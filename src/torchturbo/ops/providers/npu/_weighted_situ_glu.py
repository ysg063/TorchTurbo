from __future__ import annotations

from collections.abc import Iterator

import torch
import triton
import triton.language as tl
from triton.language.extra.cann import libdevice


_TILE_ROWS = 4
_TILE_COLS = 256
_MAX_GRID = 65535


@triton.jit
def _tile(row_start, row_end, WIDTH: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    tiles_per_row: tl.constexpr = tl.cdiv(WIDTH, C)
    col_tile = pid % tiles_per_row
    rows = row_start + (pid // tiles_per_row) * R + tl.arange(0, R)
    cols = col_tile * C + tl.arange(0, C)
    row_mask = rows < row_end
    mask = row_mask[:, None] & (cols[None, :] < WIDTH)
    output_offsets = rows.to(tl.int64)[:, None] * WIDTH + cols[None, :]
    input_offsets = rows.to(tl.int64)[:, None] * (2 * WIDTH) + cols[None, :]
    return rows, row_mask, col_tile, output_offsets, input_offsets, mask


@triton.jit
def _activate(gate, up, beta: tl.constexpr, linear_beta: tl.constexpr):
    tanh_gate = libdevice.tanh(gate / beta)
    sigmoid_gate = tl.sigmoid(gate)
    tanh_up = libdevice.tanh(up / linear_beta)
    activated_gate = (beta * tanh_gate) * sigmoid_gate
    activated_up = linear_beta * tanh_up
    return tanh_gate, sigmoid_gate, tanh_up, activated_gate, activated_up


@triton.jit(do_not_specialize=["row_start", "row_end"])
def _forward(
    packed, probs, output, row_start, row_end,
    WIDTH: tl.constexpr, R: tl.constexpr, C: tl.constexpr,
    beta: tl.constexpr, linear_beta: tl.constexpr,
):
    rows, row_mask, _, out, ix, mask = _tile(row_start, row_end, WIDTH, R, C)
    gate = tl.load(packed + ix, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(packed + ix + WIDTH, mask=mask, other=0.0).to(tl.float32)
    p = tl.load(probs + rows, mask=row_mask, other=0.0).to(tl.float32)
    _, _, _, g, u = _activate(gate, up, beta, linear_beta)
    tl.store(output + out, (g * u) * p[:, None], mask=mask)


@triton.jit(do_not_specialize=["row_start", "row_end", "num_rows"])
def _backward(
    packed, probs, dy_ptr, dpacked, dprobs_partial, row_start, row_end, num_rows,
    WIDTH: tl.constexpr, R: tl.constexpr, C: tl.constexpr,
    beta: tl.constexpr, linear_beta: tl.constexpr,
):
    rows, row_mask, col_tile, out, ix, mask = _tile(row_start, row_end, WIDTH, R, C)
    gate = tl.load(packed + ix, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(packed + ix + WIDTH, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + out, mask=mask, other=0.0).to(tl.float32)
    p = tl.load(probs + rows, mask=row_mask, other=0.0).to(tl.float32)
    tanh_gate, sigmoid_gate, tanh_up, g, u = _activate(gate, up, beta, linear_beta)
    dp = tl.sum(dy * (g * u), axis=1)
    tl.store(dprobs_partial + col_tile * num_rows + rows, dp, mask=row_mask)

    weighted_dy = dy * p[:, None]
    gate_derivative = sigmoid_gate * (1.0 - tanh_gate * tanh_gate) + g * (1.0 - sigmoid_gate)
    dg = (weighted_dy * u) * gate_derivative
    du = (weighted_dy * g) * (1.0 - tanh_up * tanh_up)
    tl.store(dpacked + ix, dg, mask=mask)
    tl.store(dpacked + ix + WIDTH, du, mask=mask)


def _launches(num_rows: int, width: int) -> Iterator[tuple[tuple[int], int, int]]:
    num_col_tiles = triton.cdiv(width, _TILE_COLS)
    # A single Ascend launch can cover at most _MAX_GRID tiles.
    rows_per_launch = (_MAX_GRID // num_col_tiles) * _TILE_ROWS
    for start in range(0, num_rows, rows_per_launch):
        end = min(num_rows, start + rows_per_launch)
        yield (triton.cdiv(end - start, _TILE_ROWS) * num_col_tiles,), start, end


class _WeightedSiTUGLU(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, gate_up: torch.Tensor, probs: torch.Tensor, beta: float, linear_beta: float,
    ) -> torch.Tensor:
        ctx.save_for_backward(gate_up, probs)
        ctx.beta = beta
        ctx.linear_beta = linear_beta
        num_rows, packed_width = gate_up.shape
        width = packed_width // 2
        output = gate_up.new_empty((num_rows, width))
        for grid, start, end in _launches(num_rows, width):
            _forward[grid](
                gate_up, probs, output, start, end, width, _TILE_ROWS, _TILE_COLS,
                beta, linear_beta,
            )
        return output

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        gate_up, probs = ctx.saved_tensors
        num_rows, packed_width = gate_up.shape
        width = packed_width // 2
        d_gate_up = torch.empty_like(gate_up)
        if num_rows == 0:
            return d_gate_up, torch.empty_like(probs), None, None

        grad_output = grad_output.contiguous()
        # Each tile reduces its columns in FP32. Sum the partials for each routed row.
        partials = probs.new_empty((triton.cdiv(width, _TILE_COLS), num_rows))
        for grid, start, end in _launches(num_rows, width):
            _backward[grid](
                gate_up, probs, grad_output, d_gate_up, partials, start, end, num_rows,
                width, _TILE_ROWS, _TILE_COLS, ctx.beta, ctx.linear_beta,
            )
        return d_gate_up, partials.sum(dim=0).view_as(probs), None, None


def weighted_situ_glu(
    gate_up: torch.Tensor, probs: torch.Tensor, beta: float, linear_beta: float,
) -> torch.Tensor:
    """Fuse Kimi's SiTU-GLU for packed FC1 output and FP32 routing probabilities."""
    return _WeightedSiTUGLU.apply(gate_up.contiguous(), probs.contiguous(), beta, linear_beta)
