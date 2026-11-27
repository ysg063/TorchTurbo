#!/usr/bin/env python3
"""Compare eager, recomputed and Triton-Ascend weighted SiTU-GLU.

Example:
    torchrun --standalone --nproc-per-node=16 benchmark_situ_glu_npu.py
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
import time
from collections.abc import Callable
from functools import partial
from types import ModuleType

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint


BETA = 4.0
LINEAR_BETA = 25.0
MIB = 1024**2
MAX_GRID = 65535
KINDS = ("torch_eager", "torch_recompute", "triton_ascend")
Operation = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
Inputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def torch_eager(gate_up: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """Match Kimi's FP32 activation and weighting before the BF16 cast."""
    gate, up = gate_up.chunk(2, dim=-1)
    gate = gate.float()
    activated_gate = BETA * (gate / BETA).tanh() * gate.sigmoid()
    activated_up = LINEAR_BETA * (up.float() / LINEAR_BETA).tanh()
    return (activated_gate * activated_up * probs).to(gate_up.dtype)


class TorchRecompute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, probs: torch.Tensor, chunk_rows: int) -> torch.Tensor:
        ctx.save_for_backward(gate_up, probs)
        ctx.chunk_rows = chunk_rows
        rows, packed_width = gate_up.shape
        output = gate_up.new_empty((rows, packed_width // 2))
        for start in range(0, rows, chunk_rows):
            sl = slice(start, start + chunk_rows)
            output[sl] = torch_eager(gate_up[sl], probs[sl])
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        gate_up, probs = ctx.saved_tensors
        rows, packed_width = gate_up.shape
        width = packed_width // 2
        d_gate_up = torch.empty_like(gate_up)
        d_probs = torch.empty_like(probs)
        for start in range(0, rows, ctx.chunk_rows):
            sl = slice(start, start + ctx.chunk_rows)
            gate, up = gate_up[sl].float().chunk(2, dim=-1)
            tanh_gate, sigmoid_gate = (gate / BETA).tanh(), gate.sigmoid()
            tanh_up = (up / LINEAR_BETA).tanh()
            activated_gate = (BETA * tanh_gate) * sigmoid_gate
            activated_up = LINEAR_BETA * tanh_up
            dy = grad_output[sl].float()
            weighted_dy = dy * probs[sl]
            gate_derivative = sigmoid_gate * (1.0 - tanh_gate.square())
            gate_derivative = gate_derivative + activated_gate * (1.0 - sigmoid_gate)
            d_gate_up[sl, :width] = weighted_dy * activated_up * gate_derivative
            d_gate_up[sl, width:] = weighted_dy * activated_gate * (1.0 - tanh_up.square())
            d_probs[sl] = (dy * (activated_gate * activated_up)).sum(dim=-1, keepdim=True)
        return d_gate_up, d_probs, None


def torch_recompute(
    gate_up: torch.Tensor, probs: torch.Tensor, *, chunk_rows: int,
) -> torch.Tensor:
    return TorchRecompute.apply(gate_up, probs, chunk_rows)


def make_triton_ascend(tile_rows: int, tile_cols: int) -> tuple[Operation, str]:
    # Triton-Ascend 3.2.2 resolves JIT dependencies from module globals.
    global tl, libdevice, _tile, _activate

    import triton
    import triton.language as tl
    from triton.language.extra.cann import libdevice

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

    def launches(rows: int, width: int):
        col_tiles = triton.cdiv(width, tile_cols)
        rows_per_launch = (MAX_GRID // col_tiles) * tile_rows
        for start in range(0, rows, rows_per_launch):
            end = min(rows, start + rows_per_launch)
            yield (triton.cdiv(end - start, tile_rows) * col_tiles,), start, end

    class FusedSiTU(torch.autograd.Function):
        @staticmethod
        def forward(ctx, gate_up: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
            ctx.save_for_backward(gate_up, probs)
            rows, packed_width = gate_up.shape
            width = packed_width // 2
            output = gate_up.new_empty((rows, width))
            for grid, start, end in launches(rows, width):
                _forward[grid](
                    gate_up, probs, output, start, end, width, tile_rows, tile_cols, BETA, LINEAR_BETA,
                )
            return output

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            gate_up, probs = ctx.saved_tensors
            rows, packed_width = gate_up.shape
            width = packed_width // 2
            d_gate_up = torch.empty_like(gate_up)
            if rows == 0:
                return d_gate_up, torch.empty_like(probs)
            grad_output = grad_output.contiguous()
            partials = probs.new_empty((triton.cdiv(width, tile_cols), rows))
            for grid, start, end in launches(rows, width):
                _backward[grid](
                    gate_up, probs, grad_output, d_gate_up, partials, start, end, rows,
                    width, tile_rows, tile_cols, BETA, LINEAR_BETA,
                )
            return d_gate_up, partials.sum(dim=0).view_as(probs)

    return FusedSiTU.apply, triton.__version__


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=("npu", "cpu"), default="npu")
    parser.add_argument("--rows", type=int, nargs="+", default=[8192, 65536], help="Routed expert rows per rank.")
    parser.add_argument("--hidden-size", type=int, default=3072, help="Width of one FC1 half.")
    parser.add_argument("--impl", nargs="+", choices=KINDS)
    parser.add_argument("--checkpoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--chunk-rows", type=int, default=1024)
    parser.add_argument("--tile-rows", type=int, default=4)
    parser.add_argument("--tile-cols", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--check-rows", type=int, default=257)
    parser.add_argument("--check-error", type=float, default=0.005, help="Maximum relative L2 error per gradient.")
    parser.add_argument("--check-only", action="store_true", help="Run only the small correctness cases.")
    parser.add_argument("--local-rank", "--local_rank", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.impl is None:
        args.impl = KINDS if args.device == "npu" else KINDS[:2]
    if args.device == "cpu" and "triton_ascend" in args.impl:
        parser.error("triton_ascend requires an NPU.")
    if min(*args.rows, args.hidden_size, args.chunk_rows, args.iters, args.check_rows) < 1:
        parser.error("Row counts, widths, --iters and --check-rows must be positive.")
    if args.warmup < 0 or args.check_error <= 0:
        parser.error("Require a nonnegative warmup count and positive check error.")
    for tile in (args.tile_rows, args.tile_cols):
        if tile < 1 or tile & (tile - 1):
            parser.error("Triton tile sizes must be positive powers of two.")
    if (args.hidden_size + args.tile_cols - 1) // args.tile_cols > MAX_GRID:
        parser.error("The hidden size requires too many column tiles for an Ascend launch.")
    return args


def make_inputs(rows: int, width: int, device: torch.device, *, check: bool = False) -> Inputs:
    gate_up = torch.randn(rows, 2 * width, device=device, dtype=torch.bfloat16)
    probs = torch.rand(rows, 1, device=device, dtype=torch.float32) * 0.3
    if check:
        # Exercise saturation and ensure d_probs is computed for zero probabilities.
        gate_up[::7] *= 32
        probs[::5] = 0
    grad_output = torch.randn(rows, width, device=device, dtype=torch.bfloat16)
    return gate_up.requires_grad_(), probs.requires_grad_(), grad_output


def forward(op: Operation, inputs: Inputs, use_checkpoint: bool) -> torch.Tensor:
    gate_up, probs, _ = inputs
    if use_checkpoint:
        return checkpoint(op, gate_up, probs, use_reentrant=False, preserve_rng_state=False)
    return op(gate_up, probs)


def backward(output: torch.Tensor, inputs: Inputs) -> tuple[torch.Tensor, torch.Tensor]:
    gate_up, probs, grad_output = inputs
    return torch.autograd.grad(output, (gate_up, probs), grad_output)


def check_correctness(
    op: Operation, inputs: Inputs, args: argparse.Namespace,
    name: str, rank: int,
) -> dict[str, float]:
    expected = forward(torch_eager, inputs, False)
    expected_gate_up, expected_prob = backward(expected, inputs)
    actual = forward(op, inputs, args.checkpoint)
    actual_gate_up, actual_prob = backward(actual, inputs)
    values = (actual, *actual_gate_up.chunk(2, dim=-1), actual_prob)
    references = (expected, *expected_gate_up.chunk(2, dim=-1), expected_prob)
    errors = {}
    for label, got, ref in zip(("out", "dgate", "dup", "dprob"), values, references, strict=True):
        if got.shape != ref.shape or got.dtype != ref.dtype:
            raise AssertionError(f"{name} rank={rank}: {label} has the wrong shape or dtype.")
        got, ref = got.detach().float(), ref.detach().float()
        error = ((got - ref).norm() / ref.norm().clamp_min(1e-12)).item()
        if not math.isfinite(error) or error > args.check_error:
            raise AssertionError(f"{name} rank={rank}: {label} relative L2 error {error:.3e}")
        errors[label] = error
    return errors


def measure(
    op: Operation, inputs: Inputs, args: argparse.Namespace, npu: ModuleType | None,
) -> dict[str, float]:
    synchronize = npu.synchronize if npu is not None else lambda: None
    synchronize()
    if dist.is_initialized():
        dist.barrier()
    elapsed = []
    for _ in range(args.iters):
        start = time.perf_counter()
        backward(forward(op, inputs, args.checkpoint), inputs)
        synchronize()
        elapsed.append((time.perf_counter() - start) * 1000.0)
    result = {"step_ms": statistics.median(elapsed)}
    if npu is not None:
        npu.empty_cache()
        synchronize()
        base = npu.memory_allocated()
        npu.reset_peak_memory_stats()
        output = forward(op, inputs, args.checkpoint)
        synchronize()
        fwd_peak = npu.max_memory_allocated()
        fwd_live = npu.memory_allocated()
        grads = backward(output, inputs)
        synchronize()
        step_peak = npu.max_memory_allocated()
        del output, grads
        result.update(
            base_mib=base / MIB,
            fwd_peak_extra_mib=(fwd_peak - base) / MIB,
            fwd_live_extra_mib=(fwd_live - base) / MIB,
            step_peak_extra_mib=(step_peak - base) / MIB,
            step_peak_total_mib=step_peak / MIB,
        )
    return result


def report(name: str, result: dict[str, float], rank: int, world_size: int) -> None:
    records = [result] if world_size == 1 else [{} for _ in range(world_size)]
    if world_size > 1:
        dist.all_gather_object(records, result)
    if rank == 0:
        worst = {key: max(record[key] for record in records) for key in result}
        metrics = []
        if "step_ms" in result:
            median = statistics.median(record["step_ms"] for record in records)
            metrics.append(f"step_ms(rank_median/max)={median:.2f}/{worst['step_ms']:.2f}")
        errors = "/".join(f"{worst[key]:.2e}" for key in ("out", "dgate", "dup", "dprob"))
        metrics.append(f"rel_l2(out/dgate/dup/dprob)={errors}")
        metrics.extend(f"{key}={value:.1f}" for key, value in worst.items() if key.endswith("_mib"))
        print(f"{name:16} " + "  ".join(metrics), flush=True)


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(args.local_rank)))
    npu = None
    versions = [f"torch={torch.__version__}"]
    device = torch.device("cpu")
    if args.device == "npu":
        import torch_npu

        npu = torch_npu.npu
        if local_rank >= npu.device_count():
            raise RuntimeError(f"LOCAL_RANK={local_rank}, only {npu.device_count()} NPUs are visible.")
        npu.set_device(local_rank)
        device = torch.device("npu", local_rank)
        versions.append(f"torch_npu={torch_npu.__version__}")
    ops = {"torch_eager": torch_eager, "torch_recompute": partial(torch_recompute, chunk_rows=args.chunk_rows)}
    if "triton_ascend" in args.impl:
        ops["triton_ascend"], triton_version = make_triton_ascend(args.tile_rows, args.tile_cols)
        versions.append(f"triton={triton_version}")

    if world_size > 1:
        dist.init_process_group("gloo")
    try:
        if rank == 0:
            print(
                f"{' '.join(versions)} device={args.device} ranks={world_size} dtype=bf16 "
                f"checkpoint={args.checkpoint} chunk_rows={args.chunk_rows} "
                f"tile={args.tile_rows}x{args.tile_cols} warmup={args.warmup} iters={args.iters}",
                flush=True,
            )
        for rows in args.rows:
            torch.manual_seed(1234 + rank)
            check_rows = min(rows, args.check_rows)
            if not args.check_only:
                inputs = make_inputs(rows, args.hidden_size, device)
            if rank == 0:
                print(f"\nM_local={rows} I={args.hidden_size} check_rows={check_rows}", flush=True)
            for name in args.impl:
                if rank == 0:
                    print(f"Checking {name}...", flush=True)
                if rank != 0:
                    dist.barrier()
                torch.manual_seed(4321 + rank)
                check_inputs = make_inputs(check_rows, args.hidden_size, device, check=True)
                check_op = ops[name]
                if name == "torch_recompute":
                    check_chunk = min(args.chunk_rows, max(1, check_rows // 2))
                    check_op = partial(torch_recompute, chunk_rows=check_chunk)
                result = check_correctness(check_op, check_inputs, args, name, rank)
                del check_inputs
                if not args.check_only:
                    for _ in range(args.warmup):
                        backward(forward(ops[name], inputs, args.checkpoint), inputs)
                if rank == 0 and world_size > 1:
                    if npu is not None:
                        npu.synchronize()
                    dist.barrier()
                if not args.check_only:
                    result.update(measure(ops[name], inputs, args, npu))
                report(name, result, rank, world_size)
            if not args.check_only:
                del inputs
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
