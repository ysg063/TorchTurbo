"""Compare KDA context parallelism and TorchTurbo Ulysses after Q/K/V convolution.

Run with torchrun on an Ascend host. See docs/kda_kcp_npu.md for the scope.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from importlib.metadata import PackageNotFoundError, version
from itertools import accumulate

import torch
import torch.distributed as dist

DIM = 128
SCALE = DIM**-0.5
OPTIONS = dict(
    use_qk_l2norm_in_kernel=True,
    use_beta_sigmoid_in_kernel=True,
    use_gate_in_kernel=True,
    safe_gate=True,
    lower_bound=-5.0,
)


def _report_environment() -> None:
    if dist.get_rank() != 0:
        return

    import fla

    packages = ("torch", "torch_npu", "triton", "triton-ascend", "transformers", "flash-linear-attention-npu-a3")
    versions = {"fla": fla.__version__}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    print(json.dumps({"versions": versions, "fla_path": fla.__file__}), flush=True)


def _merge(summary, cp, *, forward):
    from fla_npu.ops.ascendc import npu_merge_fwd_bwd_kernel

    # All ranks participate, including those with no continuing document.
    gathered = summary.new_empty((cp.group.size(), *summary.shape))
    dist.all_gather_into_tensor(gathered, summary, group=cp.group)
    states = summary.new_zeros((len(cp.cu_seqlens_cpu) - 1, summary.size(0), DIM, DIM))
    count = cp.pre_num_ranks if forward else cp.post_num_ranks
    if count:
        npu_merge_fwd_bwd_kernel(
            states[0 if forward else -1], gathered, count, cp.group.rank(), forward=forward,
        )
    return states


class _AscendCKCP(torch.autograd.Function):
    """Compose the AscendC training primitives for contiguous CP shards."""

    @staticmethod
    def forward(ctx, q, k, v, g, beta, a_log, bias, cp, metadata):
        from fla_npu.ops import ascendc

        cu = metadata["cu_seqlens"]
        prepared = ascendc.npu_chunk_kda_fwd_prepare(
            q, k, v, g, beta, SCALE, layout="NTD", A_log=a_log, dt_bias=bias,
            backward_mode="save", **OPTIONS, **metadata,
        )
        gk, aqk, akk, w, u, qg, kg, qg_scaled, q_hat, k_hat, qr, kr, beta_eff = prepared
        # The scan takes rank-4 tensors even when Prepare uses packed NTD.
        scan = (kg[None], w[None], u[None])
        if cp.is_last_rank:
            summary = kg.new_zeros((kg.size(0), DIM, 2 * DIM), dtype=torch.float32)
        else:
            summary = ascendc.npu_pre_process_fwd_kernel_merged(
                *scan, gk=gk[None], cu_seqlens=cu[-2:],
            )[0]
        h0 = _merge(summary, cp, forward=True)
        h, v_new, _ = ascendc.npu_chunk_fwd_h(
            *scan, gk=gk[None], initial_state=h0, use_exp2=True, **metadata,
        )
        out = ascendc.npu_chunk_kda_fwd_finalize(
            qg_scaled, aqk, v_new, h, output_layout="TND", **metadata,
        )
        ctx.cp, ctx.chunk_metadata = cp, metadata
        ctx.save_for_backward(
            q_hat, k_hat, v, g, beta_eff, a_log, bias, gk, aqk, akk, w, qg, kg, v_new[0], h[0], qr, kr,
        )
        return out[None]

    @staticmethod
    def backward(ctx, grad):
        from fla_npu.ops import ascendc

        cp, metadata = ctx.cp, ctx.chunk_metadata
        q, k, v, g, beta, a_log, bias, gk, aqk, akk, w, qg, kg, v_new, h, qr, kr = ctx.saved_tensors
        do = grad[0].transpose(0, 1).contiguous()
        daqk, dv_local, dq_raw = ascendc.npu_chunk_kda_bwd_prepare(
            aqk, v_new, do, h, scale=SCALE, layout="NTD", **metadata,
        )
        scan = (qg[None], kg[None], w[None], do[None], dv_local[None], SCALE, 64)
        if cp.is_first_rank:
            summary = kg.new_zeros((kg.size(0), DIM, 2 * DIM), dtype=torch.float32)
        else:
            # Only the CP backward summary requires gk to match qg's dtype.
            summary = ascendc.npu_pre_process_bwd_kernel_merged(
                *scan, gk=gk[None].bfloat16(), cu_seqlens=metadata["cu_seqlens"][:2],
            )
        dht = _merge(summary, cp, forward=False)
        dh, _, dv_scan = ascendc.npu_chunk_gated_delta_rule_bwd_dhu(
            *scan, gK=gk[None], dht=dht.bfloat16(), use_exp2=True, **metadata,
        )
        dq, dk, dv, db, dg, da, dbias = ascendc.npu_chunk_kda_bwd_finalize(
            q, k, v, gk, g, beta, a_log, bias.view(-1, DIM), akk, v_new, h, dh[0],
            dv_scan[0], daqk, dq_raw, scale=SCALE, use_beta_sigmoid_in_kernel=True,
            q_rstd=qr, k_rstd=kr, output_layout="NTD", **metadata,
        )
        return dq, dk, dv, dg, db, da, dbias.reshape_as(bias), None, None


def _make_paths(backend, lengths, group, device):
    host = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.long)
    cu = host.to(device=device, dtype=torch.int32)
    return _attention_paths(backend, host, cu, group)


def _attention_paths(backend, host, cu, group, conv_size=None):
    from fla.ops.cp import build_cp_context

    from torchturbo.models.modules.attention.ulysses.ulysses import (
        gather_heads_scatter_seq,
        gather_seq_scatter_heads,
    )
    from torchturbo.ops import ops

    cp = build_cp_context(
        cu, group=group, cu_seqlens_cpu=host, conv1d_kernel_size=conv_size,
    )
    size = group.size()
    if backend == "ascendc":
        from torchturbo.ops.providers.npu.kda import _chunk_indices

        local = cp.cu_seqlens_cpu.tolist()
        metadata = dict(cu_seqlens=local, chunk_indices=_chunk_indices(local))
    else:
        from fla.ops.kda import chunk_kda

    def convolve(x, weight, **kwargs):
        from fla.modules.convolution import causal_conv1d

        y, _ = causal_conv1d(x=x.flatten(2), weight=weight, activation="silu", **kwargs)
        return y.view_as(x)

    def kcp(q, k, v, g, beta, a_log, bias, conv=None):
        if conv is not None:
            q, k, v = [
                convolve(x, weight, cp_context=cp)
                for x, weight in zip((q, k, v), conv, strict=True)
            ]
        if backend == "ascendc":
            inputs = [x[0].transpose(0, 1).contiguous() for x in (q, k, v, g, beta)]
            return _AscendCKCP.apply(*inputs, a_log, bias, cp, metadata)
        out, _ = chunk_kda(
            q, k, v, g, beta, A_log=a_log, dt_bias=bias, cp_context=cp, **OPTIONS,
        )
        return out

    def ulysses(q, k, v, g, beta, a_log, bias, conv=None):
        q, k, v, g, beta = [
            gather_seq_scatter_heads(x, 1, 2, group, size) for x in (q, k, v, g, beta)
        ]
        if conv is not None:
            q, k, v = [
                convolve(x, weight.chunk(size)[group.rank()], cu_seqlens=cu, cu_seqlens_cpu=host)
                for x, weight in zip((q, k, v), conv, strict=True)
            ]
        out, _ = ops.kda(
            q.flatten(2), k.flatten(2), v.flatten(2), g, beta,
            A_log=a_log.chunk(size)[group.rank()], dt_bias=bias.chunk(size)[group.rank()],
            cu_seqlens=cu, impl=f"{backend}_kda", **OPTIONS,
        )
        return gather_heads_scatter_seq(out, 2, 1, group, size)

    return ulysses, kcp


def _inputs(tokens, heads, rank, device):
    torch.manual_seed(1234 + rank)
    shape = (1, tokens, heads, DIM)
    q, k, v, g, do = [torch.randn(shape, dtype=torch.bfloat16, device=device) for _ in range(5)]
    beta = torch.randn(shape[:-1], device=device)
    # Weak decay keeps cross-rank contributions visible in the correctness check.
    a_log = torch.linspace(0, 0.3, heads, device=device)
    bias = torch.linspace(-7, -5, heads * DIM, device=device)
    return tuple(x.requires_grad_() for x in (q, k, v, g, beta, a_log, bias)), do


def _check(paths, inputs, do, group, tolerance):
    def results(fn):
        out = fn(*inputs)
        grads = torch.autograd.grad(out, inputs, do)
        # Ulysses owns head slices and CP owns token slices. Compare full parameter gradients.
        for grad in grads[-2:]:
            dist.all_reduce(grad, group=group)
        return (out.detach(), *grads)

    def relative_l2(ref, got):
        if got.shape != ref.shape:
            raise ValueError(f"Shape mismatch: {got.shape} vs {ref.shape}")
        ref = ref.float()
        return (got.float() - ref).norm() / ref.norm().clamp_min(1e-8)

    reference, actual = map(results, paths)
    errors = [relative_l2(ref, got) for ref, got in zip(reference, actual, strict=True)]
    # A missing h0 or dht can affect only a small fraction of a long shard.
    errors.append(relative_l2(reference[0][:, :64], actual[0][:, :64]))
    errors.append(relative_l2(reference[3][:, -64:], actual[3][:, -64:]))
    errors = torch.stack(errors).nan_to_num(nan=math.inf, posinf=math.inf)
    dist.all_reduce(errors, op=dist.ReduceOp.MAX, group=group)
    names = ("out", "dq", "dk", "dv", "dg", "dbeta", "dA_log", "ddt_bias", "first_out", "last_dv")
    report = dict(zip(names, errors.tolist(), strict=True))
    if group.rank() == 0:
        print(json.dumps({"max_rank_relative_l2": report}), flush=True)
    if any(not math.isfinite(e) or e > tolerance for e in report.values()):
        raise RuntimeError(f"KCP vs Ulysses exceeded relative L2 tolerance {tolerance}: {report}")


def _measure(fn, inputs, do, group, args, backward):
    def step():
        out = fn(*inputs)
        if backward:
            torch.autograd.grad(out, inputs, do)

    for _ in range(args.warmup):
        step()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    samples = []
    for _ in range(args.iters):
        dist.barrier(group=group)
        torch.npu.synchronize()
        start = time.perf_counter()
        step()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    stats = torch.tensor([*samples, torch.npu.max_memory_allocated() / 2**20], device=do.device)
    dist.all_reduce(stats, op=dist.ReduceOp.MAX, group=group)
    *times, peak = stats.tolist()
    ms = statistics.median(times)
    if group.rank() == 0:
        print(json.dumps(dict(
            backend=args.backend, path=fn.__name__, mode="fwd_bwd" if backward else "fwd",
            world_size=group.size(), lengths=args.lengths, heads=args.heads, median_ms=ms,
            global_tokens_per_s=sum(args.lengths) * 1000 / ms, peak_allocated_mib=peak,
        )), flush=True)
    return ms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("fla", "ascendc"), required=True)
    parser.add_argument("--lengths", nargs="+", type=int, default=[4096], help="Global document lengths.")
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--tolerance", type=float, default=0.03)
    args = parser.parse_args()
    size = int(os.environ.get("WORLD_SIZE", "1"))
    if size < 2 or args.heads % size or sum(args.lengths) % size:
        parser.error("Use torchrun with >=2 ranks dividing both heads and total tokens.")
    if min(*args.lengths, args.heads, args.warmup, args.iters) < 1 or not 0 < args.tolerance < math.inf:
        parser.error("Lengths, heads, warmup, iterations and tolerance must be positive.")

    from torchturbo.ops import get_or_create_ops
    from torchturbo.runtime import TurboDevice, get_device_runtime

    runtime = get_device_runtime()
    if runtime.turbo_device != TurboDevice.NPU:
        raise RuntimeError("This benchmark requires an Ascend NPU runtime.")
    runtime.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend=runtime.dist_backend)
    try:
        _report_environment()
        get_or_create_ops(device_runtime=runtime)
        group = dist.group.WORLD
        device = torch.device("npu", torch.npu.current_device())
        paths = _make_paths(args.backend, args.lengths, group, device)
        inputs, do = _inputs(sum(args.lengths) // size, args.heads, group.rank(), device)
        _check(paths, inputs, do, group, args.tolerance)
        for backward in (False, True):
            base, cp = [_measure(fn, inputs, do, group, args, backward) for fn in paths]
            if group.rank() == 0:
                print(json.dumps({"mode": "fwd_bwd" if backward else "fwd", "ulysses_ms_over_kcp_ms": base / cp}))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
