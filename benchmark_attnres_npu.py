#!/usr/bin/env python3
"""Benchmark Kimi-style block Attention Residuals on one NPU per process.

Example:
    torchrun --standalone --nproc-per-node=16 benchmark_attnres_npu.py
"""

from __future__ import annotations

import argparse
import gc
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


MIB = 1024**2
IMPLEMENTATIONS = ("torch", "torch_chunked", "fla", "fla_chunked")
Mix = Callable[..., torch.Tensor]
Inputs = tuple[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor, torch.Tensor]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=("npu", "cpu"), default="npu")
    parser.add_argument("--tokens", nargs="+", type=int, default=[4096], help="Token counts per rank.")
    parser.add_argument("--sources", nargs="+", type=int, default=[9], help="Candidate counts including current.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--hidden-size", type=int, default=7168)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--impl", nargs="+", choices=IMPLEMENTATIONS, default=list(IMPLEMENTATIONS))
    parser.add_argument("--checkpoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fla-checkpoint-level", type=int, choices=(0, 1), default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--check-tokens", type=int, default=257)
    parser.add_argument("--check-error", type=float, default=0.02, help="Maximum relative L2 error per tensor.")
    parser.add_argument("--eps", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--local-rank", "--local_rank", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(*args.tokens, args.batch_size, args.hidden_size, args.chunk_size, args.iters, args.check_tokens) < 1:
        parser.error("Token counts, sizes, --iters and --check-tokens must be positive.")
    if min(args.sources) < 2 or args.warmup < 0 or args.eps <= 0 or args.check_error <= 0:
        parser.error("Require at least two sources, nonnegative warmup, positive epsilon and positive check error.")
    if args.device == "cpu" and any(name.startswith("fla") for name in args.impl):
        parser.error("For a CPU smoke run, pass --device cpu --impl torch torch_chunked.")
    return args


def make_inputs(
    batch: int, tokens: int, hidden: int, num_sources: int, device: torch.device
) -> Inputs:
    shape = (batch, tokens, hidden)
    sources = tuple(
        torch.randn(shape, device=device, dtype=torch.bfloat16, requires_grad=True)
        for _ in range(num_sources)
    )
    query = (torch.randn(hidden, device=device) / math.sqrt(hidden)).bfloat16().requires_grad_()
    rms_weight = (1.0 + 0.1 * torch.randn(hidden, device=device)).bfloat16().requires_grad_()
    upstream_grad = torch.randn_like(sources[0])
    return sources, query, rms_weight, upstream_grad


def torch_mix(sources: tuple[torch.Tensor, ...], score_weight: torch.Tensor, eps: float) -> torch.Tensor:
    states = torch.stack(sources, dim=-2).float()
    inv_rms = (states.square().mean(dim=-1) + eps).rsqrt()
    scores = (states * score_weight).sum(dim=-1) * inv_rms
    output = (states * scores.softmax(dim=-1).unsqueeze(-1)).sum(dim=-2)
    return output.to(sources[0].dtype)


def make_mix(name: str, chunk_size: int, eps: float, fla_mix: Mix | None) -> Mix:
    def mix(query: torch.Tensor, rms_weight: torch.Tensor, *sources: torch.Tensor) -> torch.Tensor:
        # Share the FP32 casts across chunks so gradients accumulate before the BF16 cast.
        query = query.float()
        rms_weight = rms_weight.float()
        if name.startswith("fla"):
            assert fla_mix is not None

            def aggregate(chunk: tuple[torch.Tensor, ...]) -> torch.Tensor:
                return fla_mix(query=query, residuals=chunk, rms_weight=rms_weight, rms_eps=eps)
        else:
            score_weight = query * rms_weight

            def aggregate(chunk: tuple[torch.Tensor, ...]) -> torch.Tensor:
                return torch_mix(chunk, score_weight, eps)

        if not name.endswith("_chunked") or sources[0].shape[1] <= chunk_size:
            return aggregate(sources)
        chunks = zip(*(source.split(chunk_size, dim=1) for source in sources))
        return torch.cat([aggregate(chunk) for chunk in chunks], dim=1)

    return mix


def forward(mix: Mix, inputs: Inputs, recompute: bool) -> torch.Tensor:
    sources, query, rms_weight, _ = inputs
    if recompute:
        return checkpoint(mix, query, rms_weight, *sources, use_reentrant=False, preserve_rng_state=False)
    return mix(query, rms_weight, *sources)


def backward(output: torch.Tensor, inputs: Inputs) -> tuple[torch.Tensor, ...]:
    sources, query, rms_weight, upstream_grad = inputs
    return torch.autograd.grad(output, (*sources, query, rms_weight), upstream_grad)


def check_correctness(
    name: str,
    args: argparse.Namespace,
    tokens: int,
    num_sources: int,
    device: torch.device,
    fla_mix: Mix | None,
    rank: int,
) -> tuple[float, float, float]:
    torch.manual_seed(args.seed + rank)
    check_tokens = min(tokens, args.check_tokens)
    # Exercise splits and the tail even when verification uses fewer tokens than the timed run.
    check_chunk = min(args.chunk_size, max(1, check_tokens // 2))
    inputs = make_inputs(args.batch_size, check_tokens, args.hidden_size, num_sources, device)
    reference = forward(make_mix("torch", check_chunk, args.eps, None), inputs, False)
    ref_grads = backward(reference, inputs)
    result = forward(make_mix(name, check_chunk, args.eps, fla_mix), inputs, args.checkpoint)
    result_grads = backward(result, inputs)
    errors = []
    for label, actual, expected in zip(
        ("output", *(f"residual_{i}" for i in range(num_sources)), "query", "rms_weight"),
        (result, *result_grads),
        (reference, *ref_grads),
        strict=True,
    ):
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise AssertionError(f"{name} rank {rank}: wrong shape or dtype for {label}")
        actual, expected = actual.detach().float(), expected.detach().float()
        error = ((actual - expected).norm() / expected.norm().clamp_min(1e-12)).item()
        if not math.isfinite(error) or error > args.check_error:
            raise AssertionError(
                f"{name} rank {rank}: {label} relative L2 error {error:.4g} exceeds {args.check_error:.4g}"
            )
        errors.append(error)
    return errors[0], max(errors[1:-2]), max(errors[-2:])


def benchmark(
    mix: Mix,
    inputs: Inputs,
    args: argparse.Namespace,
    npu: ModuleType | None,
) -> dict[str, float]:
    synchronize = npu.synchronize if npu is not None else lambda: None
    synchronize()
    if dist.is_initialized():
        dist.barrier()

    timings = []
    for _ in range(args.iters):
        start = time.perf_counter()
        backward(forward(mix, inputs, args.checkpoint), inputs)
        synchronize()
        timings.append((time.perf_counter() - start) * 1000.0)

    result = {"step_ms": statistics.median(timings)}
    if npu is not None:
        gc.collect()
        npu.empty_cache()
        synchronize()
        base = npu.memory_allocated()
        npu.reset_peak_memory_stats()
        output = forward(mix, inputs, args.checkpoint)
        synchronize()
        forward_peak = npu.max_memory_allocated()
        forward_live = npu.memory_allocated()
        grads = backward(output, inputs)
        synchronize()
        step_peak = npu.max_memory_allocated()
        del output, grads
        result.update(
            base_mib=base / MIB,
            fwd_peak_extra_mib=(forward_peak - base) / MIB,
            fwd_live_extra_mib=(forward_live - base) / MIB,
            step_peak_extra_mib=(step_peak - base) / MIB,
            step_peak_total_mib=step_peak / MIB,
        )
    return result


def report(name: str, local: dict[str, float], rank: int, world_size: int) -> None:
    rows = [local] if world_size == 1 else [{} for _ in range(world_size)]
    if world_size > 1:
        dist.all_gather_object(rows, local)
    if rank == 0:
        worst = {key: max(row[key] for row in rows) for key in local}
        median = statistics.median(row["step_ms"] for row in rows)
        metrics = [
            f"step_ms(rank_median/max)={median:.2f}/{worst['step_ms']:.2f}",
            f"rel_l2(out/residual/weights)={worst['output_error']:.2e}/"
            f"{worst['residual_error']:.2e}/{worst['weight_error']:.2e}",
        ]
        metrics.extend(f"{key}={value:.1f}" for key, value in worst.items() if key.endswith("_mib"))
        print(f"{name:14} " + "  ".join(metrics), flush=True)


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
            raise RuntimeError(f"LOCAL_RANK={local_rank} but only {npu.device_count()} NPUs are visible.")
        npu.set_device(local_rank)
        device = torch.device("npu", local_rank)
        versions.append(f"torch_npu={torch_npu.__version__}")
    fla_mix = None
    if any(name.startswith("fla") for name in args.impl):
        try:
            import fla
            from fla.ops.attnres import fused_attnres
        except ImportError as exc:
            raise RuntimeError(
                "The FLA comparison needs fla-org/flash-linear-attention with its Triton-Ascend "
                "AttnRes backend. To run only PyTorch, pass --impl torch torch_chunked."
            ) from exc
        fla_mix = partial(fused_attnres, checkpoint_level=args.fla_checkpoint_level)
        versions.append(f"fla={fla.__version__}")

    if world_size > 1:
        dist.init_process_group("gloo")
    try:
        if rank == 0:
            print(
                f"{' '.join(versions)} device={args.device} ranks={world_size} dtype=bf16 "
                f"checkpoint={args.checkpoint} fla_checkpoint_level={args.fla_checkpoint_level} "
                f"chunk_size={args.chunk_size} warmup={args.warmup} iters={args.iters}",
                flush=True,
            )
        for tokens in args.tokens:
            for num_sources in args.sources:
                torch.manual_seed(args.seed + rank)
                inputs = make_inputs(args.batch_size, tokens, args.hidden_size, num_sources, device)
                if rank == 0:
                    print(
                        f"\nB={args.batch_size} T_local={tokens} D={args.hidden_size} sources={num_sources}",
                        flush=True,
                    )
                for name in args.impl:
                    if rank == 0:
                        print(f"Checking and warming up {name}...", flush=True)
                    # Let rank zero populate the shared Triton cache before other ranks compile.
                    if rank != 0:
                        dist.barrier()
                    mix = make_mix(name, args.chunk_size, args.eps, fla_mix)
                    errors = check_correctness(name, args, tokens, num_sources, device, fla_mix, rank)
                    for _ in range(args.warmup):
                        backward(forward(mix, inputs, args.checkpoint), inputs)
                    if rank == 0 and world_size > 1:
                        if npu is not None:
                            npu.synchronize()
                        dist.barrier()
                    result = benchmark(mix, inputs, args, npu)
                    result.update(zip(("output_error", "residual_error", "weight_error"), errors, strict=True))
                    report(name, result, rank, world_size)
                del inputs
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
