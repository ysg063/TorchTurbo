"""Benchmark packed KDA training steps under TorchTurbo FSDP2 on Ascend.

Launch with torchrun -m scripts.benchmarks.benchmark_kda_e2e_npu.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from itertools import accumulate
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor, distribute_tensor
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from torchturbo.engine import EngineConfig, TorchTurboEngine
from torchturbo.engine.distributed import init_process_group_if_needed
from torchturbo.models.base import TurboModel
from torchturbo.parallel import FSDPParallelPlan, FSDPPlanSpec
from torchturbo.runtime import TurboDevice, get_device_runtime

from .benchmark_kda_kcp_npu import DIM, _attention_paths, _report_environment

CONV_SIZE = 4
VOCAB_SIZE = 1024


class _KDABlock(nn.Module):
    def __init__(self, heads: int) -> None:
        super().__init__()
        width = heads * DIM
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.conv = nn.Parameter(torch.empty(3, width, CONV_SIZE))
        self.decay = nn.Linear(width, width, bias=False)
        self.beta = nn.Linear(width, heads, bias=False)
        self.a_log = nn.Parameter(torch.empty(heads))
        self.dt_bias = nn.Parameter(torch.empty(width))
        self.out_norm = nn.RMSNorm(DIM, eps=1e-6)
        self.gate = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, hidden, attention):
        x = self.norm(hidden)
        q, k, v = self.qkv(x).unflatten(-1, (3, -1, DIM)).unbind(2)
        y = attention(
            q, k, v, self.decay(x).unflatten(-1, (-1, DIM)), self.beta(x).float(),
            self.a_log.float(), self.dt_bias.float(), self.conv,
        )
        y = self.out_norm(y).flatten(2) * self.gate(x).sigmoid()
        return hidden + self.out(y)


class _KDALanguageModel(TurboModel, PreTrainedModel):
    config_class = PretrainedConfig

    def __init__(self, config: PretrainedConfig) -> None:
        # KDA handles its own attention dispatch without Transformers FlashAttention.
        config._attn_implementation = "eager"
        super().__init__(config)
        self.embed = nn.Embedding(VOCAB_SIZE, config.hidden_size)
        self.layers = nn.ModuleList(
            _KDABlock(config.num_attention_heads) for _ in range(config.num_hidden_layers)
        )
        self.norm = nn.RMSNorm(config.hidden_size, eps=1e-6)
        self.lm_head = nn.Linear(config.hidden_size, VOCAB_SIZE, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    @classmethod
    def get_default_parallel_plan(cls, **kwargs: Any) -> FSDPParallelPlan:
        return FSDPParallelPlan(plan={"layers.*": FSDPPlanSpec(activation_checkpoint=True)})

    @torch.no_grad()
    def on_materialized(self) -> None:
        # Generate one global parameter at a time so initialization is independent of SP and world size.
        rng = torch.Generator(device="cpu").manual_seed(1234)
        for name, param in self.named_parameters():
            value = torch.empty(param.shape, dtype=torch.float32, device="cpu")
            if name.endswith("norm.weight"):
                value.fill_(1)
            elif name.endswith("a_log"):
                value.uniform_(0, 0.3, generator=rng)
            elif name.endswith("dt_bias"):
                value.uniform_(-7, -5, generator=rng)
            else:
                std = 0.1 if name == "embed.weight" else value.size(-1) ** -0.5
                value.normal_(std=std, generator=rng)
            value = value.to(param.device)
            if isinstance(param, DTensor):
                value = distribute_tensor(value, param.device_mesh, param.placements, src_data_rank=None)
            param.copy_(value)

    def forward(self, input_ids, attention, **kwargs):
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x, attention)
        return CausalLMOutput(logits=self.lm_head(self.norm(x)))


def _setup(args):
    config = EngineConfig(parallel_plan=FSDPParallelPlan(sp_size=args.sp_size))
    config.activation_checkpointing.enabled = args.checkpoint
    engine = TorchTurboEngine(config)
    model_config = PretrainedConfig(
        hidden_size=args.heads * DIM, num_attention_heads=args.heads, num_hidden_layers=args.layers,
        vocab_size=VOCAB_SIZE, tie_word_embeddings=False,
    )
    # prepare_model always loads a checkpoint. Register the synthetic model after materialization.
    engine.model = engine.build_model(
        "kda-benchmark", model_cls=_KDALanguageModel,
        init_kwargs={"config": model_config}, load_weights=False,
    )
    engine.model.train()
    engine.prepare_optimizer(lr=1e-4, weight_decay=0.01)
    device = engine.device_runtime.device
    dp = engine.get_dp_info()
    rng = torch.Generator(device="cpu").manual_seed(2026 + dp["dp_rank"])
    ids = torch.randint(VOCAB_SIZE, (1, sum(args.lengths)), generator=rng, device="cpu").to(device)
    host = torch.tensor(list(accumulate(args.lengths, initial=0)), dtype=torch.long, device="cpu")
    cu = host.to(device=device, dtype=torch.int32)
    # The synthetic batch is fixed. Keep its host metadata outside FSDP's input transfer.
    group = engine.get_sp_info()["sp_group"]
    ulysses, kcp = _attention_paths(args.backend, host, cu, group, CONV_SIZE)
    batch = dict(
        input_ids=ids, labels=ids.clone(), cu_seq_lens_q=cu, cu_seq_lens_k=cu,
        max_length_q=max(args.lengths), max_length_k=max(args.lengths),
    )
    return engine, {"ulysses": dict(batch, attention=ulysses), "kcp": dict(batch, attention=kcp)}


def _backward(engine, batch):
    engine.optimizer.zero_grad(set_to_none=True)
    loss, outputs = engine.compute_loss(engine.model, batch.copy(), return_outputs=True)
    # Match TorchTurbo's SFT adapters when num_items_in_batch is not provided.
    loss = loss * engine.get_sp_info()["sp_size"]
    loss.backward()
    return loss.detach(), outputs.logits.detach()


def _check(engine, batches, tolerance):
    def run(path):
        loss, logits = _backward(engine, batches[path])
        values = {"loss": loss, "logits": logits}
        for name, param in engine.model.named_parameters():
            grad = param.grad
            if grad is None:
                raise RuntimeError(f"Missing gradient for {name} on {path}")
            values[name] = grad.to_local() if isinstance(grad, DTensor) else grad
        return values

    # No optimizer update between passes. Sum squared norms over the FSDP shards.
    ref = run("ulysses")
    actual = run("kcp")
    norms = []
    for name, value in ref.items():
        value = value.float()
        norms.extend([(actual[name].float() - value).square().sum(), value.square().sum()])
    norms = torch.stack(norms).reshape(-1, 2)
    dist.all_reduce(norms)
    errors = (norms[:, 0] / norms[:, 1].clamp_min(1e-16)).sqrt().tolist()
    report = dict(zip(ref, errors, strict=True))
    worst = max(report, key=report.get)
    if dist.get_rank() == 0:
        print(json.dumps(dict(
            loss_rel=report["loss"], logits_rel_l2=report["logits"],
            worst_tensor=worst, worst_rel_l2=report[worst],
        )), flush=True)
    failures = {name: error for name, error in report.items() if not math.isfinite(error) or error > tolerance}
    if failures:
        raise RuntimeError(f"End-to-end KCP check failed: {failures}")
    engine.optimizer.zero_grad(set_to_none=True)


def _step(engine, batch):
    loss, logits = _backward(engine, batch)
    del logits
    engine.optimizer.step()
    return loss


def _measure(engine, batch, args):
    runtime = engine.device_runtime
    for _ in range(args.warmup):
        _step(engine, batch)
    runtime.synchronize()
    torch.npu.reset_peak_memory_stats()
    times = []
    losses = []
    for _ in range(args.windows):
        dist.barrier()
        runtime.synchronize()
        start = time.perf_counter()
        for _ in range(args.steps):
            losses.append(_step(engine, batch))
        runtime.synchronize()
        times.append(1000 * (time.perf_counter() - start) / args.steps)
    stats = torch.tensor([*times, torch.npu.max_memory_allocated() / 2**20], device=runtime.device)
    dist.all_reduce(stats, op=dist.ReduceOp.MAX)
    *times, peak = stats.tolist()
    losses = torch.stack(losses).float()
    dist.all_reduce(losses)
    losses /= dist.get_world_size()
    if not losses.isfinite().all().item():
        raise RuntimeError("Non-finite training loss")
    ms = statistics.median(times)
    dp_size = engine.get_dp_info()["dp_size"]
    tokens = sum(args.lengths) * dp_size
    return dict(
        **vars(args), world_size=dist.get_world_size(), dp_size=dp_size,
        median_step_ms=ms, window_step_ms=times, peak_allocated_mib=peak,
        global_tokens_per_step=tokens, global_tokens_per_s=1000 * tokens / ms,
        first_loss=losses[0].item(), last_loss=losses[-1].item(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("fla", "ascendc"), required=True)
    parser.add_argument("--path", choices=("ulysses", "kcp"), required=True)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--lengths", nargs="+", type=int, default=[4096])
    world = int(os.environ.get("WORLD_SIZE", "1"))
    parser.add_argument("--sp-size", type=int, default=world)
    parser.add_argument("--checkpoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--windows", type=int, default=5)
    parser.add_argument("--steps", type=int, default=5, help="Consecutive optimizer steps per window.")
    parser.add_argument("--tolerance", type=float, default=0.05)
    args = parser.parse_args()
    if args.sp_size < 2 or world % args.sp_size or args.heads % args.sp_size:
        parser.error("SP size must be >= 2 and divide world size and head count.")
    if min(args.heads, args.layers, args.warmup, args.windows, args.steps, *args.lengths) < 1:
        parser.error("All counts and lengths must be positive.")
    tokens = sum(args.lengths)
    if tokens % args.sp_size or tokens // args.sp_size < CONV_SIZE - 1 or tokens == len(args.lengths):
        parser.error("Need equal SP shards of at least 3 tokens and at least one next-token target.")
    if not 0 < args.tolerance < math.inf:
        parser.error("Tolerance must be finite and positive.")
    if get_device_runtime().turbo_device != TurboDevice.NPU:
        parser.error("This benchmark requires Ascend NPU.")
    init_process_group_if_needed()
    try:
        _report_environment()
        engine, batches = _setup(args)
        _check(engine, batches, args.tolerance)
        result = _measure(engine, batches[args.path], args)
        if dist.get_rank() == 0:
            print(json.dumps(result), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
