"""Run the TorchTurbo training path with CPU stand-ins for device kernels."""

import os
import sys
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank, init_file, checkpoint, world_size):
    from scripts.benchmarks import benchmark_kda_e2e_npu as bench
    from torchturbo.runtime.cpu import CpuRuntime
    import torchturbo.runtime.runtime as runtime

    runtime._SELECTED_RUNTIME = CpuRuntime()
    torch.set_num_threads(1)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size,
        timeout=timedelta(seconds=45),
    )

    def context(cu, *, group, conv1d_kernel_size, cu_seqlens_cpu):
        assert group is not dist.group.WORLD
        assert cu.tolist() == cu_seqlens_cpu.tolist() == [0, 7, 32]
        assert conv1d_kernel_size == 4
        return group

    def conv(x, weight, activation, cp_context=None, cu_seqlens=None, cu_seqlens_cpu=None):
        if cp_context is not None:
            assert cp_context is engine.get_sp_info()["sp_group"]
            assert cu_seqlens is None and cu_seqlens_cpu is None
        else:
            assert cu_seqlens.tolist() == cu_seqlens_cpu.tolist() == [0, 7, 32]
        assert x.shape == ((1, 16, 256) if cp_context else (1, 32, 128))
        assert weight.shape == (x.size(-1), 4)
        return x * weight[:, -1], None

    def kda(q, k, v, g, beta, A_log, dt_bias, **kwargs):
        scale = A_log[None, None, :, None] + dt_bias.view(1, 1, -1, 128)
        return (q + k + v + g + beta.unsqueeze(-1) + scale).to(q.dtype), None

    sys.modules["fla.ops.cp"] = SimpleNamespace(build_cp_context=context)
    sys.modules["fla.ops.kda"] = SimpleNamespace(chunk_kda=kda)
    sys.modules["fla.modules.convolution"] = SimpleNamespace(causal_conv1d=conv)
    try:
        args = SimpleNamespace(
            heads=2, layers=2, lengths=[7, 25], sp_size=2, checkpoint=checkpoint, backend="fla",
            warmup=1, windows=2, steps=2, path="kcp" if checkpoint else "ulysses",
        )
        engine, batches = bench._setup(args)
        assert isinstance(engine.model.layers[0], torch.distributed.fsdp.FSDPModule)
        assert engine.get_dp_info()["dp_rank"] == rank // args.sp_size
        ids = batches["kcp"]["input_ids"]
        gathered = [torch.empty_like(ids) for _ in range(world_size)]
        dist.all_gather(gathered, ids)
        for peer, row in enumerate(gathered):
            assert torch.equal(ids, row) == (peer // args.sp_size == rank // args.sp_size)
        bench._check(engine, batches, 0.05)
        before = engine.model.embed.weight.to_local().detach().clone()
        torch.npu = SimpleNamespace(reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 0)
        result = bench._measure(engine, batches[args.path], args)
        assert result["global_tokens_per_step"] == 32 * (world_size // args.sp_size)
        assert result["global_tokens_per_s"] > 0
        assert not torch.equal(before, engine.model.embed.weight.to_local())
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("checkpoint,world_size", [(False, 2), (True, 4)])
def test_fsdp2_training_step(tmp_path, checkpoint, world_size):
    pytest.importorskip("transformers")
    mp.spawn(_worker, args=(str(tmp_path / "store"), checkpoint, world_size), nprocs=world_size)
