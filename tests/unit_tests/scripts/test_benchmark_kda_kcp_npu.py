"""CPU checks for packed KDA context-parallel orchestration."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from scripts.benchmarks import benchmark_kda_kcp_npu as bench


@pytest.mark.parametrize("continues", [True, False])
def test_ascendc_packed_boundaries(monkeypatch, continues):
    # Rank 1 finishes one document and begins another, or owns two complete documents.
    group = SimpleNamespace(size=lambda: 3, rank=lambda: 1)
    cp = SimpleNamespace(
        group=group, cu_seqlens_cpu=torch.tensor([0, 3, 8]),
        pre_num_ranks=int(continues), post_num_ranks=int(continues),
        is_first_rank=not continues, is_last_rank=not continues,
    )
    metadata = dict(cu_seqlens=[0, 3, 8], chunk_indices=[0, 0, 1, 0])
    q = torch.zeros(2, 8, 128, dtype=torch.bfloat16)
    beta = torch.zeros(2, 8)
    a, bias = torch.zeros(2), torch.zeros(256)
    summary = torch.ones(2, 128, 256)
    h = torch.zeros(1, 2, 2, 128, 128, dtype=q.dtype)
    aqk = q[..., :64].contiguous()
    kernels = Mock()
    kernels.npu_chunk_kda_fwd_prepare.return_value = (
        q.float(), aqk, aqk, q, q, q, q, q, q, q, beta, beta, beta,
    )
    kernels.npu_pre_process_fwd_kernel_merged.return_value = summary[None]
    kernels.npu_chunk_fwd_h.return_value = (h, q[None], None)
    kernels.npu_chunk_kda_fwd_finalize.return_value = q.transpose(0, 1).contiguous()
    kernels.npu_chunk_kda_bwd_prepare.return_value = (aqk.float(), q, q.float())
    kernels.npu_pre_process_bwd_kernel_merged.return_value = summary
    kernels.npu_chunk_gated_delta_rule_bwd_dhu.return_value = (h, None, q[None])
    kernels.npu_chunk_kda_bwd_finalize.return_value = (q, q, q, beta, q, a, bias.view(2, 128))

    def merge(state, gathered, count, rank, *, forward):
        assert gathered.shape == (3, 2, 128, 256)
        assert count == rank == 1
        state.fill_(1 if forward else 2)

    kernels.npu_merge_fwd_bwd_kernel.side_effect = merge
    monkeypatch.setitem(sys.modules, "fla_npu.ops", SimpleNamespace(ascendc=kernels))
    monkeypatch.setitem(sys.modules, "fla_npu.ops.ascendc", kernels)
    gather = Mock()
    monkeypatch.setattr(bench.dist, "all_gather_into_tensor", gather)
    inputs = tuple(x.clone().requires_grad_() for x in (q, q, q, q, beta, a, bias))
    out = bench._AscendCKCP.apply(*inputs, cp, metadata)
    assert out.shape == (1, 8, 2, 128)
    torch.autograd.grad(out.sum(), inputs)
    assert gather.call_count == 2
    assert kernels.npu_merge_fwd_bwd_kernel.call_count == 2 * int(continues)
    h0 = kernels.npu_chunk_fwd_h.call_args.kwargs["initial_state"]
    dht = kernels.npu_chunk_gated_delta_rule_bwd_dhu.call_args.kwargs["dht"]
    assert h0.dtype == torch.float32 and dht.dtype == torch.bfloat16
    assert h0[:, 0, 0, 0].tolist() == [int(continues), 0]
    assert dht[:, 0, 0, 0].tolist() == [0, 2 * int(continues)]
    if continues:
        assert kernels.npu_pre_process_fwd_kernel_merged.call_args.kwargs["cu_seqlens"] == [3, 8]
        backward = kernels.npu_pre_process_bwd_kernel_merged.call_args.kwargs
        assert backward["cu_seqlens"] == [0, 3]
        assert backward["gk"].dtype == torch.bfloat16
    else:
        kernels.npu_pre_process_fwd_kernel_merged.assert_not_called()
        kernels.npu_pre_process_bwd_kernel_merged.assert_not_called()
    finalize = kernels.npu_chunk_kda_bwd_finalize.call_args.kwargs
    assert finalize["q_rstd"] is beta and finalize["k_rstd"] is beta
