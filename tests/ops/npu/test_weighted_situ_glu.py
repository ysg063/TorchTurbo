from __future__ import annotations

import pytest
import torch
from torch.utils.checkpoint import checkpoint

pytest.importorskip("torch_npu")

from torchturbo.ops import OpDispatcher, OpPolicy, registry
from torchturbo.runtime.npu import NpuRuntime


@pytest.mark.parametrize("num_rows", [0, 257])
def test_npu_weighted_situ_glu_matches_eager_with_checkpoint(num_rows: int) -> None:
    width = 3072
    beta, linear_beta = 3.0, 21.0
    fused_ops = OpDispatcher(device_runtime=NpuRuntime(), registry=registry, default_policy=OpPolicy.CUSTOM)
    native_ops = OpDispatcher(device_runtime=NpuRuntime(), registry=registry, default_policy=OpPolicy.NATIVE)
    torch.manual_seed(1234)
    gate_up = torch.randn(num_rows, 2 * width, dtype=torch.bfloat16, device="npu")
    probs = torch.rand(num_rows, 1, dtype=torch.float32, device="npu")
    # Exercise saturation and the probability derivative at zero probability.
    gate_up[::7] *= 32
    probs[::5] = 0
    gate_up.requires_grad_()
    probs.requires_grad_()
    grad_output = torch.randn_like(gate_up[:, :width])

    actual = checkpoint(
        fused_ops.weighted_situ_glu,
        gate_up, probs, beta=beta, linear_beta=linear_beta, use_reentrant=False,
    )
    actual_grads = torch.autograd.grad(actual, (gate_up, probs), grad_output)
    expected = native_ops.weighted_situ_glu(gate_up, probs, beta=beta, linear_beta=linear_beta)
    expected_grads = torch.autograd.grad(expected, (gate_up, probs), grad_output)

    for result, reference in zip((actual, *actual_grads), (expected, *expected_grads), strict=True):
        assert result.shape == reference.shape
        assert result.dtype == reference.dtype
        if num_rows:
            result, reference = result.float(), reference.float()
            rel_error = (result - reference).norm() / reference.norm()
            assert rel_error.item() < 5e-4
