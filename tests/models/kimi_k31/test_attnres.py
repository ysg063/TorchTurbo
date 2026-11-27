from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from torchturbo.models.kimi_k31.modeling_kimi_k31 import mix_attention_residuals


def test_mix_attention_residuals_matches_torch_formula():
    completed = torch.tensor([[[1.0, 4.0], [-1.0, 2.0]]])
    current = torch.tensor([[[3.0, 1.0], [2.0, -2.0]]])
    score_norm = nn.RMSNorm(2, eps=1e-5)
    score_proj = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        score_norm.weight.copy_(torch.tensor([1.0, 0.75]))
        score_proj.weight.copy_(torch.tensor([[0.0, 1.0]]))

    score_a = score_proj(score_norm(completed))
    score_b = score_proj(score_norm(current))
    weight = (score_a - score_b).sigmoid()
    expected = weight * completed + (1 - weight) * current

    assert mix_attention_residuals(current, (), score_norm, score_proj) is current
    torch.testing.assert_close(
        mix_attention_residuals(current, (completed,), score_norm, score_proj), expected
    )


@pytest.mark.parametrize("device_type", ["cuda", "npu"])
def test_fla_attnres_bf16_forward_and_gradients(monkeypatch, device_type):
    accelerator = torch.cuda if device_type == "cuda" else pytest.importorskip("torch_npu").npu
    if not accelerator.is_available():
        pytest.skip(f"{device_type} is required")
    fla_attnres = pytest.importorskip("fla.ops.attnres")
    device = torch.device(device_type)
    torch.manual_seed(23)
    hidden_size = 7168
    residuals = tuple(
        torch.randn(1, 17, hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)
        for _ in range(9)
    )
    completed, current = residuals[:-1], residuals[-1]
    score_norm = nn.RMSNorm(hidden_size, eps=1e-5, device=device, dtype=torch.bfloat16)
    score_proj = nn.Linear(hidden_size, 1, bias=False, device=device, dtype=torch.bfloat16)
    parameters = (*residuals, score_proj.weight, score_norm.weight)

    states = torch.stack(residuals, dim=-2).float()
    normalized = F.rms_norm(states, (hidden_size,), score_norm.weight.float(), score_norm.eps)
    scores = (normalized * score_proj.weight.float().flatten()).sum(dim=-1)
    expected = (states * scores.softmax(dim=-1).unsqueeze(-1)).sum(dim=-2).to(current.dtype)

    fused_attnres = Mock(wraps=fla_attnres.fused_attnres)
    monkeypatch.setattr(fla_attnres, "fused_attnres", fused_attnres)
    actual = mix_attention_residuals(current, completed, score_norm, score_proj)
    assert fused_attnres.call_count == 1
    for actual_residual, original_residual in zip(
        fused_attnres.call_args.kwargs["residuals"], residuals, strict=True
    ):
        assert actual_residual is original_residual

    grad_output = torch.randn_like(expected)
    expected_grads = torch.autograd.grad(expected, parameters, grad_output)
    actual_grads = torch.autograd.grad(actual, parameters, grad_output)
    for got, ref in zip((actual, *actual_grads), (expected, *expected_grads), strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        error = (got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)
        assert error.item() < 0.02
