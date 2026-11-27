from __future__ import annotations

import torch

from ...base import OpImpl, OpImplKind
from ...registry import register_op


@register_op(
    op_name="weighted_situ_glu",
    impl_name="torch_weighted_situ_glu",
    kind=OpImplKind.NATIVE,
    priority=0,
    devices=(),
)
class TorchWeightedSiTUGLU(OpImpl):
    def __call__(
        self, gate_up: torch.Tensor, probs: torch.Tensor, *, beta: float, linear_beta: float,
    ) -> torch.Tensor:
        """Activate packed [rows, 2 * width] projections with FP32 row weights [rows, 1]."""
        gate, up = gate_up.float().chunk(2, dim=-1)
        activated_gate = beta * (gate / beta).tanh() * gate.sigmoid()
        activated_up = linear_beta * (up / linear_beta).tanh()
        return (activated_gate * activated_up * probs).to(gate_up.dtype)
