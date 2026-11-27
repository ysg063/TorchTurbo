from __future__ import annotations

import torch

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...registry import register_op


@register_op(
    op_name="weighted_situ_glu",
    impl_name="triton_ascend_weighted_situ_glu",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class TritonAscendWeightedSiTUGLU(OpImpl):
    def available(self) -> bool:
        try:
            from triton.language.extra.cann import libdevice  # noqa: F401
        except ImportError:
            return False
        return True

    def __call__(
        self, gate_up: torch.Tensor, probs: torch.Tensor, *, beta: float, linear_beta: float,
    ) -> torch.Tensor:
        from ._weighted_situ_glu import weighted_situ_glu

        return weighted_situ_glu(gate_up, probs, beta, linear_beta)
