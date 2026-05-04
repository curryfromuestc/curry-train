"""RMSNorm primitive (skill: primitive-rmsnorm).

Reference implementation included; this primitive is small enough that
shipping a working version makes the layer-boundary contract concrete.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root mean square layer normalization, no mean centering, no bias.

    y = x / sqrt(mean(x**2) + eps) * gamma

    Computes the reduction in fp32 to avoid bf16/fp16 underflow.
    """

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = (
            x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        )
        return (x * norm.to(x.dtype)) * self.weight
