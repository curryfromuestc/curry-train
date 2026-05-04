"""Grouped-query attention with rotary positional embedding.

Skill: primitive-gqattention. V1: stub.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch.nn as nn


@dataclass(frozen=True)
class RoPEConfig:
    """Rotary positional-embedding parameters."""

    base: int = 10000
    scaling: str | None = None  # "linear" | "dynamic_ntk" | "yarn" | None
    scaling_factor: float = 1.0


class GQAttention(nn.Module):
    """Grouped-query attention.

    Shape contract:
        input  x: (B, N, d_model)
        output  : (B, N, d_model)

    For tensor parallelism, q/k/v projections are ColumnParallel and the
    output projection is RowParallel; see primitive-tp-linear.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        *,
        rope: RoPEConfig | None = None,
        causal: bool = True,
        attn_backend: str = "sdpa",  # "sdpa" | "flash" | "triton_flash"
    ) -> None:
        super().__init__()
        if n_heads % n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.rope = rope or RoPEConfig()
        self.causal = causal
        self.attn_backend = attn_backend

    def forward(self, x: Any, *, attn_mask: Any | None = None, kv_cache: Any | None = None) -> Any:
        raise NotImplementedError(
            "GQAttention is a V1 stub. See skills/primitive-gqattention."
        )
