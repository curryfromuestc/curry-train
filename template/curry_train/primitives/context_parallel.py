"""Context-parallel attention (skill: primitive-context-parallel). V1: stub."""

from __future__ import annotations

from typing import Any

import torch.nn as nn


class ContextParallel(nn.Module):
    """Wrap an inner attention so the sequence dim is sharded via Ring Attention."""

    def __init__(
        self,
        inner_attention: nn.Module,
        *,
        cp_group: Any | None = None,
        pattern: str = "ring",  # "ring" | "double_ring"
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.inner_attention = inner_attention
        self.cp_group = cp_group
        self.pattern = pattern
        self.causal = causal

    @classmethod
    def wrap(cls, inner_attention: nn.Module, **kwargs: Any) -> "ContextParallel":
        return cls(inner_attention, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            "ContextParallel is a V1 stub. Reference: Liu et al. 2023 "
            "'Ring Attention'; see skills/primitive-context-parallel."
        )
