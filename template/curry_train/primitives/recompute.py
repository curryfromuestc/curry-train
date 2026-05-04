"""Activation checkpointing primitive (skill: primitive-recompute).

V1: stub. Reference implementation uses
torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=False).
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn


class Recompute(nn.Module):
    """Wrap an inner module so its forward activations are recomputed in backward.

    Implementations should delegate to torch.utils.checkpoint.checkpoint with
    use_reentrant=False unless an explicit reason exists to differ.
    """

    def __init__(self, inner: nn.Module, *, enabled: bool = True) -> None:
        super().__init__()
        self.inner = inner
        self.enabled = enabled

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            "Recompute is a V1 stub. Implement using "
            "torch.utils.checkpoint.checkpoint with use_reentrant=False; "
            "see skills/primitive-recompute."
        )
