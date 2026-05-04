"""MoE expert bank with EP-aware dispatch / combine.

Skill: primitive-experts. V1: stub.
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from curry_train.primitives.topk_router import RouteInfo


class Experts(nn.Module):
    """Set of expert MLPs plus dispatch/combine."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_experts: int,
        *,
        activation: str = "silu",
        glu: bool = True,
        drop_path: float = 0.0,
        ep_size: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_experts = n_experts
        self.activation = activation
        self.glu = glu
        self.drop_path = drop_path
        self.ep_size = ep_size

    def forward(self, x: Any, route: RouteInfo) -> Any:
        raise NotImplementedError(
            "Experts is a V1 stub. See skills/primitive-experts. "
            "EP dispatch uses all-to-all; obtain the EP group from ParallelState."
        )
