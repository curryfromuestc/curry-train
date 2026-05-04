"""Top-K MoE router (skill: primitive-topk-router). V1: stub."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch.nn as nn


@dataclass
class RouteInfo:
    """Output of the router; consumed by Experts.

    expert_indices: (B, N, K) — which expert each token slot routes to.
    expert_weights: (B, N, K) — gating weights for combining expert outputs.
    capacity_mask:  (B, N, K) — 1 if the slot is kept under capacity.
    aux_loss: scalar, added to main loss when aux_loss_weight > 0.
    """

    expert_indices: Any
    expert_weights: Any
    capacity_mask: Any
    aux_loss: Any


class TopKRouter(nn.Module):
    """Compute per-token routing to top-K of E experts."""

    def __init__(
        self,
        d_model: int,
        n_experts: int,
        *,
        top_k: int = 2,
        capacity_factor: float = 1.25,
        aux_loss_weight: float = 0.01,
        jitter_noise: float = 0.0,
    ) -> None:
        super().__init__()
        if top_k > n_experts:
            raise ValueError("top_k cannot exceed n_experts")
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor
        self.aux_loss_weight = aux_loss_weight
        self.jitter_noise = jitter_noise

    def forward(self, x: Any) -> RouteInfo:
        raise NotImplementedError(
            "TopKRouter is a V1 stub. See skills/primitive-topk-router."
        )
