"""Leaky Integrate-and-Fire spiking neuron with surrogate gradient.

Skill: primitive-lif-neuron. V1: stub.

A working reference implementation exists at
/home/yanggl/code/autoresearch/csla_mt/model/spiking_neuron.py and should
be the starting point when filling this primitive in.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class SurrogateGradient(nn.Module):
    """Triangular / sigmoid / atan surrogate for the Heaviside step.

    forward: Heaviside step at threshold theta.
    backward: smooth surrogate (does NOT match the forward; that's the point).
    """

    def __init__(self, kind: str = "triangular", *, gamma: float = 1.0) -> None:
        super().__init__()
        if kind not in {"triangular", "sigmoid", "atan"}:
            raise ValueError(f"unknown surrogate kind {kind!r}")
        if gamma <= 0:
            raise ValueError(f"gamma must be positive, got {gamma}")
        self.kind = kind
        self.gamma = gamma

    def forward(self, u: torch.Tensor, theta: Any) -> torch.Tensor:
        raise NotImplementedError(
            "SurrogateGradient is a V1 stub. See "
            "/home/yanggl/code/autoresearch/csla_mt/model/spiking_neuron.py "
            "for a reference triangular implementation; "
            "skills/primitive-lif-neuron documents the variants."
        )


class LIFNeuron(nn.Module):
    """Leaky Integrate-and-Fire neuron.

    Shape contract:
        input  x: (B, N, d_model)   continuous
        output  : (B, T, N, d_model) binary spikes in {0, 1}

    Backends:
        "custom"        — pure PyTorch + torch.autograd.Function for surrogate.
        "spikingjelly"  — wrap SpikingJelly's ParametricLIFNode (multi-step).
    """

    def __init__(
        self,
        d_model: int,
        *,
        T: int = 4,
        init_theta: float = 1.0,
        init_beta: float = 0.5,
        gamma: float = 1.0,
        backend: str = "custom",  # "custom" | "spikingjelly"
    ) -> None:
        super().__init__()
        if backend not in {"custom", "spikingjelly"}:
            raise ValueError(f"unknown LIF backend {backend!r}")
        self.d_model = d_model
        self.T = T
        self.gamma = gamma
        self.backend = backend
        # Learnable per-feature parameters
        self.theta = nn.Parameter(torch.full((d_model,), float(init_theta)))
        self.beta = nn.Parameter(torch.full((d_model,), float(init_beta)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "LIFNeuron is a V1 stub. See "
            "/home/yanggl/code/autoresearch/csla_mt/model/spiking_neuron.py "
            "for the reference custom implementation."
        )
