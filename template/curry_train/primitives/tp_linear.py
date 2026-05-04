"""Tensor-parallel column / row linear layers.

Skill: primitive-tp-linear. V1: stub.
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn


class ColumnParallelLinear(nn.Module):
    """Linear with output dim sharded across TP ranks."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        tp_group: Any | None = None,
        bias: bool = False,
        gather_output: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.tp_group = tp_group
        self.bias_enabled = bias
        self.gather_output = gather_output

    def forward(self, x: Any) -> Any:
        raise NotImplementedError(
            "ColumnParallelLinear is a V1 stub. See skills/primitive-tp-linear."
        )


class RowParallelLinear(nn.Module):
    """Linear with input dim sharded across TP ranks; all-reduces outputs."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        tp_group: Any | None = None,
        bias: bool = False,
        input_is_parallel: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.tp_group = tp_group
        self.bias_enabled = bias
        self.input_is_parallel = input_is_parallel

    def forward(self, x: Any) -> Any:
        raise NotImplementedError(
            "RowParallelLinear is a V1 stub. See skills/primitive-tp-linear."
        )
