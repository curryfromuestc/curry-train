"""Pipeline-parallel schedule (skill: primitive-pipeline-schedule). V1: stub."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch.nn as nn


@dataclass
class PipelineStepResult:
    """Result of one optimizer step under a pipeline schedule."""

    loss: float | None
    micro_count: int
    bubble_seconds: float
    raw: dict[str, Any]


class PipelineSchedule:
    """Coordinate forward / backward across PP stages."""

    def __init__(
        self,
        *,
        kind: str = "1F1B",  # "1F1B" | "interleaved" | "gpipe"
        n_microbatches: int,
        stages: Sequence[nn.Module],
        pp_group: Any | None = None,
    ) -> None:
        if kind not in {"1F1B", "interleaved", "gpipe"}:
            raise ValueError(f"unknown schedule kind {kind!r}")
        self.kind = kind
        self.n_microbatches = n_microbatches
        self.stages = list(stages)
        self.pp_group = pp_group

    def train_step(self, microbatches: Sequence[Any]) -> PipelineStepResult:
        raise NotImplementedError(
            "PipelineSchedule.train_step is a V1 stub. "
            "Reference: Megatron-LM core/pipeline_parallel/schedules.py; "
            "see skills/primitive-pipeline-schedule."
        )
