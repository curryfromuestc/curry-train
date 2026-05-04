"""Gradient accumulation primitive shared by runtimes and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class GradientAccumulation:
    """Microbatch schedule for one optimizer step."""

    steps: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.steps, int) or self.steps < 1:
            raise ValueError(
                f"gradient accumulation steps must be an integer >= 1, got {self.steps!r}"
            )

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        key: str = "gradient_accumulation_steps",
    ) -> "GradientAccumulation":
        training = config.get("training", {})
        if not isinstance(training, Mapping):
            raise TypeError("config['training'] must be a mapping")
        return cls(int(training.get(key, 1)))

    @property
    def enabled(self) -> bool:
        return self.steps > 1

    def is_first(self, micro_step: int) -> bool:
        self._validate_micro_step(micro_step)
        return micro_step == 0

    def is_last(self, micro_step: int) -> bool:
        self._validate_micro_step(micro_step)
        return micro_step == self.steps - 1

    @property
    def loss_divisor(self) -> int:
        return self.steps

    def train_step_kwargs(
        self,
        micro_step: int,
        *,
        collect_metrics_on_last: bool = True,
    ) -> dict[str, Any]:
        """Return kwargs matching `CSLATrainer.train_step` microbatch controls."""

        last = self.is_last(micro_step)
        return {
            "zero_grad": self.is_first(micro_step),
            "sync_gradients": last,
            "step_optimizer": last,
            "loss_divisor": self.loss_divisor,
            "collect_metrics": last if collect_metrics_on_last else False,
        }

    def _validate_micro_step(self, micro_step: int) -> None:
        if not 0 <= micro_step < self.steps:
            raise IndexError(
                f"micro_step must be in [0, {self.steps}), got {micro_step}"
            )
