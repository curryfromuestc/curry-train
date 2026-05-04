"""Benchmark orchestration helpers for curryTrain runtimes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from curry_train.primitives import GradientAccumulation
from curry_train.runtime import (
    ForwardBackwardResult,
    ModelHandle,
    OptimizerStepResult,
    TrainingRuntime,
)


ForwardKwargsFn = Callable[[Any, int], dict[str, Any]]
DataFn = Callable[[Any], Any]


@dataclass
class AccumulatedStepResult:
    """Result for one optimizer step made from one or more microbatches."""

    loss: float | None
    tokens: int
    micro_steps: int
    forward_results: list[ForwardBackwardResult] = field(default_factory=list)
    optimizer: OptimizerStepResult | None = None
    lr: float | list[float] | None = None

    @property
    def step(self) -> int | None:
        if self.forward_results:
            return self.forward_results[-1].step
        return self.optimizer.step if self.optimizer is not None else None


def run_accumulated_step(
    runtime: TrainingRuntime,
    handle: ModelHandle,
    microbatches: Sequence[Any] | Iterable[Any],
    accumulation: GradientAccumulation,
    *,
    batch_to_data: DataFn | None = None,
    forward_kwargs: ForwardKwargsFn | None = None,
) -> AccumulatedStepResult:
    """Run one optimizer update from accumulated microbatches.

    Runtime-specific batch structure stays outside this helper. Callers can
    provide a `batch_to_data` adapter and per-microbatch `forward_kwargs`.
    """

    batches = list(microbatches)
    if len(batches) != accumulation.steps:
        raise ValueError(
            f"expected {accumulation.steps} microbatches, got {len(batches)}"
        )

    forward_results: list[ForwardBackwardResult] = []
    total_tokens = 0
    with runtime.train_mode(handle):
        for micro_step, batch in enumerate(batches):
            data = batch_to_data(batch) if batch_to_data is not None else batch
            kwargs = accumulation.train_step_kwargs(micro_step)
            kwargs["step_optimizer"] = False
            if forward_kwargs is not None:
                kwargs.update(forward_kwargs(batch, micro_step))
            result = runtime.forward_backward(handle, data, **kwargs)
            forward_results.append(result)
            if result.tokens is not None:
                total_tokens += int(result.tokens)

        optimizer = runtime.optimizer_step(handle)
        lr = runtime.lr_scheduler_step(handle)

    return AccumulatedStepResult(
        loss=forward_results[-1].loss if forward_results else None,
        tokens=total_tokens,
        micro_steps=len(forward_results),
        forward_results=forward_results,
        optimizer=optimizer,
        lr=lr,
    )
