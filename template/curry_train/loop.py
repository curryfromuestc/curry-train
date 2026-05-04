"""Training-loop orchestration for curryTrain runtimes."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from curry_train.benchmark import (
    AccumulatedStepResult,
    DataFn,
    ForwardKwargsFn,
    run_accumulated_step,
)
from curry_train.primitives import GradientAccumulation
from curry_train.runtime import ModelHandle, TrainingRuntime


NextBatchFn = Callable[[], Any]
StepCallback = Callable[[int, AccumulatedStepResult, list[Any]], None]
SimpleStepCallback = Callable[[int], None]
IoWaitCallback = Callable[[float], None]


@dataclass
class TrainingLoopResult:
    """Result from a multi-step training loop."""

    losses: list[float | None] = field(default_factory=list)
    final_step: int = 0


def run_training_steps(
    runtime: TrainingRuntime,
    handle: ModelHandle,
    *,
    max_steps: int,
    start_step: int,
    accumulation: GradientAccumulation,
    next_batch: NextBatchFn,
    batch_to_data: DataFn | None = None,
    forward_kwargs: ForwardKwargsFn | None = None,
    log_every: int = 50,
    save_every: int = 5000,
    write_final_checkpoint: bool = True,
    on_io_wait: IoWaitCallback | None = None,
    on_step_start: SimpleStepCallback | None = None,
    on_step_end: StepCallback | None = None,
    log_step: Callable[[int, AccumulatedStepResult], None] | None = None,
    save_checkpoint: SimpleStepCallback | None = None,
) -> TrainingLoopResult:
    """Run optimizer steps until `max_steps`.

    Data loading and model-specific batch adaptation remain caller-owned.
    The generic loop owns repeated microbatch collection, accumulated runtime
    stepping, callback ordering, checkpoint cadence, and returned losses.
    """

    step = start_step
    losses: list[float | None] = []
    while step < max_steps:
        if on_step_start is not None:
            on_step_start(step)

        microbatches = []
        for _ in range(accumulation.steps):
            t_io_start = time.perf_counter()
            batch = next_batch()
            t_io_end = time.perf_counter()
            if on_io_wait is not None:
                on_io_wait(t_io_end - t_io_start)
            microbatches.append(batch)

        result = run_accumulated_step(
            runtime,
            handle,
            microbatches,
            accumulation,
            batch_to_data=batch_to_data,
            forward_kwargs=forward_kwargs,
        )
        step += 1
        losses.append(result.loss)

        if on_step_end is not None:
            on_step_end(step, result, microbatches)
        if log_step is not None and log_every > 0 and step % log_every == 0:
            log_step(step, result)
        if save_checkpoint is not None and save_every > 0 and step % save_every == 0:
            save_checkpoint(step)

    if save_checkpoint is not None and write_final_checkpoint:
        save_checkpoint(step)

    return TrainingLoopResult(losses=losses, final_step=step)
