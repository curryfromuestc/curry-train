"""curryTrain: lightweight training infrastructure for research models."""

from curry_train.benchmark import AccumulatedStepResult, run_accumulated_step
from curry_train.loop import TrainingLoopResult, run_training_steps
from curry_train.models import (
    ModelSpec,
    create_runtime,
    get_model,
    list_models,
    register_model,
)
from curry_train.runtime import (
    ForwardBackwardResult,
    ModelHandle,
    OptimizerStepResult,
    RuntimeConfig,
    TrainingRuntime,
)

__all__ = [
    "ForwardBackwardResult",
    "AccumulatedStepResult",
    "ModelHandle",
    "ModelSpec",
    "OptimizerStepResult",
    "RuntimeConfig",
    "TrainingRuntime",
    "TrainingLoopResult",
    "create_runtime",
    "get_model",
    "list_models",
    "register_model",
    "run_accumulated_step",
    "run_training_steps",
]
