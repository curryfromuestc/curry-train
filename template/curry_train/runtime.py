"""Runtime protocols and shared result types for curryTrain."""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, runtime_checkable


@dataclass(frozen=True)
class RuntimeConfig:
    """Backend-independent runtime configuration."""

    backend: str = "local"
    model_name: str | None = None
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class ModelHandle:
    """Opaque model handle returned by a runtime."""

    name: str
    model: Any
    runtime_state: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ForwardBackwardResult:
    """Result from a forward/backward training microstep."""

    loss: float | None = None
    step: int | None = None
    tokens: int | None = None
    raw: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class OptimizerStepResult:
    """Result from an optimizer update."""

    ok: bool = True
    grad_norm: float | None = None
    zero_grad_count: int = 0
    lr: float | list[float] | None = None
    step: int | None = None
    raw: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class TrainingRuntime(Protocol):
    """Small public training API inspired by Bumblebee's runtime layer."""

    def build_model(
        self,
        hf_path: str | None = None,
        cfg: Any = None,
    ) -> ModelHandle:
        """Build or return a model handle."""

    def train_mode(self, handle: ModelHandle) -> AbstractContextManager[Any]:
        """Context manager that puts a model into training mode."""

    def zero_grad(self, handle: ModelHandle) -> None:
        """Clear gradients for the model/optimizer pair."""

    def forward_backward(
        self,
        handle: ModelHandle,
        data: Any,
        loss_fn: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> ForwardBackwardResult:
        """Run forward + backward without necessarily stepping optimizer."""

    def optimizer_step(self, handle: ModelHandle, **kwargs: Any) -> OptimizerStepResult:
        """Run one optimizer update."""

    def lr_scheduler_step(self, handle: ModelHandle) -> float | list[float]:
        """Advance LR schedule and return the latest LR value(s)."""

    def save_checkpoint(
        self,
        handle: ModelHandle,
        path: str,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        """Persist model/runtime state."""

    def load_checkpoint(
        self,
        handle: ModelHandle,
        path: str,
        *,
        weights_only: bool = False,
    ) -> None:
        """Load model/runtime state."""
