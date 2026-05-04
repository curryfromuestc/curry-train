"""LocalTorchRuntime — single-process PyTorch backend.

Implements the curry_train.runtime.TrainingRuntime protocol. This is the
simplest concrete runtime; multi-rank and parallelism-aware runtimes
should follow the same protocol with additional setup.

Most methods are stubs in V1; they document the expected behavior so that
filling them in does not require re-deriving the protocol contract.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager
from typing import Any, Callable, Mapping

from curry_train.runtime import (
    ForwardBackwardResult,
    ModelHandle,
    OptimizerStepResult,
    RuntimeConfig,
)


class LocalTorchRuntime:
    """Single-process PyTorch runtime.

    Construct with a build_fn that returns a (model, optimizer, scheduler) triple,
    or pass them directly via build_model().
    """

    def __init__(
        self,
        config: RuntimeConfig | None = None,
        *,
        build_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config or RuntimeConfig(backend="local")
        self.build_fn = build_fn
        self._handle: ModelHandle | None = None

    def build_model(self, hf_path: str | None = None, cfg: Any = None) -> ModelHandle:
        if self.build_fn is None:
            raise RuntimeError(
                "LocalTorchRuntime needs a build_fn; pass one to __init__ "
                "or override build_model in a subclass."
            )
        bundle = self.build_fn(hf_path=hf_path, cfg=cfg)
        # Expected: dict-like with keys 'model', 'optimizer', 'scheduler' (optional)
        if not isinstance(bundle, Mapping) or "model" not in bundle:
            raise ValueError("build_fn must return a mapping with at least 'model'")
        handle = ModelHandle(
            name=str(getattr(cfg, "name", "model")),
            model=bundle["model"],
            runtime_state=bundle,
            metadata={"backend": self.config.backend},
        )
        self._handle = handle
        return handle

    @contextmanager
    def train_mode(self, handle: ModelHandle) -> AbstractContextManager[Any]:
        prev = handle.model.training
        handle.model.train()
        try:
            yield handle.model
        finally:
            handle.model.train(prev)

    def zero_grad(self, handle: ModelHandle) -> None:
        opt = self._optimizer(handle)
        opt.zero_grad(set_to_none=True)

    def forward_backward(
        self,
        handle: ModelHandle,
        data: Any,
        loss_fn: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> ForwardBackwardResult:
        # Concrete training step is intentionally model-specific. Subclass or
        # provide an override via build_fn that includes a 'train_step' callable.
        train_step = handle.runtime_state.get("train_step")
        if train_step is None:
            raise NotImplementedError(
                "LocalTorchRuntime expects build_fn to provide 'train_step'. "
                "See skills/stage1-scaffolder for the four-file model contract."
            )
        return train_step(handle, data, loss_fn=loss_fn, **kwargs)

    def optimizer_step(self, handle: ModelHandle, **kwargs: Any) -> OptimizerStepResult:
        opt = self._optimizer(handle)
        opt.step()
        return OptimizerStepResult(ok=True, lr=self._current_lr(handle))

    def lr_scheduler_step(self, handle: ModelHandle) -> float | list[float]:
        scheduler = handle.runtime_state.get("scheduler")
        if scheduler is None:
            return self._current_lr(handle)
        scheduler.step()
        return self._current_lr(handle)

    def save_checkpoint(
        self,
        handle: ModelHandle,
        path: str,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        raise NotImplementedError(
            "LocalTorchRuntime.save_checkpoint is a V1 stub. Use torch.save "
            "for a single-process baseline; for distributed runs, see "
            "primitive-dcp."
        )

    def load_checkpoint(
        self,
        handle: ModelHandle,
        path: str,
        *,
        weights_only: bool = False,
    ) -> None:
        raise NotImplementedError(
            "LocalTorchRuntime.load_checkpoint is a V1 stub."
        )

    # --- helpers ---

    def _optimizer(self, handle: ModelHandle) -> Any:
        opt = handle.runtime_state.get("optimizer")
        if opt is None:
            raise RuntimeError("ModelHandle.runtime_state is missing 'optimizer'")
        return opt

    def _current_lr(self, handle: ModelHandle) -> float | list[float]:
        opt = self._optimizer(handle)
        lrs = [g["lr"] for g in opt.param_groups]
        return lrs[0] if len(lrs) == 1 else lrs
