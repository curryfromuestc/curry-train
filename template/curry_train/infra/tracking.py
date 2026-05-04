"""Tracking-backend protocol (skill: infra-tracking-backend).

Default backend is TensorBoard (zero dependency). W&B and other backends
are added by implementing the TrackingBackend protocol.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Protocol, runtime_checkable


@runtime_checkable
class TrackingBackend(Protocol):
    """Minimal interface for any experiment-tracking sink."""

    def log_metrics(self, metrics: dict[str, float], step: int) -> None: ...
    def log_artifact(self, name: str, path: str | Path) -> None: ...
    def log_config(self, cfg: dict[str, Any]) -> None: ...
    def finish(self) -> None: ...


class TensorBoardBackend:
    """Zero-dependency default; uses torch.utils.tensorboard.SummaryWriter."""

    def __init__(self, log_dir: str | Path) -> None:
        from torch.utils.tensorboard import SummaryWriter

        self._writer = SummaryWriter(log_dir=str(log_dir))

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        for key, value in metrics.items():
            self._writer.add_scalar(key, value, step)

    def log_artifact(self, name: str, path: str | Path) -> None:
        # TB has no artifact concept; record the path as text.
        self._writer.add_text(f"artifact/{name}", str(path))

    def log_config(self, cfg: dict[str, Any]) -> None:
        import json

        self._writer.add_text("config", json.dumps(cfg, indent=2, default=str))

    def finish(self) -> None:
        self._writer.close()


class CompositeBackend:
    """Fan-out backend; useful for 'TB locally + W&B for sharing'."""

    def __init__(self, backends: Iterable[TrackingBackend]) -> None:
        self.backends = list(backends)

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        for b in self.backends:
            b.log_metrics(metrics, step)

    def log_artifact(self, name: str, path: str | Path) -> None:
        for b in self.backends:
            b.log_artifact(name, path)

    def log_config(self, cfg: dict[str, Any]) -> None:
        for b in self.backends:
            b.log_config(cfg)

    def finish(self) -> None:
        for b in self.backends:
            b.finish()
