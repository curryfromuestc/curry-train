"""Run journal + kill criteria (skills: stage5-run-journal, stage3-kill-criterion)."""

from __future__ import annotations

import collections
import json
import time
from pathlib import Path
from typing import Any, Callable, Optional


class Run:
    """Context manager that owns a run's journal directory.

    Usage:
        with Run(cfg) as run:
            for step, batch in enumerate(loader):
                ...
                run.log_metric(step=step, loss=loss.item(), grad_norm=gn)
            run.record_final({"final_loss": last_loss})
    """

    def __init__(self, cfg: Any, run_dir: str | Path | None = None) -> None:
        self.cfg = cfg
        if run_dir is None:
            base = getattr(cfg.paths, "runs", "runs") if hasattr(cfg, "paths") else "runs"
            name = getattr(cfg.experiment, "name", "default") if hasattr(cfg, "experiment") else "default"
            run_dir = Path(base) / name / _now_id()
        self.run_dir = Path(run_dir)
        self._metrics_writer = None
        self._events_writer = None
        self._final: dict[str, Any] = {}

    def __enter__(self) -> "Run":
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._write_static_metadata()
        self._metrics_writer = (self.run_dir / "metrics.jsonl").open("a")
        self._events_writer = (self.run_dir / "events.jsonl").open("a")
        self.log_event("start")
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> None:
        status = "ok" if exc is None else f"failed:{exc_type.__name__}"
        (self.run_dir / "final.json").write_text(
            json.dumps({"status": status, **self._final}, indent=2, default=str)
        )
        self.log_event("end", status=status)
        if self._metrics_writer is not None:
            self._metrics_writer.close()
        if self._events_writer is not None:
            self._events_writer.close()

    def log_metric(self, *, step: int, **fields: Any) -> None:
        if self._metrics_writer is None:
            return
        self._metrics_writer.write(
            json.dumps({"ts": time.time(), "step": step, **fields}, default=str) + "\n"
        )

    def log_event(self, kind: str, **fields: Any) -> None:
        if self._events_writer is None:
            return
        self._events_writer.write(
            json.dumps({"ts": time.time(), "kind": kind, **fields}, default=str) + "\n"
        )

    def record_final(self, summary: dict[str, Any]) -> None:
        self._final = dict(summary)

    def _write_static_metadata(self) -> None:
        try:
            from omegaconf import OmegaConf

            (self.run_dir / "config.yaml").write_text(OmegaConf.to_yaml(self.cfg))
        except Exception:
            (self.run_dir / "config.yaml").write_text(
                json.dumps(self.cfg, indent=2, default=str)
            )
        (self.run_dir / "git_sha.txt").write_text(_git_sha())
        (self.run_dir / "git_dirty.diff").write_text(_git_diff())
        seed = getattr(self.cfg, "seed", None) if not isinstance(self.cfg, dict) else self.cfg.get("seed")
        (self.run_dir / "seed.txt").write_text(str(seed))
        (self.run_dir / "env.txt").write_text(_env_summary())


class KillCriteria:
    """Composable kill criteria; raise PrematureExit when triggered.

    See skills/stage3-kill-criterion for guidance on which criteria to enable.
    """

    def __init__(self, criteria: list[Callable[["RunState"], Optional[str]]]) -> None:
        self.criteria = criteria

    def check(self, state: "RunState") -> Optional[str]:
        for criterion in self.criteria:
            reason = criterion(state)
            if reason is not None:
                return reason
        return None


class RunState:
    """Lightweight snapshot passed to KillCriteria each step."""

    def __init__(self) -> None:
        self.step: int = 0
        self.recent_losses: collections.deque[float] = collections.deque(maxlen=2000)


# --- private helpers ---


def _now_id() -> str:
    return time.strftime("%Y-%m-%d_%H-%M-%S")


def _git_sha() -> str:
    try:
        import subprocess

        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        return (out.stdout or "unknown").strip()
    except Exception:
        return "unknown"


def _git_diff() -> str:
    try:
        import subprocess

        out = subprocess.run(
            ["git", "diff", "--no-color"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        return out.stdout or ""
    except Exception:
        return ""


def _env_summary() -> str:
    import platform
    import sys

    lines = [
        f"python: {sys.version.split()[0]}",
        f"platform: {platform.platform()}",
    ]
    try:
        import torch

        lines.append(f"torch: {torch.__version__}")
        if torch.cuda.is_available():
            lines.append(f"cuda: {torch.version.cuda}")
            lines.append(f"gpu: {torch.cuda.get_device_name(0)}")
            lines.append(f"gpu_count: {torch.cuda.device_count()}")
    except Exception:
        lines.append("torch: not available")
    return "\n".join(lines) + "\n"
