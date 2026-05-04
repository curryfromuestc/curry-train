"""Distributed checkpoint primitive (skill: primitive-dcp). V1: stub."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class DCP:
    """Wrapper around torch.distributed.checkpoint."""

    @staticmethod
    def save(state: dict[str, Any], checkpoint_id: str | Path) -> None:
        raise NotImplementedError(
            "DCP.save is a V1 stub. Reference: torch.distributed.checkpoint.save; "
            "see skills/primitive-dcp."
        )

    @staticmethod
    def load(state: dict[str, Any], checkpoint_id: str | Path) -> None:
        raise NotImplementedError(
            "DCP.load is a V1 stub. Reference: torch.distributed.checkpoint.load."
        )
