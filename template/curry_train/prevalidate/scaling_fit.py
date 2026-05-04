"""Power-law scaling fit (skill: stage3-scaling-fit)."""

from __future__ import annotations

from typing import Callable


def kaplan_fit(sizes: list[float], losses: list[float]) -> dict[str, object]:
    """Fit L = A * N**(-alpha) + L_inf to (sizes, losses).

    Returns dict with keys A, alpha, L_inf, predict (callable), ci_width_at_target.

    Requires scipy; not imported at module load to keep the import path lean.
    """
    raise NotImplementedError(
        "kaplan_fit is a stub; reference implementation uses scipy.optimize.curve_fit. "
        "See skills/stage3-scaling-fit."
    )
