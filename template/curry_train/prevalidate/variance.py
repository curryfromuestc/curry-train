"""Multi-seed variance utilities (skill: stage3-multi-seed-variance)."""

from __future__ import annotations

import math
from typing import Any, Callable


def multi_seed_run(
    config: Any,
    n_seeds: int,
    *,
    train_fn: Callable[[Any], Any],
) -> dict[str, Any]:
    """Run the same config with n_seeds different seeds.

    Returns dict with per_seed_metrics, mean, std (sample std with ddof=1), n.
    """
    raise NotImplementedError(
        "multi_seed_run is a stub; see skills/stage3-multi-seed-variance."
    )


def compare_arms(arm_b: dict[str, float], arm_v: dict[str, float]) -> str:
    """Return a one-line variance-aware verdict comparing two arm summaries.

    arm_b and arm_v must each contain at least 'mean' and 'std'.
    """
    if "mean" not in arm_b or "std" not in arm_b or "mean" not in arm_v or "std" not in arm_v:
        return "verdict: unknown — arms must each have 'mean' and 'std'"
    pooled = math.sqrt((arm_b["std"] ** 2 + arm_v["std"] ** 2) / 2.0)
    delta = arm_v["mean"] - arm_b["mean"]
    if pooled == 0.0:
        return "verdict: unknown — pooled std is zero (single seed?)"
    if abs(delta) > 2 * pooled:
        direction = "better" if delta > 0 else "worse"
        return f"verdict: V {direction} (Δ {delta:+.4f}, pooled σ {pooled:.4f}, |Δ| > 2σ)"
    return f"verdict: indistinguishable (Δ {delta:+.4f}, pooled σ {pooled:.4f}, |Δ| ≤ 2σ)"
