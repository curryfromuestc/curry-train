"""muP coord check (skill: stage3-mup-coord-check)."""

from __future__ import annotations

from typing import Any, Callable


def coord_check(
    *,
    build_model_at_width: Callable[[int], Any],
    widths: tuple[int, ...] = (256, 512, 1024),
    num_steps: int = 3,
    batch_size: int = 8,
) -> dict[int, dict[str, dict[int, dict[str, float]]]]:
    """Run a few training steps at each width; record per-layer activation stats.

    Returns nested dict[width][layer_name][step] -> {"std": float, "mean": float, ...}.

    The caller plots width-overlaid curves; the skill documents the pass
    criterion: width curves should overlap.
    """
    raise NotImplementedError(
        "coord_check is a stub; see skills/stage3-mup-coord-check."
    )
