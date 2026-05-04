"""Smith LR range test (skill: stage3-lr-range-test).

Sweep the learning rate exponentially over a few hundred mini-batches and
record the smoothed loss to identify the steepest-descent point.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable


def lr_range_test(
    *,
    model: Any,
    loader: Iterable[Any],
    optimizer: Any,
    loss_fn: Callable[..., Any],
    lr_start: float = 1e-7,
    lr_end: float = 1.0,
    num_steps: int = 500,
    smooth_beta: float = 0.98,
    diverge_factor: float = 4.0,
) -> tuple[list[float], list[float]]:
    """Run a single pass with exponentially increasing LR.

    Returns (lrs, smoothed_losses). The caller plots and picks the LR at
    the steepest descent, then divides by 10 (Smith's empirical rule).

    Stops early when smoothed loss exceeds diverge_factor * min_loss_so_far.
    """
    raise NotImplementedError(
        "lr_range_test is a stub; see skills/stage3-lr-range-test for the "
        "reference implementation outline."
    )
