"""Compute-budget estimator (skill: stage3-compute-budget)."""

from __future__ import annotations


def estimate_run_cost(
    *,
    n_params: float,
    t_tokens: float,
    gpus: int,
    gpu_tflops: float,
    mfu: float = 0.4,
    dollar_per_gpu_hour: float = 1.5,
) -> dict[str, float]:
    """Estimate FLOPs, wall time, and dollar cost for a run.

    Uses the Kaplan approximation FLOPs ≈ 6 * N * T for transformers.
    MFU defaults to 0.4 (typical for dense transformer on A100/H100); set
    lower for MoE / SNN / CNN-heavy models.
    """
    if mfu <= 0 or mfu > 1:
        raise ValueError(f"mfu must be in (0, 1], got {mfu}")
    if n_params <= 0 or t_tokens <= 0 or gpus <= 0 or gpu_tflops <= 0:
        raise ValueError("all of n_params, t_tokens, gpus, gpu_tflops must be positive")
    flops = 6.0 * n_params * t_tokens
    aggregate_tflops = gpus * gpu_tflops * mfu
    wall_seconds = flops / (aggregate_tflops * 1e12)
    wall_hours = wall_seconds / 3600.0
    dollar_cost = wall_hours * gpus * dollar_per_gpu_hour
    return {
        "flops": flops,
        "wall_seconds": wall_seconds,
        "wall_hours": wall_hours,
        "wall_days": wall_hours / 24.0,
        "dollar_cost": dollar_cost,
    }
