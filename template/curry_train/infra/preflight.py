"""Preflight assertions — see skills/stage1-preflight-asserts.

Each assert is a function taking (model, optimizer, ...) and returning
a list of PreflightError. None of them raise on the first failure;
run_preflight collects everything so the user fixes them in one pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable


@dataclass(frozen=True)
class PreflightError:
    code: str
    message: str
    remediation: str


def assert_zero_grad_idempotent(model: Any, optimizer: Any) -> list[PreflightError]:
    """Assert two consecutive zero_grad calls leave no parameter with .grad."""
    raise NotImplementedError(
        "stub; see skills/stage1-preflight-asserts (assert 1)"
    )


def assert_train_eval_mode_clean(model: Any) -> list[PreflightError]:
    """Toggle train/eval and confirm model.training tracks correctly."""
    raise NotImplementedError(
        "stub; see skills/stage1-preflight-asserts (assert 2)"
    )


def assert_input_shape_contract(model: Any, dummy_batch: Any, expected_out_shape: Any | None = None) -> list[PreflightError]:
    """Forward once on dummy_batch; confirm output shape matches contract."""
    raise NotImplementedError(
        "stub; see skills/stage1-preflight-asserts (assert 3)"
    )


def assert_init_loss_is_reasonable(model: Any, dummy_batch: Any, loss_fn: Any, num_classes: int) -> list[PreflightError]:
    """Confirm initial loss is within 0.7×–1.5× of -log(1/C)."""
    raise NotImplementedError(
        "stub; see skills/stage1-preflight-asserts (assert 4) "
        "and skills/stage2-init-loss-check"
    )


def assert_grad_flows_to_inputs(model: Any, dummy_batch: Any, loss_fn: Any) -> list[PreflightError]:
    """One backward; confirm every nn.Parameter has non-zero grad."""
    raise NotImplementedError(
        "stub; see skills/stage1-preflight-asserts (assert 5)"
    )


def assert_no_leak_in_data_pipeline(train_pipeline: Any, val_pipeline: Any) -> list[PreflightError]:
    """Confirm transforms were fit on train only."""
    raise NotImplementedError(
        "stub; see skills/stage1-preflight-asserts (assert 6) "
        "and skills/stage1-data-pipeline"
    )


def assert_dropout_off_in_eval(model: Any, dummy_batch: Any) -> list[PreflightError]:
    """Forward twice in eval mode; outputs must be bit-identical."""
    raise NotImplementedError(
        "stub; see skills/stage1-preflight-asserts (assert 7)"
    )


def assert_optimizer_groups_cover_all_params(model: Any, optimizer: Any) -> list[PreflightError]:
    """Confirm every nn.Parameter appears in some optimizer.param_groups[*].params."""
    raise NotImplementedError(
        "stub; see skills/stage1-preflight-asserts (assert 8)"
    )


_ALL_ASSERTS: dict[str, Callable[..., list[PreflightError]]] = {
    "zero_grad": assert_zero_grad_idempotent,
    "train_eval": assert_train_eval_mode_clean,
    "input_shape": assert_input_shape_contract,
    "init_loss": assert_init_loss_is_reasonable,
    "grad_flow": assert_grad_flows_to_inputs,
    "data_leak": assert_no_leak_in_data_pipeline,
    "dropout_eval": assert_dropout_off_in_eval,
    "optimizer_cover": assert_optimizer_groups_cover_all_params,
}


def run_preflight(
    *,
    model: Any | None = None,
    optimizer: Any | None = None,
    loss_fn: Any | None = None,
    dummy_batch: Any | None = None,
    train_pipeline: Any | None = None,
    val_pipeline: Any | None = None,
    num_classes: int | None = None,
    asserts: str | Iterable[str] = "all",
) -> list[PreflightError]:
    """Run a selected subset of asserts and collect all errors.

    Returns an empty list if everything passes.
    """
    raise NotImplementedError(
        "run_preflight is a stub; orchestrates the eight asserts above. "
        "See skills/stage1-preflight-asserts."
    )
