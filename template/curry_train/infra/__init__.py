"""Cross-stage infrastructure: config, tracking, journal, preflight.

These modules are the glue between the runtime / primitives layer and
the methodology stages defined in the curryTrain skill set.
"""

from curry_train.infra.preflight import (
    PreflightError,
    run_preflight,
    assert_zero_grad_idempotent,
    assert_train_eval_mode_clean,
    assert_input_shape_contract,
    assert_init_loss_is_reasonable,
    assert_grad_flows_to_inputs,
    assert_no_leak_in_data_pipeline,
    assert_dropout_off_in_eval,
    assert_optimizer_groups_cover_all_params,
)
from curry_train.infra.tracking import (
    TrackingBackend,
    TensorBoardBackend,
    CompositeBackend,
)
from curry_train.infra.journal import Run, KillCriteria

__all__ = [
    "PreflightError",
    "run_preflight",
    "assert_zero_grad_idempotent",
    "assert_train_eval_mode_clean",
    "assert_input_shape_contract",
    "assert_init_loss_is_reasonable",
    "assert_grad_flows_to_inputs",
    "assert_no_leak_in_data_pipeline",
    "assert_dropout_off_in_eval",
    "assert_optimizer_groups_cover_all_params",
    "TrackingBackend",
    "TensorBoardBackend",
    "CompositeBackend",
    "Run",
    "KillCriteria",
]
