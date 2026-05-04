"""White-box numerical comparison helpers."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class ScalarComparison:
    name: str
    actual: float
    expected: float
    abs_diff: float
    passed: bool


@dataclass(frozen=True)
class TensorComparison:
    name: str
    shape_match: bool
    max_abs_diff: float
    mean_abs_diff: float
    cosine_similarity: float | None
    passed: bool


@dataclass
class WhiteBoxReport:
    """Collection of scalar/tensor comparisons."""

    scalars: list[ScalarComparison] = field(default_factory=list)
    tensors: list[TensorComparison] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(item.passed for item in self.scalars + self.tensors)

    def add_scalar(self, item: ScalarComparison) -> None:
        self.scalars.append(item)

    def add_tensor(self, item: TensorComparison) -> None:
        self.tensors.append(item)


def compare_scalars(
    name: str,
    actual: float,
    expected: float,
    *,
    atol: float = 1e-6,
) -> ScalarComparison:
    diff = abs(float(actual) - float(expected))
    return ScalarComparison(
        name=name,
        actual=float(actual),
        expected=float(expected),
        abs_diff=diff,
        passed=diff <= atol,
    )


def compare_tensors(
    name: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> TensorComparison:
    actual_t = actual.detach().float().cpu()
    expected_t = expected.detach().float().cpu()
    shape_match = actual_t.shape == expected_t.shape
    if not shape_match:
        return TensorComparison(
            name=name,
            shape_match=False,
            max_abs_diff=float("inf"),
            mean_abs_diff=float("inf"),
            cosine_similarity=None,
            passed=False,
        )

    diff = (actual_t - expected_t).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    mean_abs = float(diff.mean().item()) if diff.numel() else 0.0
    actual_flat = actual_t.reshape(-1)
    expected_flat = expected_t.reshape(-1)
    cosine = None
    if actual_flat.numel() and actual_flat.norm() > 0 and expected_flat.norm() > 0:
        cosine = float(
            torch.nn.functional.cosine_similarity(
                actual_flat, expected_flat, dim=0
            ).item()
        )
    return TensorComparison(
        name=name,
        shape_match=True,
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        cosine_similarity=cosine,
        passed=bool(torch.allclose(actual_t, expected_t, atol=atol, rtol=rtol)),
    )
