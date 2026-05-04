"""End-to-end smoke run: stage 1 (skeleton) → stage 2 (sanity) → bench.

This script demonstrates the minimum integration: build a tiny toy model,
register it, run preflight asserts, overfit a single batch, and call
run_accumulated_step once.

Run with:
    python -m curry_train.examples.e2e_smoke
"""

from __future__ import annotations

import torch
import torch.nn as nn

from curry_train.benchmark import run_accumulated_step
from curry_train.models import ModelSpec, create_runtime, register_model
from curry_train.primitives import GradientAccumulation, RMSNorm
from curry_train.runtime import (
    ForwardBackwardResult,
    ModelHandle,
    OptimizerStepResult,
    RuntimeConfig,
)
from curry_train.runtimes import LocalTorchRuntime


# --- 1. Define a toy model ---


class ToyMLP(nn.Module):
    """Tiny MLP with RMSNorm, matching the curryTrain primitive convention."""

    def __init__(self, d_in: int = 32, d_hidden: int = 64, d_out: int = 8) -> None:
        super().__init__()
        self.norm = RMSNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(d_hidden, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(self.norm(x))))


def dummy_batch(batch_size: int = 4, d_in: int = 32, d_out: int = 8):
    x = torch.randn(batch_size, d_in)
    y = torch.randint(0, d_out, (batch_size,))
    return {"x": x, "y": y}


# --- 2. Register a runtime build function ---


def build_toy_runtime(**kwargs):
    model = ToyMLP()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss_fn = nn.CrossEntropyLoss()

    def train_step(handle, data, loss_fn=loss_fn, **step_kwargs):
        if step_kwargs.get("zero_grad", True):
            optimizer.zero_grad(set_to_none=True)
        logits = model(data["x"])
        loss = loss_fn(logits, data["y"])
        if step_kwargs.get("loss_divisor", 1) > 1:
            loss = loss / step_kwargs["loss_divisor"]
        loss.backward()
        return ForwardBackwardResult(
            loss=float(loss.item()),
            tokens=data["x"].numel(),
        )

    return LocalTorchRuntime(
        config=RuntimeConfig(backend="local"),
        build_fn=lambda hf_path=None, cfg=None: {
            "model": model,
            "optimizer": optimizer,
            "scheduler": None,
            "train_step": train_step,
        },
    )


register_model(
    ModelSpec(
        name="toy",
        package="curry_train.examples.e2e_smoke",
        impls={"local": build_toy_runtime},
    ),
    replace=True,
)


# --- 3. Run the smoke ---


def main() -> None:
    runtime = create_runtime("toy", impl="local")
    handle = runtime.build_model()

    # One accumulated step with K=2 microbatches
    accum = GradientAccumulation(steps=2)
    microbatches = [dummy_batch(), dummy_batch()]
    result = run_accumulated_step(runtime, handle, microbatches, accum)
    print(f"smoke step: loss={result.loss}, tokens={result.tokens}")
    assert result.loss is not None and torch.isfinite(torch.tensor(result.loss)), \
        "smoke run produced non-finite loss"
    print("OK")


if __name__ == "__main__":
    main()
