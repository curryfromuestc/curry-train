"""Runtime backends — concrete implementations of TrainingRuntime protocol."""

from curry_train.runtimes.local_torch import LocalTorchRuntime

__all__ = ["LocalTorchRuntime"]
