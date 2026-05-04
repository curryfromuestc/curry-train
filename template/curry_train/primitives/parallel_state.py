"""Centralized parallelism topology and process groups.

Skill: primitive-parallel-state. V1: stub.
"""

from __future__ import annotations

from typing import Any


class ParallelState:
    """Singleton-ish state for DP / TP / PP / EP / CP groups.

    Initialized once after torchrun's world is up; consumed by every
    other parallelism primitive.
    """

    _instance: "ParallelState | None" = None

    def __init__(
        self,
        *,
        dp_size: int = 1,
        tp_size: int = 1,
        pp_size: int = 1,
        ep_size: int = 1,
        cp_size: int = 1,
    ) -> None:
        self.dp_size = dp_size
        self.tp_size = tp_size
        self.pp_size = pp_size
        self.ep_size = ep_size
        self.cp_size = cp_size
        self._initialized = False

    @classmethod
    def init(cls, **kwargs: Any) -> "ParallelState":
        raise NotImplementedError(
            "ParallelState.init is a V1 stub. Should call "
            "torch.distributed.init_process_group and create per-axis "
            "groups; see skills/primitive-parallel-state."
        )

    @classmethod
    def get(cls) -> "ParallelState":
        if cls._instance is None:
            raise RuntimeError("ParallelState not initialized; call init() first")
        return cls._instance

    def get_dp_group(self) -> Any:
        raise NotImplementedError

    def get_tp_group(self) -> Any:
        raise NotImplementedError

    def get_pp_group(self) -> Any:
        raise NotImplementedError

    def get_ep_group(self) -> Any:
        raise NotImplementedError

    def get_cp_group(self) -> Any:
        raise NotImplementedError

    def is_first_pp_stage(self) -> bool:
        raise NotImplementedError

    def is_last_pp_stage(self) -> bool:
        raise NotImplementedError
