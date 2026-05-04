"""ZeRO / FSDP wrapper (skill: primitive-distributed-optimizer). V1: stub."""

from __future__ import annotations

from typing import Any

import torch.nn as nn


class DistributedOptimizer:
    """Wrap a model with FSDP / ZeRO sharding.

    Reference implementation should delegate to PyTorch's FSDP
    (torch.distributed.fsdp.FullyShardedDataParallel) or DeepSpeed.
    """

    @staticmethod
    def wrap(
        model: nn.Module,
        *,
        sharding: str = "full",  # "no_shard" | "shard_grad_op" | "full"
        mixed_precision: str = "bf16",
        cpu_offload: bool = False,
        backward_prefetch: str = "backward_pre",
        use_orig_params: bool = True,
    ) -> nn.Module:
        raise NotImplementedError(
            "DistributedOptimizer.wrap is a V1 stub. Reference: "
            "torch.distributed.fsdp.FullyShardedDataParallel; "
            "see skills/primitive-distributed-optimizer."
        )
