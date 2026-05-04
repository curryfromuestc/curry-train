"""Composable primitives for curryTrain models.

Most primitives are V1 stubs whose interface is fixed and whose body
raises NotImplementedError. Each primitive maps 1:1 to a skill at
plugins://curry-train/skills/primitive-<name>/.
"""

from curry_train.primitives.grad_accum import GradientAccumulation
from curry_train.primitives.recompute import Recompute
from curry_train.primitives.gqattention import GQAttention, RoPEConfig
from curry_train.primitives.topk_router import TopKRouter, RouteInfo
from curry_train.primitives.experts import Experts
from curry_train.primitives.parallel_state import ParallelState
from curry_train.primitives.distributed_optimizer import DistributedOptimizer
from curry_train.primitives.hf_bridge import (
    HFBridge,
    HFBridgeError,
    NetworkUnavailable,
    offline_download_instructions,
)
from curry_train.primitives.dcp import DCP
from curry_train.primitives.tp_linear import ColumnParallelLinear, RowParallelLinear
from curry_train.primitives.pipeline_schedule import PipelineSchedule, PipelineStepResult
from curry_train.primitives.context_parallel import ContextParallel
from curry_train.primitives.rmsnorm import RMSNorm
from curry_train.primitives.lif_neuron import LIFNeuron, SurrogateGradient

__all__ = [
    "GradientAccumulation",
    "Recompute",
    "GQAttention",
    "RoPEConfig",
    "TopKRouter",
    "RouteInfo",
    "Experts",
    "ParallelState",
    "DistributedOptimizer",
    "HFBridge",
    "HFBridgeError",
    "NetworkUnavailable",
    "offline_download_instructions",
    "DCP",
    "ColumnParallelLinear",
    "RowParallelLinear",
    "PipelineSchedule",
    "PipelineStepResult",
    "ContextParallel",
    "RMSNorm",
    "LIFNeuron",
    "SurrogateGradient",
]
