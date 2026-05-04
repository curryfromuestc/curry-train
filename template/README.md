# curryTrain — project template

This is the Python template that `/curry-train:init` copies into your project. After copying, edit it freely; it's yours.

## Layout

```
curry_train/
├── runtime.py            Runtime protocol (TrainingRuntime, 8 methods)
├── models.py             ModelSpec + register_model + create_runtime
├── benchmark.py          run_accumulated_step (one optimizer step from K microbatches)
├── loop.py               run_training_steps (multi-step orchestration)
├── primitives/           composable building blocks (14 of them; most are V1 stubs)
│   ├── grad_accum.py     IMPLEMENTED — GradientAccumulation primitive
│   ├── rmsnorm.py        IMPLEMENTED — RMSNorm primitive
│   └── ...               12 stubs (recompute, gqattention, topk_router, ...)
├── runtimes/
│   └── local_torch.py    LocalTorchRuntime (single-process baseline)
├── infra/
│   ├── tracking.py       Logger protocol + TensorBoard default
│   ├── journal.py        Run journal + KillCriteria
│   └── preflight.py      8 sanity asserts (stubs)
├── prevalidate/
│   ├── lr_range.py       Smith LR finder (stub)
│   ├── variance.py       Multi-seed variance (compare_arms is implemented)
│   ├── mup_coord.py      muP coord check (stub)
│   ├── scaling_fit.py    Power-law fit (stub)
│   └── compute_budget.py FLOP / wall-time / cost estimator (IMPLEMENTED)
├── validation/
│   └── whitebox.py       Numerical comparison helpers (compare_scalars/tensors)
└── examples/
    └── e2e_smoke.py      Run end-to-end: python -m curry_train.examples.e2e_smoke
```

## What's implemented vs. stub

The framework intentionally ships with most primitives and helpers as **stubs** that raise `NotImplementedError`. The interfaces are pinned; you fill in the implementation when (and only when) a model needs that primitive.

**Implemented today**:
- `GradientAccumulation` (the original primitive)
- `RMSNorm` (small enough to ship)
- `validation/whitebox.py` (numerical comparison)
- `infra/journal.py` (Run + KillCriteria + RunState)
- `infra/tracking.py` (TensorBoardBackend, CompositeBackend)
- `prevalidate/variance.py` `compare_arms` (the variance-aware verdict)
- `prevalidate/compute_budget.py` (cost estimator)
- `runtimes/local_torch.py` (single-process baseline; some methods stubbed)

**Stubs** (interface defined, body raises `NotImplementedError` with a pointer to the relevant skill):
- `Recompute`, `GQAttention`, `TopKRouter`, `Experts`, `ParallelState`, `DistributedOptimizer`, `HFBridge`, `DCP`, `ColumnParallelLinear`, `RowParallelLinear`, `PipelineSchedule`, `ContextParallel`, `LIFNeuron` + `SurrogateGradient`
- All 8 preflight asserts in `infra/preflight.py`
- `lr_range.py`, `mup_coord.py`, `scaling_fit.py`

When you fill a stub, the relevant `skills/primitive-<name>/SKILL.md` (in the plugin) documents the methodology and references; this README and the source docstrings document the interface.

## Smoke test

After `pip install -e .[all]` (with all optional deps):

```bash
python -m curry_train.examples.e2e_smoke
```

Expected output:
```
smoke step: loss=<some float>, tokens=128
OK
```

## Adding a new model

In Claude Code, ask in natural language — e.g. "scaffold a new model called <name>" or "add a model called <name>". The `new-experiment` skill auto-activates and the `scaffolder` agent will generate `curry_train/models/<name>/{config,model,checkpoint,protocol}.py` plus a Hydra config. Then ask Claude to smoke-test the runtime (the `bench` skill auto-activates) to confirm it produces a finite loss in one step.

## Adding a primitive implementation

1. Pick a primitive whose stub you need (e.g. `Recompute`).
2. Read `plugins://curry-train/skills/primitive-recompute/SKILL.md` for methodology.
3. Replace the `raise NotImplementedError` body with a real implementation.
4. Add a unit test under `tests/primitives/test_<name>.py`.
5. If it's a parallelism primitive, validate against a non-parallel reference using `validation/whitebox.py`.

## License

MIT.
