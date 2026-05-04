"""Model registration for curryTrain."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping


RuntimeFactory = Callable[..., Any]


@dataclass(frozen=True)
class ModelSpec:
    """Description of a trainable model family and its runtime impls."""

    name: str
    package: str
    model_types: tuple[str, ...] = ()
    impls: Mapping[str, RuntimeFactory] = field(default_factory=dict)
    default_impl: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ModelSpec.name must be non-empty")
        if not self.package:
            raise ValueError("ModelSpec.package must be non-empty")
        if not self.impls:
            raise ValueError("ModelSpec.impls must contain at least one runtime")
        default_impl = self.default_impl or next(iter(self.impls))
        if default_impl not in self.impls:
            raise ValueError(
                f"default_impl {default_impl!r} is not in impls for {self.name!r}"
            )
        object.__setattr__(self, "default_impl", default_impl)
        object.__setattr__(self, "model_types", tuple(self.model_types))
        object.__setattr__(self, "impls", dict(self.impls))
        object.__setattr__(self, "metadata", dict(self.metadata))


_REGISTRY: dict[str, ModelSpec] = {}
_ALIASES: dict[str, str] = {}


def register_model(spec: ModelSpec, *, replace: bool = False) -> ModelSpec:
    """Register a model spec and its aliases."""

    if spec.name in _REGISTRY and not replace:
        raise KeyError(f"model {spec.name!r} is already registered")
    for alias in spec.model_types:
        existing = _ALIASES.get(alias)
        if existing is not None and existing != spec.name and not replace:
            raise KeyError(f"model alias {alias!r} is already registered")
    _REGISTRY[spec.name] = spec
    for alias in spec.model_types:
        _ALIASES[alias] = spec.name
    return spec


def get_model(name_or_type: str) -> ModelSpec:
    """Resolve a model by registered name or model-type alias."""

    name = _ALIASES.get(name_or_type, name_or_type)
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"model {name_or_type!r} is not registered") from exc


def list_models() -> list[ModelSpec]:
    """Return registered model specs sorted by name."""

    return [_REGISTRY[name] for name in sorted(_REGISTRY)]


def create_runtime(
    model: str,
    *,
    impl: str | None = None,
    **kwargs: Any,
) -> Any:
    """Instantiate a registered runtime implementation."""

    spec = get_model(model)
    impl_name = impl or spec.default_impl
    assert impl_name is not None
    try:
        factory = spec.impls[impl_name]
    except KeyError as exc:
        available = ", ".join(sorted(spec.impls))
        raise KeyError(
            f"runtime impl {impl_name!r} is not registered for {spec.name!r}; "
            f"available: {available}"
        ) from exc
    return factory(**kwargs)
