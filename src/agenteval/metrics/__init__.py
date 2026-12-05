"""Metric registry. A metric is one module in this package that calls `register`.

Adding a metric means adding one file:

    # src/agenteval/metrics/my_metric.py
    from agenteval.metrics import Metric, Score, register

    @register
    class MyMetric(Metric):
        name = "my_metric"
        description = "One line for the report."

        def score(self, case) -> Score:
            return Score(value=1.0)

Modules are discovered on import, so nothing else needs editing.
"""

from __future__ import annotations

import importlib
import pkgutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..trace import Case


@dataclass(frozen=True)
class Score:
    value: float  # 0.0 (worst) to 1.0 (best)
    reasons: list[str] = field(default_factory=list)  # why points were lost, shown in reports
    applicable: bool = True  # False when the case doesn't exercise this metric

    def __post_init__(self) -> None:
        if not 0.0 <= self.value <= 1.0:
            raise ValueError(f"score must be within [0, 1], got {self.value}")


NOT_APPLICABLE = Score(value=1.0, applicable=False)


class Metric(ABC):
    name: str
    description: str

    @abstractmethod
    def score(self, case: Case) -> Score: ...


_REGISTRY: dict[str, type[Metric]] = {}


def register(cls: type[Metric]) -> type[Metric]:
    if not getattr(cls, "name", None):
        raise TypeError(f"{cls.__name__} needs a `name`")
    if cls.name in _REGISTRY and _REGISTRY[cls.name] is not cls:
        raise ValueError(f"metric {cls.name!r} is registered twice")
    _REGISTRY[cls.name] = cls
    return cls


def available() -> dict[str, type[Metric]]:
    for module in pkgutil.iter_modules(__path__):
        importlib.import_module(f"{__name__}.{module.name}")
    return dict(sorted(_REGISTRY.items()))


def build(names: list[str] | None = None) -> list[Metric]:
    registry = available()
    names = names or list(registry)
    unknown = sorted(set(names) - set(registry))
    if unknown:
        raise KeyError(f"unknown metric(s): {', '.join(unknown)}; available: {', '.join(registry)}")
    return [registry[n]() for n in names]
