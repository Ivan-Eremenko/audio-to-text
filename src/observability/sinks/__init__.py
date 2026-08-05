"""Trace sink implementations."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.observability.sinks.composite import CompositeTraceSink
from src.observability.sinks.jsonl import JsonlTraceSink

if TYPE_CHECKING:
    from src.observability.sinks.mlflow import MlflowTraceSink

__all__ = ["CompositeTraceSink", "JsonlTraceSink", "MlflowTraceSink"]


def __getattr__(name: str):
    if name == "MlflowTraceSink":
        from src.observability.sinks.mlflow import MlflowTraceSink

        return MlflowTraceSink
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
