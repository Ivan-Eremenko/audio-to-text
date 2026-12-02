"""Retrieval metrics for the EntitySummary embedding benchmark."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence


def recall_at_k(relevant: Sequence[str], ranked: Sequence[str], k: int) -> float:
    if not relevant:
        return 0.0
    hit = set(ranked[:k]).intersection(relevant)
    return len(hit) / len(set(relevant))


def mrr_at_k(relevant: Sequence[str], ranked: Sequence[str], k: int) -> float:
    wanted = set(relevant)
    for rank, item_id in enumerate(ranked[:k], start=1):
        if item_id in wanted:
            return 1.0 / rank
    return 0.0


def mean(values: Iterable[float]) -> float:
    collected = list(values)
    if not collected:
        return 0.0
    return sum(collected) / len(collected)


def slice_metrics(
    per_query: list[dict],
    *,
    slice_key: str,
    k: int,
    min_slice_size: int,
) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in per_query:
        grouped[str(row.get(slice_key) or "unknown")].append(row)
    report: dict[str, dict[str, float | int]] = {}
    for name, rows in grouped.items():
        report[name] = {
            "n": len(rows),
            "recall_at_k": mean(float(row["recall_at_k"]) for row in rows),
            "mrr_at_k": mean(float(row["mrr_at_k"]) for row in rows),
            "eligible": int(len(rows) >= min_slice_size),
        }
    return report
