"""Validate Perplexity normalize response against the request batch."""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID

from src.contracts.perplexity_normalize import (
    EntityNormalizeBatch,
    EntityNormalizeItem,
    compute_name_corrected,
    names_equal,
)


@dataclass(frozen=True)
class ValidateIssue:
    code: str
    message: str
    entity_id: UUID | None = None


@dataclass
class ValidatedNormalizeResult:
    ok: bool
    items: list[EntityNormalizeItem] = field(default_factory=list)
    issues: list[ValidateIssue] = field(default_factory=list)

    @property
    def corrected_items(self) -> list[EntityNormalizeItem]:
        return [item for item in self.items if item.name_corrected]


def validate_normalize_response(
    request_batch: EntityNormalizeBatch,
    response_batch: EntityNormalizeBatch,
) -> ValidatedNormalizeResult:
    """
    Fail-closed semantic checks before any DB write.

    Rejects the whole batch on id/count/canonical/category/flag mismatches.
    """
    issues: list[ValidateIssue] = []
    request_by_id = {item.id: item for item in request_batch.entities}
    response_by_id = {item.id: item for item in response_batch.entities}

    if len(response_batch.entities) != len(request_batch.entities):
        issues.append(
            ValidateIssue(
                code="count_mismatch",
                message=(
                    f"response has {len(response_batch.entities)} entities, "
                    f"request had {len(request_batch.entities)}"
                ),
            )
        )

    request_ids = set(request_by_id)
    response_ids = set(response_by_id)
    missing = request_ids - response_ids
    extra = response_ids - request_ids
    for entity_id in sorted(missing, key=str):
        issues.append(
            ValidateIssue(
                code="missing_id",
                message=f"response missing entity id {entity_id}",
                entity_id=entity_id,
            )
        )
    for entity_id in sorted(extra, key=str):
        issues.append(
            ValidateIssue(
                code="extra_id",
                message=f"response has unexpected entity id {entity_id}",
                entity_id=entity_id,
            )
        )

    if issues:
        return ValidatedNormalizeResult(ok=False, issues=issues)

    ordered: list[EntityNormalizeItem] = []
    for request_item in request_batch.entities:
        response_item = response_by_id[request_item.id]

        if not names_equal(response_item.canonical_name, request_item.canonical_name):
            issues.append(
                ValidateIssue(
                    code="canonical_name_mismatch",
                    message=(
                        f"canonical_name changed for {request_item.id}: "
                        f"{request_item.canonical_name!r} -> {response_item.canonical_name!r}"
                    ),
                    entity_id=request_item.id,
                )
            )
        if response_item.category != request_item.category:
            issues.append(
                ValidateIssue(
                    code="category_mismatch",
                    message=(
                        f"category changed for {request_item.id}: "
                        f"{request_item.category!r} -> {response_item.category!r}"
                    ),
                    entity_id=request_item.id,
                )
            )

        normalized = response_item.perplexity_normalize_entity.strip()
        if not normalized:
            issues.append(
                ValidateIssue(
                    code="empty_normalized_name",
                    message=f"empty perplexity_normalize_entity for {request_item.id}",
                    entity_id=request_item.id,
                )
            )
            continue

        expected_flag = compute_name_corrected(request_item.canonical_name, normalized)
        if response_item.name_corrected != expected_flag:
            issues.append(
                ValidateIssue(
                    code="flag_mismatch",
                    message=(
                        f"name_corrected={response_item.name_corrected} but "
                        f"expected {expected_flag} for {request_item.id}"
                    ),
                    entity_id=request_item.id,
                )
            )
            continue

        ordered.append(response_item)

    if issues:
        return ValidatedNormalizeResult(ok=False, issues=issues)
    return ValidatedNormalizeResult(ok=True, items=ordered)
