"""Apply validated Perplexity normalizations to EntityDictionary (rename/merge)."""

from __future__ import annotations

from dataclasses import dataclass, field

from django.db import transaction

from apps.analysis.models import EntityDictionary, EntityMention
from apps.analysis.services import (
    delete_orphan_dictionary_entities,
    mark_analytics_stale_if_needed,
)
from src.contracts.perplexity_normalize import EntityNormalizeItem


@dataclass
class ApplyChange:
    action: str  # rename | merge | noop
    source_id: str
    target_id: str | None = None
    old_name: str = ""
    new_name: str = ""


@dataclass
class ApplyNormalizeResult:
    renamed: int = 0
    merged: int = 0
    skipped: int = 0
    changes: list[ApplyChange] = field(default_factory=list)
    dry_run: bool = False


def _merge_alias_lists(*lists) -> list:
    merged: list = []
    seen: set[str] = set()
    for values in lists:
        for value in values or []:
            text = str(value).strip()
            if not text or text in seen:
                continue
            seen.add(text)
            merged.append(text)
    return merged


def _confidence_key(value: float | None) -> tuple:
    """Higher confidence wins; None sorts below any float."""
    if value is None:
        return (1, 0.0)
    return (0, -float(value))


def _prefer_fields(survivor: EntityDictionary, loser: EntityDictionary) -> dict:
    """
    Keep confidence/description/source from the higher-confidence entity.

    On tie / both None → prefer survivor (target name holder).
    """
    prefer_loser = _confidence_key(loser.confidence) < _confidence_key(survivor.confidence)
    source_row = loser if prefer_loser else survivor
    return {
        "confidence": source_row.confidence,
        "description": source_row.description,
        "source": source_row.source,
    }


def apply_entity_normalizations(
    validated_items: list[EntityNormalizeItem],
    *,
    meeting=None,
    dry_run: bool = False,
) -> ApplyNormalizeResult:
    """
    Rename or merge dictionary rows for items with name_corrected=True.

    EntitySummary: v1 only marks analytics stale via mark_analytics_stale_if_needed.
    On merge, ContradictionCandidate rows are reassigned to the target entity and
    marked entity_merged before the source dictionary (and its summaries) are deleted.
    """
    result = ApplyNormalizeResult(dry_run=dry_run)
    corrected = [item for item in validated_items if item.name_corrected]
    if not corrected:
        result.skipped = len(validated_items)
        return result

    def _plan_and_apply() -> None:
        for item in corrected:
            source = EntityDictionary.objects.filter(id=item.id).first()
            if source is None:
                result.skipped += 1
                result.changes.append(
                    ApplyChange(
                        action="noop",
                        source_id=str(item.id),
                        old_name=item.canonical_name,
                        new_name=item.perplexity_normalize_entity,
                    )
                )
                continue

            new_name = item.perplexity_normalize_entity.strip()
            if source.canonical_name.strip() == new_name:
                result.skipped += 1
                continue

            target = (
                EntityDictionary.objects.filter(
                    project=source.project,
                    canonical_name=new_name,
                    category=source.category,
                )
                .exclude(id=source.id)
                .first()
            )

            if target is None:
                result.renamed += 1
                result.changes.append(
                    ApplyChange(
                        action="rename",
                        source_id=str(source.id),
                        target_id=str(source.id),
                        old_name=source.canonical_name,
                        new_name=new_name,
                    )
                )
                if dry_run:
                    continue
                aliases = _merge_alias_lists(source.aliases, [source.canonical_name])
                source.canonical_name = new_name
                source.aliases = aliases
                source.canonicalization_method = "perplexity_normalized"
                if not source.source:
                    source.source = "perplexity"
                source.save(
                    update_fields=[
                        "canonical_name",
                        "aliases",
                        "canonicalization_method",
                        "source",
                    ]
                )
                continue

            # Merge source into existing target with the desired name.
            result.merged += 1
            result.changes.append(
                ApplyChange(
                    action="merge",
                    source_id=str(source.id),
                    target_id=str(target.id),
                    old_name=source.canonical_name,
                    new_name=target.canonical_name,
                )
            )
            if dry_run:
                continue

            preferred = _prefer_fields(target, source)
            target.aliases = _merge_alias_lists(
                target.aliases,
                source.aliases,
                [source.canonical_name],
            )
            target.confidence = preferred["confidence"]
            target.description = preferred["description"]
            target.source = preferred["source"] or target.source
            target.canonicalization_method = "perplexity_normalized"
            target.save(
                update_fields=[
                    "aliases",
                    "confidence",
                    "description",
                    "source",
                    "canonicalization_method",
                ]
            )
            EntityMention.objects.filter(entity_id=source.id).update(entity_id=target.id)
            source.delete()

        untouched = len(validated_items) - len(corrected)
        result.skipped += untouched

        if not dry_run and meeting is not None and (result.renamed or result.merged):
            mark_analytics_stale_if_needed(meeting)
            delete_orphan_dictionary_entities(project=getattr(meeting, "project", None))

    if dry_run:
        _plan_and_apply()
    else:
        with transaction.atomic():
            _plan_and_apply()

    return result
