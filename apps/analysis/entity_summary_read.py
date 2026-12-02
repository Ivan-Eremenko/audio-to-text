"""Permission-scoped reads of EntitySummary rows and embedding status."""

from __future__ import annotations

from apps.analysis.models import EntitySummary
from apps.projects.permissions import get_accessible_meetings


def accessible_entity_summaries(user, project):
    """Project-scoped EntitySummary queryset limited to meetings the user can access."""
    meeting_ids = get_accessible_meetings(user).filter(project=project).values("id")
    return EntitySummary.objects.filter(
        meeting_id__in=meeting_ids,
        meeting__project=project,
    )


def embedding_read_metadata(summary: EntitySummary) -> dict:
    """Cohort-safe embedding status for one summary."""
    from apps.analysis.entity_embedding_read import (
        embedding_provenance_for_summary,
        summary_embedding_is_current,
    )

    provenance = embedding_provenance_for_summary(summary)
    return {
        "has_vector": summary.embedding is not None,
        "is_current": summary_embedding_is_current(summary),
        "provenance": provenance.model_dump(mode="json") if provenance else None,
    }
