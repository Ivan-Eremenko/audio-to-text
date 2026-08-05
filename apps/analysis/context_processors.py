from apps.analysis.models import EntityMention
from apps.projects.permissions import get_accessible_meetings


def review_counts(request):
    if not getattr(request, "user", None) or not request.user.is_authenticated:
        return {}
    return {
        "global_review_count": EntityMention.objects.filter(
            needs_human_review=True,
            meeting__in=get_accessible_meetings(request.user),
        ).count()
    }
