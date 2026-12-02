"""Server-side i18n helpers: category chips and the JS chrome catalog."""

from __future__ import annotations

from django.utils.translation import get_language
from django.utils.translation import gettext as _
from django.utils.translation import pgettext

from apps.analysis.models import EntityCategory

# Stable badge codes and colors. Display names come from EntityCategory labels.
CATEGORY_UI_META = {
    EntityCategory.BUSINESS_PROCESS: {"code": "PROC", "color": "orange"},
    EntityCategory.SYSTEM: {"code": "SYS", "color": "purple"},
    EntityCategory.ROLE: {"code": "ROLE", "color": "primary"},
    EntityCategory.DOCUMENT: {"code": "DOC", "color": "blue"},
    EntityCategory.REQUIREMENT: {"code": "REQ", "color": "gold"},
    EntityCategory.CONSTRAINT: {"code": "CON", "color": "warn"},
    EntityCategory.METRIC: {"code": "MET", "color": "success"},
    EntityCategory.DECISION: {"code": "DEC", "color": "primary"},
    EntityCategory.PRODUCT_GROUP: {"code": "PROD", "color": "blue"},
}

RELATION_UI_META = (
    (
        "current_state",
        "STATE",
        "Current state",
        "Current state — describes the current state of affairs",
    ),
    (
        "proposal",
        "PROP",
        "Proposal",
        "Proposal — suggests a change or option",
    ),
    (
        "requirement",
        "REQ",
        "Requirement",
        "Requirement — states a requirement",
    ),
    (
        "problem",
        "PROB",
        "Problem",
        "Problem — points out a problem",
    ),
    (
        "decision",
        "DEC",
        "Decision",
        "Decision — records a decision made",
    ),
    (
        "evidence",
        "EVID",
        "Evidence",
        "Evidence — provides a fact or evidence",
    ),
)


def category_chip(category: str | None) -> dict:
    """Return stable badge code/color for an entity category value."""
    meta = CATEGORY_UI_META.get(category or "")
    if meta:
        return {"label": meta["code"], "color": meta["color"]}
    code = (category or "ENT")[:4].upper() if category else "ENT"
    return {"label": code, "color": "primary"}


def relation_chip(relation_type: str | None) -> dict:
    """Return localized relation badge code/label/tooltip for a stable relation key."""
    key = relation_type or ""
    if not key:
        return {"key": "", "code": "", "label": "", "tooltip": ""}
    for rel_key, code, label, tooltip in RELATION_UI_META:
        if rel_key == key:
            return {
                "key": rel_key,
                "code": code,
                "label": _(label),
                "tooltip": _(tooltip),
            }
    fallback = key[:4].upper()
    return {
        "key": key,
        "code": fallback,
        "label": key or _("Unknown"),
        "tooltip": "",
    }


def js_i18n_catalog() -> dict:
    """Build a JSON-serializable chrome catalog for the active locale."""
    categories = {}
    for value, label in EntityCategory.choices:
        meta = CATEGORY_UI_META.get(value, {"code": (value or "ENT")[:4].upper(), "color": "primary"})
        categories[value] = {
            "code": meta["code"],
            "color": meta["color"],
            "display": str(label),
        }

    relations = {}
    for key, code, label, tooltip in RELATION_UI_META:
        relations[key] = {
            "code": code,
            "label": _(label),
            "tooltip": _(tooltip),
        }

    return {
        "language": (get_language() or "en").split("-")[0],
        "categories": categories,
        "relations": relations,
        "unknownCategoryCode": "ENT",
        "unknownCategory": _("Unknown category"),
        "justNow": _("just now"),
        "minutesAgo": _("{n}m ago"),
        "hoursAgo": _("{n}h ago"),
        "daysAgo": _("{n}d ago"),
        "details": _("Details"),
        "levelSuccess": _("success"),
        "levelError": _("error"),
        "levelWarning": _("warning"),
        "levelInfo": _("info"),
        "matchOne": _("1 match"),
        "matchOther": _("{n} matches"),
        "totalCount": _("{n} total"),
        "expandQuotes": _("Expand quotes"),
        "collapseQuotes": _("Collapse quotes"),
        "expand": _("Expand"),
        "collapse": _("Collapse"),
        "expandHistory": _("Expand history"),
        "collapseHistory": _("Collapse history"),
        "createProject": _("Create project…"),
        "delete": _("Delete"),
        "deleteWithCount": _("Delete ({n})"),
        "summaryOne": _("1 summary"),
        "summaryOther": _("{n} summaries"),
        "deleteConfirm": _("Delete {label}? This cannot be undone."),
        "deleteFailedStatus": _("Delete failed ({status})."),
        "deleteFailedRetry": _("Delete failed. Please try again."),
        "selectSummaryFor": _("Select summary for {name}"),
        "noSummariesForFilter": _("No summaries for this filter."),
        "noSummariesInReport": _("No summaries in this report."),
        "renamed": _("Renamed"),
        "merged": _("Merged"),
        "unchanged": _("Unchanged"),
        "normalizeSummary": _("{renamed} renamed · {merged} merged · {unchanged} unchanged"),
        "checkedCount": _("({n} checked)"),
        "noEntitiesInReport": _("No entities in this report."),
        "summariesCreated": _("{n} summaries"),
        "triplesCount": _("({n} triples)"),
        "renameMeeting": _("Rename meeting"),
        "meetingTitleRequired": _("Meeting title is required."),
        "selectStartThenEnd": _("Select start, then end"),
        "selectEndDate": _("Select end date"),
        "noMeetings": _("No meetings"),
        "meetingCount": {
            "one": _("{n} meeting"),
            "few": pgettext("plural-few", "{n} meetings"),
            "many": pgettext("plural-many", "{n} meetings"),
            "other": _("{n} meetings"),
        },
        "all": _("All"),
        "allRelationTypes": _("All relation types"),
        "allEntityCategories": _("All entity categories"),
        "months": [
            _("January"),
            _("February"),
            _("March"),
            _("April"),
            _("May"),
            _("June"),
            _("July"),
            _("August"),
            _("September"),
            _("October"),
            _("November"),
            _("December"),
        ],
        "weekdaysShort": [
            _("Mo"),
            _("Tu"),
            _("We"),
            _("Th"),
            _("Fr"),
            _("Sa"),
            _("Su"),
        ],
    }
