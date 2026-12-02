from django.contrib import messages

from apps.analysis.entity_normalize_report import (
    ENTITY_NORMALIZE_REPORT_SESSION_KEY,
    ENTITY_NORMALIZE_REPORT_TAG,
)
from apps.analysis.entity_summary_report import (
    ENTITY_SUMMARY_REPORT_SESSION_KEY,
    ENTITY_SUMMARY_REPORT_TAG,
)
from apps.analysis.ner_ui import NER_CTRL_MESSAGE_TAG
from apps.core.i18n import js_i18n_catalog
from apps.meetings.asr_ui import ASR_CTRL_MESSAGE_TAG
from apps.analysis.meeting_context_ui import MEETING_CONTEXT_CTRL_MESSAGE_TAG


def flash_inbox(request):
    """
    Consume Django flashes once: ordinary messages → inbox seed,
    ner-ctrl / asr-ctrl / meeting-context-ctrl → meeting-detail control strips.
    """
    inbox = []
    ner_ctrl = []
    asr_ctrl = []
    meeting_context_ctrl = []
    for message in messages.get_messages(request):
        tags = message.tags or ""
        tag_set = set(tags.split())
        if NER_CTRL_MESSAGE_TAG in tag_set:
            ner_ctrl.append(message)
            continue
        if ASR_CTRL_MESSAGE_TAG in tag_set:
            asr_ctrl.append(message)
            continue
        if MEETING_CONTEXT_CTRL_MESSAGE_TAG in tag_set:
            meeting_context_ctrl.append(message)
            continue
        entry = {
            "level": message.level_tag,
            "tags": tags,
            "text": str(message),
        }
        if ENTITY_NORMALIZE_REPORT_TAG in tag_set:
            detail = request.session.pop(ENTITY_NORMALIZE_REPORT_SESSION_KEY, None)
            if isinstance(detail, dict):
                entry["detail"] = detail
        elif ENTITY_SUMMARY_REPORT_TAG in tag_set:
            detail = request.session.pop(ENTITY_SUMMARY_REPORT_SESSION_KEY, None)
            if isinstance(detail, dict):
                entry["detail"] = detail
        inbox.append(entry)
    return {
        "inbox_flash_seed": inbox,
        "ner_ctrl_messages": ner_ctrl,
        "asr_ctrl_messages": asr_ctrl,
        "meeting_context_ctrl_messages": meeting_context_ctrl,
    }


def js_i18n(request):
    """Expose a gettext-backed chrome catalog for static/js/app.js."""
    return {"js_i18n_catalog": js_i18n_catalog()}
