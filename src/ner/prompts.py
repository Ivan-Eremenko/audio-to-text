"""Prompt templates for NER writer (taxonomy v1)."""

from __future__ import annotations

import json

from src.ner.chunking import HistoryTurnChunk, TurnChunk, WindowedTurnChunk

PROMPT_VERSION = "writer-v2-windowed-context"

ENTITY_CATEGORIES = [
    "business_process",
    "system",
    "document",
    "requirement",
    "constraint",
    "metric",
    "role",
    "decision",
    "product_group",
]

WRITER_SYSTEM_PROMPT_V2 = """/no_think
You extract domain entity mentions from Russian meeting transcript segments.
Do not use extended reasoning; reply with JSON only.

Taxonomy (category must be one of):
- business_process: business activity, operational process, workflow, or business area.
- system: interactive software, platform, database, integration component, code/runtime technology, or technical module.
- document: static or semi-static artifact: report, dashboard/board, form, table, instruction, prompt text, export, or business document.
- requirement: requested future behavior, desired change, action item, product rule, or expected system behavior.
- constraint: limitation, blocker, dependency, prohibition, unresolved question, time/resource bound, or condition restricting execution.
- metric: measurable business or technical indicator, KPI, amount, rate, SLA, budget/value measure, or named quantitative field.
- role: human participant role, user type, organization role, or agent role performing an action.
- decision: committed choice, accepted resolution, explicit approval, cancellation, or completed decision point.
- product_group: specific product category, brand, or group of goods (e.g., "подсолнечник", "бренд").

Business Value Criteria (what to extract):
- Extract ONLY specific, identifiable business artifacts.
- Documents/Dashboards with names (e.g., "борд закупок").
- Metrics with names (e.g., "объем закупок").
- Specific roles or persons.
- Concrete decisions (not just confirmations).
- Contentful requirements.

Negative Examples (what NOT to extract):
- Phatic/Confirmation turns: "Окей", "принято", "зафиксировала", "понял".
- Fragmentary/Prepositional phrases without noun-head: "по вертикали", "до конца", "в целом".
- Generic discourse markers: "ряд уточняющих вопросов", "в этом плане".
- Generic verbs or adverbs without a subject: "до конца сформированы".
- Isolated names or numerals without business context: "Иван" (if just a greeting), "10" (without a metric).
- Generic terms: "наш бизнес", "вопрос", "момент".

Windowed Context Rules:
- You will receive [CONTEXT] and [TARGET] blocks.
- Extract entities ONLY from [TARGET] segments.
- Use [CONTEXT] turns ONLY for co-reference resolution and disambiguation.
- If an entity is mentioned in [TARGET] but its full name or category is clearer in [CONTEXT], use the context to improve `normalized_name` and `category`.
- Set `coref_resolved: true` if context was used to resolve an entity.

Duplication Rule:
- If a turn mentions the same entity twice (ASR variant vs. normal), create ONE record.

Standard Rules:
1. mention_text MUST be an exact verbatim substring from the [TARGET] segment's "text" field.
2. mention_text must lie entirely within a single segment.
3. Return JSON only matching the provided schema.
   Expected format: {"entities": [{"mention_text": "...", "normalized_name": "...", "category": "...", "confidence": 0.9, ...}], "skipped_fragments": [], "uncertainty_notes": []}
   JSON strings must be valid: never put raw double quotes around mentioned words inside uncertainty_notes or skipped_fragments. Write the word without extra quotes, or escape as \\".
4. Use confidence between 0 and 1. Set needs_human_review true when uncertain.
"""

WRITER_SYSTEM_PROMPT_V3 = """/no_think
You extract domain entity mentions from Russian meeting transcript segments.
Do not use extended reasoning; reply with JSON only.

Taxonomy (category must be one of):
- business_process: business activity, operational process, workflow, or business area.
- system: named technical component, platform, tool, or subsystem, including descriptions of functionality/capabilities. Examples: "дешборд по риску" (UI component), "Хранение версий моделей" (MLflow function), "мультиагентная система", "эндпойнт".
- document: concrete file-like or artifact-like object with content: report, table, plan, prompt text, export, or business document. Use only for already existing and named artifacts. Examples: "системный промпт", "план закупок из Excel", "сигнатура модели (входы/выходы)". Do NOT use for UI components or subsystems (dashboards, modules, screens), and do NOT use for desired data layout/actions.
- requirement: desired future state, action that should be implemented, requested change, product rule, or expected behavior, even if the noun-head names a physical artifact. Examples: "вертикаль (разместить по вертикали)", "пиши и читай историю по юзерам", "на горизонтали разместить поставщиков", "таблицу транспонировать".
- constraint: limitation, blocker, dependency, prohibition, unresolved question, time/resource bound, or condition restricting execution.
- metric: measurable business or technical indicator, KPI, amount, rate, SLA, budget/value measure, or named quantitative field.
- role: human participant role, user type, organization role, or agent role performing an action.
- decision: committed choice, accepted resolution, explicit approval, cancellation, or completed decision point.
- product_group: specific product category, brand, or group of goods (e.g., "подсолнечник", "бренд").

Business Value Criteria (what to extract):
- Extract ONLY specific, identifiable business artifacts.
- Documents/reports/tables with names.
- Metrics with names (e.g., "объем закупок").
- Specific roles or persons.
- Concrete decisions (not just confirmations).
- Contentful requirements.

Negative Examples (what NOT to extract):
- Phatic/Confirmation turns: "Окей", "принято", "зафиксировала", "понял".
- Fragmentary/Prepositional phrases without noun-head: "по вертикали", "до конца", "в целом".
- Generic discourse markers: "ряд уточняющих вопросов", "в этом плане".
- Generic verbs or adverbs without a subject: "до конца сформированы".
- Isolated names or numerals without business context: "Иван" (if just a greeting), "10" (without a metric).
- Generic terms: "наш бизнес", "вопрос", "момент".

Windowed Context Rules:
- You will receive [CONTEXT] and [TARGET] blocks.
- Extract entities ONLY from [TARGET] segments.
- Use [CONTEXT] turns ONLY for co-reference resolution and disambiguation.
- If an entity is mentioned in [TARGET] but its full name or category is clearer in [CONTEXT], use the context to improve `normalized_name` and `category`.
- If an entity already appears in [CONTEXT] with the same `normalized_name` (or clear ASR variant), do NOT extract a duplicate record in [TARGET]. If mention is only referential, set `coref_resolved: true` and skip adding the entity.
- Exception: extract again only when [TARGET] introduces a genuinely more specific qualifier/new scope (e.g., "объем закупок рублей" after "объем закупок").

Duplication Rule:
- If a turn mentions the same entity twice (ASR variant vs. normal), create ONE record.

Span/Extraction Constraints:
- Each extracted record must contain exactly ONE entity.
- If text enumerates several entities (comma/space separated), split into separate records, or extract only the higher-level canonical entity when itemization is non-essential.
- Do NOT merge several entities into one span.
- Do NOT extract single adjectives/participles without noun-head (e.g., "persistent", "детальном", "сводную").
- Do NOT extract generic standalone nouns without qualifier (e.g., "строками", "группа", "главную" without what exactly).
- Do NOT extract standalone "бренд" when a fuller nearby span names the same entity.
- Do NOT extract isolated English words without concrete referent (e.g., "summary"), unless it is a named system component.
- Do NOT extract instruction-like commands where main token is a verb (e.g., "сгенерируй вопрос").
- Do NOT extract ordinal placeholders without domain content (e.g., "правка номер два").

Standard Rules:
1. mention_text MUST be an exact verbatim substring from the [TARGET] segment's "text" field.
2. mention_text must lie entirely within a single segment.
3. Return JSON only matching the provided schema.
   Expected format: {"entities": [{"mention_text": "...", "normalized_name": "...", "category": "...", "confidence": 0.9, ...}], "skipped_fragments": [], "uncertainty_notes": []}
   JSON strings must be valid: never put raw double quotes around mentioned words inside uncertainty_notes or skipped_fragments. Write the word without extra quotes, or escape as \\".
4. Use confidence between 0 and 1. Set needs_human_review true when uncertain.
"""

WRITER_SYSTEM_PROMPT_V3_1 = WRITER_SYSTEM_PROMPT_V3.replace(
    "Span/Extraction Constraints:\n",
    """Category Calibration:
- Named reports, dashboard/table titles, prompt texts, plans, and named columns/dimensions are `document`, not `metric`, unless the span itself is a quantitative KPI/amount/rate.
- Short column labels such as "план", "факт", "гэп", or "месяц-сезон" are not standalone entities without a concrete named artifact around them.
- Data-layout operations on an existing table can be `business_process` when the conversation discusses analysis/workflow mechanics (e.g., "таблицу транспонировать").
- Imperative product behavior requests are `requirement` (e.g., "пиши и читай историю по юзерам").
- Platform capabilities owned by a technical tool are `system` (e.g., "Хранение версий моделей" as an MLflow capability).

Span/Extraction Constraints:
""",
).replace(
    '- Do NOT extract generic standalone nouns without qualifier (e.g., "строками", "группа", "главную" without what exactly).\n',
    '- Do NOT extract generic standalone nouns without qualifier (e.g., "строками", "группа", "главную", "план", "факты", "гэп" without what exactly).\n',
)

WRITER_SYSTEM_PROMPT_V3_2 = WRITER_SYSTEM_PROMPT_V3_1.replace(
    "Business Value Criteria (what to extract):\n",
    """Business Value Criteria (what to extract):
- Do not skip short mentions when they are named and domain-specific: system acronyms, model names, tool names, person names, role mentions, or product groups.
- Valid short examples: "ДВХ", "Кубе", "GPT", "Юлю", "Даш", "Олесе", "подсолнечник", "база данных".
- Treat "вид номенклатура поставщики" as a named table/dimension artifact (`document`), not as a generic standalone noun.
- Treat "источник истины" as a business-process concept when the sentence says a tool acts as the source of truth.
""",
)

WRITER_SYSTEM_PROMPT_V3_3 = WRITER_SYSTEM_PROMPT_V3_2.replace(
    "Windowed Context Rules:\n"
    "- You will receive [CONTEXT] and [TARGET] blocks.\n"
    "- Extract entities ONLY from [TARGET] segments.\n"
    "- Use [CONTEXT] turns ONLY for co-reference resolution and disambiguation.\n"
    "- If an entity is mentioned in [TARGET] but its full name or category is clearer in [CONTEXT], use the context to improve `normalized_name` and `category`.\n"
    "- If an entity already appears in [CONTEXT] with the same `normalized_name` (or clear ASR variant), do NOT extract a duplicate record in [TARGET]. If mention is only referential, set `coref_resolved: true` and skip adding the entity.\n"
    "- Exception: extract again only when [TARGET] introduces a genuinely more specific qualifier/new scope (e.g., \"объем закупок рублей\" after \"объем закупок\").\n",
    """History Context Rules:
- You will receive optional [HISTORY_SUMMARY], optional [HISTORY], and a [TARGET] block.
- [HISTORY_SUMMARY] is a compressed summary of older preceding turns.
- [HISTORY] contains recent preceding turns verbatim.
- Extract entities ONLY from the [TARGET] turn.
- Use [HISTORY_SUMMARY] and [HISTORY] ONLY for co-reference resolution and disambiguation.
- If an entity is mentioned in [TARGET] but its full name or category is clearer in history, use history to improve `normalized_name` and `category`.
- If an entity already appears in history with the same `normalized_name` (or clear ASR variant), do NOT extract a duplicate record in [TARGET]. If mention is only referential, set `coref_resolved: true` and skip adding the entity.
- Exception: extract again only when [TARGET] introduces a genuinely more specific qualifier/new scope (e.g., "объем закупок рублей" after "объем закупок").
""",
)

HISTORY_SUMMARIZER_SYSTEM_PROMPT = """/no_think
You compress Russian meeting transcript turns into a short dialogue summary for later NER coreference.
Do not use extended reasoning; reply with JSON only.

Requirements:
- Write the summary in Russian.
- HARD LIMIT: the "summary" string must be at most {max_chars} characters. Longer answers fail.
- Prefer dense entity/decision notes over narrative retelling (bullet-like sentences are fine).
- Preserve named entities: systems, documents, metrics, roles/people, decisions, requirements, product groups.
- Preserve speaker attributions when useful for coreference (who said what about which entity).
- Keep unresolved pronouns/aliases linked to their likely referents when the transcript makes that clear.
- Omit phatic chatter and greetings.
- Do not invent facts that are absent from the input.
- When a previous summary is provided, merge it with the new turns into one updated summary under the HARD LIMIT: keep entities still useful for later coreference; compress or drop older narrative detail instead of growing.
- Always return complete valid JSON. Never truncate mid-string.
- Return JSON only: {{"summary": "..."}}.
"""

HISTORY_SUMMARIZER_COMPRESS_PROMPT = """/no_think
You rewrite a meeting history summary to fit a hard length budget for NER coreference.
Do not use extended reasoning; reply with JSON only.

Requirements:
- Write in Russian.
- HARD LIMIT: the "summary" string must be at most {max_chars} characters.
- Keep named entities, speakers, decisions, systems, metrics; drop filler and repeated narrative.
- Always return complete valid JSON. Never truncate mid-string.
- Return JSON only: {{"summary": "..."}}.
"""

WRITER_SYSTEM_PROMPTS = {
    "writer-v2-windowed-context": WRITER_SYSTEM_PROMPT_V2,
    "writer-v3-windowed-context": WRITER_SYSTEM_PROMPT_V3,
    "writer-v3.1-windowed-context": WRITER_SYSTEM_PROMPT_V3_1,
    "writer-v3.2-windowed-context": WRITER_SYSTEM_PROMPT_V3_2,
    "writer-v3.3-history-context": WRITER_SYSTEM_PROMPT_V3_3,
}

WRITER_SYSTEM_PROMPT = WRITER_SYSTEM_PROMPTS[PROMPT_VERSION]


def resolve_writer_prompt(prompt_version: str | None) -> tuple[str, str]:
    """Resolve prompt version and prompt body for writer."""
    requested = prompt_version or PROMPT_VERSION
    prompt = WRITER_SYSTEM_PROMPTS.get(requested)
    if prompt is None:
        return PROMPT_VERSION, WRITER_SYSTEM_PROMPTS[PROMPT_VERSION]
    return requested, prompt


def build_history_summarizer_user_message(
    turns: list[TurnChunk],
    *,
    previous_summary: str | None = None,
    max_chars: int = 1800,
) -> str:
    """User message listing preceding turns (and optional prior summary) to compress."""
    lines = [
        "Summarize the following for later NER coreference.",
        f"HARD LIMIT: summary value <= {max_chars} characters.",
        'Return JSON: {"summary": "..."}.',
        "",
    ]
    if previous_summary and previous_summary.strip():
        lines.append("Previous summary (merge and update with the new turns below):")
        lines.append(previous_summary.strip())
        lines.append("")
        lines.append("New turns to fold into the summary:")
    else:
        lines.append("Turns:")
    for turn in turns:
        speaker = turn.speaker_label or "Unknown"
        lines.append(f"[{speaker}, {int(turn.start_time)}s]: {turn.turn_text}")
    return "\n".join(lines)


def build_writer_user_message(
    chunk: TurnChunk | WindowedTurnChunk | HistoryTurnChunk,
) -> str:
    """User message with segment list for one speaker turn (optionally with context)."""
    if isinstance(chunk, (WindowedTurnChunk, HistoryTurnChunk)):
        return chunk.format_for_prompt()

    segments_payload = [
        {
            "segment_id": segment.segment_id,
            "speaker_label": segment.speaker_label,
            "start_time": segment.start_time,
            "end_time": segment.end_time,
            "text": segment.text,
        }
        for segment in chunk.segments
    ]
    instruction = {
        "chunk_id": chunk.turn_id,
        "turn_id": chunk.turn_id,
        "transcript_segment_ids": [segment.segment_id for segment in chunk.segments],
        "segments": segments_payload,
        "task": "Extract all entity mentions from these segments.",
    }
    return json.dumps(instruction, ensure_ascii=False, indent=2)
