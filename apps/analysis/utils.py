from apps.analysis.models import EntityCategory

# Маппинг категорий из NER-предиктора на внутренние choices.
# Ключ — строка из JSONL, значение — EntityCategory value.
CATEGORY_IMPORT_MAPPING = {
    'business_process': EntityCategory.BUSINESS_PROCESS,
    'system':           EntityCategory.SYSTEM,
    'system_component': EntityCategory.SYSTEM,     # схлопываем в SYSTEM
    'System Component': EntityCategory.SYSTEM,
    'document':         EntityCategory.DOCUMENT,
    'requirement':      EntityCategory.REQUIREMENT,
    'constraint':       EntityCategory.CONSTRAINT,
    'metric':           EntityCategory.METRIC,
    'role':             EntityCategory.ROLE,
    'decision':         EntityCategory.DECISION,
    'product_group':    EntityCategory.PRODUCT_GROUP,
    'Process / System Component': EntityCategory.BUSINESS_PROCESS,
    'Metric / Data Type': EntityCategory.METRIC,
    'Document / Contentful Requirement': EntityCategory.DOCUMENT,
}


def normalize_import_category(raw_category, *, allow_unknown=False):
    category = CATEGORY_IMPORT_MAPPING.get(raw_category)
    if category:
        return category

    allowed = ", ".join(sorted(str(key) for key in CATEGORY_IMPORT_MAPPING))
    if allow_unknown:
        return EntityCategory.BUSINESS_PROCESS
    raise ValueError(
        f"Unknown entity category {raw_category!r}. Allowed import categories: {allowed}"
    )
