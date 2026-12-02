"""
Entity canonicalization: group mentions across turns into unique canonical entities.
"""

import argparse
import uuid
import json
from pathlib import Path
from typing import Literal

from rapidfuzz import fuzz

from src.contracts.entities import (
    CanonicalEntity,
    CanonicalizationResult,
    EntityCategory,
    EntityMentionCandidate,
)

# Categories that can be merged if they are similar
COMPATIBLE_CATEGORIES: dict[EntityCategory, list[EntityCategory]] = {
    "metric": ["metric"],
    "document": ["document"],
    "business_process": ["business_process"],
    "requirement": ["requirement"],
    "constraint": ["constraint"],
    "role": ["role"],
    "decision": ["decision"],
    "system": ["system"],
}


class EntityCanonicalizer:
    """
    Groups EntityMentionCandidate records into CanonicalEntity records.
    """

    def __init__(self, strategy: Literal["deterministic", "llm"] = "deterministic"):
        self.strategy = strategy

    def canonicalize(
        self, sample_id: str, mentions: list[EntityMentionCandidate]
    ) -> CanonicalizationResult:
        """
        Group mentions into canonical entities.
        """
        if not mentions:
            return CanonicalizationResult(sample_id=sample_id)

        entities: list[CanonicalEntity] = []

        # Group by category
        by_category: dict[EntityCategory, list[EntityMentionCandidate]] = {}
        for m in mentions:
            by_category.setdefault(m.category, []).append(m)

        for category, cat_mentions in by_category.items():
            # Within each category, group by similarity
            groups: list[list[EntityMentionCandidate]] = []

            for m in cat_mentions:
                found_group = False
                for group in groups:
                    rep = group[0]

                    # Exact match on normalized name
                    if (
                        m.normalized_name.lower().strip()
                        == rep.normalized_name.lower().strip()
                    ):
                        group.append(m)
                        found_group = True
                        break

                    # ASR similarity for documents and systems
                    if category in ["document", "system"]:
                        similarity = fuzz.ratio(
                            m.normalized_name.lower(), rep.normalized_name.lower()
                        )
                        # Threshold: 80% similarity
                        if similarity >= 80:
                            group.append(m)
                            found_group = True
                            break

                if not found_group:
                    groups.append([m])

            # Create CanonicalEntity for each group
            for group in groups:
                names = [m.normalized_name for m in group]
                canonical_name = max(set(names), key=names.count)

                # Generate a stable ID based on canonical name and category
                entity_id = f"ent_{category}_{uuid.uuid5(uuid.NAMESPACE_DNS, canonical_name).hex[:8]}"

                entities.append(
                    CanonicalEntity(
                        entity_id=entity_id,
                        canonical_name=canonical_name,
                        category=category,
                        mention_ids=[m.segment_id for m in group],
                        mention_variants=list(set(m.mention_text for m in group)),
                        confidence=sum(m.confidence for m in group) / len(group),
                        canonicalization_method="deterministic",
                        description=group[0].reasoning_summary,
                    )
                )

        return CanonicalizationResult(sample_id=sample_id, entities=entities)


def main():
    parser = argparse.ArgumentParser(description="Canonicalize NER mentions.")
    parser.add_argument(
        "input_jsonl", help="Path to input JSONL with EntityMentionCandidate records"
    )
    parser.add_argument("--output", help="Path to output JSON result")

    args = parser.parse_args()

    input_path = Path(args.input_jsonl)
    if not input_path.exists():
        print(f"Error: File not found: {input_path}")
        return

    mentions = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    mentions.append(EntityMentionCandidate.model_validate_json(line))
                except Exception as e:
                    print(f"Warning: Failed to parse line: {e}")

    # Extract sample_id from filename (e.g., purchase_meeting_mentions.jsonl -> purchase_meeting)
    sample_id = input_path.stem.replace("_mentions", "").replace("_predictions", "")

    canonicalizer = EntityCanonicalizer()
    result = canonicalizer.canonicalize(sample_id, mentions)

    output_path = Path(args.output or input_path.with_suffix(".canonical.json"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(result.model_dump_json(indent=2))

    print(f"Canonicalized {len(mentions)} mentions into {len(result.entities)} entities.")
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
