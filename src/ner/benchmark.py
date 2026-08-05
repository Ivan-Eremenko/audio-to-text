"""NER benchmark CLI: E1–E4 via LM Studio on gold speaker turns."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv

from src.contracts.entities import ChunkExtractionResult, ValidationReport
from src.datasets.ner_gold import gold_path_for_sample, load_gold_mentions
from src.datasets.sample_loader import load_sample
from src.llm.experiments_config import load_experiment
from src.llm.providers.openai_compatible_provider import OpenAICompatibleProvider
from src.ner.chunking import (
    HISTORY_FULL_THRESHOLD,
    HISTORY_RECENT_FULL,
    HistoryTurnChunk,
    TurnChunk,
    WindowedTurnChunk,
    build_history_turn_chunks,
    build_turn_chunks,
    build_windowed_turn_chunks,
    gold_turn_ids,
)
from src.ner.metrics import (
    compute_benchmark_metrics,
    error_buckets,
    gold_to_keys,
    match_mentions,
    preds_from_chunks,
)
from src.ner.validation import validate_chunk_extraction
from src.ner.writer import (
    extract_chunk,
    extract_chunk_with_history,
    extract_chunk_windowed,
    writer_metadata,
)
from src.ner.history_summarizer import summarize_turns
from src.ner.canonicalizer import EntityCanonicalizer, EntityMentionCandidate
from src.observability.sinks.jsonl import JsonlTraceSink
from src.observability.trace import AgentTrace, TraceConfig

TraceMode = Literal["debug_full", "debug_redacted", "metrics_only"]
TraceSinkChoice = Literal["jsonl", "mlflow", "both"]
ContextMode = Literal["window", "history"]

PREDICTIONS_DIR = Path("datasets/ner_predictions")
DEFAULT_DRAFTS_DIR = Path("datasets/ner_gold/drafts/v1")
DEFAULT_ARTIFACTS_DIR = Path("artifacts/traces")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NER LLM benchmark on gold speaker turns.")
    parser.add_argument("--experiment", required=True, help="Experiment id: E1, E2, E3, E4")
    parser.add_argument(
        "--samples",
        default="demo_meeting",
        help="Comma-separated sample ids (local datasets/samples/, gitignored)",
    )
    parser.add_argument("--samples-dir", default="datasets/samples")
    parser.add_argument("--gold-dir", default="datasets/ner_gold")
    parser.add_argument("--gold-version", default=None, help="Gold version subdirectory (e.g., v2)")
    parser.add_argument("--predictions-dir", default=str(PREDICTIONS_DIR))
    parser.add_argument("--drafts-dir", default=str(DEFAULT_DRAFTS_DIR))
    parser.add_argument("--config", default="configs/ner_experiments.yaml")
    parser.add_argument("--limit-turns", type=int, default=None, help="Smoke: max turns per sample")
    parser.add_argument(
        "--trace-mode",
        choices=["debug_full", "debug_redacted", "metrics_only"],
        default="debug_redacted",
    )
    parser.add_argument("--trace-sink", choices=["jsonl", "mlflow", "both"], default="jsonl")
    parser.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS_DIR))
    parser.add_argument("--dry-run", action="store_true", help="Build chunks only, no LLM calls")
    parser.add_argument(
        "--gold-draft",
        action="store_true",
        help="Write LLM suggestions for human adjudication and skip gold metrics.",
    )
    parser.add_argument("--context-window", type=int, default=0, help="Number of context turns (window size)")
    parser.add_argument(
        "--context-mode",
        choices=["window", "history"],
        default="window",
        help="Context strategy: symmetric window or preceding-history with optional LLM summary",
    )
    parser.add_argument(
        "--history-full-threshold",
        type=int,
        default=HISTORY_FULL_THRESHOLD,
        help="Summarize older turns when preceding count reaches this threshold",
    )
    parser.add_argument(
        "--history-recent-full",
        type=int,
        default=HISTORY_RECENT_FULL,
        help="Number of most recent preceding turns kept verbatim in history mode",
    )
    parser.add_argument("--canonicalize", action="store_true", help="Run entity canonicalization and entity-level metrics")
    return parser.parse_args(argv)


def _build_trace_sink(trace_sink: TraceSinkChoice, artifacts_dir: Path):
    if trace_sink == "jsonl":
        return JsonlTraceSink(output_dir=artifacts_dir)
    if trace_sink == "mlflow":
        from src.observability.sinks.mlflow import DEFAULT_NER_EXPERIMENT, MlflowTraceSink

        return MlflowTraceSink(experiment_name=DEFAULT_NER_EXPERIMENT)
    from src.observability.sinks.composite import CompositeTraceSink
    from src.observability.sinks.mlflow import DEFAULT_NER_EXPERIMENT, MlflowTraceSink

    return CompositeTraceSink(
        [
            JsonlTraceSink(output_dir=artifacts_dir),
            MlflowTraceSink(experiment_name=DEFAULT_NER_EXPERIMENT),
        ]
    )


def _prediction_record(
    *,
    experiment_id: str,
    sample_id: str,
    model_id: str,
    turn_id: str,
    chunk_id: str,
    candidate: dict[str, Any],
) -> dict[str, Any]:
    return {
        "experiment_id": experiment_id,
        "sample_id": sample_id,
        "model_id": model_id,
        "turn_id": turn_id,
        "chunk_id": chunk_id,
        **candidate,
    }


def run_benchmark(
    *,
    experiment_id: str,
    sample_ids: list[str],
    samples_dir: Path | str = "datasets/samples",
    gold_dir: Path | str = "datasets/ner_gold",
    gold_version: str | None = None,
    predictions_dir: Path | str = PREDICTIONS_DIR,
    drafts_dir: Path | str = DEFAULT_DRAFTS_DIR,
    config_path: Path | str = "configs/ner_experiments.yaml",
    limit_turns: int | None = None,
    trace_mode: TraceMode = "debug_redacted",
    trace_sink: TraceSinkChoice = "jsonl",
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    dry_run: bool = False,
    gold_draft: bool = False,
    context_window: int = 0,
    context_mode: ContextMode = "window",
    history_full_threshold: int = HISTORY_FULL_THRESHOLD,
    history_recent_full: int = HISTORY_RECENT_FULL,
    canonicalize: bool = False,
    provider: OpenAICompatibleProvider | None = None,
) -> dict[str, Any]:
    load_dotenv()
    experiment = load_experiment(experiment_id, config_path)
    writer_meta = writer_metadata(experiment)
    llm = provider or OpenAICompatibleProvider()

    sink = _build_trace_sink(trace_sink, Path(artifacts_dir))
    trace = AgentTrace(sink=sink, config=TraceConfig(mode=trace_mode))

    run_id = trace.start_run(
        "ner_benchmark",
        attrs={
            "experiment_id": experiment_id,
            "model_id": experiment.model_id,
            "runtime": experiment.runtime,
            "trace_mode": trace_mode,
            "gold_draft": gold_draft,
            "context_mode": context_mode,
            **writer_meta,
        },
    )

    all_gold_keys = []
    all_gold_mentions = []
    all_chunks: list[ChunkExtractionResult] = []
    all_validations: list[ValidationReport] = []
    schema_valid_chunks = 0
    failed_chunk_count = 0
    predictions_out: dict[str, list[dict[str, Any]]] = {sid: [] for sid in sample_ids}
    total_latency = 0.0

    output_root = Path(drafts_dir if gold_draft else predictions_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    def _turn_id_for_chunk(chunk: TurnChunk | WindowedTurnChunk | HistoryTurnChunk) -> str:
        if isinstance(chunk, (WindowedTurnChunk, HistoryTurnChunk)):
            return chunk.target_turn.turn_id
        return chunk.turn_id

    for sample_id in sample_ids:
        with trace.span(run_id, "prepare_sample", attrs={"sample_id": sample_id}) as span:
            loaded = load_sample(sample_id, samples_dir=samples_dir)
            gold_mentions = load_gold_mentions(gold_path_for_sample(sample_id, gold_dir=gold_dir, version=gold_version))
            all_gold_mentions.extend(gold_mentions)
            turn_ids = gold_turn_ids(gold_mentions)
            span.set_output({"gold_mention_count": len(gold_mentions), "gold_turn_count": len(turn_ids)})

        if context_mode == "history":
            chunks: list[TurnChunk | WindowedTurnChunk | HistoryTurnChunk] = list(
                build_history_turn_chunks(
                    loaded.transcript,
                    sample_id=sample_id,
                    target_turn_ids=turn_ids,
                    history_full_threshold=history_full_threshold,
                    history_recent_full=history_recent_full,
                )
            )
        elif context_window > 0:
            chunks = list(
                build_windowed_turn_chunks(
                    loaded.transcript,
                    sample_id=sample_id,
                    target_turn_ids=turn_ids,
                    window_size=context_window,
                )
            )
        else:
            chunks = list(build_turn_chunks(loaded.transcript, sample_id=sample_id, turn_ids=turn_ids))

        if limit_turns is not None:
            chunks = chunks[:limit_turns]

        with trace.span(run_id, "prepare_chunks", attrs={"sample_id": sample_id}) as span:
            span.set_output(
                {
                    "chunk_count": len(chunks),
                    "turn_ids": [_turn_id_for_chunk(chunk) for chunk in chunks],
                }
            )

        sample_gold = [
            mention
            for mention in gold_mentions
            if mention.turn_id in {_turn_id_for_chunk(chunk) for chunk in chunks}
        ]
        all_gold_keys.extend(gold_to_keys(sample_gold))

        rolling_summary: str | None = None
        for chunk in chunks:
            if dry_run:
                continue

            turn_id = _turn_id_for_chunk(chunk)
            raw_artifacts: list[str] = []
            try:
                with trace.span(
                    run_id,
                    "writer_llm_call",
                    attrs={
                        "turn_id": turn_id,
                        "chunk_id": turn_id,
                        "sample_id": sample_id,
                    },
                ) as writer_span:

                    def _on_completion(result, parsed_json: str) -> None:
                        nonlocal total_latency
                        total_latency += result.latency_sec
                        writer_span.set_output(
                            {
                                "latency_sec": result.latency_sec,
                                "prompt_tokens": result.prompt_tokens,
                                "completion_tokens": result.completion_tokens,
                            }
                        )
                        raw_artifacts.append(parsed_json)

                    if isinstance(chunk, HistoryTurnChunk):
                        prepared = chunk
                        if chunk.needs_summary:
                            with trace.span(
                                run_id,
                                "history_summarizer_llm_call",
                                attrs={"turn_id": turn_id, "sample_id": sample_id},
                            ) as summary_span:
                                def _on_summary(result, parsed_json: str) -> None:
                                    nonlocal total_latency
                                    total_latency += result.latency_sec
                                    summary_span.set_output(
                                        {
                                            "latency_sec": result.latency_sec,
                                            "prompt_tokens": result.prompt_tokens,
                                            "completion_tokens": result.completion_tokens,
                                            "summarized_turn_count": len(chunk.turns_to_summarize),
                                            "incremental": bool(rolling_summary),
                                        }
                                    )
                                    raw_artifacts.append(parsed_json)

                                summary_text, _summary_completions = summarize_turns(
                                    chunk.turns_to_summarize,
                                    provider=llm,
                                    experiment=experiment,
                                    previous_summary=rolling_summary,
                                    on_completion=_on_summary,
                                )
                                rolling_summary = summary_text
                                prepared = chunk.with_summary(summary_text)
                        elif rolling_summary:
                            prepared = chunk.with_summary(rolling_summary)
                        chunk_result, _completions = extract_chunk_with_history(
                            prepared,
                            provider=llm,
                            experiment=experiment,
                            on_completion=_on_completion,
                        )
                    elif context_window > 0:
                        chunk_result, _completions = extract_chunk_windowed(
                            chunk,
                            provider=llm,
                            experiment=experiment,
                            on_completion=_on_completion,
                        )
                    else:
                        chunk_result, _completions = extract_chunk(
                            chunk,
                            provider=llm,
                            experiment=experiment,
                            on_completion=_on_completion,
                        )

                with trace.span(run_id, "pydantic_validate", attrs={"turn_id": turn_id}) as pydantic_span:
                    pydantic_span.set_output({"entity_count": len(chunk_result.entities)})

                validation = validate_chunk_extraction(chunk_result, transcript=loaded.transcript)
                with trace.span(run_id, "deterministic_validate", attrs={"turn_id": turn_id}) as val_span:
                    val_span.set_output(
                        {
                            "validation_valid": validation.valid,
                            "validation_issue_count": len(validation.issues),
                        }
                    )

                all_chunks.append(chunk_result)
                all_validations.append(validation)
                schema_valid_chunks += 1

                for entity in chunk_result.entities:
                    predictions_out[sample_id].append(
                        _prediction_record(
                            experiment_id=experiment_id,
                            sample_id=sample_id,
                            model_id=experiment.model_id,
                            turn_id=turn_id,
                            chunk_id=turn_id,
                            candidate=entity.model_dump(),
                        )
                    )

                trace.log_artifact(
                    run_id,
                    f"chunks/{sample_id}_{turn_id}_result.json",
                    chunk_result.model_dump_json(indent=2),
                )
            except Exception as exc:
                failed_chunk_count += 1
                trace.log_event(
                    run_id,
                    "chunk_failed",
                    {"sample_id": sample_id, "turn_id": turn_id, "error": str(exc)},
                )

        suffix = "draft" if gold_draft else ""
        pred_name = (
            f"{experiment_id}_{sample_id}_{suffix}.jsonl"
            if suffix
            else f"{experiment_id}_{sample_id}.jsonl"
        )
        pred_path = output_root / pred_name
        lines = [json.dumps(row, ensure_ascii=False) for row in predictions_out[sample_id]]
        pred_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    if gold_draft:
        summary = {
            "experiment_id": experiment_id,
            "model_id": experiment.model_id,
            "runtime": experiment.runtime,
            "prompt_version": writer_meta["prompt_version"],
            "lm_studio_base_url": os.getenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1"),
            "samples": sample_ids,
            "dry_run": dry_run,
            "gold_draft": True,
            "metrics": None,
            "error_buckets": None,
            "prediction_count": sum(len(rows) for rows in predictions_out.values()),
            "total_latency_sec": total_latency,
        }
        summary_path = output_root / f"{experiment_id}_draft_summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        trace.log_artifact(run_id, "gold_draft_summary.json", json.dumps(summary, ensure_ascii=False, indent=2))
        trace.end_run(run_id, summary=summary)
        return summary

    preds = preds_from_chunks(all_chunks)

    entity_recall = 0.0
    canonical_entity_count = 0
    canonical_noise_ratio = 0.0

    if canonicalize:
        # 1. Canonicalize predictions
        all_pred_candidates = []
        for chunk in all_chunks:
            all_pred_candidates.extend(chunk.entities)

        canonicalizer = EntityCanonicalizer()
        pred_canonical = canonicalizer.canonicalize("aggregate", all_pred_candidates)
        canonical_entity_count = len(pred_canonical.entities)

        # 2. Canonicalize gold
        gold_candidates = [
            EntityMentionCandidate(
                segment_id=m.segment_id or "unknown",
                mention_text=m.mention_text,
                normalized_name=m.canonical_name or m.normalized_name,
                category=m.category,
                confidence=1.0,
            )
            for m in all_gold_mentions
        ]
        gold_canonical = canonicalizer.canonicalize("gold", gold_candidates)

        # 3. Compute entity-level recall
        if gold_canonical.entities:
            matched_entities = 0
            for g_ent in gold_canonical.entities:
                for p_ent in pred_canonical.entities:
                    if (
                        p_ent.category == g_ent.category
                        and p_ent.canonical_name.lower() == g_ent.canonical_name.lower()
                    ):
                        matched_entities += 1
                        break
            entity_recall = matched_entities / len(gold_canonical.entities)

        # 4. Compute canonical noise ratio
        if pred_canonical.entities:
            unmatched_entities = 0
            for p_ent in pred_canonical.entities:
                found = False
                for g_ent in gold_canonical.entities:
                    if (
                        p_ent.category == g_ent.category
                        and p_ent.canonical_name.lower() == g_ent.canonical_name.lower()
                    ):
                        found = True
                        break
                if not found:
                    unmatched_entities += 1
            canonical_noise_ratio = unmatched_entities / len(pred_canonical.entities)

    metrics = compute_benchmark_metrics(
        gold_keys=all_gold_keys,
        preds=preds,
        chunks=all_chunks,
        validations=all_validations,
        schema_valid_chunks=schema_valid_chunks,
        failed_chunk_count=failed_chunk_count,
        entity_recall=entity_recall,
        canonical_entity_count=canonical_entity_count,
        canonical_noise_ratio=canonical_noise_ratio,
    )
    assignment = match_mentions(all_gold_keys, preds)
    buckets = error_buckets(assignment)

    with trace.span(run_id, "evaluate_against_gold") as eval_span:
        eval_span.set_output(metrics.model_dump())

    for name, value in metrics.model_dump().items():
        if isinstance(value, (int, float)):
            trace.log_metric(run_id, name, float(value))

    summary = {
        "experiment_id": experiment_id,
        "model_id": experiment.model_id,
        "runtime": experiment.runtime,
        "prompt_version": writer_meta["prompt_version"],
        "lm_studio_base_url": os.getenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1"),
        "samples": sample_ids,
        "dry_run": dry_run,
        "gold_draft": False,
        "context_window": context_window,
        "context_mode": context_mode,
        "history_full_threshold": history_full_threshold,
        "history_recent_full": history_recent_full,
        "canonicalize": canonicalize,
        "metrics": metrics.model_dump(),
        "error_buckets": buckets,
        "total_latency_sec": total_latency,
    }

    summary_path = output_root / f"{experiment_id}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    trace.log_artifact(run_id, "benchmark_summary.json", json.dumps(summary, ensure_ascii=False, indent=2))
    trace.end_run(run_id, summary=summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    sample_ids = [part.strip() for part in args.samples.split(",") if part.strip()]
    summary = run_benchmark(
        experiment_id=args.experiment,
        sample_ids=sample_ids,
        samples_dir=args.samples_dir,
        gold_dir=args.gold_dir,
        gold_version=args.gold_version,
        predictions_dir=args.predictions_dir,
        drafts_dir=args.drafts_dir,
        config_path=args.config,
        limit_turns=args.limit_turns,
        trace_mode=args.trace_mode,
        trace_sink=args.trace_sink,
        artifacts_dir=args.artifacts_dir,
        dry_run=args.dry_run,
        gold_draft=args.gold_draft,
        context_window=args.context_window,
        context_mode=args.context_mode,
        history_full_threshold=args.history_full_threshold,
        history_recent_full=args.history_recent_full,
        canonicalize=args.canonicalize,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
