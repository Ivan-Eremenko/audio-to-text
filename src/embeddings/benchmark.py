"""EntitySummary embedding retrieval benchmark CLI."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.embeddings.cohort import (
    EmbeddingCohort,
    load_benchmark_gates,
    load_embedding_candidates,
    load_embedding_cohort,
)
from src.embeddings.errors import EmbeddingConfigError
from src.embeddings.fake import FakeEmbeddingProvider
from src.embeddings.metrics import mean, mrr_at_k, recall_at_k, slice_metrics
from src.embeddings.provider import cosine_similarity, resolve_device

DEFAULT_FIXTURE = Path("tests/fixtures/embeddings/cross_meeting_v1")
DEFAULT_ARTIFACTS = Path("artifacts/embedding_benchmark")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark EntitySummary embedding cohorts on a public fixture."
    )
    parser.add_argument("--cohort", default=None, help="Candidate cohort id from the registry")
    parser.add_argument("--all-candidates", action="store_true")
    parser.add_argument("--config", default="configs/embedding_cohort.yaml")
    parser.add_argument("--fixture", default=str(DEFAULT_FIXTURE))
    parser.add_argument("--encoder", choices=["auto", "fake", "sentence-transformers"], default="auto")
    parser.add_argument("--device", default="cpu", help="cpu (canonical), or explicit mps/cuda")
    parser.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS))
    parser.add_argument("--k", type=int, default=None)
    return parser.parse_args(argv)


def load_fixture(fixture_dir: Path) -> dict[str, Any]:
    manifest = json.loads((fixture_dir / "manifest.json").read_text(encoding="utf-8"))
    positions = [
        json.loads(line)
        for line in (fixture_dir / "positions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pairs = [
        json.loads(line)
        for line in (fixture_dir / "pairs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {"manifest": manifest, "positions": positions, "pairs": pairs}


def _relevant_by_query(pairs: list[dict]) -> dict[str, set[str]]:
    relevant: dict[str, set[str]] = defaultdict(set)
    for pair in pairs:
        if not pair.get("should_retrieve"):
            continue
        left = str(pair["left_id"])
        right = str(pair["right_id"])
        relevant[left].add(right)
        relevant[right].add(left)
    return relevant


def _pair_lookup(pairs: list[dict]) -> dict[tuple[str, str], dict]:
    lookup: dict[tuple[str, str], dict] = {}
    for pair in pairs:
        left = str(pair["left_id"])
        right = str(pair["right_id"])
        lookup[(left, right)] = pair
        lookup[(right, left)] = pair
    return lookup


def _peak_rss_mb() -> float | None:
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return usage / (1024 * 1024)
        return usage / 1024
    except Exception:  # noqa: BLE001
        return None


def _build_provider(encoder: str, cohort: EmbeddingCohort, device: str):
    if encoder == "fake":
        return FakeEmbeddingProvider()
    if encoder == "sentence-transformers":
        from src.embeddings.provider import SentenceTransformerEmbeddingProvider

        return SentenceTransformerEmbeddingProvider(cohort, device=device)
    try:
        from src.embeddings.provider import SentenceTransformerEmbeddingProvider

        return SentenceTransformerEmbeddingProvider(cohort, device=device)
    except Exception:
        return FakeEmbeddingProvider()


def _query_slices(
    query: dict,
    ranked_ids: list[str],
    pair_lookup: dict[tuple[str, str], dict],
) -> dict[str, str]:
    languages = {query.get("language") or "unknown"}
    kinds: set[str] = set()
    challenges: set[str] = set()
    for other_id in ranked_ids:
        pair = pair_lookup.get((str(query["id"]), other_id))
        if not pair:
            continue
        languages.add(str(pair.get("language") or query.get("language") or "unknown"))
        kinds.add(str(pair.get("pair_kind") or "unknown"))
        if pair.get("challenge"):
            challenges.add(str(pair.get("challenge_type") or "challenge"))
    language = "mixed" if len(languages) > 1 else next(iter(languages))
    pair_kind = "mixed" if len(kinds) != 1 else next(iter(kinds)) if kinds else "none"
    challenge = "challenge" if challenges else "other"
    return {
        "language": language,
        "pair_kind": pair_kind,
        "challenge": challenge,
    }


def evaluate_cohort(
    cohort: EmbeddingCohort,
    fixture: dict[str, Any],
    *,
    encoder: str,
    device: str,
    k: int,
    min_slice_size: int = 1,
) -> dict[str, Any]:
    positions = fixture["positions"]
    pairs = fixture["pairs"]
    relevant = _relevant_by_query(pairs)
    pair_lookup = _pair_lookup(pairs)
    provider = _build_provider(encoder, cohort, device)
    prepared = [provider.prepare(str(row["text"]), cohort) for row in positions]
    started = time.perf_counter()
    vectors = provider.encode_prepared(prepared, cohort)
    latency_sec = time.perf_counter() - started
    by_id = {
        str(row["id"]): {"position": row, "vector": vector, "prepared": item}
        for row, vector, item in zip(positions, vectors, prepared, strict=True)
    }
    truncated = sum(1 for item in prepared if item.input_truncated)
    per_query: list[dict[str, Any]] = []
    for query_id, query_row in by_id.items():
        wanted = relevant.get(query_id) or set()
        if not wanted:
            continue
        scored = []
        for other_id, other in by_id.items():
            if other_id == query_id:
                continue
            score = cosine_similarity(query_row["vector"], other["vector"])
            scored.append((score, other_id))
        scored.sort(key=lambda item: (-item[0], item[1]))
        ranked = [item_id for _score, item_id in scored]
        slices = _query_slices(query_row["position"], ranked, pair_lookup)
        per_query.append(
            {
                "query_id": query_id,
                "language": slices["language"],
                "pair_kind": slices["pair_kind"],
                "challenge": slices["challenge"],
                "n_relevant": len(wanted),
                "recall_at_k": recall_at_k(sorted(wanted), ranked, k),
                "mrr_at_k": mrr_at_k(sorted(wanted), ranked, k),
            }
        )
    overall_recall = mean(row["recall_at_k"] for row in per_query)
    overall_mrr = mean(row["mrr_at_k"] for row in per_query)
    encoder_name = type(provider).__name__
    return {
        "cohort": cohort.snapshot_dict(),
        "encoder": encoder_name,
        "device": resolve_device(device, cohort=cohort),
        "k": k,
        "n_positions": len(positions),
        "n_pairs": len(pairs),
        "n_queries": len(per_query),
        "truncated_inputs": truncated,
        "latency_sec": round(latency_sec, 4),
        "peak_rss_mb": _peak_rss_mb(),
        "recall_at_k": overall_recall,
        "mrr_at_k": overall_mrr,
        "slices": {
            "language": slice_metrics(
                per_query, slice_key="language", k=k, min_slice_size=min_slice_size
            ),
            "pair_kind": slice_metrics(
                per_query, slice_key="pair_kind", k=k, min_slice_size=min_slice_size
            ),
            "challenge": slice_metrics(
                per_query, slice_key="challenge", k=k, min_slice_size=min_slice_size
            ),
        },
        "per_query": per_query,
    }


def apply_gates(result: dict[str, Any], gates: dict[str, Any]) -> dict[str, Any]:
    min_slice = int(gates["gates"]["min_slice_size"])
    recall_gate = float(gates["gates"]["recall_at_k"])
    slice_gate = float(gates["gates"]["recall_at_k_critical_slice"])
    mrr_gate = float(gates["gates"]["mrr_at_k"])
    failures: list[str] = []
    if result["recall_at_k"] < recall_gate:
        failures.append(
            f"Recall@{result['k']} {result['recall_at_k']:.3f} < {recall_gate:.2f}"
        )
    if result["mrr_at_k"] < mrr_gate:
        failures.append(f"MRR@{result['k']} {result['mrr_at_k']:.3f} < {mrr_gate:.2f}")
    for slice_name in gates["critical_slices"]:
        for label, payload in (result["slices"].get(slice_name) or {}).items():
            if int(payload["n"]) < min_slice:
                continue
            if float(payload["recall_at_k"]) < slice_gate:
                failures.append(
                    f"Recall@{result['k']} slice {slice_name}={label} "
                    f"{payload['recall_at_k']:.3f} < {slice_gate:.2f} (n={payload['n']})"
                )
    result["gates_passed"] = not failures
    result["gate_failures"] = failures
    return result


def challenge_share(pairs: list[dict]) -> float:
    if not pairs:
        return 0.0
    return sum(1 for pair in pairs if pair.get("challenge")) / len(pairs)


def run_benchmark(
    *,
    cohort_ids: list[str],
    config_path: Path | str,
    fixture_dir: Path | str,
    encoder: str = "auto",
    device: str = "cpu",
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS,
    k: int | None = None,
) -> dict[str, Any]:
    gates = load_benchmark_gates(config_path)
    fixture = load_fixture(Path(fixture_dir))
    share = challenge_share(fixture["pairs"])
    min_share = float(gates["gates"]["min_challenge_pair_share"])
    if share < min_share:
        raise EmbeddingConfigError(
            f"fixture challenge share {share:.2f} < required {min_share:.2f}"
        )
    k_value = int(k or gates["k"])
    results = []
    for cohort_id in cohort_ids:
        cohort = load_embedding_cohort(cohort_id, config_path)
        evaluated = evaluate_cohort(
            cohort,
            fixture,
            encoder=encoder,
            device=device,
            k=k_value,
            min_slice_size=int(gates["gates"]["min_slice_size"]),
        )
        results.append(apply_gates(evaluated, gates))
    summary = {
        "config_path": str(config_path),
        "fixture": str(fixture_dir),
        "fixture_version": fixture["manifest"].get("fixture_version"),
        "challenge_pair_share": share,
        "gates": gates["gates"],
        "results": results,
    }
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = "-".join(cohort_ids)[:80] or "embedding"
    path = out_dir / f"{stamp}_summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary["artifact_path"] = str(path)
    return summary


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.all_candidates:
        cohort_ids = list(load_embedding_candidates(args.config))
    elif args.cohort:
        cohort_ids = [args.cohort]
    else:
        raise SystemExit("pass --cohort ID or --all-candidates")
    summary = run_benchmark(
        cohort_ids=cohort_ids,
        config_path=args.config,
        fixture_dir=args.fixture,
        encoder=args.encoder,
        device=args.device,
        artifacts_dir=args.artifacts_dir,
        k=args.k,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
