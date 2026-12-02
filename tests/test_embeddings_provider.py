"""Unit tests for embedding input, cohort, fake provider, and benchmark gates."""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.embeddings.benchmark import apply_gates, run_benchmark
from src.embeddings.cohort import (
    EMBEDDING_VECTOR_DIMENSIONS,
    load_embedding_candidates,
    load_embedding_cohort,
    load_production_embedding_cohort,
    require_pinned_revision,
)
from src.embeddings.errors import (
    EmbeddingConfigError,
    EmbeddingTransientError,
    EmbeddingValidationError,
)
from src.embeddings.fake import FakeEmbeddingProvider
from src.embeddings.input import WhitespaceTokenizer, prepare_embedding_input
from src.embeddings.metrics import mrr_at_k, recall_at_k
from src.embeddings.provider import (
    cosine_similarity,
    l2_normalize,
    resolve_device,
    validate_embedding_vector,
)


def test_require_pinned_revision_rejects_floating_refs() -> None:
    with pytest.raises(EmbeddingConfigError, match="floating"):
        require_pinned_revision("main")
    with pytest.raises(EmbeddingConfigError, match="40-character"):
        require_pinned_revision("abc123")
    sha = "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3"
    assert require_pinned_revision(sha) == sha


def test_production_cohort_is_pinned_1024d() -> None:
    cohort = load_production_embedding_cohort()
    assert cohort.cohort_id == "e5-large-query-l2-v1"
    assert cohort.dimensions == EMBEDDING_VECTOR_DIMENSIONS
    assert cohort.input_prefix_policy == "query_colon"
    assert cohort.prefix == "query: "
    assert len(cohort.model_revision) == 40
    candidates = load_embedding_candidates()
    assert "bge-m3-dense-l2-v1" in candidates
    assert candidates["mpnet-base-l2-v1"].dimensions == 768
    assert candidates["mpnet-base-l2-v1"].enqueue_enabled is False


def test_prefix_and_dual_hashes() -> None:
    cohort = load_production_embedding_cohort()
    tokenizer = WhitespaceTokenizer()
    prepared = prepare_embedding_input(
        "  We will complete the cloud migration in September.  ",
        cohort,
        tokenizer,
    )
    assert prepared.source_text == "We will complete the cloud migration in September."
    assert prepared.model_input.startswith("query: ")
    assert prepared.source_text_hash != prepared.model_input_hash
    assert prepared.input_truncated is False
    again = prepare_embedding_input(prepared.source_text, cohort, tokenizer)
    assert again.source_text_hash == prepared.source_text_hash
    assert again.model_input_hash == prepared.model_input_hash


def test_token_aware_truncation_changes_model_input_hash() -> None:
    cohort = replace(
        load_production_embedding_cohort(),
        max_input_tokens=4,
    )
    tokenizer = WhitespaceTokenizer()
    long_text = "alpha beta gamma delta epsilon zeta eta theta"
    prepared = prepare_embedding_input(long_text, cohort, tokenizer)
    assert prepared.input_truncated is True
    assert prepared.source_token_count > 4
    full = prepare_embedding_input(long_text, replace(cohort, max_input_tokens=512), tokenizer)
    assert prepared.source_text_hash == full.source_text_hash
    assert prepared.model_input_hash != full.model_input_hash


def test_fake_provider_is_deterministic_and_normalized() -> None:
    cohort = load_production_embedding_cohort()
    provider = FakeEmbeddingProvider()
    prepared = [provider.prepare("The cloud migration deadline is September.", cohort)]
    first = provider.encode_prepared(prepared, cohort)
    second = provider.encode_prepared(prepared, cohort)
    assert first == second
    assert len(first[0]) == cohort.dimensions
    norm = sum(value * value for value in first[0]) ** 0.5
    assert abs(norm - 1.0) < 1e-6


def test_validate_embedding_rejects_bad_vectors() -> None:
    with pytest.raises(EmbeddingValidationError, match="dimension"):
        validate_embedding_vector([1.0, 0.0], dimensions=3)
    with pytest.raises(EmbeddingValidationError, match="non-finite"):
        validate_embedding_vector([1.0, float("nan")], dimensions=2)
    with pytest.raises(EmbeddingValidationError, match="norm"):
        validate_embedding_vector([0.0, 0.0], dimensions=2)
    out = l2_normalize([3.0, 4.0])
    assert abs(out[0] - 0.6) < 1e-9


def test_canonical_device_is_cpu(monkeypatch) -> None:
    monkeypatch.delenv("ENTITY_EMBEDDING_DEVICE", raising=False)
    monkeypatch.setattr(
        "src.embeddings.provider._device_from_django_settings", lambda: ""
    )
    assert resolve_device(None) == "cpu"
    assert resolve_device("auto") == "cpu"
    assert resolve_device("canonical") == "cpu"
    assert resolve_device("mps") == "mps"


def test_encode_chunk_splits_transient_oversize_batch() -> None:
    from apps.analysis.entity_embedding_pipeline import (
        EntityEmbeddingPipelineResult,
        _encode_chunk,
        _is_transient,
    )

    assert _is_transient(EmbeddingTransientError("simulated oom"))
    assert not _is_transient(EmbeddingValidationError("bad dim"))

    cohort = load_production_embedding_cohort()
    inner = FakeEmbeddingProvider()
    chunk = [
        (object(), inner.prepare("We will complete the cloud migration in September.", cohort)),
        (object(), inner.prepare("We rejected the cloud migration; we will stay on-premises.", cohort)),
    ]

    class SplitOnBatch:
        def encode_prepared(self, prepared, _cohort):
            if len(prepared) > 1:
                raise EmbeddingTransientError("simulated oom")
            return inner.encode_prepared(prepared, _cohort)

    result = EntityEmbeddingPipelineResult()
    encoded, failed = _encode_chunk(
        SplitOnBatch(), chunk, cohort, result, retries_left=3
    )
    assert failed == []
    assert len(encoded) == 2
    assert result.batches_retried >= 1
    assert result.batches_processed == 2


def test_accelerator_tolerance_and_topk_stability() -> None:
    left = l2_normalize([1.0, 2.0, 3.0, 4.0])
    noisy = l2_normalize([1.01, 1.99, 3.02, 3.97])
    assert cosine_similarity(left, noisy) > 0.999
    ranked_cpu = ["a", "b", "c", "d"]
    ranked_acc = ["a", "c", "b", "d"]
    overlap = len(set(ranked_cpu[:3]).intersection(ranked_acc[:3])) / 3
    assert overlap >= 0.6


def test_recall_and_mrr_helpers() -> None:
    assert recall_at_k(["x", "y"], ["y", "z", "x"], 2) == 0.5
    assert mrr_at_k(["x"], ["y", "x"], 10) == 0.5


def test_fake_benchmark_meets_fixture_share_and_writes_artifact(tmp_path) -> None:
    summary = run_benchmark(
        cohort_ids=["e5-large-query-l2-v1"],
        config_path="configs/embedding_cohort.yaml",
        fixture_dir="tests/fixtures/embeddings/cross_meeting_v1",
        encoder="fake",
        device="cpu",
        artifacts_dir=tmp_path,
        k=10,
    )
    assert summary["challenge_pair_share"] >= 0.25
    result = summary["results"][0]
    assert result["n_positions"] == 16
    assert result["n_queries"] >= 1
    assert 0.0 <= result["recall_at_k"] <= 1.0
    gated = apply_gates(result, {"gates": summary["gates"], "critical_slices": []})
    assert "gates_passed" in gated


def test_sqlite_vector_field_rejects_writes() -> None:
    from apps.analysis.fields import SqliteSafeVectorField

    field = SqliteSafeVectorField(dimensions=1024)

    class _SqliteConnection:
        vendor = "sqlite"

    with pytest.raises(ValueError, match="PostgreSQL"):
        field.get_db_prep_save([0.0] * 1024, _SqliteConnection())
    assert field.get_db_prep_save(None, _SqliteConnection()) is None


def test_unknown_cohort_fails_closed() -> None:
    with pytest.raises(EmbeddingConfigError, match="unknown embedding cohort"):
        load_embedding_cohort("not-a-real-cohort")


@pytest.mark.ml
def test_sentence_transformers_smoke_cpu() -> None:
    cohort = load_production_embedding_cohort()
    from src.embeddings.provider import SentenceTransformerEmbeddingProvider

    provider = SentenceTransformerEmbeddingProvider(cohort, device="cpu")
    prepared = provider.prepare("We will complete the cloud migration in September.", cohort)
    vectors = provider.encode_prepared([prepared], cohort)
    assert len(vectors[0]) == cohort.dimensions
    other = provider.prepare("We rejected the cloud migration; we will stay on-premises.", cohort)
    close = provider.encode_prepared([other], cohort)
    assert cosine_similarity(vectors[0], close[0]) > 0.3
