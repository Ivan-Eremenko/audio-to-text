"""Tests for NER model listing and Process-time model selection."""

from __future__ import annotations

from unittest.mock import MagicMock

import httpx
import pytest
from django.urls import reverse

from apps.analysis.models import MeetingAnalysisState, NerRunJob
from apps.analysis.ner_models import (
    load_ner_model_catalog,
    normalize_requested_model_id,
)
from src.llm.providers.openai_compatible_provider import OpenAICompatibleProvider
from tests.test_permission_matrix import build_permission_matrix_fixture
from tests.test_web_ner_jobs import (
    _fake_success_result,
    _import_transcript,
    _login,
    _post_live,
)


def test_normalize_requested_model_id() -> None:
    assert normalize_requested_model_id(" qwen/qwen3.5-9b ") == "qwen/qwen3.5-9b"
    assert normalize_requested_model_id("") is None
    assert normalize_requested_model_id("   ") is None
    assert normalize_requested_model_id(None) is None
    assert normalize_requested_model_id("x" * 201) is None


def test_openai_compatible_provider_list_models_ready_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    class FakeNativeResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "data": [
                    {"id": "qwen/qwen3.5-9b", "state": "loaded", "type": "vlm"},
                    {
                        "id": "gemma-4-26b-a4b-it-optiq",
                        "state": "loaded",
                        "type": "llm",
                    },
                    {
                        "id": "mistral-small-3.2-24b-instruct-2506",
                        "state": "not-loaded",
                        "type": "llm",
                    },
                    {
                        "id": "text-embedding-nomic-embed-text-v1.5",
                        "state": "not-loaded",
                        "type": "embeddings",
                    },
                    {"id": "qwen/qwen3.5-9b", "state": "loaded"},
                    {"id": "", "state": "loaded"},
                    "skip-me",
                ]
            }

    class FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            captured["timeout"] = kwargs.get("timeout")

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def get(self, url, headers=None):
            captured.setdefault("urls", []).append(url)
            captured["headers"] = headers
            return FakeNativeResponse()

    monkeypatch.setattr(httpx, "Client", FakeClient)
    provider = OpenAICompatibleProvider(
        base_url="http://127.0.0.1:1234/v1",
        api_key="lm-studio",
    )
    assert provider.list_models() == [
        "qwen/qwen3.5-9b",
        "gemma-4-26b-a4b-it-optiq",
    ]
    assert captured["urls"] == ["http://127.0.0.1:1234/api/v0/models"]
    assert captured["headers"]["Authorization"] == "Bearer lm-studio"


def test_openai_compatible_provider_list_models_falls_back_to_v1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    class FakeMissingNative:
        status_code = 404

        def raise_for_status(self) -> None:
            raise httpx.HTTPStatusError(
                "404",
                request=MagicMock(),
                response=MagicMock(status_code=404),
            )

    class FakeOpenAIResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "data": [
                    {"id": "qwen/qwen3.5-9b"},
                    {"id": "stored-but-unloaded"},
                ]
            }

    class FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            return None

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def get(self, url, headers=None):
            captured.setdefault("urls", []).append(url)
            if url.endswith("/api/v0/models"):
                return FakeMissingNative()
            return FakeOpenAIResponse()

    monkeypatch.setattr(httpx, "Client", FakeClient)
    provider = OpenAICompatibleProvider(base_url="http://127.0.0.1:1234/v1")
    assert provider.list_models() == ["qwen/qwen3.5-9b", "stored-but-unloaded"]
    assert captured["urls"] == [
        "http://127.0.0.1:1234/api/v0/models",
        "http://127.0.0.1:1234/v1/models",
    ]


def test_load_ner_model_catalog_prefers_experiment_default() -> None:
    provider = MagicMock()
    provider.list_models.return_value = [
        "llm gemma-4-26b-a4b-it-optiq",
        "qwen/qwen3.5-9b",
    ]
    catalog = load_ner_model_catalog(experiment_id="E5", provider=provider)
    assert catalog.models == (
        "llm gemma-4-26b-a4b-it-optiq",
        "qwen/qwen3.5-9b",
    )
    assert catalog.default_model_id == "qwen/qwen3.5-9b"
    assert catalog.error == ""


def test_load_ner_model_catalog_handles_unreachable_server() -> None:
    provider = MagicMock()
    provider.list_models.side_effect = httpx.ConnectError("refused")
    catalog = load_ner_model_catalog(experiment_id="E5", provider=provider)
    assert catalog.models == ()
    assert catalog.default_model_id
    assert "refused" in catalog.error


@pytest.mark.django_db
def test_detail_shows_model_select_when_job_queued(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _import_transcript(
        project=fixture.project.name,
        sample_id="ner_model_select_ui",
    )
    _login(client, fixture.users["pm"])
    _post_live(client, meeting)

    monkeypatch.setattr(
        "apps.meetings.views.load_ner_model_catalog",
        lambda **kwargs: type(
            "Catalog",
            (),
            {
                "models": (
                    "qwen/qwen3.5-9b",
                    "llm gemma-4-26b-a4b-it-optiq",
                ),
                "default_model_id": "qwen/qwen3.5-9b",
                "error": "",
            },
        )(),
    )

    html = client.get(reverse("meetings:detail", args=[meeting.id])).content.decode()
    assert 'data-ner-model-select' in html
    assert 'name="model_id"' in html
    assert "qwen/qwen3.5-9b" in html
    assert "llm gemma-4-26b-a4b-it-optiq" in html
    assert "Process NER job" in html


@pytest.mark.django_db
def test_process_posts_selected_model_id_to_executor(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _import_transcript(
        project=fixture.project.name,
        sample_id="ner_model_select_process",
    )
    _login(client, fixture.users["pm"])
    _post_live(client, meeting)
    job = NerRunJob.objects.get(meeting=meeting)
    assert job.status == NerRunJob.Status.QUEUED

    captured: dict = {}

    def _fake_executor(meeting_arg, **kwargs):
        captured["kwargs"] = kwargs
        MeetingAnalysisState.objects.update_or_create(
            meeting=meeting_arg,
            defaults={"ner_status": MeetingAnalysisState.NerStatus.DONE},
        )
        return _fake_success_result(meeting_arg)

    monkeypatch.setattr(
        "apps.analysis.ner_job_runner.run_live_ner_for_meeting",
        _fake_executor,
    )

    detail_url = reverse("meetings:detail", args=[meeting.id])
    response = client.post(
        reverse("analysis:process_meeting_ner_job", args=[meeting.id]),
        {
            "next": detail_url,
            "model_id": "llm gemma-4-26b-a4b-it-optiq",
        },
        follow=True,
    )
    assert response.status_code == 200
    assert captured["kwargs"].get("model_id") == "llm gemma-4-26b-a4b-it-optiq"

    job.refresh_from_db()
    assert job.status == NerRunJob.Status.SUCCEEDED
    assert job.metadata.get("requested_model_id") == "llm gemma-4-26b-a4b-it-optiq"
