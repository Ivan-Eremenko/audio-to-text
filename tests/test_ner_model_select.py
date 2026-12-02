"""Tests for NER model listing and start-time model selection."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
from django.urls import reverse

from apps.analysis.models import MeetingAnalysisState, NerRunJob
from apps.analysis.ner_models import (
    load_ner_model_catalog,
    normalize_requested_model_id,
)
from src.llm.providers.base import ChatMessage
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
            if url.endswith("/models/status"):
                return _JsonResponse({}, status_code=404)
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
    assert captured["urls"] == [
        "http://127.0.0.1:1234/v1/models/status",
        "http://127.0.0.1:1234/api/v0/models",
    ]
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
            if url.endswith("/models/status") or url.endswith("/api/v0/models"):
                return FakeMissingNative()
            return FakeOpenAIResponse()

    monkeypatch.setattr(httpx, "Client", FakeClient)
    provider = OpenAICompatibleProvider(base_url="http://127.0.0.1:1234/v1")
    assert provider.list_models() == ["qwen/qwen3.5-9b", "stored-but-unloaded"]
    assert captured["urls"] == [
        "http://127.0.0.1:1234/v1/models/status",
        "http://127.0.0.1:1234/api/v0/models",
        "http://127.0.0.1:1234/v1/models",
    ]


def _isolate_default_llm_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OMLX_API_KEY", raising=False)
    monkeypatch.delenv("OMLX_BASE_PATH", raising=False)
    monkeypatch.delenv("LM_STUDIO_BASE_URL", raising=False)
    monkeypatch.delenv("LM_STUDIO_API_KEY", raising=False)
    monkeypatch.setattr(
        "src.llm.providers.openai_compatible_provider._read_omlx_settings_api_key",
        lambda: "",
    )


def _fake_httpx_client(captured: dict, *, get=None, post=None):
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
            assert get is not None
            return get(url)

        def post(self, url, json=None, headers=None):
            captured.setdefault("urls", []).append(url)
            captured["headers"] = headers
            captured["json"] = json
            assert post is not None
            return post(url)

    return FakeClient


class _JsonResponse:
    def __init__(self, payload: dict, *, status_code: int = 200) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = ""
        self.request = MagicMock()
        self.request.url = "http://example.test/v1/models"

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                str(self.status_code),
                request=self.request,
                response=self,
            )

    def json(self) -> dict:
        return self._payload


def test_openai_compatible_provider_list_models_omlx_status_ready_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_default_llm_endpoints(monkeypatch)
    captured: dict = {}

    def get(url: str):
        if url.endswith("/models/status"):
            return _JsonResponse(
                {
                    "loaded_count": 1,
                    "models": [
                        {
                            "id": "Qwen3.8-27B-MLX-4bit",
                            "loaded": True,
                            "model_alias": "",
                        },
                        {"id": "KAT-Coder-V2.5-Dev-OptiQ-4bit", "loaded": False},
                        {
                            "id": "gemma-4-26B-A4B-it-OptiQ-4bit",
                            "loaded": True,
                            "model_alias": "gemma-alias",
                        },
                        {
                            "id": "whisper-large",
                            "loaded": False,
                            "is_loading": True,
                        },
                    ],
                }
            )
        return _JsonResponse({}, status_code=404)

    monkeypatch.setattr(httpx, "Client", _fake_httpx_client(captured, get=get))
    assert OpenAICompatibleProvider().list_models() == [
        "Qwen3.8-27B-MLX-4bit",
        "gemma-alias",
    ]
    assert captured["urls"] == ["http://127.0.0.1:8001/v1/models/status"]


def test_openai_compatible_provider_list_models_defaults_to_omlx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_default_llm_endpoints(monkeypatch)
    captured: dict = {}

    def get(url: str):
        if url.endswith("/models/status"):
            return _JsonResponse(
                {"models": [{"id": "omlx-model", "loaded": True}]},
            )
        return _JsonResponse({}, status_code=404)

    monkeypatch.setattr(httpx, "Client", _fake_httpx_client(captured, get=get))
    provider = OpenAICompatibleProvider()
    assert provider.list_models() == ["omlx-model"]
    assert captured["urls"] == ["http://127.0.0.1:8001/v1/models/status"]
    timeout = captured["timeout"]
    assert isinstance(timeout, httpx.Timeout)
    assert timeout.connect == 5.0


def test_openai_compatible_provider_list_models_failsover_on_primary_connect_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_default_llm_endpoints(monkeypatch)
    captured: dict = {}

    def get(url: str):
        if "8001" in url:
            raise httpx.ConnectError("Connection refused")
        if url.endswith("/models/status"):
            return _JsonResponse({}, status_code=404)
        return _JsonResponse(
            {"data": [{"id": "lm-studio-model", "state": "loaded"}]},
        )

    monkeypatch.setattr(httpx, "Client", _fake_httpx_client(captured, get=get))
    provider = OpenAICompatibleProvider()
    assert provider.list_models() == ["lm-studio-model"]
    assert captured["urls"] == [
        "http://127.0.0.1:8001/v1/models/status",
        "http://127.0.0.1:1234/v1/models/status",
        "http://127.0.0.1:1234/api/v0/models",
    ]


def test_openai_compatible_provider_list_models_unloaded_omlx_does_not_failover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_default_llm_endpoints(monkeypatch)
    captured: dict = {}

    def get(url: str):
        if "8001" in url and url.endswith("/models/status"):
            return _JsonResponse(
                {"models": [{"id": "downloaded-only", "loaded": False}]}
            )
        return _JsonResponse(
            {"data": [{"id": "lm-studio-model", "state": "loaded"}]},
        )

    monkeypatch.setattr(httpx, "Client", _fake_httpx_client(captured, get=get))
    provider = OpenAICompatibleProvider()
    assert provider.list_models() == []
    assert captured["urls"] == ["http://127.0.0.1:8001/v1/models/status"]


def test_openai_compatible_provider_list_models_failsover_on_empty_primary_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_default_llm_endpoints(monkeypatch)
    captured: dict = {}

    def get(url: str):
        if "8001" in url:
            if url.endswith("/v1/models"):
                return _JsonResponse({"data": []})
            return _JsonResponse({}, status_code=404)
        if url.endswith("/models/status"):
            return _JsonResponse({}, status_code=404)
        return _JsonResponse(
            {"data": [{"id": "lm-studio-model", "state": "loaded"}]},
        )

    monkeypatch.setattr(httpx, "Client", _fake_httpx_client(captured, get=get))
    provider = OpenAICompatibleProvider()
    assert provider.list_models() == ["lm-studio-model"]
    assert captured["urls"] == [
        "http://127.0.0.1:8001/v1/models/status",
        "http://127.0.0.1:8001/api/v0/models",
        "http://127.0.0.1:8001/v1/models",
        "http://127.0.0.1:1234/v1/models/status",
        "http://127.0.0.1:1234/api/v0/models",
    ]


def test_openai_compatible_provider_list_models_explicit_base_url_skips_failover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    def get(url: str):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(httpx, "Client", _fake_httpx_client(captured, get=get))
    provider = OpenAICompatibleProvider(base_url="http://127.0.0.1:1234/v1")
    with pytest.raises(httpx.ConnectError):
        provider.list_models()
    assert captured["urls"] == ["http://127.0.0.1:1234/v1/models/status"]


def test_openai_compatible_provider_list_models_empty_fallback_env_disables_failover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_default_llm_endpoints(monkeypatch)
    monkeypatch.setenv("LM_STUDIO_BASE_URL", "")
    captured: dict = {}

    def get(url: str):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(httpx, "Client", _fake_httpx_client(captured, get=get))
    provider = OpenAICompatibleProvider()
    with pytest.raises(httpx.ConnectError):
        provider.list_models()
    assert captured["urls"] == ["http://127.0.0.1:8001/v1/models/status"]


def test_openai_compatible_provider_list_models_http_error_does_not_failover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_default_llm_endpoints(monkeypatch)
    captured: dict = {}

    def get(url: str):
        if url.endswith("/models/status"):
            return _JsonResponse({"error": "boom"}, status_code=500)
        return _JsonResponse({}, status_code=404)

    monkeypatch.setattr(httpx, "Client", _fake_httpx_client(captured, get=get))
    provider = OpenAICompatibleProvider()
    with pytest.raises(httpx.HTTPStatusError):
        provider.list_models()
    assert captured["urls"] == ["http://127.0.0.1:8001/v1/models/status"]


def test_openai_compatible_provider_list_models_uses_llm_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_default_llm_endpoints(monkeypatch)
    monkeypatch.setenv("LLM_API_KEY", "from-env")
    captured: dict = {}

    def get(url: str):
        if url.endswith("/models/status"):
            return _JsonResponse({"models": [{"id": "omlx-model", "loaded": True}]})
        return _JsonResponse({}, status_code=404)

    monkeypatch.setattr(httpx, "Client", _fake_httpx_client(captured, get=get))
    assert OpenAICompatibleProvider().list_models() == ["omlx-model"]
    assert captured["headers"]["Authorization"] == "Bearer from-env"


def test_openai_compatible_provider_list_models_reads_omlx_settings_api_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OMLX_API_KEY", raising=False)
    monkeypatch.delenv("LM_STUDIO_BASE_URL", raising=False)
    monkeypatch.delenv("LM_STUDIO_API_KEY", raising=False)
    (tmp_path / "settings.json").write_text(
        json.dumps({"auth": {"api_key": "omlx-from-settings"}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("OMLX_BASE_PATH", str(tmp_path))
    captured: dict = {}

    def get(url: str):
        if url.endswith("/models/status"):
            return _JsonResponse({"models": [{"id": "omlx-model", "loaded": True}]})
        return _JsonResponse({}, status_code=404)

    monkeypatch.setattr(httpx, "Client", _fake_httpx_client(captured, get=get))
    assert OpenAICompatibleProvider().list_models() == ["omlx-model"]
    assert captured["headers"]["Authorization"] == "Bearer omlx-from-settings"


def test_openai_compatible_provider_list_models_401_explains_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_default_llm_endpoints(monkeypatch)
    captured: dict = {}

    def get(url: str):
        response = _JsonResponse(
            {"error": {"message": "API key required"}},
            status_code=401,
        )
        response.text = json.dumps({"error": {"message": "API key required"}})
        return response

    monkeypatch.setattr(httpx, "Client", _fake_httpx_client(captured, get=get))
    with pytest.raises(httpx.HTTPStatusError, match="LLM_API_KEY"):
        OpenAICompatibleProvider().list_models()
    assert captured["urls"] == ["http://127.0.0.1:8001/v1/models/status"]


def test_openai_compatible_provider_complete_chat_failsover_on_connect_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_default_llm_endpoints(monkeypatch)
    captured: dict = {}

    def post(url: str):
        if "8001" in url:
            raise httpx.ConnectTimeout("connect timed out")
        return _JsonResponse(
            {
                "model": "lm-studio-model",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
            }
        )

    monkeypatch.setattr(httpx, "Client", _fake_httpx_client(captured, post=post))
    provider = OpenAICompatibleProvider()
    result = provider.complete_chat(
        model="lm-studio-model",
        messages=[ChatMessage(role="user", content="hi")],
    )
    assert result.content == "ok"
    assert result.model == "lm-studio-model"
    assert captured["urls"] == [
        "http://127.0.0.1:8001/v1/chat/completions",
        "http://127.0.0.1:1234/v1/chat/completions",
    ]
    assert captured["headers"]["Authorization"] == "Bearer lm-studio"
    timeout = captured["timeout"]
    assert isinstance(timeout, httpx.Timeout)
    assert timeout.connect == 5.0
    assert timeout.read == 600.0


def test_openai_compatible_provider_complete_chat_read_timeout_does_not_failover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_default_llm_endpoints(monkeypatch)
    captured: dict = {}

    def post(url: str):
        raise httpx.ReadTimeout("read timed out")

    monkeypatch.setattr(httpx, "Client", _fake_httpx_client(captured, post=post))
    provider = OpenAICompatibleProvider()
    with pytest.raises(httpx.ReadTimeout):
        provider.complete_chat(
            model="omlx-model",
            messages=[ChatMessage(role="user", content="hi")],
        )
    assert captured["urls"] == ["http://127.0.0.1:8001/v1/chat/completions"]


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
def test_detail_shows_model_select_on_start_form(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _import_transcript(
        project=fixture.project.name,
        sample_id="ner_model_select_ui",
    )
    _login(client, fixture.users["pm"])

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
    assert '<option value="" selected disabled>Select loaded model</option>' in html
    assert '<option value="qwen/qwen3.5-9b">qwen/qwen3.5-9b</option>' in html
    assert "qwen/qwen3.5-9b" in html
    assert "llm gemma-4-26b-a4b-it-optiq" in html
    assert "Process NER job" not in html
    assert 'data-live-ner-action="1"' in html

    _post_live(client, meeting)
    queued = client.get(reverse("meetings:detail", args=[meeting.id])).content.decode()
    assert 'data-ner-model-select' not in queued
    assert "Process NER job" not in queued
    assert 'data-live-job-status="queued"' in queued
    assert 'data-job-poll="1"' in queued


@pytest.mark.django_db
def test_detail_disables_start_when_loaded_models_are_unavailable(
    client,
    monkeypatch,
) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _import_transcript(
        project=fixture.project.name,
        sample_id="ner_model_unavailable",
    )
    _login(client, fixture.users["pm"])

    monkeypatch.setattr(
        "apps.meetings.views.load_ner_model_catalog",
        lambda **kwargs: type(
            "Catalog",
            (),
            {
                "models": (),
                "default_model_id": "qwen/qwen3.5-9b",
                "error": "LM Studio unavailable",
            },
        )(),
    )

    html = client.get(reverse("meetings:detail", args=[meeting.id])).content.decode()
    assert 'data-ner-model-select' not in html
    assert 'data-ner-models-error="1"' in html
    assert "Loaded model list unavailable. Start is disabled." in html
    assert 'data-live-ner-action="1" disabled' in html


@pytest.mark.django_db
def test_start_posts_selected_model_id_before_worker_claim(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _import_transcript(
        project=fixture.project.name,
        sample_id="ner_model_select_process",
    )
    _login(client, fixture.users["pm"])
    detail_url = reverse("meetings:detail", args=[meeting.id])
    response = client.post(
        reverse("analysis:start_live_meeting_ner", args=[meeting.id]),
        {
            "next": detail_url,
            "model_id": "llm gemma-4-26b-a4b-it-optiq",
        },
    )
    assert response.status_code == 302
    job = NerRunJob.objects.get(meeting=meeting)
    assert job.status == NerRunJob.Status.QUEUED
    assert job.metadata.get("requested_model_id") == "llm gemma-4-26b-a4b-it-optiq"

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

    from io import StringIO

    from django.core.management import call_command

    call_command("run_db_job_worker", once=True, stdout=StringIO(), stderr=StringIO())
    assert captured["kwargs"].get("model_id") == "llm gemma-4-26b-a4b-it-optiq"

    job.refresh_from_db()
    assert job.status == NerRunJob.Status.SUCCEEDED
    assert job.metadata.get("requested_model_id") == "llm gemma-4-26b-a4b-it-optiq"
