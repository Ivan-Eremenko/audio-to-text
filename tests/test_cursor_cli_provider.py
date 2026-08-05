"""Unit tests for CursorCliProvider (mocked subprocess, no real CLI)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.llm.providers.base import ChatMessage
from src.llm.providers.cursor_cli_provider import (
    CursorCliConfigError,
    CursorCliProvider,
    cursor_cli_available,
    default_cursor_agent_model,
    resolve_cursor_agent_bin,
)


def _completed(*, returncode: int = 0, stdout: str = "", stderr: str = "") -> MagicMock:
    result = MagicMock()
    result.returncode = returncode
    result.stdout = stdout
    result.stderr = stderr
    return result


def test_default_model_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CURSOR_AGENT_MODEL", "composer-1")
    assert default_cursor_agent_model() == "composer-1"
    monkeypatch.delenv("CURSOR_AGENT_MODEL", raising=False)
    assert default_cursor_agent_model() == "auto"


def test_unavailable_when_which_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CURSOR_AGENT_BIN", raising=False)
    with patch("src.llm.providers.cursor_cli_provider.shutil.which", return_value=None):
        with patch(
            "src.llm.providers.cursor_cli_provider.os.path.isfile",
            return_value=False,
        ):
            assert resolve_cursor_agent_bin() is None
            assert cursor_cli_available() is False


def test_falls_back_to_home_local_bin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CURSOR_AGENT_BIN", raising=False)
    home_bin = "/Users/test/.local/bin/agent"
    with patch("src.llm.providers.cursor_cli_provider.Path.home") as home:
        home.return_value = Path("/Users/test")
        with patch("src.llm.providers.cursor_cli_provider.shutil.which", return_value=None):
            with patch(
                "src.llm.providers.cursor_cli_provider.os.path.isfile",
                side_effect=lambda p: p == home_bin,
            ):
                with patch(
                    "src.llm.providers.cursor_cli_provider.os.access",
                    return_value=True,
                ):
                    with patch(
                        "src.llm.providers.cursor_cli_provider.subprocess.run",
                        return_value=_completed(returncode=0, stdout="1.0.0"),
                    ):
                        assert resolve_cursor_agent_bin() == home_bin
                        assert cursor_cli_available() is True


def test_ide_cursor_path_not_available(monkeypatch: pytest.MonkeyPatch) -> None:
    ide = "/Applications/Cursor.app/Contents/Resources/app/bin/cursor"
    monkeypatch.setenv("CURSOR_AGENT_BIN", ide)
    with patch("src.llm.providers.cursor_cli_provider.os.path.isfile", return_value=True):
        with patch("src.llm.providers.cursor_cli_provider.os.access", return_value=True):
            assert resolve_cursor_agent_bin() is None
            assert cursor_cli_available() is False


def test_available_when_which_and_version_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CURSOR_AGENT_BIN", raising=False)
    with patch(
        "src.llm.providers.cursor_cli_provider.shutil.which",
        side_effect=lambda name: "/usr/local/bin/agent" if name == "agent" else None,
    ):
        with patch(
            "src.llm.providers.cursor_cli_provider.subprocess.run",
            return_value=_completed(returncode=0, stdout="1.0.0"),
        ):
            assert resolve_cursor_agent_bin() == "/usr/local/bin/agent"
            assert cursor_cli_available() is True


def test_complete_chat_builds_argv_and_parses_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CURSOR_AGENT_WORKSPACE", "/tmp/ws")
    cli_payload = {"result": '{"entities":[]}'}
    calls: list[list[str]] = []

    def fake_run(argv, **kwargs):
        if argv[-1:] == ["--version"] or (len(argv) == 2 and argv[1] == "--version"):
            return _completed(returncode=0, stdout="1.0.0")
        calls.append(list(argv))
        return _completed(returncode=0, stdout=json.dumps(cli_payload))

    provider = CursorCliProvider(
        agent_bin="/usr/local/bin/agent",
        timeout_sec=30,
        workspace="/tmp/ws",
    )
    with patch("src.llm.providers.cursor_cli_provider.subprocess.run", side_effect=fake_run):
        result = provider.complete_chat(
            model="auto",
            messages=[
                ChatMessage(role="system", content="sys"),
                ChatMessage(role="user", content="user-prompt"),
            ],
        )

    assert len(calls) == 1
    argv = calls[0]
    assert argv[0] == "/usr/local/bin/agent"
    assert "-p" in argv
    assert argv[argv.index("--model") + 1] == "auto"
    assert argv[argv.index("--output-format") + 1] == "json"
    assert argv[argv.index("--mode") + 1] == "ask"
    assert "--trust" in argv
    assert argv[argv.index("--workspace") + 1] == "/tmp/ws"
    assert "user-prompt" in argv[-1]
    assert result.content == '{"entities":[]}'
    assert result.model == "auto"
    assert result.raw_response == cli_payload


def test_complete_chat_missing_bin_raises() -> None:
    provider = CursorCliProvider(agent_bin="")
    with patch(
        "src.llm.providers.cursor_cli_provider.resolve_cursor_agent_bin",
        return_value=None,
    ):
        with pytest.raises(CursorCliConfigError, match="Cursor Agent CLI not found"):
            provider.complete_chat(
                model="auto",
                messages=[ChatMessage(role="user", content="hi")],
            )


def test_complete_chat_nonzero_exit_raises() -> None:
    provider = CursorCliProvider(agent_bin="/usr/local/bin/agent")

    def fake_run(argv, **kwargs):
        if argv[-1] == "--version" or (len(argv) == 2 and argv[1] == "--version"):
            return _completed(returncode=0, stdout="1.0.0")
        return _completed(returncode=2, stderr="auth failed")

    with patch("src.llm.providers.cursor_cli_provider.subprocess.run", side_effect=fake_run):
        with pytest.raises(RuntimeError, match="Cursor Agent CLI failed"):
            provider.complete_chat(
                model="auto",
                messages=[ChatMessage(role="user", content="hi")],
            )


def test_complete_chat_timeout_raises() -> None:
    import subprocess as sp

    provider = CursorCliProvider(agent_bin="/usr/local/bin/agent", timeout_sec=1)

    def fake_run(argv, **kwargs):
        if len(argv) == 2 and argv[1] == "--version":
            return _completed(returncode=0, stdout="1.0.0")
        raise sp.TimeoutExpired(cmd=argv, timeout=1)

    with patch("src.llm.providers.cursor_cli_provider.subprocess.run", side_effect=fake_run):
        with pytest.raises(TimeoutError, match="timed out"):
            provider.complete_chat(
                model="auto",
                messages=[ChatMessage(role="user", content="hi")],
            )


def test_complete_chat_missing_result_field_raises() -> None:
    provider = CursorCliProvider(agent_bin="/usr/local/bin/agent")

    def fake_run(argv, **kwargs):
        if len(argv) == 2 and argv[1] == "--version":
            return _completed(returncode=0, stdout="1.0.0")
        return _completed(returncode=0, stdout=json.dumps({"type": "result"}))

    with patch("src.llm.providers.cursor_cli_provider.subprocess.run", side_effect=fake_run):
        with pytest.raises(ValueError, match="missing '\\.result'"):
            provider.complete_chat(
                model="auto",
                messages=[ChatMessage(role="user", content="hi")],
            )
