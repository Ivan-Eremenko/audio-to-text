"""Cursor Agent CLI provider (subprocess ``agent -p --model auto``)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from src.config import BASE_DIR
from src.llm.providers.base import ChatMessage, CompletionResult

_INSTALL_HINT = (
    "Cursor Agent CLI not found. Install: "
    "curl https://cursor.com/install -fsS | bash "
    'and ensure ~/.local/bin is on PATH (then restart runserver).'
)


class CursorCliConfigError(ValueError):
    """Raised when the Cursor Agent CLI binary is missing or unusable."""


def default_cursor_agent_model() -> str:
    return os.getenv("CURSOR_AGENT_MODEL", "auto").strip() or "auto"


def _is_ide_cursor_binary(path: str) -> bool:
    """Reject Cursor.app IDE launcher; only Agent CLI is supported."""
    normalized = path.replace("\\", "/").lower()
    if "/applications/cursor.app/" in normalized:
        return True
    name = Path(path).name.lower()
    return name == "cursor"


def _candidate_names() -> list[str]:
    configured = os.getenv("CURSOR_AGENT_BIN", "").strip()
    if configured:
        return [configured]
    # Official install puts binaries in ~/.local/bin; Cursor/debugpy runserver
    # often lacks that dir on PATH even when the interactive shell has it.
    home_local = Path.home() / ".local" / "bin"
    return [
        "agent",
        "cursor-agent",
        str(home_local / "agent"),
        str(home_local / "cursor-agent"),
    ]


def _version_ok(bin_path: str) -> bool:
    try:
        completed = subprocess.run(
            [bin_path, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return False
    return completed.returncode == 0


def _resolve_candidate(name: str) -> str | None:
    if os.path.isabs(name) or os.sep in name or (os.altsep and os.altsep in name):
        if os.path.isfile(name) and os.access(name, os.X_OK):
            return name
        return None
    return shutil.which(name)


def resolve_cursor_agent_bin() -> str | None:
    """
    Resolve Agent CLI path via CURSOR_AGENT_BIN, PATH, or ~/.local/bin fallback.

    Returns None if missing, IDE launcher, or ``--version`` fails.
    """
    for name in _candidate_names():
        resolved = _resolve_candidate(name)
        if not resolved:
            continue
        if _is_ide_cursor_binary(resolved):
            continue
        if not _version_ok(resolved):
            continue
        return resolved
    return None


def cursor_cli_available() -> bool:
    return resolve_cursor_agent_bin() is not None


def _messages_to_prompt(messages: list[ChatMessage]) -> str:
    parts: list[str] = []
    for message in messages:
        role = (message.role or "user").strip().upper()
        parts.append(f"[{role}]\n{message.content}")
    return "\n\n".join(parts)


def _default_workspace() -> str:
    configured = os.getenv("CURSOR_AGENT_WORKSPACE", "").strip()
    if configured:
        return configured
    return str(BASE_DIR)


class CursorCliProvider:
    """Invoke Cursor Agent CLI headless and return the agent result text."""

    def __init__(
        self,
        *,
        agent_bin: str | None = None,
        model: str | None = None,
        timeout_sec: float | None = None,
        workspace: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self._agent_bin = (agent_bin or "").strip() or None
        self.model = (model if model is not None else default_cursor_agent_model()).strip() or "auto"
        self.timeout_sec = float(
            timeout_sec
            if timeout_sec is not None
            else os.getenv("CURSOR_AGENT_TIMEOUT_SEC", "120")
        )
        self.workspace = (workspace or _default_workspace()).strip()
        self.api_key = (
            api_key if api_key is not None else os.getenv("CURSOR_API_KEY", "")
        ).strip()

    def _resolve_bin(self) -> str:
        if self._agent_bin:
            if _is_ide_cursor_binary(self._agent_bin):
                raise CursorCliConfigError(_INSTALL_HINT)
            if not _version_ok(self._agent_bin):
                raise CursorCliConfigError(_INSTALL_HINT)
            return self._agent_bin
        resolved = resolve_cursor_agent_bin()
        if not resolved:
            raise CursorCliConfigError(_INSTALL_HINT)
        return resolved

    def _subprocess_env(self) -> dict[str, str]:
        env = os.environ.copy()
        if self.api_key:
            env["CURSOR_API_KEY"] = self.api_key
        return env

    def complete_chat(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float = 0.1,
        max_tokens: int = 2500,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> CompletionResult:
        del temperature, max_tokens, response_format, extra_body  # unused by CLI
        bin_path = self._resolve_bin()
        model_id = (model or self.model or "auto").strip() or "auto"
        prompt = _messages_to_prompt(messages)
        argv = [
            bin_path,
            "-p",
            "--model",
            model_id,
            "--output-format",
            "json",
            "--mode",
            "ask",
            "--trust",
            "--workspace",
            self.workspace,
            prompt,
        ]

        started = time.perf_counter()
        try:
            completed = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                env=self._subprocess_env(),
                cwd=self.workspace,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"Cursor Agent CLI timed out after {self.timeout_sec}s"
            ) from exc
        except FileNotFoundError as exc:
            raise CursorCliConfigError(_INSTALL_HINT) from exc

        latency_sec = time.perf_counter() - started
        if completed.returncode != 0:
            stderr = (completed.stderr or "").strip()
            stdout = (completed.stdout or "").strip()
            detail = stderr or stdout or f"exit {completed.returncode}"
            raise RuntimeError(f"Cursor Agent CLI failed: {detail}")

        stdout = (completed.stdout or "").strip()
        if not stdout:
            raise ValueError("Cursor Agent CLI returned empty stdout")

        try:
            cli_json = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Cursor Agent CLI stdout is not JSON: {stdout[:200]!r}"
            ) from exc

        if not isinstance(cli_json, dict):
            raise ValueError("Cursor Agent CLI JSON root must be an object")

        result_text = cli_json.get("result")
        if result_text is None:
            raise ValueError("Cursor Agent CLI JSON missing '.result'")
        if not isinstance(result_text, str):
            result_text = json.dumps(result_text, ensure_ascii=False)

        return CompletionResult(
            content=result_text,
            model=model_id,
            latency_sec=latency_sec,
            raw_response=cli_json,
        )
