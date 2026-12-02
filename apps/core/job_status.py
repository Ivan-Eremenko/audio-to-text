"""Helpers for HTMX job-status polling fragments."""

from __future__ import annotations

POLLABLE_JOB_STATUSES = frozenset({"queued", "running"})


def is_pollable_job_status(status: str | None) -> bool:
    return (status or "") in POLLABLE_JOB_STATUSES


def maybe_hx_refresh(request, response, *, pollable: bool):
    """Ask HTMX to reload the page once when a polled job becomes terminal."""
    if getattr(request, "htmx", False) and not pollable:
        response["HX-Refresh"] = "true"
    return response
