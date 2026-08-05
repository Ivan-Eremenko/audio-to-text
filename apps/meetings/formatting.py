"""Display helpers for meeting UI timestamps."""


def format_clock_seconds(value) -> str:
    """Render seconds as ``M:SS (Ns)``, e.g. ``11:27 (687.7s)``."""
    clock = format_clock_mmss(value)
    if not clock:
        return ""
    try:
        total_abs = abs(float(value))
    except (TypeError, ValueError):
        return clock
    return f"{clock} ({total_abs:.1f}s)"


def format_clock_mmss(value) -> str:
    """Render seconds as ``M:SS``, e.g. ``11:27``."""
    if value is None or value == "":
        return ""
    try:
        total = float(value)
    except (TypeError, ValueError):
        return ""

    sign = "-" if total < 0 else ""
    total_abs = abs(total)
    minutes = int(total_abs // 60)
    seconds = int(total_abs % 60)
    return f"{sign}{minutes}:{seconds:02d}"


def format_duration_label(value) -> str:
    """Compact pipeline duration for chips/cards, e.g. ``12.3s`` or ``2m 05s``."""
    if value is None or value == "":
        return ""
    try:
        total = abs(float(value))
    except (TypeError, ValueError):
        return ""
    if total < 60:
        return f"{total:.1f}s"
    minutes = int(total // 60)
    seconds = int(round(total % 60))
    if seconds == 60:
        minutes += 1
        seconds = 0
    return f"{minutes}m {seconds:02d}s"


def format_rtf_label(value) -> str:
    """Compact RTF chip fragment, e.g. ``RTF 0.049`` or ``RTF 0.1``."""
    if value is None or value == "":
        return ""
    try:
        rtf = float(value)
    except (TypeError, ValueError):
        return ""
    if rtf < 0:
        return ""
    text = f"{rtf:.3f}".rstrip("0").rstrip(".")
    return f"RTF {text}"


def wall_clock_duration_sec(started_at, completed_at) -> float | None:
    """Seconds between two datetimes, or None when either bound is missing."""
    if started_at is None or completed_at is None:
        return None
    try:
        return round((completed_at - started_at).total_seconds(), 3)
    except TypeError:
        return None
