from django import template

from apps.meetings.formatting import (
    format_clock_mmss,
    format_clock_seconds,
    format_duration_label,
)

register = template.Library()


@register.filter(name="clock_ts")
def clock_ts(value):
    """Format a second offset as ``M:SS (Ns)``."""
    return format_clock_seconds(value)


@register.filter(name="clock_mmss")
def clock_mmss(value):
    """Format a second offset as ``M:SS``."""
    return format_clock_mmss(value)


@register.filter(name="duration_label")
def duration_label(value):
    """Format pipeline runtime as ``12.3s`` or ``2m 05s``."""
    return format_duration_label(value)
