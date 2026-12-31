"""Config loading and typed settings."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .bounds import (
    ALLOWED_STYLES,
    DEFAULT_HEAD_CLEAN_MARKS,
    DEFAULT_TAIL_CLEAN_MARKS,
    MAX_DELAY_BASE,
    MAX_DELAY_MAX,
    MAX_DELAY_PER_CHAR,
    MAX_MIN_LENGTH,
    MAX_SEGMENTS,
    MAX_STREAMING_MAX_CHARS,
    MAX_STREAMING_MIN_CHARS,
    MAX_TIMEOUT_SECONDS,
    MIN_STREAMING_MAX_CHARS,
    MIN_TIMEOUT_SECONDS,
)

type Marks = str | tuple[str, ...]


@dataclass(slots=True)
class SegmentationSettings:
    provider_id: str = ""
    style: str = "active"
    min_length: int = 12
    max_segments: int = 5
    timeout_seconds: float = 30.0
    delay_base: float = 0.8
    delay_per_char: float = 0.025
    delay_max: float = 2.5
    head_clean_enabled: bool = False
    head_clean_marks: Marks = DEFAULT_HEAD_CLEAN_MARKS
    tail_clean_enabled: bool = False
    tail_clean_marks: Marks = DEFAULT_TAIL_CLEAN_MARKS
    streaming_compat_enabled: bool = False
    streaming_min_chars: int = 18
    streaming_max_chars: int = 90

    @property
    def active_head_marks(self) -> Marks:
        return self.head_clean_marks if self.head_clean_enabled else ""

    @property
    def active_tail_marks(self) -> Marks:
        return self.tail_clean_marks if self.tail_clean_enabled else ""


_DEFAULTS = SegmentationSettings()


def as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    return default


def _cleaning_marks(value: Any, default: Marks) -> Marks:
    if isinstance(value, (list, tuple)) and all(
        isinstance(mark, str) for mark in value
    ):
        return tuple(value)
    return default


def is_enabled(config: Mapping[str, Any]) -> bool:
    return as_bool(config.get("enabled"), True)


def load_settings(config: Mapping[str, Any]) -> SegmentationSettings | None:
    """Return settings when enabled, otherwise None."""
    if not is_enabled(config):
        return None

    get = config.get
    defaults = _DEFAULTS

    def number[T: (int, float)](key: str, default: T, lower: T, upper: T) -> T:
        convert = type(default)
        try:
            value = convert(get(key, default))
        except (TypeError, ValueError, OverflowError):
            return default
        if isinstance(value, float) and math.isnan(value):
            return default
        return min(upper, max(lower, value))

    style = str(get("style")).strip()
    streaming_min = number(
        "streaming_min_chars", defaults.streaming_min_chars, 1, MAX_STREAMING_MIN_CHARS
    )
    streaming_max = number(
        "streaming_max_chars",
        defaults.streaming_max_chars,
        MIN_STREAMING_MAX_CHARS,
        MAX_STREAMING_MAX_CHARS,
    )

    return SegmentationSettings(
        provider_id=str(get("provider_id") or defaults.provider_id).strip(),
        style=style if style in ALLOWED_STYLES else defaults.style,
        min_length=number("min_length", defaults.min_length, 0, MAX_MIN_LENGTH),
        max_segments=number("max_segments", defaults.max_segments, 1, MAX_SEGMENTS),
        timeout_seconds=number(
            "timeout_seconds",
            defaults.timeout_seconds,
            MIN_TIMEOUT_SECONDS,
            MAX_TIMEOUT_SECONDS,
        ),
        delay_base=number("delay_base", defaults.delay_base, 0.0, MAX_DELAY_BASE),
        delay_per_char=number(
            "delay_per_char", defaults.delay_per_char, 0.0, MAX_DELAY_PER_CHAR
        ),
        delay_max=number("delay_max", defaults.delay_max, 0.0, MAX_DELAY_MAX),
        head_clean_enabled=as_bool(
            get("head_clean_enabled"), defaults.head_clean_enabled
        ),
        head_clean_marks=_cleaning_marks(
            get("head_clean_marks"), defaults.head_clean_marks
        ),
        tail_clean_enabled=as_bool(
            get("tail_clean_enabled"), defaults.tail_clean_enabled
        ),
        tail_clean_marks=_cleaning_marks(
            get("tail_clean_marks"), defaults.tail_clean_marks
        ),
        streaming_compat_enabled=as_bool(
            get("streaming_compat_enabled"), defaults.streaming_compat_enabled
        ),
        streaming_min_chars=streaming_min,
        streaming_max_chars=max(streaming_min, streaming_max),
    )
