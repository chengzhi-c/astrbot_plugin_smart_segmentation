from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

from astrbot_plugin_smart_segmentation.settings import SegmentationSettings, load_settings

SCHEMA = json.loads((Path(__file__).resolve().parents[1] / "_conf_schema.json").read_text(encoding="utf-8"))


def test_defaults_match_settings() -> None:
    defaults = SegmentationSettings()
    for field in fields(SegmentationSettings):
        expected = getattr(defaults, field.name)
        if field.name in {"head_clean_marks", "tail_clean_marks"}:
            expected = list(expected)
        assert SCHEMA[field.name]["default"] == expected, field.name


def test_disabled_returns_none() -> None:
    assert load_settings({"enabled": False}) is None
