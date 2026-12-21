from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import pytest
from astrbot_plugin_smart_segmentation.settings import (
    SegmentationSettings,
    load_settings,
)

SCHEMA = json.loads(
    (Path(__file__).resolve().parents[1] / "_conf_schema.json").read_text(
        encoding="utf-8"
    )
)


class TestConfigSchema:
    def test_slider_limits_are_accepted(self) -> None:
        for key, item in SCHEMA.items():
            if "slider" not in item:
                continue
            for bound in ("min", "max"):
                value = item["slider"][bound]
                settings = load_settings({key: value})
                assert getattr(settings, key) == value, (key, bound)

    def test_defaults_match_settings(self) -> None:
        defaults = SegmentationSettings()
        for field in fields(SegmentationSettings):
            expected = getattr(defaults, field.name)
            if field.name in {"head_clean_marks", "tail_clean_marks"}:
                expected = list(expected)
            assert SCHEMA[field.name]["default"] == expected, field.name


class TestLoadSettings:
    def test_tail_clean_toggle_tracks_config_changes(self) -> None:
        config = {}
        assert load_settings(config).tail_clean_enabled is False
        config["tail_clean_enabled"] = True
        assert load_settings(config).tail_clean_enabled is True
        config["tail_clean_enabled"] = False
        assert load_settings(config).tail_clean_enabled is False
        config["tail_clean_marks"] = ["？", "！"]
        assert load_settings(config).tail_clean_marks == "？！"
        config["tail_clean_marks"] = []
        assert load_settings(config).tail_clean_marks == ""

    @pytest.mark.parametrize("value", [None, 1, ["？", 1]])
    def test_invalid_cleaning_marks_use_defaults(self, value) -> None:
        settings = load_settings(
            {"head_clean_marks": value, "tail_clean_marks": value}
        )
        defaults = SegmentationSettings()
        assert settings.head_clean_marks == defaults.head_clean_marks
        assert settings.tail_clean_marks == defaults.tail_clean_marks

    def test_disabled_returns_none(self) -> None:
        assert load_settings({"enabled": False}) is None

    @pytest.mark.parametrize(
        "key,value", [("max_segments", float("inf")), ("timeout_seconds", float("nan"))]
    )
    def test_nonfinite_numbers_use_defaults(self, key, value) -> None:
        settings = load_settings({key: value})
        assert getattr(settings, key) == getattr(SegmentationSettings(), key)

    def test_streaming_max_not_below_min(self) -> None:
        settings = load_settings(
            {
                "enabled": True,
                "streaming_min_chars": 80,
                "streaming_max_chars": 20,
            },
        )
        assert settings is not None
        assert settings.streaming_max_chars >= settings.streaming_min_chars
