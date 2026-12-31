from astrbot_plugin_smart_segmentation.bounds import MAX_SEGMENT_CHARS
from astrbot_plugin_smart_segmentation.segmentation import (
    parse_segments_from_model_output,
    split_text_locally,
)


def test_thinking_tags_in_code_are_visible() -> None:
    code = '```html\n<think>示例</think>\n<think origin="x"/>\n```'
    text = code + "\n<think>内部推理</think>回答。"
    assert split_text_locally(text, max_segments=5) == [code, "回答。"]


def test_local_split_separates_actions_and_keeps_repeated_periods() -> None:
    assert split_text_locally("等等（抬手）我再想想。。。好吧。", max_segments=5) == [
        "等等",
        "（抬手）",
        "我再想想。。。",
        "好吧。",
    ]


def test_segment_cap_preserves_inner_periods_and_line_breaks() -> None:
    assert split_text_locally("一。二。三。四。", max_segments=2) == [
        "一。",
        "二。\n三。\n四。",
    ]


def test_table_stays_separate_from_following_text() -> None:
    table = "| 项目 | 状态 |\n| --- | --- |\n| 备份 | 完成。 |"
    assert split_text_locally(table + "\n后续。", max_segments=5) == [table, "后续。"]


def test_fenced_model_output_rejoins_split_action() -> None:
    raw = '```json\n["等一下。", "（抬", "手）", "走吧！"]\n```'
    assert parse_segments_from_model_output(raw, max_segments=5) == [
        "等一下。",
        "（抬手）",
        "走吧！",
    ]


def test_message_limit_takes_priority_over_segment_cap() -> None:
    text = "甲" * (MAX_SEGMENT_CHARS // 2) + "\n" + "乙" * (MAX_SEGMENT_CHARS // 2)
    parts = split_text_locally(text, max_segments=1)
    assert max(map(len, parts)) <= MAX_SEGMENT_CHARS
    assert "".join(parts) == text
