from __future__ import annotations

from types import SimpleNamespace

import pytest
from astrbot.api.event import MessageChain
from astrbot.api.message_components import Plain
from astrbot_plugin_smart_segmentation.segmentation import (
    clean_segment_head,
    clean_segment_tail,
    has_visible_text,
    parse_segments_from_model_output,
    same_content,
    split_and_clean_segments,
    split_text_locally,
    strip_thinking_content,
)
from astrbot_plugin_smart_segmentation.settings import CleanMarks, SegmentationSettings
from astrbot_plugin_smart_segmentation.streaming.wrapper import (
    STREAMING_SEGMENT_CHAIN_TYPE,
    decorate_streaming_result,
    find_stream_boundary,
    stream_realtime_segments,
)


async def _collect_stream(text: str, settings: SegmentationSettings) -> list[str]:
    async def source():
        for char in text:
            yield MessageChain([Plain(char)])

    return [
        chain.get_plain_text()
        async for chain in stream_realtime_segments(source(), settings)
    ]


@pytest.mark.asyncio
async def test_stream_trailing_newlines_match_whole_chunk() -> None:
    settings = SegmentationSettings(streaming_min_chars=2, streaming_max_chars=40)

    async def collect(text: str, whole: bool) -> str:
        async def source():
            if whole:
                yield MessageChain([Plain(text)])
                return
            for char in text:
                yield MessageChain([Plain(char)])

        parts = [
            chain.get_plain_text()
            async for chain in stream_realtime_segments(source(), settings)
        ]
        return "".join(parts)

    for text in ("abc\n\n", "```py\nx\n```\n\n"):
        assert await collect(text, False) == await collect(text, True) == text


@pytest.mark.asyncio
async def test_stream_tail_clean_waits_for_closing_quote() -> None:
    text = "他说：“今天天气真不错，我们出去玩吧。”\n\n好的。"
    settings = SegmentationSettings(
        tail_clean_enabled=True, streaming_min_chars=18, streaming_max_chars=90
    )

    async def source():
        cut = text.index("。”") + 1
        yield MessageChain([Plain(text[:cut])])
        yield MessageChain([Plain(text[cut:])])

    result = [
        chain.get_plain_text()
        async for chain in stream_realtime_segments(source(), settings)
    ]
    assert "".join(result) == text[:-1]


@pytest.mark.asyncio
async def test_stream_head_cleaning_and_multicodepoint_tail_marks() -> None:
    settings = SegmentationSettings(
        head_clean_enabled=True,
        tail_clean_enabled=True,
        streaming_min_chars=2,
        streaming_max_chars=90,
    )
    assert await _collect_stream("，你好。再见。", settings) == ["你好", "再见"]

    hearts = CleanMarks("❤️", ("❤️",))
    assert clean_segment_head("❤️爱你", hearts) == "爱你"
    assert clean_segment_tail("爱你❤️", hearts) == "爱你"


def test_cleaning_preserves_dotfiles_and_ignores_zero_width_marks() -> None:
    assert clean_segment_head(".env 是环境变量文件") == ".env 是环境变量文件"
    assert clean_segment_head(".gitignore 应保留") == ".gitignore 应保留"
    assert clean_segment_tail("你好,\ufe0f") == "你好"
    assert not has_visible_text("\ufe0f")
    assert has_visible_text("e\u0301")


def test_table_tail_punctuation_is_cleaned_without_touching_table() -> None:
    table = "| a | b |\n| - | - |\n| 1 | 2 |"
    assert clean_segment_tail(table + "，") == table
    assert clean_segment_tail("看 https://example.com/path。") == "看 https://example.com/path"
    assert (
        clean_segment_tail("https://en.wikipedia.org/wiki/Foo_(bar).")
        == "https://en.wikipedia.org/wiki/Foo_(bar)"
    )
    assert (
        clean_segment_tail("https://example.com/a_(b);")
        == "https://example.com/a_(b);"
    )


def test_forced_split_cleaning_keeps_numbers_and_code_atoms() -> None:
    for text in ("x" * 1498 + "3.14", "x" * 1490 + "config.json"):
        parts = split_and_clean_segments([text])
        assert "".join(parts) == text
    text = "甲" * 1499 + "：" + "，" + "乙" * 10
    assert split_and_clean_segments(
        [text], head_clean_marks="：，", tail_clean_marks="：，"
    ) == ["甲" * 1499, "乙" * 10]
    filename = "x" * 1497 + "合同." + "最终版.pdf"
    assert "".join(split_and_clean_segments([filename], tail_clean_marks=".,:;")) == filename
    fullwidth_filename = "x" * 1497 + "说明：附录.pdf"
    assert (
        "".join(
            split_and_clean_segments(
                [fullwidth_filename], head_clean_marks="：", tail_clean_marks="："
            )
        )
        == fullwidth_filename
    )
    before_colon = "x" * 1500 + "：pdf"
    assert (
        "".join(
            split_and_clean_segments(
                [before_colon],
                head_clean_marks="：",
                tail_clean_marks="：",
            )
        )
        == before_colon
    )


def test_inline_code_link_and_balanced_url_parens_stay_whole() -> None:
    text = "看 [use `foo()`](https://example.com/a)! 后文。"
    assert split_text_locally(text, max_segments=5) == [
        "看 [use `foo()`](https://example.com/a)!",
        "后文",
    ]

    url_text = "看 https://example.com/a_(b)!c 然后。"
    assert any(
        "https://example.com/a_(b)!c" in segment
        for segment in split_text_locally(url_text, max_segments=5)
    )

    link_with_parens = "看[文档](https://example.com/a_(b)!c)结束。下一句。"
    assert any(
        "[文档](https://example.com/a_(b)!c)" in segment
        for segment in split_text_locally(link_with_parens, max_segments=5)
    )


def test_think_tags_require_real_attribute_syntax() -> None:
    text = "前<think about this>后"
    assert strip_thinking_content(text) == text
    code = "-     <think>VIS</think>"
    assert strip_thinking_content(code) == code
    assert strip_thinking_content("<think/>可见") == "可见"
    assert strip_thinking_content('<think time="5">hidden</think>可见') == "可见"
    assert strip_thinking_content("<think>hidden<think/>still</think>可见") == "可见"


def test_repeated_closing_think_tags_keep_content() -> None:
    text = "a</think>" * 4000
    assert strip_thinking_content(text) == "a" * 4000


def test_same_content_rejects_removed_inner_space_and_grapheme_splits() -> None:
    assert not same_content(["helloworld", "再见"], "hello world。再见。")
    assert not same_content(
        ["👩\u200d", "💻", "这是测试文本"], "👩‍💻。这是测试文本。"
    )
    assert same_content(["你好", "世界"], "你好。世界。")
    assert same_content(["hello world", "再见"], "hello world。再见。")

    marks = CleanMarks("!!", ("!!",))
    assert not same_content(
        ["第一句", "第二句"],
        "第一句!第二句!",
        tail_clean_enabled=True,
        tail_clean_marks=marks,
    )
    assert same_content(
        ["第一句", "第二句"],
        "第一句!!第二句!!",
        tail_clean_enabled=True,
        tail_clean_marks=marks,
    )


def test_json_array_with_trailing_annotation_is_parsed() -> None:
    raw = '["你好", "世界"] 完毕 [注]'
    assert parse_segments_from_model_output(raw, max_segments=5) == ["你好", "世界"]


@pytest.mark.asyncio
async def test_long_unclosed_link_is_not_split_mid_stream() -> None:
    text = "看 [" + "链接文字。" * 50 + "](https://e.com/a?b=1) 后文。"
    settings = SegmentationSettings(streaming_min_chars=18, streaming_max_chars=300)
    assert await _collect_stream(text, settings) == [text]

    url_text = "https://example.com/a_(" + "x" * 70 + ");"
    cleaned = await _collect_stream(
        url_text, SegmentationSettings(tail_clean_enabled=True)
    )
    assert "".join(cleaned) == url_text

    head_url = "https://example.com/abcd:efgh"
    cleaned = await _collect_stream(
        head_url,
        SegmentationSettings(
            streaming_min_chars=1,
            streaming_max_chars=24,
            head_clean_enabled=True,
        ),
    )
    assert "".join(cleaned) == head_url

    inline_text = "`" + "x\n" * 20 + "` tail,"
    inline_cleaned = await _collect_stream(
        inline_text,
        SegmentationSettings(
            tail_clean_enabled=True, streaming_min_chars=1, streaming_max_chars=90
        ),
    )
    assert "".join(inline_cleaned) == inline_text.rstrip(",")


def test_local_sentence_split_keeps_combining_mark_with_punctuation() -> None:
    text = "你好~\u0301世界"
    assert split_text_locally(
        text, max_segments=5, strip_trailing_period=False
    ) == ["你好", "~\u0301世界"]
    bracket_text = "（你好）\u0301世界"
    assert split_text_locally(
        bracket_text, max_segments=5, strip_trailing_period=False
    ) == ["（你好）\u0301", "世界"]


def test_masked_atoms_and_escaped_private_chars_survive_local_split() -> None:
    for text in ("`a`\u200d~\u200d,", "[a `b?`](u)\u200d~\u200d,"):
        parts = split_text_locally(
            text, max_segments=5, split_long=False, strip_trailing_period=True
        )
        assert "".join(parts) == text
    text = "a\ue000\u200d…\u200d,xyz"
    parts = split_text_locally(
        text, max_segments=5, split_long=False, strip_trailing_period=True
    )
    assert "".join(parts) == text


def test_zero_width_chars_do_not_satisfy_stream_minimum() -> None:
    assert (
        find_stream_boundary("\u200b" * 17 + "。", min_chars=18, max_chars=90)
        is None
    )
    text = "\u200b" * 17 + "。\n后面的正文继续写一点内容。"
    assert find_stream_boundary(text, min_chars=18, max_chars=90) is None


def test_stream_strong_boundary_does_not_split_emoji_cluster() -> None:
    assert find_stream_boundary("a？\ufe0f后续内容继续写。", min_chars=2, max_chars=90) != 2
    assert (
        find_stream_boundary("b？\u200d👩后续内容继续写。", min_chars=2, max_chars=90)
        != 2
    )
    weak_text = "a" * 17 + "，\u0301后续内容继续" + "b" * 20
    assert find_stream_boundary(weak_text, min_chars=18, max_chars=20) != 18


class _StreamEvent:
    def __init__(self, platform: str) -> None:
        self.extra: dict = {}
        self.plugins_name = None
        self.platform_meta = SimpleNamespace(support_streaming_message=True)
        self._platform = platform

    def get_platform_name(self) -> str:
        return self._platform

    def get_extra(self, key: str, default=None):
        return self.extra.get(key, default)

    def set_extra(self, key: str, value) -> None:
        self.extra[key] = value


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("platform", "expect_breaks"),
    [("qq_official_webhook", True), ("wecom_ai_bot", False)],
)
async def test_stream_break_signal_matches_host_support(
    platform: str, expect_breaks: bool
) -> None:
    async def source():
        yield MessageChain([Plain("第一句。第二句。")])

    result = SimpleNamespace(async_stream=source())
    event = _StreamEvent(platform)
    settings = SegmentationSettings(
        streaming_compat_enabled=True, streaming_min_chars=2
    )
    decorate_streaming_result(event, result, settings)  # type: ignore[arg-type]

    types = [chain.type async for chain in result.async_stream]
    segment_types = [kind for kind in types if kind == STREAMING_SEGMENT_CHAIN_TYPE]
    assert len(segment_types) == 2
    assert ("break" in types) is expect_breaks
