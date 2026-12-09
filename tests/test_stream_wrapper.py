from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from astrbot.api.event import MessageChain
from astrbot.api.message_components import At, Image, Plain, Reply
from astrbot_plugin_smart_segmentation.settings import (
    SegmentationSettings,
    load_settings,
)
from astrbot_plugin_smart_segmentation.streaming.wrapper import (
    STREAMING_SEGMENT_CHAIN_TYPE,
    decorate_streaming_result,
    stream_realtime_segments,
)


def _collected(items: list[MessageChain]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for chain in items:
        for comp in chain.chain:
            if isinstance(comp, Plain):
                out.append(("plain", comp.text))
            elif isinstance(comp, At):
                out.append(("at", str(getattr(comp, "qq", ""))))
    return out


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "Use `<think>\nvisible\n</think>` tags.<think>hidden</think>answer",
            "Use `<think>\nvisible\n</think>` tags.answer",
        ),
        (
            "prefix `<think>SECRET</think>\n```text\n<think>VISIBLE</think>\n```\n<think>PRIVATE</think>answer",
            "prefix `\n```text\n<think>VISIBLE</think>\n```\nanswer",
        ),
        (r"\`<think>hidden</think>`Answer", r"\``Answer"),
        ("<think>SECRET1\n\nanswer<think>SECRET2", ""),
    ],
    ids=["inline-code", "block-replay", "escaped-marker", "unfinished-thought"],
)
async def test_stream_thinking_state_crosses_chunks(text, expected) -> None:
    async def gen():
        for char in text:
            yield MessageChain([Plain(char)])

    output = [
        chain.get_plain_text()
        async for chain in stream_realtime_segments(
            gen(), SegmentationSettings(streaming_min_chars=2, streaming_max_chars=90)
        )
    ]
    assert "".join(output) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prefix,code",
    [
        ("", "> ```html\n> <think>visible。code。</think>\n> ```"),
        ("a" * 17 + "\n", "~~~python\nprint('x');\n~~~"),
    ],
    ids=["container-code", "partial-tilde-fence"],
)
async def test_stream_preserves_code_while_cleaning_surrounding_text(
    prefix, code
) -> None:
    text = prefix + code + "\n\n<think>hidden</think>Answer."

    async def source():
        for char in text:
            yield MessageChain([Plain(char)])

    output = [
        chain.get_plain_text()
        async for chain in stream_realtime_segments(
            source(),
            SegmentationSettings(
                tail_clean_enabled=True, streaming_min_chars=18, streaming_max_chars=90
            ),
        )
    ]
    assert "".join(output) == prefix + code + "\n\nAnswer"
    assert any(code in segment for segment in output)


@pytest.mark.asyncio
async def test_closing_stream_closes_source() -> None:
    closed = False

    async def gen():
        nonlocal closed
        try:
            yield MessageChain([Plain("第一句。第二句。")])
        finally:
            closed = True

    source = gen()
    stream = stream_realtime_segments(
        source, SegmentationSettings(streaming_min_chars=2)
    )
    try:
        await anext(stream)
        await stream.aclose()
        assert closed
    finally:
        await source.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_stream_tail_clean_handles_boundaries_and_final_flush(
    enabled: bool,
) -> None:
    text = "第一句，\n第二句；\n最后一句；"

    async def gen():
        yield MessageChain([At(qq="1")])
        for char in text:
            yield MessageChain([Plain(char)])

    settings = load_settings({"tail_clean_enabled": enabled, "streaming_min_chars": 2})
    collected = [chain async for chain in stream_realtime_segments(gen(), settings)]
    assert _collected(collected) == [
        ("at", "1"),
        ("plain", "第一句\n" if enabled else "第一句，\n"),
        ("plain", "第二句\n" if enabled else "第二句；\n"),
        ("plain", "最后一句" if enabled else "最后一句；"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "marks,text,expected",
    [
        ([], "第一句。\n最后，", "第一句。\n最后，"),
        (
            ["？", "?", ";"],
            "`a?;`，\nhttps://example.com/q?;\n末尾？",
            "`a?;`，\nhttps://example.com/q?;\n末尾",
        ),
    ],
)
async def test_custom_tail_marks_apply_to_stream(marks, text, expected):
    async def gen():
        for char in text:
            yield MessageChain([Plain(char)])

    settings = load_settings(
        {
            "tail_clean_enabled": True,
            "tail_clean_marks": marks,
            "streaming_min_chars": 2,
            "streaming_max_chars": 40,
        }
    )
    collected = [chain async for chain in stream_realtime_segments(gen(), settings)]
    assert "".join(part for _, part in _collected(collected)) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", [".", "1,"])
async def test_stream_cleans_final_tail_at_length_limit(suffix) -> None:
    text = "x" * (40 - len(suffix)) + suffix

    async def gen():
        for char in text:
            yield MessageChain([Plain(char)])

    settings = SegmentationSettings(
        tail_clean_enabled=True, streaming_min_chars=6, streaming_max_chars=40
    )
    collected = [chain async for chain in stream_realtime_segments(gen(), settings)]
    assert "".join(part for _, part in _collected(collected)) == text.rstrip(".,:：")


@pytest.mark.asyncio
@pytest.mark.parametrize("flush_punctuation", [False, True])
async def test_stream_tail_clean_keeps_at_for_next_visible_segment(
    flush_punctuation: bool,
) -> None:
    async def gen():
        yield MessageChain([At(qq="1"), Plain("，" if flush_punctuation else "。")])
        if flush_punctuation:
            yield MessageChain([Plain("原始类型。")], type="reasoning")
        yield MessageChain([Plain("正文。")])

    settings = load_settings({"tail_clean_enabled": True, "streaming_min_chars": 1})
    collected = [chain async for chain in stream_realtime_segments(gen(), settings)]
    if flush_punctuation:
        assert collected.pop(0).type == "reasoning"
    assert _collected(collected) == [("at", "1"), ("plain", "正文")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text", ["x" * 38 + "3.14\n", "x" * 38 + "1,234\n"], ids=["decimal", "thousands"]
)
async def test_stream_tail_clean_preserves_content_across_hard_cuts(text: str) -> None:
    async def gen():
        for char in text:
            yield MessageChain([Plain(char)])

    settings = SegmentationSettings(
        tail_clean_enabled=True, streaming_min_chars=6, streaming_max_chars=40
    )
    collected = [chain async for chain in stream_realtime_segments(gen(), settings)]
    assert "".join(part for _, part in _collected(collected)) == text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "atom",
    [
        "https://example.com/" + "x" * 4000 + ";\n",
        '```json\n{"value":"' + "x" * 4000 + '"}\n```\n',
    ],
    ids=["url", "fenced-json-line"],
)
async def test_stream_tail_clean_scans_long_atoms_linearly(
    atom: str, monkeypatch
) -> None:
    from astrbot_plugin_smart_segmentation.streaming import wrapper

    scanned = 0
    original = wrapper.mask_uncuttable_spans

    def count_scan(text, **kwargs):
        nonlocal scanned
        scanned += len(text)
        return original(text, **kwargs)

    monkeypatch.setattr(wrapper, "mask_uncuttable_spans", count_scan)
    text = atom + "后续正文，"

    async def gen():
        for start in range(0, len(text), 90):
            yield MessageChain([Plain(text[start : start + 90])])

    collected = [
        chain
        async for chain in stream_realtime_segments(
            gen(), SegmentationSettings(tail_clean_enabled=True)
        )
    ]
    assert "".join(part for _, part in _collected(collected)) == atom + "后续正文"
    assert scanned < len(text) * 8


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "component", [Image.fromURL("https://example.com/image.png"), At(qq="1")]
)
async def test_stream_inline_code_does_not_cross_nontext_component(component) -> None:
    async def gen():
        yield MessageChain(
            [Plain("before `"), component, Plain("<think>SECRET</think>`answer")]
        )

    collected = [
        chain
        async for chain in stream_realtime_segments(
            gen(), SegmentationSettings(streaming_min_chars=2, streaming_max_chars=90)
        )
    ]
    visible = "".join(value for kind, value in _collected(collected) if kind == "plain")
    assert visible == "before ``answer"
    assert any(component is item for chain in collected for item in chain.chain)


@pytest.mark.asyncio
async def test_stream_resumes_after_closed_thinking_segment() -> None:
    consumed = 0

    async def gen():
        nonlocal consumed
        consumed += 1
        yield MessageChain([Plain("<think>private</think>visible。")])
        consumed += 1
        yield MessageChain([Plain("后续。")])

    stream = stream_realtime_segments(
        gen(), SegmentationSettings(streaming_min_chars=2, streaming_max_chars=90)
    )
    try:
        first = await anext(stream)
        assert _collected([first]) == [("plain", "visible。")]
        assert consumed == 1
    finally:
        await stream.aclose()


@pytest.mark.asyncio
async def test_stream_keeps_mention_for_first_visible_segment() -> None:
    mention = At(qq="123", name="\u2060")

    async def gen():
        yield MessageChain([mention, Plain("\u200b \u200b\n今天天气不错。")])
        yield MessageChain([Plain("\u2060 \u2060\n")])
        yield MessageChain([Plain("我们出去玩吧。\ufeff")])

    collected = [
        chain
        async for chain in stream_realtime_segments(
            gen(),
            SegmentationSettings(streaming_min_chars=2, streaming_max_chars=90),
        )
    ]
    assert len(collected) == 2
    assert collected[0].chain[0] is mention
    assert _collected(collected) == [
        ("at", "123"),
        ("plain", "今天天气不错。"),
        ("plain", "我们出去玩吧。"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text,expected",
    [
        ("前", "前"),
        ("说明 `<think>secret</think>可见正文", "说明 `可见正文"),
        ("正文<thi", "正文<thi"),
        ("正文<think>secret", "正文"),
    ],
)
async def test_stream_exception_flushes_then_reraises(text, expected) -> None:
    """源流异常必须先 flush 已缓冲内容，再上抛。

    吞掉异常会让平台以为流正常结束，用户拿到静默截断的回复；未打补丁的核心
    语义就是让异常冒泡。
    """

    async def gen():
        yield MessageChain([Plain(text)])
        raise RuntimeError("boom")

    settings = SegmentationSettings(streaming_min_chars=2, streaming_max_chars=90)
    collected: list[MessageChain] = []
    with pytest.raises(RuntimeError):
        async for chain in stream_realtime_segments(gen(), settings):
            collected.append(chain)
    assert _collected(collected) == [("plain", expected)]


@pytest.mark.asyncio
async def test_stream_accumulates_multiple_plain_chunks() -> None:
    """多个 Plain chunk 必须累加进同一 buffer（逐 token 流式输出的常态）。"""

    async def gen():
        yield MessageChain([Plain("你好啊，")])
        yield MessageChain([Plain("接下来继续说。")])
        yield MessageChain([Plain("尾巴")])

    settings = SegmentationSettings(streaming_min_chars=2, streaming_max_chars=90)
    collected = [chain async for chain in stream_realtime_segments(gen(), settings)]
    texts = [c.text for chain in collected for c in chain.chain if isinstance(c, Plain)]
    assert texts == ["你好啊，接下来继续说。", "尾巴"]


@pytest.mark.asyncio
async def test_stream_flushes_buffer_before_non_plain_component() -> None:
    """非 Plain 组件到达时若 buffer 非空，待发段必须排在它之前。"""

    async def gen():
        yield MessageChain([Plain("还没到边界的半句话")])
        yield MessageChain([At(qq="1")])
        yield MessageChain([Plain("接着说的话。第二句。")])

    settings = SegmentationSettings(streaming_min_chars=2, streaming_max_chars=90)
    collected = [chain async for chain in stream_realtime_segments(gen(), settings)]
    assert _collected(collected) == [
        ("plain", "还没到边界的半句话"),
        ("at", "1"),
        ("plain", "接着说的话。"),
        ("plain", "第二句。"),
    ]


@pytest.mark.asyncio
async def test_stream_flush_keeps_trailing_newline() -> None:
    """中途 flush 只能剥空格/制表符：换行符是内容（平台无分隔符拼接各段），
    剥掉它会把 markdown 列表/分步说明黏成一行。"""

    async def gen():
        yield MessageChain([Plain("- 甲\n")])
        yield MessageChain([At(qq="1")])
        yield MessageChain([Plain("- 乙\n")])

    settings = SegmentationSettings(streaming_min_chars=100, streaming_max_chars=300)
    collected = [chain async for chain in stream_realtime_segments(gen(), settings)]
    assert _collected(collected) == [
        ("plain", "- 甲\n"),
        ("at", "1"),
        ("plain", "- 乙\n"),
    ]


class _FakeEvent:
    def __init__(self) -> None:
        self.extra: dict = {}
        self.plugins_name = None
        self.platform_meta = SimpleNamespace(support_streaming_message=True)

    def get_extra(self, key: str, default=None):
        return self.extra.get(key, default)

    def set_extra(self, key: str, value) -> None:
        self.extra[key] = value


@pytest.mark.asyncio
async def test_stream_never_emits_carriage_return() -> None:
    """CRLF 里的 \r 若留在段里会作为字面量发给用户（flush 路径没有下一次归一化）。"""

    async def gen():
        yield MessageChain([Plain("abc\r")])

    collected = [
        chain
        async for chain in stream_realtime_segments(
            gen(),
            SegmentationSettings(
                streaming_compat_enabled=True,
                streaming_min_chars=8,
                streaming_max_chars=200,
            ),
        )
    ]
    assert [c.text for chain in collected for c in chain.chain] == ["abc\n"]


@pytest.mark.asyncio
async def test_stream_joins_crlf_split_across_chunks() -> None:
    """块边界把 \r\n 切开时不能多出一个换行（孤立的 \r 要等下一块再归一化）。"""

    async def gen():
        yield MessageChain([Plain("abc\r")])
        yield MessageChain([Plain("\ndef。")])

    collected = [
        chain
        async for chain in stream_realtime_segments(
            gen(),
            SegmentationSettings(
                streaming_compat_enabled=True,
                streaming_min_chars=8,
                streaming_max_chars=200,
            ),
        )
    ]
    assert "".join(c.text for chain in collected for c in chain.chain) == "abc\ndef。"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text, first_segment",
    [
        (
            "详情见 https://example.com/a?b=1&c=2\n后续正文。",
            "详情见 https://example.com/a?b=1&c=2\n",
        ),
        (
            "```python\nprint('hello?')\nprint('world!')\n```\n后续正文。",
            "```python\nprint('hello?')\nprint('world!')\n```\n",
        ),
        (
            "| a | b |\n| - | - |\n| 1 | 2 |\n后续正文。",
            "| a | b |\n| - | - |\n| 1 | 2 |\n",
        ),
    ],
)
async def test_stream_keeps_atoms_across_chunks(text: str, first_segment: str) -> None:
    async def gen():
        for char in text:
            yield MessageChain([Plain(char)])

    collected = [
        chain
        async for chain in stream_realtime_segments(
            gen(),
            SegmentationSettings(streaming_min_chars=6, streaming_max_chars=90),
        )
    ]
    assert _collected(collected) == [("plain", first_segment), ("plain", "后续正文。")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "https://example.com/a?b=1&c=2" + "x" * 160,
        "```python\n" + "print('x?')\n" * 20,
    ],
)
async def test_stream_oversized_atom_yields_before_source_finishes(text: str) -> None:
    consumed = 0

    async def gen():
        nonlocal consumed
        for char in text:
            consumed += 1
            yield MessageChain([Plain(char)])

    stream = stream_realtime_segments(
        gen(),
        SegmentationSettings(streaming_min_chars=6, streaming_max_chars=40),
    )
    try:
        first = await anext(stream)
        assert _collected([first]) == [("plain", text[:40])]
        assert consumed <= 41  # 允许读取一个后继字符确认字形簇边界。
        collected = [first, *[chain async for chain in stream]]
        parts = [item[1] for item in _collected(collected)]
        assert all(6 <= len(part) <= 40 for part in parts[:-1])
        assert "".join(parts) == text
    finally:
        await stream.aclose()


@pytest.mark.asyncio
async def test_flush_keeps_leading_indentation() -> None:
    """收尾那条消息同样不能丢行首缩进（缩进代码块靠它渲染）。"""

    async def gen():
        yield MessageChain([Plain("    code")])

    collected = [
        chain
        async for chain in stream_realtime_segments(
            gen(),
            SegmentationSettings(
                streaming_compat_enabled=True,
                streaming_min_chars=18,
                streaming_max_chars=90,
            ),
        )
    ]
    assert len(collected) == 1
    assert collected[0].chain[0].text == "    code"


@pytest.mark.asyncio
async def test_stream_decorations_follow_next_text() -> None:
    mention, reply, trailing = At(qq="42"), Reply(id="9"), At(qq="43")

    async def gen():
        yield MessageChain([Plain("前面的话"), mention])
        yield MessageChain([Plain("后面的话"), reply])
        yield MessageChain([Plain("回复内容。"), trailing])

    collected = [
        chain
        async for chain in stream_realtime_segments(
            gen(), SegmentationSettings(streaming_min_chars=8, streaming_max_chars=200)
        )
    ]
    assert [chain.get_plain_text() for chain in collected] == [
        "前面的话",
        "后面的话",
        "回复内容。",
    ]
    assert collected[1].chain[0] is mention
    assert collected[2].chain[0] is reply
    assert all(item is not trailing for chain in collected for item in chain.chain)


@pytest.mark.parametrize(
    ("enabled", "support_streaming"),
    [(False, True), (True, False)],
    ids=["disabled", "platform-without-streaming"],
)
def test_decorate_skips_when_streaming_not_usable(
    enabled: bool,
    support_streaming: bool,
) -> None:
    """关闭或平台不支持流式消息时不接管 async_stream。

    平台不支持流式时宿主会把每条链重新拼起来再按标点切分，本插件的实时分段
    到不了用户，只多一层缓冲延迟。
    """

    async def gen():
        if False:
            yield MessageChain()

    result = SimpleNamespace(async_stream=gen())
    original_stream = result.async_stream
    event = _FakeEvent()
    event.platform_meta = SimpleNamespace(support_streaming_message=support_streaming)
    settings = SegmentationSettings(streaming_compat_enabled=enabled)
    decorate_streaming_result(event, result, settings)  # type: ignore[arg-type]
    assert result.async_stream is original_stream


@pytest.mark.asyncio
async def test_guarded_streaming_waits_before_consuming_source() -> None:
    wait_started, release_wait = asyncio.Event(), asyncio.Event()
    consumed = 0

    async def source():
        nonlocal consumed
        consumed += 1
        yield MessageChain([Plain("第一句。第二句。")])

    async def wait_for_session_idle():
        wait_started.set()
        await release_wait.wait()

    result = SimpleNamespace(async_stream=source())
    event = _FakeEvent()
    settings = SegmentationSettings(
        streaming_compat_enabled=True, streaming_min_chars=2
    )
    decorate_streaming_result(
        event,
        result,
        settings,
        wait_for_session_idle=wait_for_session_idle,
    )  # type: ignore[arg-type]

    stream = result.async_stream
    try:
        first_task = asyncio.create_task(anext(stream))
        await asyncio.wait_for(wait_started.wait(), timeout=1)
        assert consumed == 0

        release_wait.set()
        first = await first_task
        remainder = [chain async for chain in stream]
        texts = [first.get_plain_text(), *(chain.get_plain_text() for chain in remainder)]
        assert texts == [
            "第一句。",
            "第二句。",
        ]
    finally:
        release_wait.set()
        await stream.aclose()


@pytest.mark.asyncio
async def test_stream_flushes_before_passing_through_typed_chain() -> None:
    typed_chain = MessageChain([Plain("专用内容。保持完整。")], type="reasoning")

    async def gen():
        yield MessageChain([Plain("还没到边界的半句话")])
        yield typed_chain
        yield MessageChain([Plain("你好。世界。")])

    settings = SegmentationSettings(streaming_min_chars=2, streaming_max_chars=90)
    collected = [chain async for chain in stream_realtime_segments(gen(), settings)]
    assert [c.type for c in collected] == [
        STREAMING_SEGMENT_CHAIN_TYPE,
        "reasoning",
        STREAMING_SEGMENT_CHAIN_TYPE,
        STREAMING_SEGMENT_CHAIN_TYPE,
    ]
    assert collected[1] is typed_chain
    assert [chain.get_plain_text() for chain in collected] == [
        "还没到边界的半句话",
        "专用内容。保持完整。",
        "你好。",
        "世界。",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("cluster", ["👩‍💻", "🇺🇸"])
async def test_stream_waits_for_grapheme_after_exact_length_limit(cluster: str) -> None:
    text = "a" * 19 + cluster + "z"

    async def source():
        for char in text:
            yield MessageChain([Plain(char)])

    output = [
        chain.get_plain_text()
        async for chain in stream_realtime_segments(
            source(),
            SegmentationSettings(streaming_min_chars=5, streaming_max_chars=20),
        )
    ]
    assert "".join(output) == text
    assert all(len(segment) <= 20 for segment in output)
    assert any(cluster in segment for segment in output)


@pytest.mark.asyncio
@pytest.mark.parametrize("chunk_size", [1, 256])
async def test_stream_tail_clean_scans_long_inline_code_linearly(
    monkeypatch, chunk_size: int
) -> None:
    from astrbot_plugin_smart_segmentation.streaming import wrapper

    scanned = 0
    original = wrapper.mask_uncuttable_spans

    def count_scan(text, **kwargs):
        nonlocal scanned
        scanned += len(text)
        return original(text, **kwargs)

    monkeypatch.setattr(wrapper, "mask_uncuttable_spans", count_scan)
    code = "``" + "x," * 2000 + "``"
    text = code + " next,"

    async def source():
        for offset in range(0, len(text), chunk_size):
            yield MessageChain([Plain(text[offset : offset + chunk_size])])

    output = [
        chain.get_plain_text()
        async for chain in stream_realtime_segments(
            source(), SegmentationSettings(tail_clean_enabled=True)
        )
    ]
    assert "".join(output) == code + " next"
    # 每次边界查找只看当前长度窗口；代码清理也不能重扫已经发送的正文。
    assert scanned < len(text) * (100 if chunk_size == 1 else 8)
