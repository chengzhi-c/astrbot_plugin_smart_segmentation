from __future__ import annotations

import pytest
from astrbot.api.event import MessageChain
from astrbot.api.message_components import At, Plain, Reply
from astrbot_plugin_smart_segmentation.settings import SegmentationSettings, load_settings
from astrbot_plugin_smart_segmentation.streaming.wrapper import stream_realtime_segments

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
