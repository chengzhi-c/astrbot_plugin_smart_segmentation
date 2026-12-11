from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from astrbot_plugin_smart_segmentation.segmenter import OutboundSegmenter
from astrbot_plugin_smart_segmentation.settings import SegmentationSettings

class FakeContext:
    def __init__(
        self, *, provider_id: str = "p1", completion: str | None = '["你好", "世界"]'
    ) -> None:
        self._provider_id = provider_id
        self._completion = completion
        self.generate_calls: list[dict] = []
        self.provider_lookups = 0
        self.delay = 0.0
        self.raise_cancelled = False

    async def get_current_chat_provider_id(self, umo: str | None = None) -> str:
        self.provider_lookups += 1
        return self._provider_id

    async def llm_generate(self, **kwargs):
        self.generate_calls.append(kwargs)
        if self.raise_cancelled:
            raise asyncio.CancelledError()
        if self.delay:
            await asyncio.sleep(self.delay)
        return SimpleNamespace(completion_text=self._completion)

@pytest.mark.asyncio
async def test_segment_llm_success() -> None:
    ctx = FakeContext(completion='["你好，", "世界"]')
    segmenter = OutboundSegmenter(ctx)  # type: ignore[arg-type]
    event = SimpleNamespace(unified_msg_origin="sess:1")
    settings = SegmentationSettings(min_length=2, max_segments=5, timeout_seconds=5)
    segs = await segmenter.segment(event, "你好，世界", settings)  # type: ignore[arg-type]
    assert segs == ["你好，", "世界"]
    # 只传 prompt 与 provider：temperature/max_tokens 传过去也会被 provider 丢弃
    assert set(ctx.generate_calls[0]) == {"prompt", "chat_provider_id"}

@pytest.mark.asyncio
async def test_segment_rejects_model_output_that_changed_text(caplog) -> None:
    """模型漏字/改写时不能拿它的结果替换原链：用户会收到一条被改残的回复。"""
    ctx = FakeContext()

    async def lossy_generate(**kwargs):
        return SimpleNamespace(
            completion_text='["今天下午去看了那场展览", "人比想象中少很多"]',
        )

    ctx.llm_generate = lossy_generate  # type: ignore[method-assign]
    segmenter = OutboundSegmenter(ctx)  # type: ignore[arg-type]
    text = "今天下午去看了那场展览。人比想象中少很多。不过展品没什么意思。"
    segs = await segmenter.segment(
        SimpleNamespace(unified_msg_origin="sess:1"),  # type: ignore[arg-type]
        text,
        SegmentationSettings(min_length=2, max_segments=5, timeout_seconds=5),
    )
    # 退回本地切分：漏掉的那句必须还在
    assert "".join(segs).replace("。", "") == text.replace("。", "")
    assert "分段结果与原文不一致" in caplog.text

@pytest.mark.asyncio
async def test_segment_fallback_on_bad_json() -> None:
    ctx = FakeContext(completion="not-json")
    segmenter = OutboundSegmenter(ctx)  # type: ignore[arg-type]
    event = SimpleNamespace(unified_msg_origin="sess:1")
    settings = SegmentationSettings(min_length=2, max_segments=5, timeout_seconds=5)
    segs = await segmenter.segment(event, "第一句。第二句。", settings)  # type: ignore[arg-type]
    assert segs == ["第一句", "第二句"]
