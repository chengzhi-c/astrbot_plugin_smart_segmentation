"""流式补丁与真实宿主装饰阶段的集成。"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from astrbot.api.event import MessageChain, MessageEventResult, ResultContentType
from astrbot.api.message_components import Plain
from astrbot.core.pipeline.result_decorate.stage import ResultDecorateStage
from astrbot_plugin_smart_segmentation.main import SmartSegmentationPlugin


class _FakeContext:
    async def send_message(self, session, chain):
        return True


class _FakeEvent:
    def __init__(self, result) -> None:
        self._result = result
        self.unified_msg_origin = "test:session"
        self.extra: dict = {}
        self.plugins_name = None
        self.platform_meta = SimpleNamespace(
            name="test", id="test", support_streaming_message=True
        )

    def get_result(self):
        return self._result

    def get_extra(self, key, default=None):
        return self.extra.get(key, default)

    def set_extra(self, key, value) -> None:
        self.extra[key] = value

    def get_platform_name(self) -> str:
        return self.platform_meta.name


@pytest.fixture(autouse=True)
def _restore_stage_process():
    original = ResultDecorateStage.process
    yield
    ResultDecorateStage.process = original


@pytest.mark.asyncio
async def test_patch_wraps_real_streaming_result() -> None:
    async def source():
        yield MessageChain([Plain("第一句。第二句。")])

    plugin = SmartSegmentationPlugin(
        _FakeContext(),  # type: ignore[arg-type]
        {"streaming_compat_enabled": True, "streaming_min_chars": 2},
    )
    try:
        result = MessageEventResult(
            result_content_type=ResultContentType.STREAMING_RESULT,
            async_stream=source(),
        )
        event = _FakeEvent(result)
        original_stream = result.async_stream

        async for _ in ResultDecorateStage.process(ResultDecorateStage(), event):
            pass

        assert result.async_stream is not original_stream
        wrapped = result.async_stream
        async for _ in ResultDecorateStage.process(ResultDecorateStage(), event):
            pass
        assert result.async_stream is wrapped
        assert [chain.get_plain_text() async for chain in wrapped] == [
            "第一句。",
            "第二句。",
        ]
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
async def test_streaming_consumes_without_waiting_for_previous_session_followups() -> None:
    previous_started, release_previous = asyncio.Event(), asyncio.Event()
    consumed = 0

    async def source():
        nonlocal consumed
        consumed += 1
        yield MessageChain([Plain("第一句。第二句。")])

    plugin = SmartSegmentationPlugin(
        _FakeContext(),  # type: ignore[arg-type]
        {"streaming_compat_enabled": True, "streaming_min_chars": 2},
    )
    result = MessageEventResult(
        result_content_type=ResultContentType.STREAMING_RESULT,
        async_stream=source(),
    )
    event = _FakeEvent(result)

    async def send_previous_follow_up():
        previous_started.set()
        await release_previous.wait()

    previous = plugin._follow_ups._track(
        send_previous_follow_up,
        event.unified_msg_origin,
        event,  # type: ignore[arg-type]
    )
    stream = None
    try:
        await asyncio.wait_for(previous_started.wait(), timeout=1)
        async for _ in ResultDecorateStage.process(ResultDecorateStage(), event):
            pass

        stream = result.async_stream
        first = await asyncio.wait_for(anext(stream), timeout=1)
        assert consumed == 1
        remainder = [chain async for chain in stream]
        texts = [first.get_plain_text(), *(chain.get_plain_text() for chain in remainder)]
        assert texts == [
            "第一句。",
            "第二句。",
        ]
    finally:
        release_previous.set()
        await previous
        if stream is not None:
            await stream.aclose()
        await plugin.terminate()


@pytest.mark.asyncio
async def test_patched_process_delegates_non_streaming_to_original() -> None:
    """补丁必须把非流式结果委托给原 stage，并透传其产出。

    漏掉这步不会破坏流式路径，但开启流式兼容后所有普通回复都会跳过
    ResultDecorateStage——所有插件的 on_decorating_result 钩子、回复前缀、
    内置分段回复、TTS 全部静默失效。
    """
    delegated: list[str] = []

    async def stub_process(stage_self, event):
        delegated.append("original")
        yield "sentinel"

    # 补丁捕获原 process，替身用于检查普通回复是否委托给它。
    ResultDecorateStage.process = stub_process
    plugin = SmartSegmentationPlugin(
        _FakeContext(),
        {"enabled": True, "streaming_compat_enabled": True},
    )
    try:
        result = MessageEventResult()
        result.chain = [Plain("普通回复。")]
        result.result_content_type = ResultContentType.LLM_RESULT
        event = _FakeEvent(result)

        items = [
            item
            async for item in ResultDecorateStage.process(ResultDecorateStage(), event)
        ]
        assert delegated == ["original"]
        assert items == ["sentinel"]
    finally:
        await plugin.terminate()
