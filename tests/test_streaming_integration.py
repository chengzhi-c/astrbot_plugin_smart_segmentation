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
async def test_stream_waits_for_previous_session_followups() -> None:
    previous_started, release_previous = asyncio.Event(), asyncio.Event()
    first_consumed = 0
    second_consumed = 0

    async def first_source():
        nonlocal first_consumed
        first_consumed += 1
        yield MessageChain([Plain("第一句。第二句。")])

    async def second_source():
        nonlocal second_consumed
        second_consumed += 1
        yield MessageChain([Plain("第三句。第四句。")])

    plugin = SmartSegmentationPlugin(
        _FakeContext(),  # type: ignore[arg-type]
        {"streaming_compat_enabled": True, "streaming_min_chars": 2},
    )
    result = MessageEventResult(
        result_content_type=ResultContentType.STREAMING_RESULT,
        async_stream=first_source(),
    )
    event = _FakeEvent(result)
    second_result = MessageEventResult(
        result_content_type=ResultContentType.STREAMING_RESULT,
        async_stream=second_source(),
    )
    second_event = _FakeEvent(second_result)

    async def send_previous_follow_up():
        previous_started.set()
        await release_previous.wait()

    previous = plugin._follow_ups._track(
        send_previous_follow_up,
        event.unified_msg_origin,
        event,  # type: ignore[arg-type]
    )
    first_task = second_task = None
    try:
        await asyncio.wait_for(previous_started.wait(), timeout=1)
        async for _ in ResultDecorateStage.process(ResultDecorateStage(), event):
            pass
        async for _ in ResultDecorateStage.process(
            ResultDecorateStage(), second_event
        ):
            pass

        stream = result.async_stream
        second_stream = second_result.async_stream
        first_task = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        assert first_consumed == 0
        assert not first_task.done()
        second_task = asyncio.create_task(anext(second_stream))
        await asyncio.sleep(0)
        assert second_consumed == 0

        release_previous.set()
        await previous
        first = await first_task
        await asyncio.sleep(0)
        assert second_consumed == 0
        remainder = [chain async for chain in stream]
        second_first = await second_task
        second_remainder = [chain async for chain in second_stream]
        texts = [first.get_plain_text(), *(chain.get_plain_text() for chain in remainder)]
        assert texts == [
            "第一句。",
            "第二句。",
        ]
        assert [
            second_first.get_plain_text(),
            *(chain.get_plain_text() for chain in second_remainder),
        ] == ["第三句。", "第四句。"]
    finally:
        release_previous.set()
        await previous
        tasks = [task for task in (first_task, second_task) if task is not None]
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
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
