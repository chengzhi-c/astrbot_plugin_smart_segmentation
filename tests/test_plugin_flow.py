from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from astrbot.api.event import MessageEventResult, ResultContentType
from astrbot.api.message_components import Plain
from astrbot_plugin_smart_segmentation.main import SmartSegmentationPlugin


class FakeResult(MessageEventResult):
    def __init__(self, text: str) -> None:
        super().__init__(
            chain=[Plain(text)],
            result_content_type=ResultContentType.LLM_RESULT,
        )

class FakeEvent:
    def __init__(self, result: FakeResult) -> None:
        self._result = result
        self.extra: dict = {}
        self.unified_msg_origin = "sess:1"
        self.sent = []

    def get_result(self):
        return self._result

    def get_extra(self, key: str, default=None):
        return self.extra.get(key, default)

    def set_extra(self, key: str, value) -> None:
        self.extra[key] = value

    def get_platform_name(self) -> str:
        return "aiocqhttp"

    async def send(self, message):
        self.sent.append(message)

class FakeContext:
    # 桩输出默认与下文文本一致；分段模型路径若失效（校验拒绝/调用失败）会退回本地
    # 切分，而这些文本没有本地边界，因此断言能区分「模型分段生效」与「全程兜底」。
    def __init__(self, completion: str = '["今天天气不错", "我们出去玩吧"]') -> None:
        self.sent: list[tuple[str, str]] = []
        self.generate_calls: list[dict] = []
        self.completion = completion

    def get_config(self, umo=None):
        return {}

    async def get_current_chat_provider_id(self, umo: str | None = None) -> str:
        return "p1"

    async def llm_generate(self, **kwargs):
        self.generate_calls.append(kwargs)
        return SimpleNamespace(completion_text=self.completion)

    async def send_message(self, session, chain):
        text = "".join(getattr(c, "text", "") for c in chain.chain)
        self.sent.append((session, text))
        return True

@pytest.mark.asyncio
async def test_unsegmented_reply_does_not_strand_session_turn() -> None:
    plugin = SmartSegmentationPlugin(FakeContext(), {"min_length": 100})
    first = FakeEvent(FakeResult("short"))
    second = FakeEvent(FakeResult("short"))
    try:
        await plugin.on_decorating_result(first)
        first.get_result().chain.clear()  # 下游插件清空后，宿主不会触发 after_message_sent
        await asyncio.wait_for(plugin.on_decorating_result(second), timeout=1)
    finally:
        await plugin.terminate()

@pytest.mark.asyncio
async def test_next_round_is_segmented_after_previous_followups() -> None:
    follow_up_started, release_follow_up = asyncio.Event(), asyncio.Event()
    second_model_started, release_second_model = asyncio.Event(), asyncio.Event()
    second_first_started, release_second_first = asyncio.Event(), asyncio.Event()
    send_order: list[tuple[FakeEvent, str]] = []

    class RoundEvent(FakeEvent):
        async def send(self, message):
            if self is first and self.sent:
                follow_up_started.set()
                await release_follow_up.wait()
            if self is second and not self.sent:
                second_first_started.set()
                await release_second_first.wait()
            await super().send(message)
            send_order.append((self, message.get_plain_text()))

    first = RoundEvent(FakeResult("今天天气不错我们出去玩吧"))
    second = RoundEvent(FakeResult("今天天气不错我们出去玩吧"))

    ctx = FakeContext()
    original_generate = ctx.llm_generate
    model_calls = 0

    async def generate_in_order(**kwargs):
        nonlocal model_calls
        model_calls += 1
        if model_calls == 2:
            second_model_started.set()
            await release_second_model.wait()
        return await original_generate(**kwargs)

    ctx.llm_generate = generate_in_order
    plugin = SmartSegmentationPlugin(
        ctx, {"enabled": True, "min_length": 2, "delay_max": 0}
    )  # type: ignore[arg-type]
    first_hook = None
    second_reply = None
    try:
        await plugin.on_decorating_result(first)  # type: ignore[arg-type]
        await first.send(first.get_result())
        first.get_result().chain.clear()  # TTS 等组件可能在后续补发期间移出首段
        first_hook = asyncio.create_task(plugin.after_message_sent(first))  # type: ignore[arg-type]
        await asyncio.wait_for(follow_up_started.wait(), timeout=1)

        async def send_reply(event: RoundEvent):
            await plugin.on_decorating_result(event)  # type: ignore[arg-type]
            await event.send(event.get_result())
            await plugin.after_message_sent(event)  # type: ignore[arg-type]

        second_reply = asyncio.create_task(send_reply(second))
        await asyncio.wait_for(second_model_started.wait(), timeout=1)
        assert model_calls == 2
        assert not second_reply.done(), "新回复应等上一轮余段发完后再交给宿主发送"
        assert not second.sent

        release_follow_up.set()
        await first_hook
        release_second_model.set()
        await asyncio.wait_for(second_first_started.wait(), timeout=1)
        assert second.get_result().get_plain_text() == "今天天气不错"
        assert not second.sent

        release_second_first.set()
        await second_reply
        assert send_order == [
            (first, "今天天气不错"),
            (first, "我们出去玩吧"),
            (second, "今天天气不错"),
            (second, "我们出去玩吧"),
        ]
    finally:
        release_follow_up.set()
        release_second_model.set()
        release_second_first.set()
        if first_hook is not None:
            await first_hook
        if second_reply is not None:
            await second_reply
        await plugin.terminate()
