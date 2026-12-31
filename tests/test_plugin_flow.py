from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from astrbot.api.event import MessageEventResult, ResultContentType
from astrbot.api.message_components import Plain
from astrbot_plugin_smart_segmentation.main import SmartSegmentationPlugin

pytestmark = pytest.mark.asyncio


class Reply:
    unified_msg_origin = None

    def __init__(self, *parts, kind=ResultContentType.LLM_RESULT):
        self.result = MessageEventResult(list(parts), result_content_type=kind)
        self.sent = []
        extras = {}
        self.get_extra = extras.get
        self.set_extra = extras.__setitem__

    def get_platform_name(self):
        return "memory"

    def get_result(self):
        return self.result

    def clear_result(self):
        self.result = None

    def is_stopped(self):
        return self.result.is_stopped()

    async def send(self, message):
        self.sent.append(message.chain)

    async def send_first(self, plugin):
        await plugin.on_decorating_result(self)
        await self.send(self.result)


@asynccontextmanager
async def plugin_with(completion=None, **settings):
    model = "分段模型" if completion else None
    response = SimpleNamespace(completion_text=completion)
    context = SimpleNamespace(
        get_config=lambda _: {},
        get_current_chat_provider_id=AsyncMock(return_value=model),
        llm_generate=AsyncMock(return_value=response),
    )
    plugin = SmartSegmentationPlugin(
        context, {"min_length": 1, "delay_max": 0, **settings}
    )
    try:
        yield plugin
    finally:
        await plugin.terminate()


async def test_model_split_cleans_both_ends():
    event = Reply(Plain("，今天天气"), Plain("不错我们出去玩吧！"))
    async with plugin_with(
        completion='["，今天天气不错","我们出去玩吧！"]',
        head_clean_enabled=True,
        tail_clean_enabled=True,
        tail_clean_marks=["！"],
    ) as plugin:
        await event.send_first(plugin)
        await plugin.after_message_sent(event)
        assert event.sent == [[Plain("今天天气不错")], [Plain("我们出去玩吧")]]


async def test_incomplete_model_split_uses_local_boundaries():
    event = Reply(Plain("第一句。第二句。第三句。"))
    async with plugin_with(
        completion='["第一句", "第三句"]', tail_clean_enabled=True
    ) as plugin:
        await event.send_first(plugin)
        await plugin.after_message_sent(event)
        plugin.context.llm_generate.assert_awaited_once()
        assert event.sent == [[Plain("第一句")], [Plain("第二句")], [Plain("第三句")]]


async def test_command_reply_is_unchanged():
    text = "命令回复。第二句。"
    event = Reply(Plain(text), kind=ResultContentType.GENERAL_RESULT)
    async with plugin_with() as plugin:
        await plugin.on_decorating_result(event)
        assert event.result.chain == [Plain(text)]


async def test_short_reply_hides_thinking_across_plain_components():
    event = Reply(Plain("<thi"), Plain("nk>内部推理</think>你好。请坐。"))
    async with plugin_with(min_length=12) as plugin:
        await plugin.on_decorating_result(event)
        assert event.result.get_plain_text() == "你好。请坐。"


async def test_builtin_segmentation_receives_the_whole_visible_reply():
    event = Reply(Plain("<think>内部推理</think>第一句。第二句。"))
    async with plugin_with() as plugin:
        plugin.context.get_config = lambda _: {
            "platform_settings": {"segmented_reply": {"enable": True}}
        }
        await plugin.on_decorating_result(event)
        assert event.result.get_plain_text() == "第一句。第二句。"


async def test_reload_after_first_send_delivers_the_remainder_once():
    event = Reply(Plain("第一句。第二句。"))
    async with plugin_with() as plugin:
        await event.send_first(plugin)
        assert event.sent == [[Plain("第一句")]]
    async with plugin_with() as reloaded:
        await reloaded.after_message_sent(event)
        assert event.sent == [[Plain("第一句")], [Plain("第二句")]]
