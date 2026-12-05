from __future__ import annotations

import asyncio
import inspect
import json
import time
import xml.etree.ElementTree as ET
from copy import deepcopy
from functools import wraps
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from astrbot.api.event import (
    AstrMessageEvent,
    MessageChain,
    MessageEventResult,
    ResultContentType,
)
from astrbot.api.message_components import Plain, Record
from astrbot.builtin_stars.builtin_commands.commands.conversation import (
    ConversationCommands,
)
from astrbot.core.pipeline.respond.stage import RespondStage
from astrbot.core.pipeline.result_decorate.stage import ResultDecorateStage
from astrbot.core.platform.astrbot_message import MessageMember
from astrbot.core.platform.message_type import MessageType
from astrbot.core.platform.platform_metadata import PlatformMetadata
from astrbot.core.platform.sources.webchat.webchat_event import (
    WebChatMessageEvent,
    webchat_queue_mgr,
)
from astrbot.core.star.star import StarMetadata, star_map
from astrbot.core.star.star_handler import EventType, star_handlers_registry
from astrbot_plugin_smart_segmentation.main import SmartSegmentationPlugin
from astrbot_plugin_smart_segmentation.settings import SegmentationSettings
from astrbot_plugin_smart_segmentation.streaming.wrapper import stream_realtime_segments

pytestmark = pytest.mark.asyncio
name = "astrbot_plugin_smart_segmentation"


@pytest.fixture(autouse=True)
def restore_streaming_patch(monkeypatch):
    original_process = ResultDecorateStage.process
    patch_attributes = {
        key: value
        for key, value in vars(ResultDecorateStage).items()
        if key.startswith("_smart_segmentation_")
    }

    yield
    monkeypatch.undo()
    ResultDecorateStage.process = original_process
    for key in list(vars(ResultDecorateStage)):
        if key.startswith("_smart_segmentation_"):
            delattr(ResultDecorateStage, key)
    for key, value in patch_attributes.items():
        setattr(ResultDecorateStage, key, value)


class ContextStub:
    def __init__(self, output=None):
        self.output = output
        self.sent = []

    def get_config(self, umo=None):
        return {"agent_runner": {"runner_type": "astrbot"}}

    async def get_locale(self, umo=None):
        return "zh-CN"

    async def get_current_chat_provider_id(self, umo=None):
        return "test-provider" if self.output else ""

    async def llm_generate(self, **_):
        return SimpleNamespace(completion_text=json.dumps(self.output))

    async def send_message(self, session, chain):
        self.sent.append(chain.get_plain_text())
        return True


class MemoryEvent(AstrMessageEvent):
    async def send(self, message):
        self.sent.append(message.get_plain_text())


def event_with(text=None, event_type=MemoryEvent):
    message = SimpleNamespace(
        type=MessageType.FRIEND_MESSAGE,
        self_id="bot",
        sender=MessageMember("1", "User"),
        message=[],
        message_id="review-msg",
        message_str="request",
        group=None,
    )
    event = event_type(
        "request",
        message,
        PlatformMetadata("webchat", "review", "webchat"),
        "review-session",
    )
    event.sent = []
    if text is not None:
        event.set_result(
            MessageEventResult(
                [Plain(text)], result_content_type=ResultContentType.LLM_RESULT
            )
        )
    return event


def plugin_with(context, **config):
    return SmartSegmentationPlugin(context, {"min_length": 1, "delay_max": 0, **config})


def respond_stage():
    stage = RespondStage()
    stage.platform_settings = {}
    stage.enable_seg = False
    stage.config = {}
    return stage


def bind_after(plugin, monkeypatch):
    module_name = type(plugin).__module__
    monkeypatch.setitem(
        star_map,
        module_name,
        StarMetadata(activated=True, name=name, reserved=False),
    )
    (handler,) = star_handlers_registry.get_handlers_by_event_type(
        EventType.OnAfterMessageSentEvent
    )
    monkeypatch.setattr(handler, "handler", plugin.after_message_sent)


async def decorate_with_host(plugin, event, monkeypatch, *, reply_prefix=""):
    from astrbot.core.config.default import DEFAULT_CONFIG

    config = deepcopy(DEFAULT_CONFIG)
    config["platform_settings"]["reply_prefix"] = reply_prefix
    config["platform_settings"]["segmented_reply"]["enable"] = False
    config["provider_tts_settings"]["enable"] = False
    config["t2i"] = False
    monkeypatch.setattr(plugin.context, "get_config", lambda umo=None: config)
    monkeypatch.setattr(
        plugin.context,
        "get_using_tts_provider_async",
        AsyncMock(return_value=None),
        raising=False,
    )
    monkeypatch.setattr(
        plugin.context, "get_using_tts_provider", lambda umo=None: None, raising=False
    )
    (handler,) = star_handlers_registry.get_handlers_by_event_type(
        EventType.OnDecoratingResultEvent
    )
    monkeypatch.setattr(handler, "handler", plugin.on_decorating_result)
    stage = ResultDecorateStage()
    await stage.initialize(
        SimpleNamespace(
            astrbot_config=config,
            plugin_manager=SimpleNamespace(context=plugin.context),
        )
    )
    async for _ in stage.process(event):
        pass


async def drain(plugin):
    await asyncio.gather(*list(plugin._follow_ups._tasks))


async def source(*chunks):
    for chunk in chunks:
        yield MessageChain([Plain(chunk)])


@pytest.mark.parametrize("orphan", [False, True])
@pytest.mark.parametrize("active_send", [False, True])
async def test_weixin_followups_use_the_original_reply_event(
    monkeypatch, orphan, active_send
):
    from astrbot.api.star import Context
    from astrbot.core.platform.sources.weixin_official_account.weixin_offacc_adapter import (
        WeixinOfficialAccountPlatformAdapter,
    )
    from astrbot.core.platform.sources.weixin_official_account.weixin_offacc_event import (
        WeixinOfficialAccountPlatformEvent,
    )
    from astrbot.core.utils.metrics import Metric
    from wechatpy import parse_message

    monkeypatch.setattr(Metric, "upload", AsyncMock())
    adapter = object.__new__(WeixinOfficialAccountPlatformAdapter)
    adapter.config = {"id": "weixin-review"}

    class HostSendingContext(ContextStub):
        send_message = Context.send_message

    context = HostSendingContext()
    context.platform_manager = SimpleNamespace(platform_insts=[adapter])
    plugin = plugin_with(context)
    bind_after(plugin, monkeypatch)
    text = "第一部分。第二部分。第三部分。"
    base = event_with(text)
    response = asyncio.get_running_loop().create_future()
    base.message_obj.raw_message = {
        "active_send_mode": active_send,
        "future": response,
        "message": parse_message(
            "<xml><ToUserName>bot</ToUserName><FromUserName>user</FromUserName>"
            "<CreateTime>1</CreateTime><MsgType>text</MsgType>"
            "<Content>request</Content><MsgId>1</MsgId></xml>"
        ),
    }
    sent = []
    client = SimpleNamespace(
        message=SimpleNamespace(send_text=lambda _user, value: sent.append(value))
    )
    output = {}
    kwargs = {}
    if (
        "message_out"
        in inspect.signature(WeixinOfficialAccountPlatformEvent).parameters
    ):
        kwargs["message_out"] = output
    event = WeixinOfficialAccountPlatformEvent(
        "request",
        base.message_obj,
        adapter.meta(),
        "review-session",
        client,
        **kwargs,
    )
    event.set_result(base.get_result())
    try:
        await plugin.on_decorating_result(event)
        if orphan:
            await event.send(event.get_result())
            for pending in plugin._follow_ups._pending.values():
                pending.expires_at = 0
            plugin._follow_ups.reap_expired()
        else:
            await respond_stage().process(event)
        await drain(plugin)
        if active_send:
            actual = sent
        elif kwargs:
            actual = output["cached_xml"]
        else:
            # 旧宿主的被动回复 Future 只能完成一次，因此保留完整回复。
            assert ET.fromstring(response.result()).findtext("Content") == text
            return
        assert actual == (
            ["第一部分", "第二部分\n第三部分"]
            if orphan
            else ["第一部分", "第二部分", "第三部分"]
        )
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("platform", ["wecom_ai_bot", "weixin_official_account"])
@pytest.mark.parametrize("clean", [False, True])
async def test_single_response_platform_keeps_the_whole_reply(
    monkeypatch, platform, clean
):
    plugin = plugin_with(
        ContextStub(), head_clean_enabled=clean, tail_clean_enabled=clean
    )
    event = event_with("。第一部分。第二部分。")
    event.message_obj.raw_message = {}
    monkeypatch.setattr(event, "get_platform_name", lambda: platform)
    try:
        await plugin.on_decorating_result(event)
        assert event.get_result().get_plain_text() == (
            "第一部分。第二部分" if clean else "。第一部分。第二部分。"
        )
        assert not plugin._follow_ups.pending_id_of(event)
    finally:
        await plugin.terminate()


async def test_host_dedupe_collides_with_rewritten_first_segment(monkeypatch):
    context = ContextStub()
    plugin = plugin_with(context)
    bind_after(plugin, monkeypatch)
    first = "第一部分"
    second = "还要记得带钥匙"
    event = event_with(f"{first}。{second}。")
    event.set_extra("_send_message_to_user_current_session_plain_texts", [first])
    try:
        await plugin.on_decorating_result(event)
        await respond_stage().process(event)
        await drain(plugin)
        assert any(second in reply for reply in event.sent + context.sent)
    finally:
        await plugin.terminate()


async def test_host_dedupe_recognizes_multiple_plain_components(monkeypatch):
    context = ContextStub()
    plugin = plugin_with(context)
    bind_after(plugin, monkeypatch)
    event = event_with()
    event.set_result(
        MessageEventResult(
            [Plain("第一部分"), Plain("第二部分")],
            result_content_type=ResultContentType.LLM_RESULT,
        )
    )
    event.set_extra(
        "_send_message_to_user_current_session_plain_texts", ["第一部分第二部分"]
    )
    try:
        await plugin.on_decorating_result(event)
        await respond_stage().process(event)
        await drain(plugin)
        assert event.sent + context.sent == []
    finally:
        await plugin.terminate()


async def test_host_dedupe_with_reply_prefix_keeps_remainder(monkeypatch):
    context = ContextStub()
    plugin = plugin_with(context)
    bind_after(plugin, monkeypatch)
    event = event_with("第一部分。第二部分。")
    event.set_extra(
        "_send_message_to_user_current_session_plain_texts", ["机器人：第一部分"]
    )
    try:
        await decorate_with_host(plugin, event, monkeypatch, reply_prefix="机器人：")
        await respond_stage().process(event)
        for pending in plugin._follow_ups._pending.values():
            pending.expires_at = 0
        plugin._follow_ups.reap_expired()
        await drain(plugin)
        assert event.sent + context.sent == ["机器人：第二部分"]
    finally:
        await plugin.terminate()


@pytest.mark.parametrize(
    "sent_text", ["第一部分。第二部分。", "机器人：第一部分。第二部分。"]
)
async def test_host_prefix_does_not_repeat_already_delivered_reply(
    monkeypatch, sent_text
):
    context = ContextStub()
    plugin = plugin_with(context)
    bind_after(plugin, monkeypatch)
    event = event_with("第一部分。第二部分。")
    event.set_extra("_send_message_to_user_current_session_plain_texts", [sent_text])
    try:
        plugin.config.update(head_clean_enabled=True, tail_clean_enabled=True)
        with plugin._follow_ups._guard_session(event.unified_msg_origin):
            await decorate_with_host(
                plugin, event, monkeypatch, reply_prefix="机器人："
            )
        await respond_stage().process(event)
        await drain(plugin)
        assert event.sent + context.sent == []
    finally:
        await plugin.terminate()


async def test_first_send_still_running_at_pending_ttl(monkeypatch):
    context = ContextStub()
    plugin = plugin_with(context)
    bind_after(plugin, monkeypatch)
    entered = asyncio.Event()
    release = asyncio.Event()

    class SlowEvent(MemoryEvent):
        async def send(self, message):
            entered.set()
            await release.wait()
            await super().send(message)

    event = event_with("第一部分。第二部分。", SlowEvent)
    try:
        await plugin.on_decorating_result(event)
        job = asyncio.create_task(respond_stage().process(event))
        await asyncio.wait_for(entered.wait(), timeout=2)
        pending_id = plugin._follow_ups.pending_id_of(event)
        pending = plugin._follow_ups._pending[pending_id]
        pending.expires_at = time.monotonic() - 1
        plugin._follow_ups.reap_expired()
        release.set()
        await job
        await drain(plugin)
        assert event.sent == ["第一部分", "第二部分"]
    finally:
        release.set()
        await plugin.terminate()


async def test_first_send_can_finish_after_pre_send_processing_exceeds_ttl(monkeypatch):
    context = ContextStub()
    plugin = plugin_with(context)
    bind_after(plugin, monkeypatch)
    event = event_with("第一部分。第二部分。")
    try:
        await plugin.on_decorating_result(event)
        pending_id = plugin._follow_ups.pending_id_of(event)
        plugin._follow_ups._pending[pending_id].expires_at = time.monotonic() - 1
        plugin._follow_ups.reap_expired()
        await respond_stage().process(event)
        await drain(plugin)
        assert event.sent == ["第一部分", "第二部分"]
    finally:
        await plugin.terminate()


@pytest.mark.parametrize(
    ("after_hook", "expire_before_send"),
    [(True, False), (False, False), (False, True)],
    ids=["scheduled", "pending", "restored-pending"],
)
async def test_host_stop_cancels_followups(monkeypatch, after_hook, expire_before_send):
    registry = pytest.importorskip("astrbot.core.utils.active_event_registry")
    active_event_registry = registry.active_event_registry
    if not hasattr(active_event_registry, "register_background_task"):
        pytest.skip("当前 AstrBot 版本没有后台任务停止接口")
    started = asyncio.Event()

    class BlockingEvent(MemoryEvent):
        async def send(self, message):
            if message.get_plain_text() == "第二部分":
                started.set()
                await asyncio.Event().wait()
            return await super().send(message)

    context = ContextStub()
    plugin = plugin_with(context)
    bind_after(plugin, monkeypatch)
    event = event_with("第一部分。第二部分。", BlockingEvent)
    command = event_with()
    active_event_registry.register(event)
    job = None
    try:
        await plugin.on_decorating_result(event)
        if expire_before_send:
            pending = next(iter(plugin._follow_ups._pending.values()))
            pending.expires_at = time.monotonic() - 1
            plugin._follow_ups.reap_expired()
        if after_hook:
            job = asyncio.create_task(respond_stage().process(event))
            await asyncio.wait_for(started.wait(), timeout=2)
        else:
            await event.send(event.get_result())
            active_event_registry.unregister(event)
        await asyncio.sleep(0)
        await ConversationCommands(context).stop(command)
        for pending in plugin._follow_ups._pending.values():
            pending.expires_at = time.monotonic() - 1
        plugin._follow_ups.reap_expired()
        tasks = list(plugin._follow_ups._tasks)
        await asyncio.gather(*tasks, return_exceptions=True)
        if job is not None:
            await asyncio.gather(job, return_exceptions=True)
        assert event.get_extra("agent_stop_requested") is True
        assert all(task.cancelled() for task in tasks)
        assert event.sent == ["第一部分"]
    finally:
        await plugin.terminate()
        if after_hook:
            active_event_registry.unregister(event)
        if job is not None:
            await asyncio.gather(job, return_exceptions=True)


@pytest.mark.parametrize("unknown_first", [False, True])
@pytest.mark.parametrize("other_succeeded", [False, True])
async def test_tts_mixed_send_outcomes_do_not_repeat_first_segment(
    monkeypatch, unknown_first, other_succeeded
):
    class MixedEvent(MemoryEvent):
        async def send(self, message):
            if message.get_plain_text() == "第二部分":
                return await super().send(message)
            is_voice = isinstance(message.chain[0], Record)
            if is_voice is unknown_first:
                raise TimeoutError("submitted before acknowledgement was lost")
            return None if other_succeeded else False

    context = ContextStub()
    plugin = plugin_with(context)
    bind_after(plugin, monkeypatch)
    event = event_with("第一部分。第二部分。", MixedEvent)
    try:
        await plugin.on_decorating_result(event)
        result = event.get_result()
        first_plain = result.chain[0]
        result.chain.insert(0, Record(file="file:///unused.wav", text=first_plain.text))
        await respond_stage().process(event)
        await drain(plugin)
        assert event.sent == (["第二部分"] if other_succeeded else [])
    finally:
        await plugin.terminate()


async def test_late_first_send_does_not_restore_records_after_terminate():
    plugin = plugin_with(ContextStub())
    event = event_with("第一部分。第二部分。")
    await plugin.on_decorating_result(event)
    await plugin.terminate()
    await event.send(event.get_result())
    assert plugin._follow_ups._pending == {}


async def test_stream_patch_honors_session_plugin_list():
    context = ContextStub()
    plugin = plugin_with(context, streaming_compat_enabled=True, streaming_min_chars=1)
    event = event_with()
    event.plugins_name = []
    original_stream = source("First! Second!")
    event.set_result(
        MessageEventResult(
            result_content_type=ResultContentType.STREAMING_RESULT,
            async_stream=original_stream,
        )
    )
    try:
        async for _ in ResultDecorateStage().process(event):
            pass
        output = [
            item.get_plain_text() async for item in event.get_result().async_stream
        ]
        assert output == ["First! Second!"]
    finally:
        await plugin.terminate()


async def test_wrapped_patch_is_not_owned_by_plugin(monkeypatch):
    stage_type = ResultDecorateStage
    host_process = stage_type.process
    plugin = plugin_with(ContextStub(), streaming_compat_enabled=True)
    plugin_process = stage_type.process

    @wraps(plugin_process)
    async def foreign(*args, **kwargs):
        async for item in plugin_process(*args, **kwargs):
            yield item
        yield "foreign"

    monkeypatch.setattr(stage_type, "process", foreign)
    await plugin.terminate()
    current = stage_type.process
    stage_type.process = host_process
    assert current is foreign


async def test_validated_model_segmentation_keeps_url_whole(monkeypatch):
    url = "https://example.com/guide"
    text = f"访问 {url}。请确认。"
    context = ContextStub(["访问 https://example.com/", "guide。请确认。"])
    plugin = plugin_with(context)
    bind_after(plugin, monkeypatch)
    event = event_with(text)
    try:
        await plugin.on_decorating_result(event)
        await respond_stage().process(event)
        await drain(plugin)
        output = event.sent + context.sent
        assert any(url in reply for reply in output)
    finally:
        await plugin.terminate()


async def test_webchat_hard_length_cut_keeps_word_separator(monkeypatch):
    from astrbot.core.utils.metrics import Metric

    # 宿主后台统计会在测试事件循环关闭后继续写数据库。
    monkeypatch.setattr(Metric, "upload", AsyncMock())
    event = event_with(event_type=WebChatMessageEvent)
    text = "one two three four five six seven eight"
    settings = SegmentationSettings(streaming_min_chars=10, streaming_max_chars=20)
    request_id = event.message_obj.message_id
    queue = webchat_queue_mgr.get_or_create_back_queue(request_id)
    try:
        await event.send_streaming(stream_realtime_segments(source(text), settings))
        payloads = [queue.get_nowait() for _ in range(queue.qsize())]
        complete = [
            payload["data"] for payload in payloads if payload["type"] == "complete"
        ]
        assert complete == [text]
    finally:
        webchat_queue_mgr.remove_back_queue(request_id)


async def test_long_split_does_not_send_format_only_first_chunk(monkeypatch):
    context = ContextStub()
    plugin = plugin_with(context)
    bind_after(plugin, monkeypatch)
    event = event_with("\u200b" * 1500 + "可见正文")
    try:
        await plugin.on_decorating_result(event)
        await respond_stage().process(event)
        await drain(plugin)
        got_visible = [
            bool(reply.strip("\u200b")) for reply in event.sent + context.sent
        ]
        assert all(got_visible)
    finally:
        await plugin.terminate()


async def test_stream_cleaning_does_not_treat_word_after_whitespace_as_url():
    text = "https://example.com/a separate,"
    settings = SegmentationSettings(
        tail_clean_enabled=True, streaming_min_chars=3, streaming_max_chars=21
    )
    output = [
        item.get_plain_text()
        async for item in stream_realtime_segments(source(text), settings)
    ]
    assert "".join(output) == "https://example.com/a separate"


async def test_previously_blocked_old_patch_does_not_take_back_superseded_slot(
    monkeypatch,
):
    stage_type = ResultDecorateStage
    host_process = stage_type.process
    old = plugin_with(ContextStub(), streaming_compat_enabled=True)
    fresh = None
    try:

        async def foreign(*args):
            if False:
                yield

        monkeypatch.setattr(stage_type, "process", foreign)
        old._streaming.sync(old._get_settings())
        stage_type.process = host_process
        fresh = plugin_with(ContextStub(), streaming_compat_enabled=True)
        await fresh.terminate()
        assert stage_type.process is host_process
        old._streaming.sync(old._get_settings())
        assert stage_type.process is host_process
    finally:
        if fresh is not None and not fresh._stopping:
            await fresh.terminate()
        await old.terminate()
        stage_type.process = host_process
