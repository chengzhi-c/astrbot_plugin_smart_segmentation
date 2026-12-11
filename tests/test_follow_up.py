from __future__ import annotations

import asyncio

import pytest
from astrbot_plugin_smart_segmentation.follow_up import FollowUpDispatcher
from astrbot_plugin_smart_segmentation.settings import SegmentationSettings

FAST_SETTINGS = SegmentationSettings(delay_base=0, delay_per_char=0, delay_max=0)

class FakeEvent:
    def __init__(self, session="s1") -> None:
        self.unified_msg_origin = session
        self.sent: list[tuple[str, str]] = []
        self.extra: dict = {}

    def get_extra(self, key, default=None):
        return self.extra.get(key, default)

    def set_extra(self, key, value):
        self.extra[key] = value

    async def send(self, chain):
        self.sent.append((self.unified_msg_origin, chain.get_plain_text()))

@pytest.mark.asyncio
async def test_follow_up_does_not_repeat_unknown_segment() -> None:
    class SubmittedThenFailedEvent(FakeEvent):
        fail_once = True

        async def send(self, chain):
            await super().send(chain)
            if self.fail_once:
                self.fail_once = False
                raise TimeoutError("adapter submitted before response timed out")

    event = SubmittedThenFailedEvent("test:GroupMessage:42")
    dispatcher = FollowUpDispatcher(is_enabled=lambda: True)
    settings = FAST_SETTINGS
    pending_id = dispatcher.register(
        event=event,
        segments=["二", "三", "四"],
        settings=settings,
    )
    pending = dispatcher.pop(pending_id)
    assert pending is not None
    await dispatcher._run(pending)
    assert event.sent == [
        ("test:GroupMessage:42", "二"),
        ("test:GroupMessage:42", "三\n四"),
    ]

@pytest.mark.asyncio
async def test_same_session_bursts_are_serialized() -> None:
    """同会话两轮补发必须串行：第三方 agent runner 没有会话锁，两个 burst
    并发起飞会把消息顺序打乱。"""
    order: list[str] = []

    class SlowEvent(FakeEvent):
        async def send(self, chain):
            order.append("".join(getattr(c, "text", "") for c in chain.chain))
            await asyncio.sleep(0)  # 让出事件循环，暴露交错
            return True

    event = SlowEvent()
    dispatcher = FollowUpDispatcher(is_enabled=lambda: True)
    settings = FAST_SETTINGS
    first = dispatcher.pop(
        dispatcher.register(
            event=event,
            segments=["首段1", "a1", "a2"],
            settings=settings,
        )
    )
    second = dispatcher.pop(
        dispatcher.register(
            event=event,
            segments=["首段2", "b1", "b2"],
            settings=settings,
        )
    )
    assert first is not None and second is not None
    dispatcher.schedule(first)
    dispatcher.schedule(second)
    await asyncio.gather(*list(dispatcher._tasks))
    assert order == ["a1", "a2", "b1", "b2"]
