"""Pending follow-up segment dispatch after the first message is sent."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Coroutine
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from uuid import uuid4
from weakref import WeakValueDictionary

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageChain
from astrbot.api.message_components import At, Plain, Record, Reply

from .bounds import PENDING_FOLLOW_UP_TTL_SECONDS, SHUTDOWN_TIMEOUT_SECONDS
from .errors import brief_exception, is_caller_cancelled
from .segmentation import calculate_send_delay, split_oversized_segments
from .settings import SegmentationSettings

try:
    from astrbot.core.utils.active_event_registry import active_event_registry
except ImportError:
    active_event_registry = None

_PENDING_EXTRA_KEY = "smart_segmentation_pending_id"
_PENDING_RECORD_EXTRA_KEY = "smart_segmentation_pending_record"
_APPLIED_EXTRA_KEY = "smart_segmentation_applied_result"
_FIRST_SEND_DISPATCHER_EXTRA_KEY = "smart_segmentation_first_send_dispatcher"
_FIRST_PLAIN_ATTR = "_smart_segmentation_first_plain"
# 宿主与其他插件读取此列表，确认当前事件已发往当前会话的文本。
SENT_TEXTS_EXTRA_KEY = "_send_message_to_user_current_session_plain_texts"


@dataclass(slots=True)
class PendingFollowUp:
    session: str
    segments: tuple[str, ...]
    delay_base: float
    delay_per_char: float
    delay_max: float
    expires_at: float
    event: AstrMessageEvent
    prefix: tuple[Any, ...] = ()
    first_send_delivered: bool = False
    first_send_failed: bool = False
    first_send_unknown: bool = False
    first_send_in_progress: bool = False
    handoff: asyncio.Event | None = None
    owner: Any = None


class FollowUpDispatcher:
    def __init__(
        self,
        *,
        is_enabled: Callable[[], bool],
    ) -> None:
        self._is_enabled = is_enabled
        self._pending: dict[str, PendingFollowUp] = {}
        self._tasks: set[asyncio.Task[Any]] = set()
        self._pending_waiters: set[asyncio.Task[bool]] = set()
        # 在途任务持有锁；最后一个任务结束后会话锁自动释放。
        self._session_locks: WeakValueDictionary[str, asyncio.Lock] = (
            WeakValueDictionary()
        )
        self._guards: set[str] = set()
        self._stopping = False
        # 旧宿主没有后台任务注册接口，保留原来的插件内任务管理。
        self._register_background_task = getattr(
            active_event_registry, "register_background_task", None
        )

    def mark_stopping(self) -> None:
        self._stopping = True

    async def shutdown(self) -> None:
        self._stopping = True
        to_cancel = [
            task for task in self._tasks | self._pending_waiters if not task.done()
        ]
        for task in to_cancel:
            task.cancel()
        if to_cancel:
            # 平台适配器可能吞掉取消，等待必须有上限，否则 terminate 无法完成。
            _, pending = await asyncio.wait(
                to_cancel,
                timeout=SHUTDOWN_TIMEOUT_SECONDS,
            )
            if pending:
                logger.warning(
                    "智能分段补发任务未在关停窗口内退出: %s 个",
                    len(pending),
                )
        self._tasks.clear()
        self._pending_waiters.clear()
        self._session_locks.clear()
        self._pending.clear()
        self._guards.clear()

    def is_session_guarded(self, session: str) -> bool:
        return session in self._guards

    # --- event bookkeeping (de-dupe + pending handoff) ---

    def mark_pending(self, event: Any, pending_id: str, result: Any) -> None:
        event.set_extra(_PENDING_EXTRA_KEY, pending_id)
        event.set_extra(_PENDING_RECORD_EXTRA_KEY, self._pending[pending_id])
        # 保存对象，避免同一事件后续回复复用 id() 后被误判为已处理。
        event.set_extra(_APPLIED_EXTRA_KEY, result)
        # 宿主随后会原地加回复前缀，再将此文本复制到 TTS Record.text。
        setattr(
            result,
            _FIRST_PLAIN_ATTR,
            next(
                component for component in result.chain if isinstance(component, Plain)
            ),
        )

    def track_first_send(self, event: Any) -> None:
        dispatcher = event.get_extra(_FIRST_SEND_DISPATCHER_EXTRA_KEY, None)
        event.set_extra(_FIRST_SEND_DISPATCHER_EXTRA_KEY, self)
        if dispatcher is not None:
            return
        original_send = event.send

        async def tracked_send(message: Any) -> Any:
            dispatcher = event.get_extra(_FIRST_SEND_DISPATCHER_EXTRA_KEY)
            pending_id = dispatcher.pending_id_of(event)
            # TTS/转图可能耗时超过 TTL；首段真正开始发送时重新接续尚未发送的记录。
            record = event.get_extra(_PENDING_RECORD_EXTRA_KEY)
            if (
                not dispatcher._stopping
                and pending_id not in dispatcher._pending
                and record is not None
                and not (record.first_send_delivered or record.first_send_failed)
            ):
                dispatcher._hold_pending(pending_id, record)
            first_message = bool(pending_id) and dispatcher._is_first_segment_message(
                event, message
            )
            pending = dispatcher._pending.get(pending_id) if first_message else None
            target = pending if pending is not None else (record if first_message else None)
            if target is not None:
                target.first_send_in_progress = True
            try:
                result = await original_send(message)
            except (Exception, asyncio.CancelledError):
                if target is not None:
                    # TTS 与文字可能分别发送；一次未知结果不能被另一次明确失败覆盖。
                    target.first_send_unknown = True
                    target.first_send_failed = False
                raise
            finally:
                if target is not None:
                    target.first_send_in_progress = False
            if target is not None:
                if result is False:
                    target.first_send_failed = not target.first_send_unknown
                else:
                    target.first_send_delivered = True
            return result

        event.send = tracked_send

    def _is_first_segment_message(self, event: Any, message: Any) -> bool:
        if not isinstance(message, MessageChain):
            return False
        applied = event.get_extra(_APPLIED_EXTRA_KEY, None)
        if event.get_result() is not applied:
            return False
        if message is applied:
            return True
        first_plain = getattr(applied, _FIRST_PLAIN_ATTR, None)
        if first_plain is None:
            return False
        # Record 会从原链抽走（4.16 没有 text）；Image/Node 仍共享组件身份。
        return any(
            (
                not isinstance(component, (At, Reply))
                and any(component is source for source in applied.chain)
            )
            or (
                isinstance(component, Record)
                and getattr(component, "text", first_plain.text) == first_plain.text
            )
            for component in message.chain
        )

    def is_first_segment_send(self, event: Any, pending_id: str, message: Any) -> bool:
        return pending_id in self._pending and self._is_first_segment_message(
            event, message
        )

    def is_result_applied(self, event: Any, result: Any) -> bool:
        marker = event.get_extra(_APPLIED_EXTRA_KEY, None)
        return marker is not None and marker is result

    def adopt_pending(self, event: Any) -> bool:
        """热重载后接管旧实例的补发记录，包括首段已发出但交接钩子未跑的情况。"""
        pending_id = self.pending_id_of(event)
        record = event.get_extra(_PENDING_RECORD_EXTRA_KEY, None)
        if (
            not pending_id
            or pending_id in self._pending
            or record is None
            or getattr(record, "event", None) is not event
        ):
            return False
        previous = event.get_extra(_FIRST_SEND_DISPATCHER_EXTRA_KEY, None)
        if isinstance(previous, FollowUpDispatcher) and previous is not self:
            # 旧实例可能没有执行 terminate；交接后不能让它的回收任务再补发。
            previous.discard(pending_id)
        self._hold_pending(pending_id, record)
        event.set_extra(_FIRST_SEND_DISPATCHER_EXTRA_KEY, self)
        return True

    def pending_id_of(self, event: Any) -> str:
        return event.get_extra(_PENDING_EXTRA_KEY, "")

    def clear_extras(self, event: Any) -> None:
        event.set_extra(_PENDING_EXTRA_KEY, "")
        event.set_extra(_PENDING_RECORD_EXTRA_KEY, None)
        event.set_extra(_APPLIED_EXTRA_KEY, "")
        # 保留包装标记；同一事件复用包装，热重载时只更新 dispatcher 归属。

    def register(
        self,
        *,
        event: AstrMessageEvent,
        segments: list[str],
        settings: SegmentationSettings,
        prefix: tuple[Any, ...] = (),
    ) -> str:
        self.reap_expired()
        pending_id = uuid4().hex
        pending = PendingFollowUp(
            session=event.unified_msg_origin,
            segments=tuple(segments),
            delay_base=settings.delay_base,
            delay_per_char=settings.delay_per_char,
            delay_max=settings.delay_max,
            expires_at=time.monotonic() + PENDING_FOLLOW_UP_TTL_SECONDS,
            event=event,
            prefix=prefix,
        )
        self._hold_pending(pending_id, pending)
        return pending_id

    def _hold_pending(self, pending_id: str, pending: PendingFollowUp) -> None:
        pending.owner = self
        self._pending[pending_id] = pending
        if self._register_background_task is not None:
            # 前台结束但交接钩子缺失时，宿主仍需能找到并停止这轮待补发内容。
            pending.handoff = asyncio.Event()
            waiter = asyncio.create_task(pending.handoff.wait())
            self._pending_waiters.add(waiter)
            waiter.add_done_callback(self._pending_waiters.discard)
            self._register_background_task(pending.event, waiter)

    def pop(self, pending_id: str) -> PendingFollowUp | None:
        # 先取再清理：被显式认领的 pending 即使刚过 TTL 也要交付。
        pending = self.discard(pending_id)
        self.reap_expired()
        return pending

    def discard(self, pending_id: str) -> PendingFollowUp | None:
        pending = self._pending.pop(pending_id, None)
        if pending is not None and pending.handoff is not None:
            pending.handoff.set()
        return pending

    def schedule(
        self, pending: PendingFollowUp, *, start_index: int = 1
    ) -> asyncio.Task[None] | None:
        if self._stopping:
            return None
        return self._track(
            lambda: self._run(pending, start_index=start_index),
            pending.session,
            pending.event,
        )

    def _track(
        self,
        send: Callable[[], Coroutine[Any, Any, None]],
        session: str,
        event: AstrMessageEvent,
    ) -> asyncio.Task[None]:
        """同会话串行发送；取消排队任务不影响其他轮次。"""
        lock = self._session_locks.setdefault(session, asyncio.Lock())

        async def send_serially() -> None:
            async with lock:
                await send()

        task = asyncio.create_task(send_serially())

        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        if self._register_background_task is not None:
            self._register_background_task(event, task)
        return task

    def reap_expired(self) -> None:
        """交接钩子缺失时回收记录；首段已送达则续发，明确失败则恢复整轮。"""
        if not self._pending:
            return
        now = time.monotonic()
        expired = [
            (key, item)
            for key, item in self._pending.items()
            if item.expires_at <= now and not item.first_send_in_progress
        ]
        for key, item in expired:
            self.discard(key)
            self._deliver_orphan(item)

    def flush_stale(self, pending_id: str) -> asyncio.Task[None] | None:
        """同一事件进入下一轮时，按首段送达状态处理旧记录。"""
        pending = self.discard(pending_id)
        if pending is not None:
            return self._deliver_orphan(pending)
        return None

    def _deliver_orphan(
        self,
        pending: PendingFollowUp,
    ) -> asyncio.Task[None] | None:
        if self._stopping or not (
            pending.first_send_delivered or pending.first_send_failed
        ):
            return None
        start_index = 1 if pending.first_send_delivered else 0
        logger.warning(
            "智能分段:上一轮 %s 段未及时发出，已合并补发剩余内容",
            len(pending.segments) - start_index,
        )
        # 已由过期回收接手的记录不再留给迟到的发送后钩子认领。
        self.clear_extras(pending.event)
        # 与正常补发共用会话锁，保持发送顺序。
        return self._track(
            lambda: self._run_orphan(pending, start_index=start_index),
            pending.session,
            pending.event,
        )

    async def _run_orphan(
        self,
        pending: PendingFollowUp,
        *,
        start_index: int = 1,
    ) -> None:
        with self._guard_session(pending.session):
            await self._send_merged_remainder(pending, start_index)

    @contextmanager
    def _guard_session(self, session: str):
        # 同会话的发送已由 _track 串行化，守卫不会重入。
        self._guards.add(session)
        try:
            yield
        finally:
            self._guards.discard(session)

    async def _run(
        self,
        pending: PendingFollowUp,
        *,
        start_index: int = 0,
    ) -> None:
        index = start_index
        with self._guard_session(pending.session):
            try:
                for index, segment in enumerate(
                    pending.segments[start_index:],
                    start=start_index,
                ):
                    if (
                        self._stopping
                        or pending.owner is not self
                        or not self._is_enabled()
                    ):
                        return
                    delay = calculate_send_delay(
                        segment,
                        pending.delay_base,
                        pending.delay_per_char,
                        pending.delay_max,
                    )
                    if delay > 0:
                        await asyncio.sleep(delay)
                    if (
                        self._stopping
                        or pending.owner is not self
                        or not self._is_enabled()
                    ):
                        return
                    sent = await self._send_segment(
                        pending,
                        segment,
                        prefix=pending.prefix if start_index == 0 and index == 0 else (),
                    )
                    if is_caller_cancelled():
                        # 平台适配器可能吞掉 CancelledError 后正常返回，/stop 仍必须生效。
                        raise asyncio.CancelledError
                    if not sent:
                        logger.warning(
                            "智能分段补发被拒绝，剩余 %s 段未发送",
                            len(pending.segments) - index,
                        )
                        return
            except asyncio.CancelledError:
                if is_caller_cancelled():
                    logger.debug(
                        "智能分段后台补发任务被取消（预期路径）",
                    )
                    raise
                # 平台取消可能发生在提交之后：当前段不重发，其余段继续补发。
                logger.warning(
                    "智能分段补发被平台取消，当前段发送状态未知，后续 %s 段将合并补发",
                    len(pending.segments) - index - 1,
                )
                await self._send_merged_remainder(pending, index + 1)
            except Exception as exc:
                # 发送抛错时提交状态未知，合并补发只包含后续段。
                logger.error(
                    "智能分段后台补发任务异常，当前段发送状态未知，后续 %s 段将合并补发，错误: %s",
                    len(pending.segments) - index - 1,
                    brief_exception(exc),
                )
                await self._send_merged_remainder(pending, index + 1)

    async def _send_segment(
        self,
        pending: PendingFollowUp,
        segment: str,
        *,
        prefix: tuple[Any, ...] = (),
    ) -> bool:
        chain = MessageChain([*prefix, Plain(segment)])
        # 原事件保留被动回复所需的消息上下文；部分平台只支持这条发送通道。
        sent = await pending.event.send(chain)
        if sent is False:
            return False
        pending.event.set_extra(
            SENT_TEXTS_EXTRA_KEY,
            [*pending.event.get_extra(SENT_TEXTS_EXTRA_KEY, []), segment],
        )
        return True

    async def _send_merged_remainder(
        self,
        pending: PendingFollowUp,
        index: int,
    ) -> None:
        """把 start_index 之后尚未送出的段合并后补发。"""
        remainder = "\n".join(
            segment for segment in pending.segments[index:] if segment.strip()
        )
        if not remainder:
            return
        for chunk_index, segment in enumerate(split_oversized_segments([remainder])):
            if (
                self._stopping
                or pending.owner is not self
                or not self._is_enabled()
            ):
                return
            try:
                prefix = pending.prefix if index == 0 and chunk_index == 0 else ()
                if not await self._send_segment(pending, segment, prefix=prefix):
                    logger.warning("智能分段剩余内容合并补发被拒绝")
                    return
                if is_caller_cancelled():
                    raise asyncio.CancelledError
            except asyncio.CancelledError:
                if is_caller_cancelled():
                    raise
                logger.warning(
                    "智能分段剩余内容合并补发再次被平台取消，当前片段发送状态未知，继续后续片段"
                )
            except Exception as exc:
                logger.error(
                    "智能分段剩余内容合并补发失败，当前片段发送状态未知，继续后续片段，错误: %s",
                    brief_exception(exc),
                )
