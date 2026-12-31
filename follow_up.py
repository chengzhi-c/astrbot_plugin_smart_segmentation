"""Pending follow-up segment dispatch after the first message is sent."""

from __future__ import annotations

import asyncio
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from copy import copy
from dataclasses import dataclass, field, fields
from itertools import accumulate
from typing import Any
from uuid import uuid4
from weakref import WeakValueDictionary

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageChain
from astrbot.api.message_components import At, Json, Plain, Record, Reply

from .bounds import (
    MAX_SEGMENT_CHARS,
    PENDING_FOLLOW_UP_TTL_SECONDS,
    SHUTDOWN_TIMEOUT_SECONDS,
)
from .errors import brief_exception, is_caller_cancelled
from .segmentation import (
    _part_cleaner,
    calculate_send_delay,
    has_visible_text,
    split_and_clean_segments,
)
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
_DISCORD_LIMIT_ATTR = "_smart_segmentation_discord_limit"
_WEBCHAT_TASK_ATTR = "_smart_segmentation_webchat_task"
# 宿主与其他插件读取此列表，确认当前事件已发往当前会话的文本。
SENT_TEXTS_EXTRA_KEY = "_send_message_to_user_current_session_plain_texts"


class _FollowUpText(str):
    # 宿主按字符串查重。热重载会更换类对象，靠标记识别旧实例补发的文本。
    __slots__ = ()
    _smart_segmentation_follow_up = True


class _SentTexts(list[str]):
    # clear_extra 会把整个附加数据写入日志，宿主去重仍需要原文列表。
    def __repr__(self) -> str:
        return f"<{len(self)} sent texts>"


def _sent_texts(event: AstrMessageEvent) -> list[str] | tuple[str, ...]:
    texts = event.get_extra(SENT_TEXTS_EXTRA_KEY)
    return texts if isinstance(texts, (list, tuple)) else ()


def _tool_texts(texts: Sequence[str]) -> list[str]:
    return [
        str(text or "").strip()
        for text in texts
        if not getattr(text, "_smart_segmentation_follow_up", False)
    ]


def begin_reply(event: AstrMessageEvent) -> Counter[str]:
    # RespondStage 按列表查重，新回复只继承工具送达记录，包括同文的次数。
    texts = _sent_texts(event)
    tools = _tool_texts(texts)
    if len(tools) < len(texts):
        event.set_extra(SENT_TEXTS_EXTRA_KEY, _SentTexts(tools))
    return Counter(tools)


def sent_text_counts(event: AstrMessageEvent) -> Counter[str]:
    return Counter(_tool_texts(_sent_texts(event)))


def host_skips_text(event: AstrMessageEvent, text: str) -> bool:
    # RespondStage 只查最终文本是否在原列表中，不按次数或等价文本匹配。
    sent = event.get_extra(SENT_TEXTS_EXTRA_KEY)
    return isinstance(sent, list) and text.strip() in sent


def delivery_keys(text: str, reply_prefix: str) -> tuple[str, ...]:
    if reply_prefix:
        return text.strip(), (reply_prefix + text).strip()
    return (text.strip(),)


def _consume(sent: Counter[str], text: str, prefix: str) -> bool:
    for key in delivery_keys(text, prefix):
        if sent[key] > 0:
            sent[key] -= 1
            if not sent[key]:
                del sent[key]
            return True
    return False


@dataclass(slots=True)
class Delivery:
    reply_prefix: str = ""
    reply_texts: tuple[str, ...] = ()
    originals: dict[int, tuple[str, int]] = field(default_factory=dict)
    skipped: tuple[str, ...] = ()
    uncapped: list[str] | None = None
    clean: Callable[[str], str] = str
    partial: dict[int, list[tuple[int, int]]] = field(default_factory=dict)

    def includes_reply(self, sent: Counter[str], prefix: str) -> bool:
        return any(
            key in sent
            for text in self.reply_texts
            for key in delivery_keys(text, prefix)
        )

    def _source_parts(
        self, segments: Sequence[str]
    ) -> dict[int, list[tuple[int, int]]]:
        """只展开封顶合并的段，代码块内部的换行仍属于同一段。"""
        if len(self.reply_texts) < 2:
            return {}
        source = self.reply_texts[1]
        bounds = _source_bounds(segments, source, self.originals, self.clean)
        parts = {i: [span] for i, span in bounds.items()}
        if bounds and self.uncapped:
            raw = list(_source_bounds(self.uncapped, source, {}, self.clean).values())
            starts = {a: i for i, (a, _) in enumerate(raw)}
            ends = {b: i + 1 for i, (_, b) in enumerate(raw)}
            for i, (begin, stop) in bounds.items():
                first = starts.get(begin)
                last = ends.get(stop, 0)
                if first is not None and last > first + 1:
                    parts[i] = raw[first:last]
        return parts

    def text(self, i: int, default: str) -> str:
        parts = self.partial.get(i)
        if not parts:
            return default
        source = self.reply_texts[1]
        return self.clean("\n".join(source[begin:stop] for begin, stop in parts))

    def delivered_prefix(
        self,
        segments: Sequence[str],
        sent: Counter[str],
        prefix: str,
        *,
        records: Sequence[str] = (),
        host_index: int | None = None,
    ) -> int:
        if not sent and host_index is None:
            return 0
        remaining = _unsent_indices(
            self, segments, sent, prefix, records=records, host_index=host_index
        )
        return next(remaining, len(segments))


def _source_bounds(
    segments: Sequence[str],
    source: str,
    originals: dict[int, tuple[str, int]],
    clean: Callable[[str], str],
) -> dict[int, tuple[int, int]]:
    """按原文定位分段和强制分片，保留原有段间空白。"""
    bounds = {}
    index = offset = 0
    while index < len(segments):
        text, end = originals.get(index, (segments[index], index + 1))
        begin = None
        for line in text.split("\n"):
            if not line:
                continue
            pos = source.find(line, offset)
            # 清理后为空的独立行已从待发段中移除，按同一规则核对原文间隙。
            if pos < 0 or any(
                has_visible_text(clean(part.strip()))
                for part in source[offset:pos].splitlines()
            ):
                return {}
            if begin is None:
                begin = pos
            offset = pos + len(line)
        if begin is None:
            return {}
        # 旧版会剥去段尾句号，补回未归入下段的那一枚。
        if source.startswith("。", offset) and (
            end == len(segments)
            or not originals.get(end, (segments[end], end + 1))[0].startswith("。")
        ):
            offset += 1
        stop = offset
        for i in range(end - 1, index, -1):
            pos = source.rfind(segments[i], begin, stop)
            if pos < 0:
                break
            bounds[i] = (pos, stop)
            stop = pos
        bounds[index] = (begin, stop)
        index = end
    return bounds


def _ordered_coverage(
    source: str,
    ordered: list[str],
    active: dict[int, int],
    complete: Callable[[int, int], bool],
    clean: Callable[[str], str],
) -> set[int]:
    """按送达顺序匹配互不重叠的完整段，重复文本取最早可用位置。"""
    covered = set()
    cursor = count = 0
    for begin in sorted(active):
        if begin >= cursor:
            if count == len(ordered):
                break
            text = ordered[count]
            end = begin + len(text)
            if not source.startswith(text, begin) or not complete(begin, end):
                # 合发按原文匹配，单段还可按清理后的文本匹配。
                end = active[begin]
                if clean(source[begin:end]).strip() != text:
                    continue
            cursor = end
            count += 1
        covered.add(begin)
    return covered if count == len(ordered) else set()


def _unsent_indices(
    delivery: Delivery,
    segments: Sequence[str],
    sent: Counter[str],
    prefix: str,
    pending: Iterable[int] | None = None,
    *,
    records: Sequence[str] = (),
    host_index: int | None = None,
    spans: dict[int, list[tuple[int, int]]] | None = None,
) -> Iterator[int]:
    """交接时核对整轮，补发期间只扣除仍在队列中的文本。"""
    previous = delivery.partial if pending is not None else {}
    indices = range(len(segments)) if pending is None else pending
    eligible = (i for i in indices if i != host_index and previous.get(i) != [])
    source = delivery.reply_texts[1] if len(delivery.reply_texts) > 1 else ""
    ordered = _tool_texts(records) if source and sent else []
    if ordered and Counter(ordered) == sent:
        # 工具进度也会记入送达列表。带回复前缀或合并换行的整段仍交给后续匹配。
        ordered = [
            text
            for text in ordered
            if text in source
            or (prefix and text.removeprefix(prefix.lstrip()) in source)
            or any(text in delivery_keys(part, prefix) for part in segments)
            or any(
                text in delivery_keys(raw, prefix)
                for raw, _ in delivery.originals.values()
            )
        ]
        if not ordered:
            sent.clear()
    else:
        ordered = []
    if not sent:
        yield from eligible
        return
    wanted = set(eligible)
    if spans is None:
        spans = delivery._source_parts(segments)
    ends = {stop: i + 1 for i, parts in spans.items() for _, stop in parts}
    active = {
        begin: stop for i in wanted for begin, stop in previous.get(i, spans.get(i, ()))
    }

    if pending is None:
        # 首段若只发了合并段的余句，工具发过的原句仍要参与本轮匹配。
        if host_index is not None and (host_sent := delivery.partial.get(host_index)):
            active.update(set(spans[host_index]).difference(host_sent))
        # 全量重算会重新扣除工具记录，只有增量补发沿用上次的匹配。
        delivery.partial.clear()

    # 合发跨过已送达的原句时，优先留给后面仍完整待发的同文。
    gaps = ends.keys() - active.values()

    def complete(begin: int, end: int) -> bool:
        return end in ends and not any(begin < gap <= end for gap in gaps)

    if spans and len(ordered) > 1:
        delivered = _ordered_coverage(source, ordered, active, complete, delivery.clean)
        if delivered:
            # 单段的送达顺序也能定位重复句。交接只读取首个待发段，先记下后文的位置。
            sent.clear()
            for i in wanted:
                parts = previous.get(i, spans.get(i, ()))
                remaining = [part for part in parts if part[0] not in delivered]
                if len(remaining) < len(parts):
                    delivery.partial[i] = remaining
            yield from (i for i in sorted(wanted) if delivery.partial.get(i) != [])
            return

        # 合发覆盖已发首段时，仍可从原文开头整块核对。
        if 0 not in wanted:
            block = "".join(ordered)
            start = 0 if source.startswith(block) else spans[0][-1][1]
            stop = start + len(block)
            if (
                source.startswith(block, start)
                and sum(start < end <= stop for end in ends) > len(ordered)
                and all(start + end in ends for end in accumulate(map(len, ordered)))
            ):
                sent.clear()
                sent[block] = 1

    lengths = {len(text) for text in sent}
    if prefix:
        stripped = prefix.lstrip()
        lengths.update(len(text.removeprefix(stripped)) for text in sent)
    sizes = sorted(lengths, reverse=True)

    def matches(begin: int) -> Iterator[tuple[int, str]]:
        for size in sizes:
            bound = begin + size
            if bound <= matched or bound not in ends:
                continue
            text = source[begin:bound]
            if any(key in sent for key in delivery_keys(text, prefix)):
                yield bound, text

    def has_later_match(text: str, start: int) -> bool:
        needed = sum(sent[key] for key in set(delivery_keys(text, prefix)))
        for pos in active:
            if (
                pos >= start
                and source.startswith(text, pos)
                and complete(pos, pos + len(text))
            ):
                needed -= 1
                if not needed:
                    return True
        return False

    def competes(begin: int, bound: int, text: str) -> bool:
        # 重复合发能留到后面时，优先保留只能在此处匹配的记录。
        return len(sent) > 1 and any(
            other != text
            and has_later_match(text, end)
            and not has_later_match(other, bound)
            for pos in active
            if begin <= pos < bound
            for end, other in matches(pos)
        )

    matched = 0
    skip_until = 0
    for i, segment in enumerate(segments):
        if i < skip_until:
            continue
        if not sent and i >= ends.get(matched, 0):
            if i in wanted:
                yield i
            continue
        parts = spans.get(i)
        if parts:
            remaining = []
            for begin, stop in parts:
                covered = begin < matched or begin not in active
                for bound, text in matches(begin):
                    if covered or not complete(begin, bound):
                        start = max(begin, matched)
                        if not any(start <= pos < bound for pos in active):
                            continue
                        if has_later_match(text, start):
                            continue
                    elif bound > stop and competes(begin, bound, text):
                        continue
                    _consume(sent, text, prefix)
                    matched = bound
                    break
                else:
                    if covered:
                        continue
                    if len(parts) > 1 and _consume(
                        sent, delivery.clean(source[begin:stop]), prefix
                    ):
                        continue
                    remaining.append((begin, stop))
            if not remaining:
                continue
            if len(remaining) < len(parts):
                delivery.partial[i] = remaining
                # 交接只取首个待发段，记下同一条合发覆盖的后文。
                for j in range(i + 1, ends.get(matched, 0)):
                    later = previous.get(j, spans.get(j, ()))
                    delivery.partial[j] = [span for span in later if span[0] >= matched]
                if not sent or not _consume(sent, delivery.text(i, segment), prefix):
                    yield i
                continue
        if i not in wanted:
            continue
        original = delivery.originals.get(i)
        if original:
            raw, end = original
            if _consume(sent, raw, prefix) or (
                end > i + 1 and _consume(sent, "".join(segments[i:end]), prefix)
            ):
                skip_until = end
                continue
        if not _consume(sent, segment, prefix):
            yield i


@dataclass(slots=True, repr=False)
class PendingFollowUp:
    session: str
    segments: tuple[str, ...]
    settings: SegmentationSettings
    expires_at: float
    event: AstrMessageEvent
    applied: Any = None
    prefix: tuple[Any, ...] = ()
    delivery: Delivery = field(default_factory=Delivery)
    first_send_delivered: bool = False
    first_text_delivered: bool = False
    first_send_failed: bool = False
    first_send_unknown: bool = False
    first_send_in_progress: bool = False
    handoff: asyncio.Event | None = None
    owner: Any = None


def _applied_result(event: AstrMessageEvent):
    record = event.get_extra(_PENDING_RECORD_EXTRA_KEY)
    # 热重载前的事件可能把首段单独保存在附加数据中。
    return getattr(record, "applied", None) or event.get_extra(_APPLIED_EXTRA_KEY)


def _retry_chunks(
    pending: PendingFollowUp, text: str, start: int
) -> Iterator[tuple[int, str]]:
    # 去重按原段定位，清理后的长度不能用来推进原文切点。
    if not start and len(text) <= MAX_SEGMENT_CHARS:
        yield len(text), text
        return
    settings = pending.settings
    clean = _part_cleaner(
        text,
        head_clean_marks=settings.active_head_marks,
        tail_clean_marks=settings.active_tail_marks,
        strip_trailing_period=not settings.tail_clean_enabled,
    )
    if start:
        clean(0, start)
    for chunk in split_and_clean_segments([text[start:]]):
        end = start + len(chunk)
        yield end, clean(start, end)
        start = end


def _reply_header(message: MessageChain) -> tuple[At | Reply, ...]:
    return tuple(part for part in message.chain if isinstance(part, (At, Reply)))


def _is_host_reasoning(event: AstrMessageEvent, part: Any) -> bool:
    content = str(event.get_extra("_llm_reasoning_content") or "")
    if not content or event.get_extra("enable_reasoning") is False:
        return False
    if isinstance(part, Plain) and part.text.lstrip().startswith("🤔"):
        # 标题随宿主语言变化，核对分隔线前的完整正文。
        body, _, divider = part.text.partition(": ")[2].rpartition("\n\n")
        return body == content and set(divider.rstrip("\n")) == {"─"}
    return (
        isinstance(part, Json)
        and part.data.get("type") == "lark_collapsible_panel_reasoning"
        and part.data.get("content") == content
    )


def _delivered_prefix(
    pending: PendingFollowUp, sent: Counter[str], *, handoff: bool = False
) -> int:
    """宿主装饰期间工具仍可送达全文或连续开头，命中去重时发送和交接钩子都会跳过。"""
    event = pending.event
    if not sent or event.get_extra(_PENDING_RECORD_EXTRA_KEY) is not pending:
        return 0
    applied = pending.applied
    first = getattr(applied, _FIRST_PLAIN_ATTR, None)
    if first is None:
        return 0
    segments = pending.segments
    delivery = pending.delivery
    offset = len(delivery.skipped)
    head = delivery.text(offset, segments[0])
    if not first.text.endswith(head):
        return 0
    # 单语音模式下宿主会抽走 Record。首段确认送达后，允许原链为空或只剩消息头。
    header = applied.chain
    if header and header[-1] is first:
        header = header[:-1]
    elif not (handoff and pending.first_send_delivered):
        return 0
    if header:
        extra = [c for c in header if not isinstance(c, (At, Reply))]
        if extra and (len(extra) != 1 or not _is_host_reasoning(event, extra[0])):
            return 0
    decoration = first.text.removesuffix(head)
    reply_prefix = decoration or delivery.reply_prefix
    current = event.get_result()
    if current is not None and current is not applied:
        # 复用事件时，新结果同样命中的文本不能用来认领上一轮。
        text = current.get_plain_text()
        if text.strip() in delivery_keys(head, reply_prefix):
            return 0
        for key in delivery_keys(text, reply_prefix):
            sent.pop(key, None)
    if delivery.includes_reply(sent, reply_prefix):
        return len(segments)
    # 工具送达的开头仍要扣次数。宿主亲自发出的首段文字让同文记录留给后续段。
    host_text = handoff and getattr(pending, "first_text_delivered", False)
    all_segments = delivery.skipped + segments
    delivered = delivery.delivered_prefix(
        all_segments,
        sent,
        reply_prefix,
        records=_sent_texts(event),
        host_index=offset if host_text else None,
    )
    if delivered < offset and not host_text:
        # 新到的合发记录可能把同文匹配移到后面，恢复先前跳过的待发句。
        delivery.skipped = all_segments[:delivered]
        pending.segments = all_segments[delivered:]
        offset = delivered
    if delivered == offset:
        first.text = decoration + delivery.text(offset, pending.segments[0])
    return max(0, delivered - offset)


class FollowUpDispatcher:
    def __init__(
        self,
        *,
        is_enabled: Callable[[], bool],
    ) -> None:
        self._is_enabled = is_enabled
        self._pending: dict[str, PendingFollowUp] = {}
        self._tasks: set[asyncio.Task[Any]] = set()
        # 在途任务持有锁；最后一个任务结束后会话锁自动释放。
        self._session_locks: WeakValueDictionary[str, asyncio.Lock] = (
            WeakValueDictionary()
        )
        self._stopping = False
        # 旧宿主没有后台任务注册接口，保留原来的插件内任务管理。
        self._register_background_task = getattr(
            active_event_registry, "register_background_task", None
        )

    def mark_stopping(self) -> None:
        self._stopping = True

    async def shutdown(self) -> None:
        self._stopping = True
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            # 平台适配器可能吞掉取消，等待必须有上限，否则 terminate 无法完成。
            _, pending = await asyncio.wait(
                self._tasks, timeout=SHUTDOWN_TIMEOUT_SECONDS
            )
            if pending:
                logger.warning(
                    "智能分段补发任务未在关停窗口内退出: %s 个",
                    len(pending),
                )
        self._tasks.clear()
        self._session_locks.clear()
        self._pending.clear()

    def mark_pending(self, event: Any, pending_id: str, result: Any) -> None:
        event.set_extra(_PENDING_EXTRA_KEY, pending_id)
        pending = self._pending[pending_id]
        pending.applied = result
        event.set_extra(_PENDING_RECORD_EXTRA_KEY, pending)
        # 换链后末尾是唯一的 Plain，宿主会原地加前缀，再按需转成语音。
        setattr(result, _FIRST_PLAIN_ATTR, result.chain[-1])

    def track_first_send(self, event: Any, *, discord_limit: int | None = None) -> None:
        if discord_limit is not None:
            setattr(event.get_result(), _DISCORD_LIMIT_ATTR, discord_limit)
        if getattr(event, "_smart_segmentation_tracked", False):
            return
        original_send = event.send

        async def send_decorated(message: Any) -> Any:
            result = event.get_result()
            limit = getattr(result, _DISCORD_LIMIT_ATTR, None)
            if limit is not None and isinstance(message, MessageChain):
                texts = [c for c in message.chain if isinstance(c, Plain)]
                if (
                    len(texts) > 1
                    and sum(len(c.text) for c in texts) > limit
                    and any(c is texts[0] for c in result.chain)
                ):
                    # 宿主把思考栏放在正文前，保留正文的回复前缀和 @。
                    derive = getattr(message, "derive", MessageChain)
                    for part in split_and_clean_segments([texts[0].text]):
                        sent = await original_send(derive([Plain(part)]))
                        if sent is False or is_caller_cancelled():
                            return sent
                    message = derive([c for c in message.chain if c is not texts[0]])
            return await original_send(message)

        async def tracked_send(message: Any) -> Any:
            if message is None:
                # 调度器以 send(None) 结束 WebChat 请求，网页只接收结束前的内容。
                await FollowUpDispatcher.finish_pending(event)
            pending = event.get_extra(_PENDING_RECORD_EXTRA_KEY)
            if pending is None or not pending.owner._is_first_segment_message(
                event, message
            ):
                return await send_decorated(message)

            dispatcher = pending.owner
            # 双输出时宿主先抽走 Record 单发，此时原结果只剩文字。
            has_text = any(isinstance(part, Plain) for part in message.chain)
            if has_text and _delivered_prefix(pending, sent_text_counts(event)):
                return

            pending_id = dispatcher.pending_id_of(event)
            # TTS/转图可能耗时超过 TTL；首段真正开始发送时重新接续尚未发送的记录。
            if (
                not dispatcher._stopping
                and pending_id not in dispatcher._pending
                and not (pending.first_send_delivered or pending.first_send_failed)
            ):
                dispatcher._hold_pending(pending_id, pending)

            pending.first_send_in_progress = True
            try:
                result = await send_decorated(message)
            except (Exception, asyncio.CancelledError):
                # TTS 与文字可能分别发送；一次未知结果不能被另一次明确失败覆盖。
                pending.first_send_unknown = True
                pending.first_send_failed = False
                raise
            finally:
                pending.first_send_in_progress = False
                if is_caller_cancelled():
                    pending.owner.discard(pending_id)
                    if event.get_extra(_PENDING_RECORD_EXTRA_KEY) is pending:
                        pending.owner.clear_extras(event)
                    raise asyncio.CancelledError
            if result is not False:
                pending.first_send_delivered = True
                if has_text:
                    pending.first_text_delivered = True
                pending.first_send_failed = False
            elif not (pending.first_send_delivered or pending.first_send_unknown):
                pending.first_send_failed = True
                # 宿主可能在装饰时添加引用和 @，单发语音时保留原有前缀。
                pending.prefix = _reply_header(message) or pending.prefix
            return result

        event.send = tracked_send

        original_clear = event.clear_result

        def tracked_clear_result() -> None:
            # 宿主去重后直接清空结果。此时仍能区分原首段和下一轮的同文结果。
            pending = event.get_extra(_PENDING_RECORD_EXTRA_KEY)
            if pending is not None and not pending.owner._stopping:
                dispatcher = pending.owner
                pending_id = dispatcher.pending_id_of(event)
                if is_caller_cancelled() or not dispatcher.is_result_applied(
                    event, event.get_result()
                ):
                    dispatcher.discard(pending_id)
                    dispatcher.clear_extras(event)
                elif not pending.first_send_in_progress:
                    dispatcher.flush_stale(pending_id, expired=pending)
            original_clear()

        event.clear_result = tracked_clear_result
        event._smart_segmentation_tracked = True

    def _is_first_segment_message(self, event: Any, message: Any) -> bool:
        if not isinstance(message, MessageChain):
            return False
        applied = _applied_result(event)
        if event.get_result() is not applied:
            return False
        first_plain = getattr(applied, _FIRST_PLAIN_ATTR, None)
        if first_plain is None:
            return False
        # Record 会从原链抽走（4.16 没有 text）；Image/Node 仍共享组件身份。
        return any(
            (
                not isinstance(component, (At, Reply, Plain))
                and any(component is source for source in applied.chain)
            )
            or component is first_plain
            or (
                isinstance(component, Record)
                and getattr(component, "text", first_plain.text) == first_plain.text
            )
            for component in message.chain
        )

    def is_result_applied(self, event: Any, result: Any) -> bool:
        marker = _applied_result(event)
        return marker is not None and marker is result

    def adopt_pending(self, event: Any) -> bool:
        """热重载后接管旧实例的补发记录，包括首段已发出但交接钩子未跑的情况。"""
        pending_id = self.pending_id_of(event)
        record = event.get_extra(_PENDING_RECORD_EXTRA_KEY)
        if (
            not pending_id
            or pending_id in self._pending
            or getattr(record, "event", None) is not event
        ):
            return False

        # 旧版记录只带部分字段，缺项沿用当前数据类的默认值。
        def carried(cls: type, old: Any) -> dict[str, Any]:
            return {
                f.name: getattr(old, f.name)
                for f in fields(cls)
                if hasattr(old, f.name)
            }

        tracker = event.get_extra(_FIRST_SEND_DISPATCHER_EXTRA_KEY)
        previous = getattr(record, "owner", tracker)
        delivery = Delivery(**carried(Delivery, getattr(record, "delivery", None)))
        if not delivery.reply_texts and (reply := getattr(record, "reply_text", "")):
            delivery.reply_texts = (reply,)
        if not hasattr(record, "applied"):
            data = carried(PendingFollowUp, record)
            if "settings" not in data:
                data["settings"] = SegmentationSettings(
                    delay_base=record.delay_base,
                    delay_per_char=record.delay_per_char,
                    delay_max=record.delay_max,
                )
            record = PendingFollowUp(
                **data, applied=event.get_extra(_APPLIED_EXTRA_KEY)
            )
            event.set_extra(_PENDING_RECORD_EXTRA_KEY, record)
        # 保留正在发送首段的旧包装持有的记录。
        record.delivery = delivery
        if previous is not None and previous is not self:
            # 旧实例可能没有执行 terminate；交接后不能让它的回收任务再补发。
            previous.discard(pending_id)
        self._hold_pending(pending_id, record)
        if tracker is not None:
            # 旧包装仍从事件读取原结果。由当前包装统一跟踪首段，并在 WebChat 结束前等完补发。
            event.set_extra(_APPLIED_EXTRA_KEY, None)
            if not tracker._stopping:
                # 同一旧实例的其他事件仍可能在发送。
                tracker = copy(tracker)
                tracker.mark_stopping()
                event.set_extra(_FIRST_SEND_DISPATCHER_EXTRA_KEY, tracker)
            self.track_first_send(event)
        return True

    def pending_id_of(self, event: Any) -> str:
        return event.get_extra(_PENDING_EXTRA_KEY, "")

    def clear_extras(self, event: Any) -> None:
        event.set_extra(_PENDING_EXTRA_KEY, "")
        event.set_extra(_PENDING_RECORD_EXTRA_KEY, None)
        event.set_extra(_APPLIED_EXTRA_KEY, None)

    def register(
        self,
        *,
        event: AstrMessageEvent,
        segments: list[str],
        settings: SegmentationSettings,
        prefix: tuple[Any, ...] = (),
        delivery: Delivery | None = None,
    ) -> str:
        self.reap_expired()
        pending_id = uuid4().hex
        pending = PendingFollowUp(
            session=event.unified_msg_origin,
            segments=tuple(segments),
            settings=settings,
            expires_at=time.monotonic() + PENDING_FOLLOW_UP_TTL_SECONDS,
            event=event,
            prefix=prefix,
            delivery=delivery or Delivery(),
        )
        self._hold_pending(pending_id, pending)
        return pending_id

    def _hold_pending(self, pending_id: str, pending: PendingFollowUp) -> None:
        pending.owner = self
        self._pending[pending_id] = pending
        if self._register_background_task is not None:
            # 前台结束但交接钩子缺失时，宿主仍需能找到并停止这轮待补发内容。
            pending.handoff = asyncio.Event()
            self._track(pending.event, asyncio.create_task(pending.handoff.wait()))

    def _track(self, event: AstrMessageEvent, task: asyncio.Task[Any]) -> None:
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        if self._register_background_task is not None:
            self._register_background_task(event, task)

    def discard(self, pending_id: str) -> PendingFollowUp | None:
        pending = self._pending.pop(pending_id, None)
        if pending is not None and pending.handoff is not None:
            pending.handoff.set()
        return pending

    def dispatch(
        self,
        pending_id: str,
        *,
        stale: bool = False,
        expired: PendingFollowUp | None = None,
    ) -> asyncio.Task[None] | None:
        pending = self.discard(pending_id) or expired
        if pending is None or self._stopping:
            return None
        if not stale:
            # 显式交接的这一轮即便刚过期也按正常节奏发送。
            self.reap_expired()

        event = pending.event
        applied = pending.applied
        texts = _sent_texts(event)
        available = Counter(_tool_texts(texts))
        seen = len(texts)
        delivered = pending.first_send_delivered
        start = _delivered_prefix(pending, available, handoff=True) or int(delivered)
        # 宿主按同文跳过首段时，工具记录可能按送达顺序匹配到后文，首段仍需补发。
        skipped = not delivered and (
            start > 0
            or (
                applied is not None
                and event.get_result() is applied
                and host_skips_text(event, applied.get_plain_text())
            )
        )
        self.clear_extras(event)
        if (
            (applied and applied.is_stopped())
            or (pending.first_send_unknown and not delivered)
            or not (delivered or skipped or pending.first_send_failed)
            or start == len(pending.segments)
        ):
            return None

        merge = stale and not skipped
        first = getattr(applied, _FIRST_PLAIN_ATTR, None)
        retry_text = None
        if not delivered and first is not None:
            pending.prefix = pending.prefix or _reply_header(applied)
            retry_text = first.text

        lock = self._session_locks.setdefault(pending.session, asyncio.Lock())

        async def send_serially() -> None:
            async with lock:
                await self._run(
                    pending, start, seen, available, merge=merge, retry_text=retry_text
                )

        task = asyncio.create_task(send_serially())
        self._track(event, task)
        if stale and event.get_platform_name() == "webchat":
            setattr(event, _WEBCHAT_TASK_ATTR, task)
        return task

    def reap_expired(self) -> None:
        """交接钩子缺失时回收记录；首段已送达则续发，明确失败则恢复整轮。"""
        now = time.monotonic()
        for key in list(self._pending):
            pending = self._pending[key]
            if pending.expires_at > now or pending.first_send_in_progress:
                continue
            event = pending.event
            applied = pending.applied
            if (
                not (pending.first_send_delivered or pending.first_send_failed)
                and applied
                and event.get_result() is applied
                and not host_skips_text(event, applied.get_plain_text())
            ):
                # 只有原文或去前缀后匹配时，宿主仍会尝试发送。保留事件上的交接记录。
                self.discard(key)
            else:
                self.flush_stale(key)

    @staticmethod
    async def finish_pending(event: AstrMessageEvent) -> None:
        pending = event.get_extra(_PENDING_RECORD_EXTRA_KEY)
        if pending is not None:
            owner = pending.owner
            owner.flush_stale(owner.pending_id_of(event), expired=pending)
        # clear_result 可能已在另一个插件实例上启动这次请求的补发。
        task = getattr(event, _WEBCHAT_TASK_ATTR, None)
        if task is not None:
            delattr(event, _WEBCHAT_TASK_ATTR)
            await asyncio.wait([task])

    def flush_stale(
        self, pending_id: str, *, expired: PendingFollowUp | None = None
    ) -> asyncio.Task[None] | None:
        # 热重载前的 clear_result 包装仍通过此入口交接。
        return self.dispatch(pending_id, stale=True, expired=expired)

    def _can_send(self, pending: PendingFollowUp) -> bool:
        applied = pending.applied
        return (
            not self._stopping
            and pending.owner is self
            and self._is_enabled()
            and not pending.event.is_stopped()
            and not (applied and applied.is_stopped())
        )

    async def _run(
        self,
        pending: PendingFollowUp,
        start_index: int,
        seen: int,
        available: Counter[str],
        *,
        merge: bool,
        retry_text: str | None,
    ) -> None:
        settings = pending.settings
        delivery = pending.delivery
        prefix = delivery.reply_prefix
        segments = delivery.skipped + pending.segments
        offset = len(delivery.skipped)
        issued = {offset} if pending.first_send_delivered else set()
        partial = delivery.partial
        spans = delivery._source_parts(segments) if available else None

        def text(i: int) -> str:
            return delivery.text(i, segments[i])

        def unsent(
            indices: Iterable[int], sent: Counter[str], records: Sequence[str] = ()
        ) -> deque[int]:
            if sent and delivery.includes_reply(sent, prefix):
                return deque()
            remaining = _unsent_indices(
                delivery, segments, sent, prefix, indices, records=records, spans=spans
            )
            return deque(remaining)

        retry_prefix = retry_text.removesuffix(text(offset)) if retry_text else ""
        queue = unsent(range(offset + start_index, len(segments)), available)
        chunks: deque[tuple[int, str]] = deque()
        consumed = 0
        # 工具抢先送达首段时，消息头交给第一条实际补发的正文。
        first = not pending.first_send_delivered
        while queue and self._can_send(pending):
            head = text(queue[0])
            if not merge and not consumed:
                delay = calculate_send_delay(
                    head,
                    settings.delay_base,
                    settings.delay_per_char,
                    settings.delay_max,
                )
                if delay > 0:
                    await asyncio.sleep(delay)
                    if not self._can_send(pending):
                        return

            texts = _sent_texts(pending.event)
            records = texts[seen:]
            seen = len(texts)
            if added := _tool_texts(records):
                if spans is None:
                    spans = delivery._source_parts(segments)
                # 先移除完整发出的段和合段中的整句，再让新记录匹配剩余的同文。
                while consumed >= len(head):
                    queue.popleft()
                    if not queue:
                        return
                    consumed = max(0, consumed - len(head) - 1)
                    head = text(queue[0])
                index = queue[0]
                parts = partial.get(index, spans.get(index, ()))
                while len(parts) > 1 and consumed >= parts[0][1] - parts[0][0]:
                    begin, stop = parts[0]
                    consumed = max(0, consumed - (stop - begin) - 1)
                    parts = partial[index] = parts[1:]

                # 待发区有工具跳过的句子时，后到的合发记录能确定同文单句的位置。
                start = max(issued, default=-1) + 1
                if (
                    not consumed
                    and not merge
                    and (len(queue) < len(segments) - start or partial)
                ):
                    partial.clear()
                    candidates = (i for i in range(len(segments)) if i not in issued)
                    queue = unsent(candidates, Counter(_tool_texts(texts)), texts)
                    while queue and queue[0] < start:
                        queue.popleft()
                else:
                    queue = unsent(queue, Counter(added), records)
                chunks.clear()
                if not queue or queue[0] != index:
                    consumed = 0
                    continue
                head = text(index)
                if consumed and parts and partial.get(index, parts)[0] != parts[0]:
                    consumed = 0

            if not chunks:
                body = "\n".join(map(text, queue)) if merge else head
                lead = retry_prefix if first else ""
                # 前缀占用发送额度，工具去重时的进度只计算正文。
                chunks.extend(
                    (end - len(lead), part)
                    for end, part in _retry_chunks(pending, lead + body, consumed)
                )

            end, chunk = chunks.popleft()
            sent = True
            if has_visible_text(chunk):
                sent = await self._send_segment(pending, chunk, first=first)
                first = False
                if sent is False:
                    return

            consumed = end
            if not chunks:
                if merge:
                    return
                issued.add(queue.popleft())
                consumed = 0
            if sent is None and not merge:
                merge = True
                chunks.clear()

    async def _send_segment(
        self,
        pending: PendingFollowUp,
        segment: str,
        *,
        first: bool,
    ) -> bool | None:
        """返回确认送达、明确拒绝或状态未知（None）。"""
        prefix = pending.prefix if first else ()
        # 与宿主首段一样继承 Markdown 等消息属性，旧版没有 derive。
        derive = getattr(pending.applied, "derive", MessageChain)
        chain = derive([*prefix, Plain(segment)])
        try:
            sent = await pending.event.send(chain)
        except (Exception, asyncio.CancelledError) as exc:
            if is_caller_cancelled():
                raise asyncio.CancelledError from None
            logger.warning("智能分段补发状态未知，错误类型 %s", brief_exception(exc))
            return None

        # 适配器可能吞掉调用方的取消并正常返回。
        if is_caller_cancelled():
            raise asyncio.CancelledError
        if sent is False:
            logger.warning("智能分段补发被平台拒绝，停止本轮发送")
            return False
        # 旧余段可能在下一轮装饰后才送达，避免把它写入新结果的去重列表。
        current = pending.event.get_result()
        if current is not None and current is not pending.applied:
            return True
        texts = _sent_texts(pending.event)
        if not isinstance(texts, _SentTexts):
            texts = _SentTexts(texts)
            pending.event.set_extra(SENT_TEXTS_EXTRA_KEY, texts)
        texts.append(_FollowUpText(segment.strip()))
        return True
