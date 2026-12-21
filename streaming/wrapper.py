"""Realtime stream wrapper helpers (pure boundary + async generator)."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import AsyncGenerator, Sequence
from typing import Any

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageChain, MessageEventResult
from astrbot.api.message_components import At, Plain, Reply

from ..bounds import PLUGIN_NAME
from ..errors import brief_exception
from ..segmentation import (
    _FENCE_RE,
    _INLINE_CODE_OPEN_TAIL_RE,
    _TABLE_RE,
    STRONG_BOUNDARY_MARKS,
    WEAK_BOUNDARY_MARKS,
    _mark_entries,
    _protected_tail_prefix,
    _shift_boundary_off_grapheme,
    _tail_mark_start,
    _ThinkingFilter,
    _url_spans,
    clean_segment_head,
    clean_segment_tail,
    has_visible_text,
    mask_uncuttable_spans,
)
from ..settings import SegmentationSettings

STREAMING_WRAPPED_KEY = "smart_segmentation_streaming_wrapped"
STREAMING_SEGMENT_CHAIN_TYPE = "smart_segmentation_stream_segment"
_BREAK_SEGMENT_PLATFORMS = frozenset(
    {"telegram", "qq_official", "qq_official_webhook", "lark"}
)
_NUMERIC_TAIL_MARKS = ".,:："
_INVISIBLE_CATEGORIES = frozenset({"Cf", "Mn", "Me"})
_CLOSING_BOUNDARY_MARKS = "”’」』）】》〉〕］｝)]}"


def _content_length(text: str) -> int:
    return sum(
        1
        for char in text.strip()
        if char not in "\r\n"
        and unicodedata.category(char) not in _INVISIBLE_CATEGORIES
    )

# At / Reply 自身没有正文：单独成条就是一条只有 @ 或只有引用、没有内容的消息。
_DECORATION_COMPONENTS = (At, Reply)


def find_stream_boundary(
    text: str,
    *,
    min_chars: int,
    max_chars: int,
) -> int | None:
    min_chars = max(1, min_chars)
    max_chars = max(min_chars, max_chars)

    # 只在 [min_chars-1, max_chars) 窗口内定位边界：合格边界的起点必落在窗口内，
    # 不必每次都对剩余全文扫描（大 chunk 下那是 O(N^2/min_chars)，阻塞事件循环）。
    window_end = min(max_chars, len(text))
    # 多看一个围栏标记，避免 max_chars 恰落在闭围栏里时误判；不扫描全文。
    scan_end = min(len(text), max_chars + len("```"))
    head = text[:scan_end]
    # 等长遮罩保留原文索引；未闭合单元也遮到窗口末尾。规则与本地分段同源，
    # 否则同一段文本在两条路径上会切出不同边界。
    spans = mask_uncuttable_spans(head, open_tails=True)
    # 行首的 ~ 可能还在组成围栏，收齐前不能当作句尾波浪号发送。
    pending_fence = re.search(r"(?:^|\n) {0,3}(~{1,2})$", head)
    if pending_fence:
        spans.append(pending_fence.span(1))
    masked = list(head)
    for start, end in spans:
        masked[start:end] = '"' * (end - start)
    window = "".join(masked[:window_end])

    # 换行受 min/max 约束：不足 min_chars 会碎，超过 max_chars 等太久。第一个
    # 换行不满足时继续看后面的换行——否则"短首行 + 按行列举"这类常见回复形状
    # 会完全失去实时分段，全文憋到流结束才发出。
    # 边界取换行 run 的末尾（含换行符本身）：平台把各段 Plain 无分隔符拼接，
    # 丢边界换行会把 markdown 列表/分步说明黏成一行。
    search_from = min_chars - 1
    while (newline_at := window.find("\n", search_from, window_end)) != -1:
        # 命中位置必在某个换行 run 内（run 可能从窗口前开始）；run 末尾超过
        # max_chars 时，后续 run 的末尾只会更大，即不存在合格换行边界。
        run_end = newline_at + 1
        run_limit = min(len(text), max_chars + 1)
        while run_end < run_limit and text[run_end] == "\n":
            run_end += 1
        if run_end > max_chars:
            break
        # 长换行 run 不能把原始长度垫过闸门，否则会产出只有两三个内容字符的
        # 碎消息。纯不可见前缀仍按旧规则切成独立片段，再由 pop 丢弃。
        prefix = text[:run_end]
        if _content_length(prefix) >= min_chars or (
            not has_visible_text(prefix) and len(prefix.strip()) >= min_chars
        ):
            return run_end
        search_from = run_end

    for index in range(min_chars - 1, window_end):
        # 强句读符同样受 max_chars 约束：只查下界会让超长句子整段穿过，
        # 且分段结果随 provider 的 chunk 大小漂移（同一文本切法不同）。
        # min_chars 按内容字符计：段首空白不能把长度垫过闸门。
        if window[index] in STRONG_BOUNDARY_MARKS:
            boundary = _shift_boundary_off_grapheme(text, index + 1)
            if boundary:
                while (
                    boundary < max_chars
                    and boundary < len(text)
                    and text[boundary] in _CLOSING_BOUNDARY_MARKS
                ):
                    boundary += 1
                if _content_length(text[:boundary]) >= min_chars:
                    return boundary

    if len(text) >= max_chars:
        split_at = max(window.rfind(mark) for mark in WEAK_BOUNDARY_MARKS)
        # 内容长度达标时 split_at 必然 >= min_chars-1，只需判内容
        boundary = _shift_boundary_off_grapheme(text, split_at + 1)
        if boundary and _content_length(text[:boundary]) >= min_chars:
            return boundary
        for start, end in spans:
            if start < max_chars <= end and _content_length(text[:start]) >= min_chars:
                return start
        if pending_fence and len(text) == len(head):
            return None
        # shortcut: 单元本身超长或其前缀不足 min 时仍在 max 硬切；宁可降级渲染，
        # 也不为等待 URL 结束/闭围栏而无限缓冲，且边界始终为正，保证 pop 前进。
        shifted = _shift_boundary_off_grapheme(text, max_chars)
        # 单个字形簇占满窗口时仍须推进，避免无限缓冲。
        return shifted or max_chars

    return None


def pop_stream_segments(
    buffer: str,
    *,
    min_chars: int,
    max_chars: int,
) -> tuple[list[str], str]:
    # 块边界可能把 "\r\n" 截成两块：末尾孤立的 "\r" 留到下一次调用再归一化，
    # 就地转成 "\n" 会让 "abc\r" + "\ndef" 多出一个空行，切法随 chunk 大小漂移。
    # flush 路径没有"下一次"，由 _make_flush_chain 归一化。
    raw = buffer
    dangling_cr = raw.endswith("\r")
    if dangling_cr:
        raw = raw[:-1]
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    segments: list[str] = []

    while text:
        boundary = find_stream_boundary(
            text,
            min_chars=min_chars,
            max_chars=max_chars,
        )
        if boundary is None:
            break
        # 平台会无分隔符拼接各段，边界空白也是单词分隔符和缩进。
        segment, text = text[:boundary], text[boundary:]
        if has_visible_text(segment):
            segments.append(segment)

    return segments, text + ("\r" if dangling_cr else "")


def make_stream_segment_chain(
    text: str,
    prefix: Sequence[Any] = (),
) -> MessageChain:
    return MessageChain([*prefix, Plain(text)], type=STREAMING_SEGMENT_CHAIN_TYPE)


def _make_flush_chain(
    buffer: str,
    prefix: Sequence[Any] = (),
) -> MessageChain | None:
    """辅助：从 buffer 构造一条消息链，空 buffer 返回 None。

    只剥尾部空格/制表符：换行符与行首缩进都是内容（平台无分隔符拼接各段）。
    """
    # 只去尾部空格：剩下的这段可能从行首开始，行首缩进是内容（代码块、嵌套列表）
    text = buffer.replace("\r\n", "\n").replace("\r", "\n").rstrip(" \t")
    return make_stream_segment_chain(text, prefix) if has_visible_text(text) else None


def _compact_protected_context(context: str) -> str:
    """Keep only the suffix shapes needed to recognize continued atoms."""
    if "\n" in context and (fence := _FENCE_RE.match(context)):
        current_line = context.rsplit("\n", 1)[-1]
        marker = re.escape(fence.group("fence")[0])
        if not re.fullmatch(rf" {{0,3}}(?:{marker}+[ \t]*\r?)?", current_line):
            current_line = "x"
        return fence.group("fence") + "\n" + current_line
    if not any(char in context for char in "`["):
        url_spans = _url_spans(context)
        if len(url_spans) == 1 and url_spans[0] == (0, len(context)):
            # Preserve unmatched opening parentheses so later closers stay part of the URL.
            open_balance = context.count("(") - context.count(")")
            return context.split("://", 1)[0] + "://x" + "(" * max(0, open_balance)
    if inline := _INLINE_CODE_OPEN_TAIL_RE.fullmatch(context):
        ticks = inline.group("fence")
        body = context[len(ticks) :]
        return ticks + "x" + body[len(body.rstrip("`")) :]
    if _TABLE_RE.match(context) and ("\n" in context or len(context) > 32):
        last_line = context.rsplit("\n", 1)[-1]
        marker = "|x|" if last_line.rstrip().endswith("|") else "|x"
        return ("|x|\n" + marker) if "\n" in context else marker
    return context


def _advance_protected_context(context: str, text: str) -> tuple[bool, str]:
    """Return whether ``text`` starts inside an open atom and the next suffix."""
    combined = context + text
    boundary = len(context)
    spans = mask_uncuttable_spans(combined, open_tails=True)
    starts_inside = any(start < boundary < end for start, end in spans)
    suffix = (
        combined[spans[-1][0] :]
        if spans and spans[-1][1] == len(combined)
        else ""
    )
    return starts_inside, _compact_protected_context(suffix)


async def stream_realtime_segments(
    stream: AsyncGenerator[MessageChain, None],
    settings: SegmentationSettings,
) -> AsyncGenerator[MessageChain, None]:
    buffer = ""
    tail_context = ""
    head_context = ""
    decorations: list[Any] = []
    thinking_filter = _ThinkingFilter()

    def take_decorations() -> list[Any]:
        carried = list(decorations)
        decorations.clear()
        return carried

    def clean_tail(
        text: str, *, final: bool = False, next_text: str | None = None
    ) -> str:
        nonlocal tail_context
        combined = tail_context + text
        spans = mask_uncuttable_spans(combined, open_tails=True)
        protected_prefix = max(
            0,
            _protected_tail_prefix(combined, spans, settings.tail_clean_marks)
            - len(tail_context),
        )
        # 长代码或 URL 被强制截断后，下一段仍属于同一受保护单元。
        tail_context = (
            combined[spans[-1][0] :] if spans and spans[-1][1] == len(combined) else ""
        )
        # 已发送内容只保留后续边界识别需要的部分，避免长行被逐段重复扫描。
        tail_context = _compact_protected_context(tail_context)
        # 数字后的标点只有在后继仍是数字时才是小数/千分位/时间的一部分。
        if (
            not final
            and len(text) >= 2
            and text[-2].isdigit()
            and text[-1] in _NUMERIC_TAIL_MARKS
            and (not next_text or next_text[0].isdigit())
        ):
            return text
        # 长度硬切处的点号可能是小数点，只清理自然断句和最终收尾。
        if final or (
            text
            and (
                text[-1] in STRONG_BOUNDARY_MARKS + WEAK_BOUNDARY_MARKS + "\n"
                or _tail_mark_start(
                    text, len(text), _mark_entries(settings.tail_clean_marks)
                )
                != len(text)
            )
        ):
            return clean_segment_tail(
                text, settings.tail_clean_marks, protected_prefix=protected_prefix
            )
        return text

    def flush() -> MessageChain | None:
        nonlocal buffer, tail_context, head_context
        pending, buffer = buffer, ""
        if settings.head_clean_enabled:
            starts_inside, _ = _advance_protected_context(head_context, pending)
            if not starts_inside:
                pending = clean_segment_head(pending, settings.head_clean_marks)
        if settings.tail_clean_enabled:
            pending = clean_tail(pending, final=True)
        tail_context = ""
        head_context = ""
        if not has_visible_text(pending):
            return None
        return _make_flush_chain(pending, take_decorations())

    def add_text(text: str) -> list[str]:
        nonlocal buffer, head_context
        if not text:
            return []
        buffer += text
        segments, buffer = pop_stream_segments(
            buffer,
            min_chars=settings.streaming_min_chars,
            max_chars=settings.streaming_max_chars,
        )
        if (
            segments
            and not buffer
            and len(segments[-1]) == settings.streaming_max_chars
        ):
            # 刚好到上限时，下一块仍可能接组合符、肤色或 ZWJ；等后继再确认切点。
            buffer = segments.pop()
        if segments and not buffer and segments[-1].endswith("\n"):
            # 换行 run 可能跨块继续到达，等后继确认段尾换行数量。
            buffer = segments.pop()
        if (
            settings.tail_clean_enabled
            and segments
            and not buffer
            and _tail_mark_start(
                segments[-1],
                len(segments[-1]),
                _mark_entries(settings.tail_clean_marks),
            )
            != len(segments[-1])
        ):
            # 块尾符号需要下一块或 EOF 才能区分数字延续、闭合引号与真正收尾。
            buffer = segments.pop()
        protected_heads: list[bool] = []
        if settings.head_clean_enabled:
            for segment in segments:
                starts_inside, head_context = _advance_protected_context(
                    head_context, segment
                )
                protected_heads.append(starts_inside)
            segments = [
                segment
                if protected_heads[index]
                else clean_segment_head(segment, settings.head_clean_marks)
                for index, segment in enumerate(segments)
            ]
        if settings.tail_clean_enabled:
            segments = [
                clean_tail(
                    segment,
                    next_text=(
                        segments[index + 1] if index + 1 < len(segments) else buffer
                    )
                    or None,
                )
                for index, segment in enumerate(segments)
            ]
        segments = [segment for segment in segments if has_visible_text(segment)]
        return segments

    try:
        async for chain in stream:
            # 带 type 的链（break / audio_chunk / reasoning / tool_call 等）承载业务
            # 语义（如 webchat 的音频播放、对话分段），不能拆也不能丢：先把待发
            # 文本 flush 出去，再原样透传。
            if chain.type is not None:
                if pending := thinking_filter.flush_pending():
                    for segment in add_text(pending):
                        yield make_stream_segment_chain(segment, take_decorations())
                if (flushed := flush()) is not None:
                    yield flushed
                yield chain
                continue

            # Preserve original component order: Plain merges into the pending
            # buffer (flushing when a boundary is reached), non-Plain flushes
            # the buffer first and passes through.
            for component in chain.chain:
                if isinstance(component, Plain):
                    for segment in add_text(thinking_filter.feed(component.text)):
                        yield make_stream_segment_chain(segment, take_decorations())
                elif isinstance(component, _DECORATION_COMPONENTS):
                    if pending := thinking_filter.flush_pending():
                        for segment in add_text(pending):
                            yield make_stream_segment_chain(segment, take_decorations())
                    # 只跟随它之后的正文：先把之前的正文 flush 出去，再挂到下一段。
                    if (flushed := flush()) is not None:
                        yield flushed
                    decorations.append(component)
                else:
                    if pending := thinking_filter.flush_pending():
                        for segment in add_text(pending):
                            yield make_stream_segment_chain(segment, take_decorations())
                    if (flushed := flush()) is not None:
                        yield flushed
                    yield MessageChain([component])

        for segment in add_text(thinking_filter.finish()):
            yield make_stream_segment_chain(segment, take_decorations())
        if (flushed := flush()) is not None:
            yield flushed
        if decorations:
            # 整条流都没有正文：装饰组件没有可依附的消息，丢弃好过发一条空 @。
            logger.debug(
                "智能分段流式兼容丢弃无正文可依附的装饰组件: %s",
                [type(component).__name__ for component in decorations],
            )
    except Exception as exc:
        # 先把已缓冲内容 flush 给用户，再上抛：未打补丁的核心语义就是让源流异常
        # 冒泡到平台，吞掉它会让用户拿到静默截断的回复还以为发送成功。
        # exc_info 不开：堆栈会写进产品日志，摘要足够定位，与 patches/follow_up 同口径。
        logger.error("智能分段流式兼容处理异常: %s", brief_exception(exc))
        for segment in add_text(thinking_filter.finish()):
            yield make_stream_segment_chain(segment, take_decorations())
        if (flushed := flush()) is not None:
            yield flushed
        raise
    finally:
        await stream.aclose()


async def _append_segment_breaks(
    stream: AsyncGenerator[MessageChain, None],
) -> AsyncGenerator[MessageChain, None]:
    try:
        async for chain in stream:
            yield chain
            if chain.type == STREAMING_SEGMENT_CHAIN_TYPE:
                yield MessageChain(type="break")
    finally:
        await stream.aclose()


def decorate_streaming_result(
    event: AstrMessageEvent,
    result: MessageEventResult,
    settings: SegmentationSettings,
) -> None:
    if not settings.streaming_compat_enabled:
        return
    plugins = event.plugins_name
    if plugins is not None and plugins != ["*"] and PLUGIN_NAME not in plugins:
        return
    # 平台不支持流式消息时，宿主会把每条链重新拼成一个 buffer 再按标点切分
    # （aiocqhttp 默认如此）：本插件实时分段的边界到不了用户，只多一层缓冲延迟。
    if not event.platform_meta.support_streaming_message:
        return
    if event.get_platform_name() == "dingtalk":
        # 宿主会先缓冲钉钉流，再整条发送。
        return
    if event.get_extra(STREAMING_WRAPPED_KEY, False):
        return

    stream = result.async_stream
    if stream is None:
        return

    stream = stream_realtime_segments(stream, settings)
    if event.get_platform_name() in _BREAK_SEGMENT_PLATFORMS:
        stream = _append_segment_breaks(stream)
    result.async_stream = stream
    event.set_extra(STREAMING_WRAPPED_KEY, True)
    logger.info("智能分段已接管流式输出，将按实时断句分段发送")
