"""Realtime stream wrapper helpers (pure boundary + async generator)."""

from __future__ import annotations

import re
from collections.abc import AsyncGenerator, Iterator, Sequence
from itertools import pairwise
from typing import Any

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageChain, MessageEventResult
from astrbot.api.message_components import At, Plain, Reply
from astrbot.core.config import default as host_config
from packaging.version import Version

from ..bounds import MAX_STREAMING_MAX_CHARS, PLUGIN_NAME
from ..errors import brief_exception
from ..segmentation import (
    _CONTAINER_START_RE,
    _FENCE_RE,
    _HARD_CUT_BOUNDARY_RE,
    _INDENTED_LINE_RE,
    _INLINE_CODE_OPEN_TAIL_RE,
    _PAIRED_MARKS,
    _TABLE_RE,
    _URL_SCHEME,
    _URL_SCHEME_MAX_CHARS,
    _URL_SCHEME_PREFIX_RE,
    _URL_TAIL_RE,
    STRONG_BOUNDARY_MARKS,
    WEAK_BOUNDARY_MARKS,
    _after_containers,
    _clean_transparent,
    _extend_sentence_end,
    _protected_tail_prefix,
    _root_line_state,
    _shift_boundary_off_grapheme,
    _ThinkingFilter,
    _track_marks,
    _url_spans,
    clean_segment_head,
    clean_segment_tail,
    has_visible_text,
    mask_uncuttable_spans,
)
from ..settings import SegmentationSettings

STREAMING_WRAPPED_KEY = "smart_segmentation_streaming_wrapped"
STREAMING_SEGMENT_CHAIN_TYPE = "smart_segmentation_stream_segment"
_QQ_PLATFORMS = frozenset({"qq_official", "qq_official_webhook"})
_QQ_STREAM_CLOSE_VERSION = Version("4.28.1")
_BREAK_SEGMENT_PLATFORMS = _QQ_PLATFORMS | {"telegram", "lark"}
_CONTINUATION_FRAMES = ("break", "reasoning", "tool_call", "tool_call_result")
_PENDING_SEPARATORS = (".", "..", ",", ":", "：")
_PARAGRAPH_PREFIX = "x\n"
_FENCE_LOOKAHEAD = 3
_URL_LOOKAHEAD = _URL_SCHEME_MAX_CHARS + len("://")
_SCHEME_END = re.compile(_URL_SCHEME + r"\Z")
_SENTENCE_END = re.compile(rf"\n+|[{re.escape(STRONG_BOUNDARY_MARKS)}]+")


def _minimum_content_end(text: str, min_chars: int) -> int:
    """返回最早满足正文长度的切点，未达标时返回窗口外的位置。"""
    length = 0
    for end, char in enumerate(text, 1):
        if not _clean_transparent(char):
            length += 1
            if length >= min_chars:
                return end
        elif length and char.isspace() and char not in "\r\n":
            # 空白只有夹在正文之间才计数，等下一个可见字符再判断是否达标。
            length += 1
    return len(text) + 1


def _mask_spans(text: str, spans: list[tuple[int, int]]) -> str:
    if not spans:
        return text
    masked = list(text)
    for start, end in spans:
        masked[start:end] = "\ufffc" * (end - start)
    return "".join(masked)


def _shift_stream_boundary(text: str, boundary: int, mark_pairs: frozenset[str]) -> int:
    # 清理项可能包含组合字符，每次回退都要保留完整字素。
    boundary = _shift_boundary_off_grapheme(text, boundary)
    while mark_pairs and boundary and text[boundary - 1 : boundary + 1] in mark_pairs:
        boundary = _shift_boundary_off_grapheme(text, boundary - 1)
    return boundary


def _continues_paragraph(text: str) -> bool:
    line = text[text.rfind("\n", 0, -1) + 1 : -1]
    return _root_line_state(line, True)[1] is not None and not _FENCE_RE.match(line)


def _pending_fence_start(text: str) -> int | None:
    start = text.rfind("\n") + 1
    line = text[start:]
    tail = _after_containers(line)
    if (
        (tail != line and not tail.strip())
        # 有序列表的数字和点号可能分属两帧。
        or _CONTAINER_START_RE.fullmatch(tail + ".")
        or re.fullmatch(r" {0,3}(?:`{1,2}|~{1,2})", tail)
    ):
        return start
    return None


def find_stream_boundary(
    text: str,
    *,
    min_chars: int,
    max_chars: int,
    continued: bool = False,
    fence: str = "",
    flushing: bool = False,
    open_marks: set[str] | frozenset[str] = frozenset(),
    mark_pairs: frozenset[str] = frozenset(),
) -> int | None:
    min_chars = max(1, min_chars)
    max_chars = max(min_chars, max_chars)
    # 长度未到上限且没有候选句界时，无需反复解析还在增长的 Markdown。
    if len(text) < max_chars and not _SENTENCE_END.search(text, min_chars - 1):
        return None

    window_end = min(max_chars, len(text))
    # 上限可能落在容器前缀或围栏里，分别为前缀和标记留出前瞻。
    scan_end_limit = max_chars + 2 * _FENCE_LOOKAHEAD
    head = text[:scan_end_limit]
    # 续行的缩进属于正文，遮罩需保持原偏移。
    if continued and not fence and _INDENTED_LINE_RE.match(head):
        head = "x" + head[1:]
    # 让 Markdown 提前识别未收齐的围栏，遮罩仍只取原文窗口。
    if (
        len(text) <= scan_end_limit
        and head.endswith(("`", "~"))
        and _pending_fence_start(head) is not None
    ):
        head += head[-1] * 2
    spans = mask_uncuttable_spans(fence + head, open_tails=True)
    if fence:
        # 上一段的围栏只参与 Markdown 识别，切点和长度仍按当前窗口计算。
        offset = len(fence)
        spans = [(max(0, a - offset), b - offset) for a, b in spans if b > offset]
    window = _mask_spans(head, spans)[:window_end]
    minimum_end = _minimum_content_end(text[:window_end], min_chars)

    # 按原文顺序选第一个合格切点，避免同块内较晚的换行吞掉已能发送的首句。
    for match in _SENTENCE_END.finditer(window, min_chars - 1):
        end = match.end()
        if window[match.start()] == "\n":
            if text.startswith("\n", end):
                # 连续换行跨过上限，交给下方长度切分。
                break
            if end >= minimum_end:
                return end
            prefix = text[:end]
            if len(prefix.strip()) >= min_chars and not has_visible_text(prefix):
                return end
            continue

        end = _extend_sentence_end(
            window,
            end,
            open_marks=open_marks,
            mark_pairs=mark_pairs,
            next_char=text[window_end : window_end + 1],
        )
        # 加粗结束符可能分两帧到达。
        if not flushing and end + 1 == len(text) < max_chars and text[end] in "*_":
            return None
        boundary = _shift_stream_boundary(text, end, mark_pairs)
        if boundary >= minimum_end:
            # 平台直接拼接各段，紧跟句尾的换行在上限内随前句发送。
            while boundary < window_end and window[boundary] == "\n":
                boundary += 1
            return boundary
        if end == window_end:
            # 剩下的句末标点都在同一串符号里。
            break

    if len(text) < max_chars:
        return None

    # 只在切点紧邻列表或引用前缀时等待后续标记。
    line_start = head.rfind("\n", 0, max_chars) + 1
    can_wait = not flushing and len(text) < scan_end_limit
    if (
        can_wait
        and 0 < max_chars - line_start <= _FENCE_LOOKAHEAD
        and _root_line_state(head[line_start:], None)[1] is False
    ):
        return None
    split_at = max(window.rfind(mark) for mark in WEAK_BOUNDARY_MARKS)
    # min=1 时也要避免把段首弱标点单独发出，例如硬切后的「,234」。
    boundary = _shift_stream_boundary(text, split_at + 1, mark_pairs)
    if boundary > 1 and boundary >= minimum_end:
        return boundary
    if not flushing and spans and spans[-1][1] > len(text):
        return None
    for start, end in spans:
        if not 0 < start < max_chars <= end:
            continue
        if start >= minimum_end:
            return start
        # 只有空白越界时，等下一行确认保护区是否延续。
        if can_wait and end == len(text) and text[max_chars:].isspace():
            return None
        if end > max_chars and has_visible_text(text[:start]):
            return start
    # 上限可能落在协议名或 :// 内。收齐分隔符就先发前文，后续仍由链接扫描器处理。
    if len(text) > max_chars:
        scheme = _URL_SCHEME_PREFIX_RE.search(window + text[max_chars:])
        if scheme and 0 < scheme.start("name") < max_chars < scheme.end():
            if scheme["delimiter"] == "://":
                return scheme.start("name")
            if not flushing and len(scheme["name"]) + len("://x") <= max_chars:
                return None
    # 连续符号占满窗口时仍按完整字素切分，单个字素超长才按上限切。
    return (
        _shift_stream_boundary(text, max_chars, mark_pairs)
        or _shift_boundary_off_grapheme(text, max_chars)
        or max_chars
    )


def make_stream_segment_chain(
    text: str,
    prefix: Sequence[Any] = (),
) -> MessageChain:
    return MessageChain([*prefix, Plain(text)], type=STREAMING_SEGMENT_CHAIN_TYPE)


def _is_url(text: str) -> bool:
    return "://" in text and _url_spans(text) == [(0, len(text))]


def _compact_protected_context(context: str) -> str:
    """Keep only the suffix shapes needed to recognize continued atoms."""
    quote = re.match(r"(?: {0,3}>[ \t]?)*", context)[0]
    if _INDENTED_LINE_RE.match(context, len(quote)):
        return quote + ("    x\n" if context.endswith("\n") else "    x")
    if "\n" in context and (
        fence := _FENCE_RE.match(_after_containers(context).lstrip(" "))
    ):
        # 保留列表和引用的原始前缀，供 Markdown 判断后续行的缩进与围栏闭合。
        header = context.partition("\n")[0]
        current_line = context.rsplit("\n", 1)[-1]
        marker = re.escape(fence.group("fence")[0])
        if not re.fullmatch(
            rf"(?: {{0,3}}>)* {{0,3}}(?:{marker}+[ \t]*\r?)?", current_line
        ):
            current_line = re.sub(r"[^ >].*", "x", current_line)
        return header + "\n" + current_line
    if context.startswith(("[", "![")):
        _, separator, target = context.partition("](")
        if separator:
            # 已配平的括号无需重扫。块尾单独的反斜杠仍会转义下一块的首字符。
            path = re.sub(r"\\.", "x", target)
            if not re.search(r"\s", path):
                depth = path.count("(") - path.count(")")
                if depth >= 0:
                    return "[x](x" + "(" * depth + ("\\" if path.endswith("\\") else "")
            context = "[x](" + re.sub(r"[^()\\\s]+", "x", target)
            # 标题的词已压成 x。保留首个分隔空白和末词，避免截在空白中改变闭合判断。
            plain_run = r"(?<!\\)[ \t]x[ \tx]+(?=x)"
        else:
            plain_run = r"[^\[\]`\\\r\n]+"
        # 已发送的普通文字只留一个最长窗口，避免每段重扫整个链接。
        if len(context) > MAX_STREAMING_MAX_CHARS:
            return re.sub(plain_run, lambda m: m[0][:MAX_STREAMING_MAX_CHARS], context)
        return context
    if _is_url(context):
        balance = context.count("(") - context.count(")")
        return context.split("://", 1)[0] + "://x" + "(" * balance
    if inline := _INLINE_CODE_OPEN_TAIL_RE.fullmatch(context):
        ticks = inline.group("fence")
        body = context[len(ticks) :]
        return ticks + "x" + body[len(body.rstrip("`")) :]
    if _TABLE_RE.match(context):
        _, newline, row = context.rpartition("\n")
        # 跨段保留表头和末行的竖线数，供段尾清理判断末行是否完整。
        header = "|" * context.partition("\n")[0].count("|") if newline else ""
        return header + newline + re.sub(r"[^|]+", "x", row.strip())
    return context


def _url_body_follows(text: str) -> bool:
    return text.startswith("//") and _URL_TAIL_RE.match(text, 2, 3) is not None


def _protected_separator(left: str, right: str) -> bool:
    if not left or not right:
        return False
    if left.endswith("!"):
        return right.startswith("[")
    # 流式逗号优先作为弱句读，只保留数字间的逗号。
    if left.endswith(","):
        return left[-2:-1].isdigit() and right[0].isdigit()
    if right.startswith(","):
        return left[-1].isdigit() and right[1:2].isdigit()
    return _HARD_CUT_BOUNDARY_RE.match(left + right[:2], len(left)) is not None


async def stream_realtime_segments(
    stream: AsyncGenerator[MessageChain, None],
    settings: SegmentationSettings,
) -> AsyncGenerator[MessageChain, None]:
    buffer = ""
    context = ""
    previous = ""
    min_chars = settings.streaming_min_chars
    max_chars = max(min_chars, settings.streaming_max_chars)
    head_marks = settings.active_head_marks
    tail_marks = settings.active_tail_marks
    marks = (*head_marks, *tail_marks)
    clean_colon = ":" in marks
    mark_pairs = frozenset(a + b for mark in marks for a, b in pairwise(mark))
    decorations: list[At | Reply] = []
    open_marks: set[str] = set()
    thinking_filter = _ThinkingFilter()
    emitted = False

    def emit(text: str) -> MessageChain:
        nonlocal emitted
        emitted = True
        chain = make_stream_segment_chain(text, decorations)
        decorations.clear()
        return chain

    def pending_delimiter() -> str:
        # 仅保留协议名时，上一段末尾的冒号可能已被清理。
        if clean_colon and context and _SCHEME_END.fullmatch(context):
            return "//" if previous.endswith(":") else "://"
        return ""

    def prepare_segment(text: str, next_text: str = "") -> str:
        nonlocal context, previous
        if not text:
            return text

        # 首尾共用原文的保护范围，避免删掉段首符号后把正文误认成表格或代码。
        # 行中切点后的缩进仍属于上一行，不能重新解释为 Markdown 代码块。
        prefix = context
        if prefix and not text.startswith(pending_delimiter()):
            prefix = ""
        if not prefix and previous and text[0] in " \t\n":
            prefix = "x"
        combined = prefix + text
        # 切点落在行首时，未收齐的缩进和引用符随下一行判断，避免变成块尾空行。
        body = combined.rstrip(" \t>")
        if not body.endswith("\n"):
            body = combined
        spans = mask_uncuttable_spans(body, open_tails=True)
        # 只统计已确定发送的正文，沿用本段的代码和链接遮罩。
        if any(mark in text for mark in _PAIRED_MARKS):
            _track_marks(open_marks, _mask_spans(combined, spans)[len(prefix) :])
        context = combined[len(body) :]
        if spans and spans[-1][1] == len(body):
            context = _compact_protected_context(body[spans[-1][0] :]) + context
        elif not next_text and body.endswith((":/", "://")):
            # break 可落在分隔符中间，下一段仍需按完整链接清理。
            scheme = _URL_SCHEME_PREFIX_RE.search(body)
            if scheme and scheme.end() == len(body):
                context = body[scheme.start("name") :]
        elif (
            body.endswith("\n")
            and next_text
            and (context or next_text[0] in " \t")
            and _continues_paragraph(body)
        ):
            context = _PARAGRAPH_PREFIX + context
        if head_marks and not _protected_separator(previous, text):
            boundary = len(prefix)
            protected_start = next(
                (start - boundary for start, end in spans if end > boundary), len(text)
            )
            text = clean_segment_head(
                text, head_marks, protected_start=protected_start, keep_spaces=emitted
            )
        # 只保留本行末两字，足以识别盘符、数字分隔符和相对路径。
        previous = combined[-2:].rpartition("\n")[2]
        cleaned = text
        if tail_marks and not _protected_separator(text, next_text):
            # 硬切和通知帧都按原链接判断下一字符，包括配对的右括号。
            if next_text and text.endswith(".") and _is_url(context + next_text[0]):
                return text
            protected_end = _protected_tail_prefix(combined, spans, tail_marks)
            offset = len(combined) - len(text)
            cleaned = clean_segment_tail(
                text, tail_marks, protected_prefix=max(0, protected_end - offset)
            )

        # 通知帧可能截在裸链接的连续点号中，只保留实际清掉的部分。
        if context and not next_text and text.endswith("."):
            previous = text[len(cleaned) :]
        if context or not clean_colon:
            return cleaned
        if text.endswith(":") and cleaned == text[:-1]:
            scheme = _SCHEME_END.search(cleaned)
            if scheme and _url_body_follows(next_text):
                context = scheme[0] + ":"
                return text
            if scheme and "//".startswith(next_text):
                context = scheme[0]
        elif (not next_text or next_text.startswith(":")) and (
            scheme := _SCHEME_END.search(text)
        ):
            context = scheme[0]
        return cleaned

    def add_text(text: str, *, flushing: bool = False) -> Iterator[MessageChain]:
        nonlocal buffer, previous
        # 等待协议名或相对路径时可能暂时超过上限，遇到非文本帧或流结束时重新切分。
        if not text and len(buffer) <= max_chars:
            return
        # 工具帧前可能已清理段尾，正文续上后再判断分隔符。
        if not buffer and previous.endswith(".") and _is_url(context + text[0]):
            buffer, previous = previous, ""
        delimiter = pending_delimiter()
        can_restore = (
            buffer in ("", ".")
            and previous
            and previous[-1] in tail_marks
            and (not context or delimiter)
        )
        buffer += text
        if (can_restore and _protected_separator(previous, buffer)) or (
            delimiter == "//" and _url_body_follows(buffer)
        ):
            # 相对路径的两个点需要一起补回。
            count = 2 if previous == ".." else 1
            buffer = previous[-count:] + buffer
            previous = previous[:-count]

        # 块尾的 CR 可能与下一块的 LF 组成一个换行。
        if "\r" in buffer:
            text = buffer.removesuffix("\r").replace("\r\n", "\n").replace("\r", "\n")
        elif len(buffer) < min_chars:
            return
        else:
            text = buffer
        trailing_cr = "\r" if buffer.endswith("\r") else ""
        cursor = 0
        pending = ""
        while cursor < len(text):
            # 续段沿用压缩的代码上下文，避免把闭合反引号当成开头。
            body = _after_containers(context).lstrip(" ")
            fence = _FENCE_RE.match(body) or _INLINE_CODE_OPEN_TAIL_RE.fullmatch(body)
            remaining = max_chars - len(pending)
            boundary = find_stream_boundary(
                text[cursor : cursor + remaining + _URL_LOOKAHEAD],
                min_chars=min(min_chars, remaining),
                max_chars=remaining,
                continued=bool(previous) or context == _PARAGRAPH_PREFIX,
                fence=context if fence and fence.end() == len(body) else "",
                flushing=flushing,
                open_marks=open_marks,
                mark_pairs=mark_pairs,
            )
            if boundary is None:
                break
            end = cursor + boundary
            segment = pending + text[cursor:end]
            if has_visible_text(segment):
                following = text[end : end + max_chars] + trailing_cr
                # 块尾可能接组合字符或 LF。切在两个点之间时，再看一位才能确认 ../。
                split_dots = (
                    following == "." and segment.endswith(".") and "." in tail_marks
                )
                if (
                    not following
                    or (following == "\r" and len(segment) < max_chars)
                    or (not flushing and split_dots)
                ):
                    break
                segment = prepare_segment(segment, following)
            cursor = end
            pending = ""
            if has_visible_text(segment):
                yield emit(segment)
            elif len(segment) < max_chars:
                pending = segment

        buffer = pending + text[cursor:] + trailing_cr

    def flush(
        *, final: bool = False, frame_type: str | None = None
    ) -> Iterator[MessageChain]:
        nonlocal buffer, context, previous, emitted
        # 宿主在工具通知前插入 break，后文仍可接续代码和数字。
        continuation = frame_type in _CONTINUATION_FRAMES
        if continuation:
            yield from add_text("", flushing=True)
            # 开围栏要带着引用或列表前缀一起留给下一帧。
            ready = buffer[: _pending_fence_start(buffer)]
            # 留下尚未收齐的链接分隔符、换行和词间空格。
            stripped = ready.strip()
            if not stripped or pending_delimiter().startswith(ready):
                return
            # 单独到达的分隔符需要两侧正文，工具帧仍立即交给宿主。
            if (marks and stripped in _PENDING_SEPARATORS) or (
                stripped == "!" and "!" in head_marks
            ):
                return
            text = ready.rstrip(" \t\r")
            buffer = buffer[len(text) :]
            pending = prepare_segment(text, buffer)
            if pending != text and not has_visible_text(pending):
                buffer = pending + buffer
                return
        else:
            text = thinking_filter.finish() if final else thinking_filter.end_block()
            yield from add_text(text, flushing=True)
            pending = prepare_segment(buffer).rstrip(" \t")
            buffer = context = previous = ""
        # 通知帧可能隔开基字符和组合符。用普通基字符判断，避免段尾 ZWJ 连上空白。
        if has_visible_text(pending) or (
            emitted
            and pending
            and not _shift_boundary_off_grapheme("x" + pending[0], 1)
        ):
            yield emit(pending.replace("\r", "\n"))
        if not continuation:
            emitted = False

    try:
        async for chain in stream:
            if chain.type is not None:
                for flushed in flush(frame_type=chain.type):
                    yield flushed
                yield chain
                continue

            for component in chain.chain:
                if isinstance(component, Plain):
                    for segment in add_text(thinking_filter.feed(component.text)):
                        yield segment
                    continue
                # 装饰只跟随后面的正文，与其他非文本组件一样先交付之前的正文。
                for flushed in flush():
                    yield flushed
                if isinstance(component, (At, Reply)):
                    decorations.append(component)
                else:
                    yield MessageChain([component])

        for flushed in flush(final=True):
            yield flushed
        if decorations:
            logger.debug(
                "智能分段流式兼容丢弃无正文可依附的装饰组件: %s",
                [type(component).__name__ for component in decorations],
            )
    except Exception as exc:
        # 先交付缓冲的正文，再让平台处理源流异常。
        logger.error("智能分段流式兼容处理异常: %s", brief_exception(exc))
        for flushed in flush(final=True):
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
    platform = event.get_platform_name()
    if platform == "dingtalk":
        # 宿主会先缓冲钉钉流，再整条发送。
        return
    if (
        platform in _QQ_PLATFORMS
        and Version(host_config.VERSION) < _QQ_STREAM_CLOSE_VERSION
    ):
        from botpy.message import C2CMessage

        # 旧版 QQ C2C 在尾缓冲为空时漏发 state=10，合并分片也会触发。
        if isinstance(event.message_obj.raw_message, C2CMessage):
            return

    # 同一事件可轮流返回多个结果，结果本身也可换流。
    stream = result.async_stream
    if stream is None or getattr(result, STREAMING_WRAPPED_KEY, None) is stream:
        return

    stream = stream_realtime_segments(stream, settings)
    if platform in _BREAK_SEGMENT_PLATFORMS:
        stream = _append_segment_breaks(stream)
    result.async_stream = stream
    setattr(result, STREAMING_WRAPPED_KEY, stream)
    logger.info("智能分段已接管流式输出，将按实时断句分段发送")
