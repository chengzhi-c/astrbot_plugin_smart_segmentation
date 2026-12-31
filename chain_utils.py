"""Pure helpers for AstrBot message chains / results."""

from __future__ import annotations

from copy import deepcopy
from itertools import count
from typing import cast

from astrbot.api.event import (
    AstrMessageEvent,
    MessageEventResult,
    ResultContentType,
)
from astrbot.api.message_components import At, Plain, Reply

from .segmentation import _ThinkingFilter, has_visible_text

type ReplyHeader = tuple[At | Reply, ...]


def requires_single_reply(event: AstrMessageEvent, platform_name: str) -> bool:
    if platform_name == "weixin_official_account":
        # 被动回复取走最后一块时，宿主会删除会话缓存。
        raw = cast(dict, event.message_obj.raw_message)
        return not raw.get("active_send_mode")
    # 企业微信同一个 stream.id 只能发送一次终止响应。
    return platform_name == "wecom_ai_bot"


def is_streaming_result(result: MessageEventResult | None) -> bool:
    return (
        result is not None
        and result.result_content_type == ResultContentType.STREAMING_RESULT
        and result.async_stream is not None
    )


def split_text_reply(result: MessageEventResult) -> tuple[ReplyHeader, str | None]:
    """只拼接前置引用和 @ 后的纯文本。"""
    chain = result.chain
    if len(chain) == 1 and isinstance(chain[0], Plain):
        return (), chain[0].text

    leading = []
    start = 0
    for i, part in enumerate(chain):
        if isinstance(part, (At, Reply)):
            leading.append(part)
            # 跳过引用和 @ 之前的不可见间隔，末尾的空格可能是正文缩进。
            start = i + 1
        elif not isinstance(part, Plain) or has_visible_text(part.text):
            break
        elif start and i == start and isinstance(leading[-1], At) and part.text.strip():
            # 只跳过 @ 后紧邻的零宽间隔，纯空格属于正文缩进。
            start += 1
    header = tuple(leading)
    if len(chain) == len(header):
        return header, None

    parts = []
    for component in chain[start:]:
        if not isinstance(component, Plain):
            return header, None
        parts.append(component.text)
    return header, "".join(parts)


def filter_mixed_reply(result: MessageEventResult) -> None:
    """整链识别标签，按原始位置写回，避免暂存的代码示例越过图片。"""
    text = "".join(part.text for part in result.chain if isinstance(part, Plain))
    if "<" not in text:
        return

    used = set(text)
    mask = next(char for char in map(chr, count()) if char not in used)
    scanner = _ThinkingFilter(mask=mask)
    parts = [
        scanner.feed(part.text) if isinstance(part, Plain) else scanner.end_block()
        for part in result.chain
    ]
    masked = "".join(parts) + scanner.finish()
    if masked == text:
        return
    if not has_visible_text(masked.replace(mask, "")) and all(
        isinstance(part, (Plain, At, Reply)) for part in result.chain
    ):
        result.chain.clear()
        return

    chain = []
    offset = 0
    for part in result.chain:
        if isinstance(part, Plain):
            end = offset + len(part.text)
            visible = masked[offset:end].replace(mask, "")
            offset = end
            if visible != part.text:
                if not visible:
                    continue
                # AstrBot 4.16 的组件浅拷贝后共享字段字典。
                part = deepcopy(part)
                part.text = visible
        chain.append(part)
    result.chain = chain


def discord_text_length(result: MessageEventResult, prefix: str) -> int:
    # 宿主先给首个 Plain 加前缀，再丢弃纯空白组件。前缀已从额度中扣除。
    texts = (part.text for part in result.chain if isinstance(part, Plain))
    return sum(
        len(text)
        for i, text in enumerate(texts)
        if text.strip() or (i == 0 and prefix.strip())
    )


def replace_plain_text_chain(
    result: MessageEventResult, header: ReplyHeader, text: str
) -> None:
    result.chain = [*header, Plain(text)]
