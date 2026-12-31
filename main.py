"""AstrBot Smart Segmentation plugin entry (wiring only)."""

from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import suppress
from typing import TYPE_CHECKING
from uuid import uuid4

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import At
from astrbot.api.platform import MessageType
from astrbot.api.star import Context, Star
from astrbot.core.config.default import VERSION
from packaging.version import Version

from .bounds import MAX_SEGMENT_CHARS, STREAMING_SYNC_INTERVAL_SECONDS
from .chain_utils import (
    ReplyHeader,
    discord_text_length,
    filter_mixed_reply,
    replace_plain_text_chain,
    requires_single_reply,
    split_text_reply,
)
from .errors import brief_exception, is_caller_cancelled
from .follow_up import (
    Delivery,
    FollowUpDispatcher,
    _applied_result,
    _sent_texts,
    begin_reply,
    host_skips_text,
    sent_text_counts,
)
from .segmentation import (
    _strip_single_trailing_period,
    cap_segments,
    clean_segment_head,
    clean_segment_tail,
    has_visible_text,
    mask_uncuttable_spans,
    split_and_clean_segments,
    strip_thinking_content,
)
from .segmenter import OutboundSegmenter
from .settings import SegmentationSettings, is_enabled, load_settings

if TYPE_CHECKING:
    from .streaming.patches import StreamingPatchManager


_SENDING_ATTR = "_smart_segmentation_sending"
_DISCORD_CONTENT_LIMIT = 2000

_HOST_VERSION = Version(VERSION)
_DISCORD_SUPPORTS_EVERYONE = _HOST_VERSION >= Version("4.29.1")
_HOST_MENTIONS_WITH_HEADER = _HOST_VERSION < Version("4.19.3")
# AstrBot 4.26 起将内置分段豁免从 QQ 官方移到 Webhook。
_HOST_SEGMENT_EXEMPT_PLATFORMS = (
    "qq_official_webhook" if _HOST_VERSION >= Version("4.26") else "qq_official",
    "weixin_official_account",
    "dingtalk",
)


class SmartSegmentationPlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig | None = None) -> None:
        super().__init__(context)
        self.config = config if config is not None else {}
        self._stopping = False
        self._segmenter = OutboundSegmenter(context, is_enabled=self._is_enabled)
        self._follow_ups = FollowUpDispatcher(is_enabled=self._is_enabled)
        self._streaming: StreamingPatchManager | None = None
        self._warned_builtin_segmentation = False
        self._warned_host_config_error = False
        self._sync_streaming(self._get_settings())
        # 流式发送会绕过普通消息 hook，补丁装卸和过期补发由周期同步接续。
        self._sync_task = asyncio.create_task(self._sync_loop())

    async def _sync_loop(self) -> None:
        while not self._stopping:
            await asyncio.sleep(STREAMING_SYNC_INTERVAL_SECONDS)
            try:
                self._sync_streaming(self._get_settings())
                self._follow_ups.reap_expired()
            except Exception as exc:
                logger.debug("智能分段流式补丁周期同步失败: %s", brief_exception(exc))

    def _is_enabled(self) -> bool:
        return not self._stopping and is_enabled(self.config)

    def _get_settings(self) -> SegmentationSettings | None:
        return load_settings(self.config)

    def _host_reply_settings(
        self, event: AstrMessageEvent, platform: str, header: ReplyHeader
    ) -> tuple[str, bool, bool, int | None]:
        try:
            config = self.context.get_config(event.unified_msg_origin)
            options = config.get("platform_settings", {})
            prefix = options.get("reply_prefix")
            prefix = prefix if isinstance(prefix, str) else ""
            direct_limit = None
            if platform == "aiocqhttp":
                # 宿主加前缀后判断折叠，再插入群聊 @ 和换行。补发直接走适配器。
                threshold = options.get("forward_threshold", MAX_SEGMENT_CHARS)
                available = threshold - len(prefix)
                if 0 < available < MAX_SEGMENT_CHARS:
                    direct_limit = available
            elif platform == "discord":
                # Discord 将 @ 和正文拼成同一个 content 后截断。
                reserved = len(prefix) + sum(
                    len("@everyone")
                    if part.qq == "all" and _DISCORD_SUPPORTS_EVERYONE
                    else len(f"<@{part.qq}>")
                    for part in header
                    if isinstance(part, At)
                )
                # 旧宿主会在手工 @ 前再插入自动 @，只有紧接正文时才补换行。
                if (
                    options.get("reply_with_mention")
                    and (not header or _HOST_MENTIONS_WITH_HEADER)
                    and event.get_message_type() != MessageType.FRIEND_MESSAGE
                ):
                    reserved += len(f"<@{event.get_sender_id()}>")
                    if not header:
                        reserved += 1
                if reserved < _DISCORD_CONTENT_LIMIT:
                    direct_limit = _DISCORD_CONTENT_LIMIT - reserved
            segmented = options.get("segmented_reply")
            builtin = (
                platform not in _HOST_SEGMENT_EXEMPT_PLATFORMS
                and isinstance(segmented, dict)
                and bool(segmented.get("enable"))
            )
            tts = config.get("provider_tts_settings", {})
            dual_tts = bool(tts.get("enable") and tts.get("dual_output"))
            return prefix, builtin, dual_tts, direct_limit
        except Exception as exc:
            if not self._warned_host_config_error:
                self._warned_host_config_error = True
                logger.warning(
                    "读取宿主回复配置失败，按无前缀、关闭内置分段处理: %s",
                    brief_exception(exc),
                )
            return "", False, False, None

    def _sync_streaming(self, settings: SegmentationSettings | None) -> None:
        if self._stopping:
            return
        if self._streaming is None:
            if settings is None or not settings.streaming_compat_enabled:
                return
            from .streaming.patches import StreamingPatchManager

            self._streaming = StreamingPatchManager(
                owner_token=uuid4().hex,
                get_settings=self._get_settings,
            )
        self._streaming.sync(settings)

    @filter.on_decorating_result(priority=-1000)
    async def on_decorating_result(self, event: AstrMessageEvent) -> None:
        settings = self._get_settings()
        self._sync_streaming(settings)
        if settings is None:
            return
        result = event.get_result()
        if getattr(result, _SENDING_ATTR, False):
            return
        # 热重载后即使宿主已换上新结果，上一轮余段也要由当前实例交接。
        self._follow_ups.adopt_pending(event)
        if self._follow_ups.is_result_applied(event, result):
            return

        try:
            if (
                result is None
                or event.get_extra("_streaming_finished", False)
                or not result.is_llm_result()
            ):
                return

            header, expected = split_text_reply(result)
            if expected is None:
                filter_mixed_reply(result)
                return

            # 宿主捕获装饰钩子的取消后仍会发送当前结果，首次等待前就要移除思考内容。
            outbound = strip_thinking_content(expected)
            if not has_visible_text(outbound):
                result.chain.clear()
                return
            original = result.get_plain_text()
            # 仅合并消息头后的文本时保留正文缩进，过滤器会修剪首尾空白。
            filtered = expected.strip() != outbound.strip()
            if filtered or (header and len(result.chain) > len(header) + 1):
                if filtered:
                    expected = outbound
                replace_plain_text_chain(result, header, expected)
        finally:
            # 即使新结果无需分段，也要交接上一轮未走发送后钩子的余段。
            await self._follow_ups.finish_pending(event)
            # 宿主也会对普通插件回复、引用和 @ 消息查重。
            if result is not None and event.get_result() is result:
                sent_texts = begin_reply(event)

        def current_header() -> ReplyHeader | None:
            if event.get_result() is not result or not result.is_llm_result():
                return None
            header, text = split_text_reply(result)
            return header if text == expected else None

        header = current_header()
        if header is None:
            return
        platform = event.get_platform_name()
        prefix, builtin, dual_tts, limit = self._host_reply_settings(
            event, platform, header
        )

        def clean(text: str, *, segment: bool = True) -> str:
            if segment and not settings.tail_clean_enabled:
                stripped = _strip_single_trailing_period(text)
                if stripped != text:
                    spans = mask_uncuttable_spans(text)
                    if not spans or spans[-1][1] < len(text):
                        text = stripped
            if marks := settings.active_head_marks:
                text = clean_segment_head(text, marks)
            if marks := settings.active_tail_marks:
                text = clean_segment_tail(text, marks)
            return text

        cleaned = clean(outbound, segment=False)
        delivery = Delivery(prefix, (original, outbound, cleaned), clean=clean)

        def skip_delivered(sent: Counter[str]) -> bool:
            if not sent or not delivery.includes_reply(sent, prefix):
                return False
            result.chain.clear()
            return True

        if skip_delivered(sent_texts):
            return

        single = requires_single_reply(event, platform)
        if not single and not builtin:
            if self._stopping or result.is_stopped():
                return
            raw = await self._segmenter.segment(event, outbound, settings)
            header = current_header()
            if header is None:
                return
            # 等待期间，工具可能已经送达整条或连续几段。
            sent = sent_text_counts(event)
            if sent != sent_texts and skip_delivered(sent):
                return
            if not self._is_enabled() or result.is_stopped():
                return

            length = len(cleaned)
            if platform == "discord" and limit is not None:
                if event.get_extra("_llm_reasoning_content"):
                    self._follow_ups.track_first_send(
                        event, discord_limit=limit + len(prefix)
                    )
                if not raw and cleaned == outbound:
                    length = max(length, discord_text_length(result, prefix))
            if raw or (limit is not None and length > limit):
                self._apply_segments(
                    event, header, settings, delivery, raw, sent, dual_tts, limit
                )
                return
        elif not single and not self._warned_builtin_segmentation:
            self._warned_builtin_segmentation = True
            logger.warning(
                "AstrBot 已开启内置分段回复，本次跳过智能分段。"
                "如需智能分段，请在 AstrBot 配置 → 平台设置中关闭分段回复。"
            )

        if cleaned != outbound:
            if not has_visible_text(cleaned):
                result.chain.clear()
                return
            replace_plain_text_chain(result, header, cleaned)
        elif single:
            result.squash_plain()

    def _apply_segments(
        self,
        event: AstrMessageEvent,
        header: ReplyHeader,
        settings: SegmentationSettings,
        delivery: Delivery,
        raw: list[str],
        sent: Counter[str],
        dual_tts: bool,
        direct_limit: int | None,
    ) -> None:
        _, text, cleaned = delivery.reply_texts
        prefix = delivery.reply_prefix
        first_limit = min(direct_limit or MAX_SEGMENT_CHARS, MAX_SEGMENT_CHARS)
        records = _sent_texts(event)
        cap = settings.max_segments
        first = 0
        if first_limit < min(len(cleaned), MAX_SEGMENT_CHARS):
            # 合并和硬切前按原句定位首段，工具记录可匹配原文或清理后的文本。
            if sent and not dual_tts:
                preview = Delivery(
                    reply_texts=delivery.reply_texts,
                    originals={i: (item, i + 1) for i, item in enumerate(raw)},
                    clean=delivery.clean,
                )
                first = preview.delivered_prefix(
                    [delivery.clean(item) for item in raw],
                    sent.copy(),
                    prefix,
                    records=records,
                )
            cap = max(cap, first + 2)
        if len(raw) > cap:
            delivery.uncapped = raw
            raw = cap_segments(raw, max_segments=cap, joiner="\n")
        single = len(raw) == 1 and len(text) <= MAX_SEGMENT_CHARS
        if single or not raw:
            raw = [text]

        segments: list[str] = []
        for i, original in enumerate(raw):
            start = len(segments)
            part = cleaned if single else delivery.clean(original)
            limit = first_limit if not start or i == first else MAX_SEGMENT_CHARS
            pieces = split_and_clean_segments(
                [part],
                first_limit=limit,
                head_clean_marks=settings.active_head_marks,
                tail_clean_marks=settings.active_tail_marks,
                strip_trailing_period=not settings.tail_clean_enabled,
            )
            segments.extend(piece for piece in pieces if has_visible_text(piece))
            if len(segments) > start and original != segments[start]:
                delivery.originals[start] = (original, len(segments))

        result = event.get_result()
        delivered = delivery.delivered_prefix(segments, sent, prefix, records=records)
        if delivered == len(segments):
            result.chain.clear()
            return
        # 宿主按文本去重，下一段同文时保留原开头，交接时再按次数续发。
        head = segments[0]
        if delivered and not dual_tts:
            candidate = delivery.text(delivered, segments[delivered])
            if len(candidate) <= first_limit and not host_skips_text(
                event, prefix + candidate
            ):
                delivery.skipped = tuple(segments[:delivered])
                segments = segments[delivered:]
                head = candidate
        if not delivery.skipped and 0 in delivery.partial:
            head = delivery.text(0, segments[0])
            if host_skips_text(event, prefix + head):
                del delivery.partial[0]
                head = segments[0]

        replace_plain_text_chain(result, header, head)
        pending_id = self._follow_ups.register(
            event=event,
            segments=segments,
            settings=settings,
            delivery=delivery,
            prefix=header,
        )
        self._follow_ups.mark_pending(event, pending_id, result)
        self._follow_ups.track_first_send(event)

    @filter.after_message_sent()
    async def after_message_sent(self, event: AstrMessageEvent) -> None:
        pending_id = self._follow_ups.pending_id_of(event)
        if not pending_id:
            return
        if not self._is_enabled():
            self._follow_ups.discard(pending_id)
            self._follow_ups.clear_extras(event)
            return

        # 首段发出后、交接钩子运行前发生热重载：旧实例已清空记录，从事件接管。
        self._follow_ups.adopt_pending(event)
        applied = _applied_result(event)
        task = self._follow_ups.dispatch(pending_id)
        if task is None:
            return
        # 只标记正在补发的结果，同一事件仍可开始新一轮。
        setattr(applied, _SENDING_ATTR, True)
        try:
            await task
        except asyncio.CancelledError:
            # 只取消补发时，宿主还要发送 WebChat 结束帧。
            if is_caller_cancelled():
                raise
        finally:
            delattr(applied, _SENDING_ATTR)

    async def terminate(self) -> None:
        self._stopping = True
        self._follow_ups.mark_stopping()
        try:
            if not self._sync_task.done():
                self._sync_task.cancel()
                with suppress(asyncio.CancelledError):
                    await self._sync_task
            if self._streaming is not None:
                self._streaming.mark_stopping()
            await self._follow_ups.shutdown()
        finally:
            if self._streaming is not None:
                self._streaming.sync(None)
