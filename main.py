"""AstrBot Smart Segmentation plugin entry (wiring only)."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from uuid import uuid4

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, MessageEventResult, filter
from astrbot.api.message_components import Plain
from astrbot.api.star import Context, Star

from .bounds import STREAMING_SYNC_INTERVAL_SECONDS
from .chain_utils import (
    extract_plain_text_chain,
    is_model_text_result,
    replace_plain_text_chain,
)
from .errors import brief_exception
from .follow_up import SENT_TEXTS_EXTRA_KEY, FollowUpDispatcher
from .segmentation import (
    clean_segment_head,
    clean_segment_tail,
    has_visible_text,
    split_oversized_segments,
)
from .segmenter import OutboundSegmenter
from .settings import SegmentationSettings, load_settings

if TYPE_CHECKING:
    from .streaming.patches import StreamingPatchManager


# 宿主 RespondStage 在流式回复结束后置位：之后再出现的结果一律不再发送。
_STREAMING_FINISHED_EXTRA_KEY = "_streaming_finished"

# 宿主自己对这几个平台跳过内置分段回复。
_HOST_SEGMENT_EXEMPT_PLATFORMS = (
    "qq_official_webhook",
    "weixin_official_account",
    "dingtalk",
)


class SmartSegmentationPlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig | None = None) -> None:
        super().__init__(context)
        self.config = config if config is not None else {}
        self._stopping = False
        self._instance_token = uuid4().hex
        self._segmenter = OutboundSegmenter(context)
        self._follow_ups = FollowUpDispatcher(
            is_enabled=lambda: self._get_settings() is not None,
        )
        self._streaming: StreamingPatchManager | None = None
        self._warned_builtin_segmentation = False
        self._warned_host_config_error = False
        self._sync_streaming(self._get_settings())
        # 流式发送会绕过普通消息 hook，补丁装卸和过期补发由周期同步接续。
        self._sync_task = asyncio.create_task(self._sync_loop())

    async def _sync_loop(self) -> None:
        while not self._stopping:
            try:
                await asyncio.sleep(STREAMING_SYNC_INTERVAL_SECONDS)
                if self._stopping:
                    return
                self._sync_streaming(self._get_settings())
                # 顺带回收交接钩子没触发的过期 pending；送达则续发余段，明确失败才重试整轮。
                self._follow_ups.reap_expired()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("智能分段流式补丁周期同步失败: %s", brief_exception(exc))

    def _get_settings(self) -> SegmentationSettings | None:
        return load_settings(self.config)

    @staticmethod
    def _host_already_sent_texts(event: AstrMessageEvent) -> list[str]:
        texts = event.get_extra(SENT_TEXTS_EXTRA_KEY, None)
        if not isinstance(texts, (list, tuple)):
            return []
        return [str(text or "").strip() for text in texts]

    def _host_platform_settings(self, event: AstrMessageEvent) -> dict:
        try:
            config = self.context.get_config(event.unified_msg_origin)
            return config.get("platform_settings", {}) or {}
        except Exception as exc:
            if not self._warned_host_config_error:
                self._warned_host_config_error = True
                logger.warning(
                    "读取宿主分段回复配置失败,按未启用处理;"
                    "若宿主已开启内置分段会出现双重切分: %s",
                    brief_exception(exc),
                )
            return {}

    def _ensure_streaming(self) -> StreamingPatchManager:
        if self._streaming is None:
            from .streaming.patches import StreamingPatchManager

            self._streaming = StreamingPatchManager(
                owner_token=self._instance_token,
                get_settings=self._get_settings,
                wait_for_session_idle=self._follow_ups.wait_for_session_idle,
                queue_session_turn=lambda event: self._follow_ups.queue_session_turn(
                    event, event.unified_msg_origin
                ),
                finish_session_turn=self._follow_ups.finish_session_turn,
            )
        return self._streaming

    def _sync_streaming(self, settings: SegmentationSettings | None) -> None:
        if self._stopping:
            # terminate 之后仍可能有 hook 在途：此时不能再装补丁，否则会重新挂上
            # 一个没人卸载的闭包（同步任务已被取消）。
            return
        enabled = bool(settings is not None and settings.streaming_compat_enabled)
        if not enabled and self._streaming is None:
            return
        self._ensure_streaming().sync(settings)

    @filter.on_decorating_result(priority=-1000)
    async def on_decorating_result(self, event: AstrMessageEvent) -> None:
        settings = self._get_settings()
        self._sync_streaming(settings)
        if settings is None:
            return
        is_guarded = self._follow_ups.is_session_guarded(event.unified_msg_origin)
        if is_guarded:
            # 同一事件对象可能还挂着上一轮的补发记录；新结果继续分段，但不能继承旧簿记。
            self._follow_ups.flush_stale(self._follow_ups.pending_id_of(event))
            self._follow_ups.clear_extras(event)

        result = event.get_result()
        if self._follow_ups.is_result_applied(event, result):
            logger.debug("智能分段跳过：当前发送结果已经处理过")
            return

        # 本轮结果没登记过，残留簿记只可能属于上一轮。上一轮可能登记了 pending 却
        # 没走到 after_message_sent（RespondStage 判空、抽走 Reply-At 后链为空、
        # 第三方插件提前停掉事件），不清会让本轮发送成功后认领它，把上一轮剩下的
        # 段补发到这一轮。
        if not is_guarded:
            stale_id = self._follow_ups.pending_id_of(event)
            if stale_id:
                self._follow_ups.flush_stale(stale_id)
                self._follow_ups.clear_extras(event)

        if result is None or not is_model_text_result(result):
            return
        if event.get_extra(_STREAMING_FINISHED_EXTRA_KEY, False):
            # 流式回复已经发完，第三方插件又把结果改回 LLM_RESULT：宿主 RespondStage
            # 会直接 return（不发、也不触发 after_message_sent），此时分段只会让剩余段
            # 在兜底超时后被当成孤儿重发一遍。
            logger.debug("智能分段跳过：本轮流式回复已经结束")
            return

        outbound_text = extract_plain_text_chain(result)
        has_thinking_marker = (
            "<think"
            in "".join(
                component.text
                for component in result.chain
                if isinstance(component, Plain)
            ).lower()
        )

        def clean_text(text: str) -> str:
            if settings.head_clean_enabled:
                text = clean_segment_head(text, settings.head_clean_marks)
            if settings.tail_clean_enabled:
                text = clean_segment_tail(text, settings.tail_clean_marks)
            return text

        def apply_outbound_text(*, clean: bool = True) -> None:
            text = clean_text(outbound_text) if clean else outbound_text
            if not has_visible_text(text):
                result.chain.clear()
            elif has_thinking_marker or text != outbound_text:
                replace_plain_text_chain(result, text)

        if not has_visible_text(outbound_text):
            # 能走到这里的一定是纯文本链（非纯文本链在 is_model_text_result 就被
            # 挡回、链原样留给宿主），所以清链只吞掉 think/零宽这类空回复。
            result.chain.clear()
            return
        platform_settings = self._host_platform_settings(event)
        reply_prefix = platform_settings.get("reply_prefix", "") or ""
        if self._already_sent(event, result, outbound_text, reply_prefix):
            return

        platform_name = event.get_platform_name()
        if platform_name == "wecom_ai_bot" or (
            platform_name == "weixin_official_account"
            and not hasattr(event, "message_out")
            and not event.message_obj.raw_message.get("active_send_mode", False)
        ):
            # 固定 stream.id 的终止响应、旧版微信被动回复的 Future 都只能完成一次。
            apply_outbound_text()
            return

        segmented = platform_settings.get("segmented_reply", {}) or {}
        if (
            platform_name not in _HOST_SEGMENT_EXEMPT_PLATFORMS
            and isinstance(segmented, dict)
            and segmented.get("enable")
        ):
            if not self._warned_builtin_segmentation:
                self._warned_builtin_segmentation = True
                logger.warning(
                    "已开启 AstrBot 内置分段回复,本次不启用智能分段"
                    "(两处同时切分会把消息条数放大、顺序打乱)。"
                    "请在 AstrBot 配置 → 平台设置 → 分段回复 中关闭它。",
                )
            # 让位时也要摘掉 think 原文：宿主会直接按链文本切分发给用户。
            apply_outbound_text()
            return

        if self._stopping:
            # 停止中不要再打一次分段模型：既浪费额度，也会拖住卸载。
            apply_outbound_text(clean=False)
            return
        session_turn = self._follow_ups.begin_session_turn(
            event, event.unified_msg_origin
        )
        try:
            segments = await self._segmenter.segment(event, outbound_text, settings)
            await self._follow_ups.wait_for_session_turn(session_turn)
            await self._follow_ups.wait_for_session_idle(event.unified_msg_origin)
        except BaseException:
            self._follow_ups.finish_session_turn(event, session_turn)
            raise
        if self._stopping or self._get_settings() is None:
            # 停止或禁用可能落在模型调用期间；此时换链会让后续段被丢弃。
            logger.debug("智能分段跳过：插件已停止或禁用")
            apply_outbound_text(clean=False)
            self._follow_ups.finish_session_turn(event, session_turn)
            return
        if not segments:
            apply_outbound_text()
            self._follow_ups.finish_session_turn(event, session_turn)
            return

        # 内容校验完成后再清理，否则删掉逗号会被判为模型改写而退回本地分段。
        segments = [clean_text(segment) for segment in segments]

        # 长度截断可能位于小数、代码或 URL 中间，必须在校验和首尾清理之后做。
        segments = [
            segment
            for segment in split_oversized_segments(segments)
            if has_visible_text(segment)
        ]
        sent_texts = self._host_already_sent_texts(event)
        while segments and (
            segments[0].strip() in sent_texts
            or (reply_prefix + segments[0]).strip() in sent_texts
        ):
            segments.pop(0)
        if not segments:
            self._follow_ups.finish_session_turn(event, session_turn)
            result.chain.clear()
            return
        first_segment = segments[0]
        # 先换链再登记是刻意顺序：登记成功但换链失败会造成补发 + 原链全文
        # 重复发送，比当前的失败模式（补发缺失）更差。
        if not replace_plain_text_chain(result, first_segment):
            self._follow_ups.finish_session_turn(event, session_turn)
            return

        pending_id = self._follow_ups.register(
            event=event,
            segments=segments,
            settings=settings,
            session_turn=session_turn,
        )
        self._follow_ups.mark_pending(event, pending_id, result)
        self._follow_ups.track_first_send(event)
        logger.debug(
            "智能分段:共 %s 段,其中 %s 段稍后补发",
            len(segments),
            len(segments) - 1,
        )

    def _already_sent(
        self,
        event: AstrMessageEvent,
        result: MessageEventResult,
        outbound_text: str,
        reply_prefix: str,
    ) -> bool:
        """已送达的结果清空，避免宿主添加前缀后再次发出。"""
        sent_texts = self._host_already_sent_texts(event)
        if not sent_texts:
            return False
        plain_text = result.get_plain_text()
        if any(
            text.strip() in sent_texts
            for text in (
                plain_text,
                outbound_text,
                reply_prefix + plain_text,
                reply_prefix + outbound_text,
            )
        ):
            logger.debug("智能分段跳过：该文本已由 send_message_to_user 发出")
            result.chain.clear()
            return True
        return False

    @filter.after_message_sent()
    async def after_message_sent(self, event: AstrMessageEvent) -> None:
        session_turn = self._follow_ups.session_turn_of(event)
        try:
            settings = self._get_settings()
            pending_id = self._follow_ups.pending_id_of(event)
            if settings is None or self._stopping:
                if pending_id:
                    self._follow_ups.discard(pending_id)
                self._follow_ups.clear_extras(event)
                return

            if not pending_id:
                self._follow_ups.clear_extras(event)
                return

            pending = self._follow_ups.pop(pending_id)
            self._follow_ups.clear_extras(event)
            if pending is None or not pending.segments:
                return
            if not pending.first_send_delivered and not pending.first_send_failed:
                return

            task = self._follow_ups.schedule(
                pending,
                start_index=1 if pending.first_send_delivered else 0,
            )
            if task is not None:
                await task
        finally:
            self._follow_ups.finish_session_turn(event, session_turn)

    async def terminate(self) -> None:
        self._stopping = True
        self._segmenter.mark_stopping()
        self._follow_ups.mark_stopping()
        try:
            if not self._sync_task.done():
                self._sync_task.cancel()
                try:
                    await self._sync_task
                except asyncio.CancelledError:
                    pass
            if self._streaming is not None:
                self._streaming.mark_stopping()
            await self._follow_ups.shutdown()
        finally:
            # 补丁必须在本方法退出前卸掉：异常路径若跳过它，补丁会永久留在
            # ResultDecorateStage 上，插件实例也随之无法回收。
            if self._streaming is not None:
                self._streaming.sync(None)
