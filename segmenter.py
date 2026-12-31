"""Outbound text segmentation use-case (LLM + local fallback)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent
from astrbot.api.star import Context

from .bounds import MAX_SEGMENT_CHARS
from .errors import brief_exception, is_caller_cancelled
from .segmentation import (
    SegmentationParseError,
    build_segmentation_prompt,
    has_visible_text,
    is_action_only_text,
    parse_segments_from_model_output,
    same_content,
    split_text_locally,
)
from .settings import SegmentationSettings


class OutboundSegmenter:
    def __init__(self, context: Context, *, is_enabled: Callable[[], bool]) -> None:
        self._context = context
        self._is_enabled = is_enabled

    async def segment(
        self,
        event: AstrMessageEvent,
        text: str,
        settings: SegmentationSettings,
    ) -> list[str]:
        if len(text) < settings.min_length or is_action_only_text(text):
            return []

        segments = None
        try:
            segments = await asyncio.wait_for(
                self._segment_with_llm(event, text, settings),
                timeout=settings.timeout_seconds,
            )
        except asyncio.CancelledError:
            if is_caller_cancelled():
                raise
            logger.warning("智能分段模型调用被取消，本次按标点拆分")
        except TimeoutError:
            logger.warning(
                "智能分段模型超时(> %.2fs)，本次按标点拆分",
                settings.timeout_seconds,
            )
        except SegmentationParseError as exc:
            logger.warning("智能分段模型输出不可用，本次按标点拆分: %s", exc)
        except Exception as exc:
            logger.warning(
                "智能分段模型调用失败，本次按标点拆分: %s", brief_exception(exc)
            )

        if segments is None:
            segments = split_text_locally(text)

        # 内容校验后才过滤纯不可见段，正文里的 ZWJ 等格式字符保持原样。
        segments = [
            segment
            for segment in segments
            if (settings.tail_clean_enabled or segment != "。")
            and has_visible_text(segment)
        ]
        if len(segments) == 1 and len(segments[0]) <= MAX_SEGMENT_CHARS:
            logger.debug("智能分段跳过：分段结果不足 2 段")
            return []
        return segments

    async def _segment_with_llm(
        self,
        event: AstrMessageEvent,
        text: str,
        settings: SegmentationSettings,
    ) -> list[str] | None:
        provider_id = (
            settings.provider_id
            or await self._context.get_current_chat_provider_id(
                umo=event.unified_msg_origin
            )
        )
        if not self._is_enabled():
            return []
        if not provider_id:
            logger.warning("未找到可用的分段模型，本次按标点拆分")
            return None

        prompt = build_segmentation_prompt(
            text,
            settings.style,
            settings.max_segments,
            tail_clean_enabled=settings.tail_clean_enabled,
            tail_clean_marks=settings.tail_clean_marks,
        )
        response = await self._context.llm_generate(
            prompt=prompt,
            chat_provider_id=provider_id,
        )
        segments = parse_segments_from_model_output(response.completion_text or "")
        originals: list[str] = []
        if not same_content(
            segments,
            text,
            tail_clean_enabled=settings.tail_clean_enabled,
            tail_clean_marks=settings.tail_clean_marks,
            head_clean_marks=settings.active_head_marks,
            source_segments=originals,
        ):
            raise SegmentationParseError("分段结果与原文不一致")
        return originals
