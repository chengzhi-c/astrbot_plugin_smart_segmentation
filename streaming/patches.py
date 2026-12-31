"""Optional streaming wrapper for ResultDecorateStage.process."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent

from ..chain_utils import is_streaming_result
from ..errors import brief_exception
from ..settings import SegmentationSettings
from .wrapper import decorate_streaming_result

_SettingsGetter = Callable[[], SegmentationSettings | None]

_PATCH_OWNER_ATTR = "_smart_segmentation_patch_owner"
_PATCH_ATTR = "_smart_segmentation_patch"
_HOST_ORIGINAL_ATTR = "_smart_segmentation_host_original"


class StreamingPatchManager:
    """只替换宿主原方法或本插件留下的流式补丁。"""

    def __init__(
        self,
        *,
        owner_token: str,
        get_settings: _SettingsGetter,
    ) -> None:
        self._owner_token = owner_token
        self._get_settings: _SettingsGetter | None = get_settings
        self._holder: Any = None
        self._patch: Callable | None = None
        self._blocked_on: Callable | None = None

    def mark_stopping(self) -> None:
        # 第三方可能长期持有旧闭包，及时释放绑定在插件实例上的方法。
        self._get_settings = None

    def sync(self, settings: SegmentationSettings | None) -> None:
        if self._get_settings is None or not (
            settings and settings.streaming_compat_enabled
        ):
            self._restore(self._patch)
            self._patch = self._blocked_on = None
            return

        try:
            blocker = self._install()
            if blocker is not None and blocker is not self._blocked_on:
                logger.warning("流式分段环节已由其他插件接管，保留现有处理")
        except Exception as exc:
            blocker = type(exc)
            if blocker is not self._blocked_on:
                logger.warning(
                    "智能分段流式兼容启用失败,本条回复按原样发送: %s",
                    brief_exception(exc),
                )
        self._blocked_on = blocker

    @property
    def _is_owner(self) -> bool:
        return getattr(self._holder, _PATCH_OWNER_ATTR) == self._owner_token

    def _install(self) -> Callable | None:
        """返回占用该环节的第三方方法，供下次同步去重告警。"""
        if self._holder is None:
            from astrbot.core.pipeline.result_decorate.stage import ResultDecorateStage

            # 即使被第三方阻挡，也要让旧实例停止接管。
            self._holder = ResultDecorateStage
            setattr(self._holder, _PATCH_OWNER_ATTR, self._owner_token)

        current = self._holder.process
        if not self._is_owner or current is self._patch:
            return None

        # wraps 会复制属性，只有函数本身可以被替换。
        host = getattr(self._holder, _HOST_ORIGINAL_ATTR, current)
        patch, original = getattr(current, _PATCH_ATTR, (None, host))
        if current is not patch and current is not original:
            return current

        async def patched_process(stage_self, event: AstrMessageEvent):
            self._before_process(patched_process, event)
            async for item in original(stage_self, event):
                yield item

        setattr(patched_process, _PATCH_ATTR, (patched_process, original))
        setattr(self._holder, _HOST_ORIGINAL_ATTR, original)
        self._holder.process = self._patch = patched_process
        logger.info("智能分段流式兼容补丁已启用")
        return None

    def _restore(self, patch: Callable | None) -> None:
        if patch is not None and self._holder.process is patch:
            _, original = getattr(patch, _PATCH_ATTR)
            self._holder.process = original
            if hasattr(self._holder, _HOST_ORIGINAL_ATTR):
                delattr(self._holder, _HOST_ORIGINAL_ATTR)

    def _before_process(self, patch: Callable, event: AstrMessageEvent) -> None:
        if self._get_settings is None or self._patch is not patch or not self._is_owner:
            self._restore(patch)
            return

        try:
            result = event.get_result()
            if not is_streaming_result(result):
                return
            settings = self._get_settings()
            if settings is not None:
                decorate_streaming_result(event, result, settings)
        except Exception as exc:
            # 装饰失败仍须交给宿主发送，宿主自身的异常由管线处理。
            logger.warning(
                "智能分段流式拆段失败,本条回复按原样发送: %s",
                brief_exception(exc),
            )
