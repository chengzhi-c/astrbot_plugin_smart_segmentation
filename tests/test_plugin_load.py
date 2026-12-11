from __future__ import annotations

def test_hooks_registered_in_astrbot_registry() -> None:
    """两个钩子必须注册进 AstrBot 的真实 handler registry。

    按事件类型 + 模块路径后缀匹配，而不是硬编码 handler_full_name：完整名字
    的格式（`f"{module}_{name}"`）和模块路径的导入方式都属于 AstrBot 内部约
    定，写死会让测试随导入方式变化而脆弱。
    """
    from astrbot.core.star.star_handler import EventType, star_handlers_registry
    from astrbot_plugin_smart_segmentation import main as main_mod

    module_suffix = main_mod.__name__

    def _registered(event_type: EventType) -> set[str]:
        return {
            handler.handler_name
            for handler in star_handlers_registry.get_handlers_by_event_type(
                event_type,
            )
            if handler.handler_module_path.endswith(module_suffix)
        }

    assert "on_decorating_result" in _registered(EventType.OnDecoratingResultEvent)
    assert "after_message_sent" in _registered(EventType.OnAfterMessageSentEvent)
