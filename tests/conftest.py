from __future__ import annotations

import atexit
import importlib.util
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

# AstrBot 导入时就会迁移根目录下的 data/cmd_config.json。
_host_root = TemporaryDirectory(prefix="astrbot-test-")
atexit.register(_host_root.cleanup)
os.environ["ASTRBOT_ROOT"] = _host_root.name
os.environ["ASTRBOT_DISABLE_METRICS"] = "1"

# 先初始化插件 API，避免旧版宿主导入管线时循环引用。
importlib.import_module("astrbot.api.star")

PKG_NAME = "astrbot_plugin_smart_segmentation"

_ROOT = Path(__file__).resolve().parents[1]

# GitHub 解压后的目录名可能带有分支后缀。
spec = importlib.util.spec_from_file_location(PKG_NAME, _ROOT / "__init__.py")
module = importlib.util.module_from_spec(spec)
sys.modules[PKG_NAME] = module
spec.loader.exec_module(module)
