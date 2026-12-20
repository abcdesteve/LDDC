"""LDDC 现代测试配置：隔离用户配置文件，避免测试污染本机配置."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

import pytest

from LDDC.common.data.config import cfg


@pytest.fixture(autouse=True)
def preserve_user_config() -> Generator[None, Any, None]:
    orig = cfg.copy()
    yield
    cfg.clear()
    cfg.update(orig)
    cfg.write_config()
