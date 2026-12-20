# SPDX-FileCopyrightText: Copyright (C) 2024-2025 沉默の金 <cmzj@cmzj.org>
# SPDX-License-Identifier: GPL-3.0-only
"""LDDC 启动入口（PySide6 + QFluentWidgets Fluent Design）."""

from __future__ import annotations

import sys
from importlib.util import find_spec
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

__author__ = "沉默の金"
__license__ = "GPL-3.0-only"
name = "LDDC"

if find_spec("LDDC") is None:
    sys.path.append(str(Path(__file__).resolve().parent.parent))

# ruff: noqa: E402
from LDDC.common.logger import logger
from LDDC.gui.main_window import MainWindow


def main() -> int:
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName("LDDC")

    window = MainWindow()
    window.show()
    logger.info("LDDC Fluent UI 启动完成")
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
