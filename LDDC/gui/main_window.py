"""LDDC 主窗口：基于 QFluentWidgets FluentWindow 的现代三页布局."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor, QIcon
from PySide6.QtWidgets import QApplication
from qfluentwidgets import FluentIcon, FluentWindow, NavigationItemPosition, Theme, setTheme, setThemeColor

from LDDC.common.data.config import cfg
from LDDC.common.thread import set_exited
from LDDC.gui.pages import DevToolsPage, SearchToolsPage, SettingsPage, WorkspacePage


def apply_saved_theme() -> None:
    mode = str(cfg["color_scheme"] or "auto").lower()
    if mode == "light":
        setTheme(Theme.LIGHT)
    elif mode == "dark":
        setTheme(Theme.DARK)
    else:
        setTheme(Theme.AUTO)

    accent = str(cfg["theme_color"] or "#0078D4")
    if accent:
        setThemeColor(accent)


class MainWindow(FluentWindow):
    """LDDC 主窗口."""

    def __init__(self) -> None:
        super().__init__()
        apply_saved_theme()

        self.setWindowTitle("LDDC")
        self.setCustomBackgroundColor(QColor(243, 243, 243), QColor(32, 32, 32))
        logo_path = Path(__file__).resolve().parent.parent / "res" / "img" / "icon" / "logo.png"
        if logo_path.is_file():
            self.setWindowIcon(QIcon(str(logo_path)))

        self.resize(1240, 780)
        self.setMinimumSize(1020, 660)

        self.workspacePage = WorkspacePage(self)
        self.searchToolsPage = SearchToolsPage(self)
        self.devToolsPage = DevToolsPage(self)
        self.settingsPage = SettingsPage(self)

        # 工作台快捷配置与设置页双向同步
        self.workspacePage.configSynced.connect(self.settingsPage.sync_from_config)
        self.workspacePage.sendToDebugRequested.connect(self._open_in_dev_tools)
        self.settingsPage.settingsChanged.connect(self.workspacePage.sync_from_config)
        self.settingsPage.settingsChanged.connect(self.searchToolsPage.rerender_search_preview)
        self.settingsPage.settingsChanged.connect(self.devToolsPage.sync_from_config)

        self.addSubInterface(self.workspacePage, FluentIcon.MUSIC, "工作台", NavigationItemPosition.TOP)
        self.addSubInterface(self.searchToolsPage, FluentIcon.SEARCH, "搜索与整理", NavigationItemPosition.TOP)
        self.addSubInterface(self.devToolsPage, FluentIcon.DEVELOPER_TOOLS, "开发调试", NavigationItemPosition.TOP)
        self.addSubInterface(self.settingsPage, FluentIcon.SETTING, "设置", NavigationItemPosition.BOTTOM)

        self.navigationInterface.setExpandWidth(180)
        self._center_on_screen()

    def _open_in_dev_tools(self, audio_path: Path) -> None:
        self.switchTo(self.devToolsPage)
        self.devToolsPage.load_audio_file(audio_path, auto_load_step1=True)

    def _center_on_screen(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            x = geo.x() + (geo.width() - self.width()) // 2
            y = geo.y() + (geo.height() - self.height()) // 2
            self.move(x, y)

    def closeEvent(self, event) -> None:
        set_exited()
        self.workspacePage.shutdown()
        self.searchToolsPage.shutdown()
        self.devToolsPage.shutdown()
        super().closeEvent(event)
