"""自定义 Fluent Design 组件（基于 QFluentWidgets 扩展，全程遵循 Fluent 主题）."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QMimeData, Qt, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDragMoveEvent, QDropEvent, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CardWidget,
    ComboBox,
    DoubleSpinBox,
    FluentIcon,
    IconWidget,
    LineEdit,
    MessageBoxBase,
    PlainTextEdit,
    SettingCard,
    SubtitleLabel,
    SwitchButton,
    isDarkTheme,
    qconfig,
    themeColor,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def is_supported_drop_mime(mime: QMimeData | None) -> bool:
    if mime is None:
        return False
    formats = mime.formats()
    if (
        'application/x-qt-windows-mime;value="foobar2000_playable_location_format"' in formats
        or 'application/x-qt-windows-mime;value="ACL.FileURIs"' in formats
    ):
        return True
    return mime.hasUrls()


def clone_drop_mime(src: QMimeData) -> QMimeData:
    """复制 QMimeData，避免事件结束后底层对象被 Qt 释放导致后台线程读取异常."""
    cloned = QMimeData()
    if src.hasUrls():
        cloned.setUrls(src.urls())
    if src.hasText():
        cloned.setText(src.text())
    for fmt in (
        'application/x-qt-windows-mime;value="foobar2000_playable_location_format"',
        'application/x-qt-windows-mime;value="ACL.FileURIs"',
    ):
        if fmt in src.formats():
            cloned.setData(fmt, src.data(fmt))
    return cloned


class DropZoneCard(CardWidget):
    """支持音频文件、文件夹及 foobar2000 / AIMP 拖拽导入的 Fluent 卡片容器."""

    mimeDropped = Signal(object)  # QMimeData 的副本

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._drag_active = False

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if is_supported_drop_mime(event.mimeData()):
            self._drag_active = True
            self.update()
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if is_supported_drop_mime(event.mimeData()):
            if not self._drag_active:
                self._drag_active = True
                self.update()
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self._drag_active = False
        self.update()
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self._drag_active = False
        self.update()
        src = event.mimeData()
        if not is_supported_drop_mime(src):
            event.ignore()
            return

        event.acceptProposedAction()
        self.mimeDropped.emit(clone_drop_mime(src))

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self._drag_active:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            color = themeColor()
            fill = QColor(color)
            fill.setAlpha(24 if isDarkTheme() else 18)
            painter.setBrush(fill)
            pen = QPen(color, 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRoundedRect(self.rect().adjusted(4, 4, -4, -4), 8, 8)
            painter.end()


class EmptyDropPlaceholder(QWidget):
    """空队列时的 Fluent 拖拽引导占位视图."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(10)

        self.iconWidget = IconWidget(FluentIcon.MUSIC_FOLDER, self)
        self.iconWidget.setFixedSize(48, 48)

        self.titleLabel = SubtitleLabel("拖入音频文件、文件夹或 foobar2000 曲目", self)
        self.titleLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.descLabel = CaptionLabel("支持 MP3、M4A、WAV、FLAC、OGG、OPUS、APE 等常见音频格式", self)
        self.descLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.btnRow = QHBoxLayout()
        self.btnRow.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.btnRow.setSpacing(12)

        layout.addWidget(self.iconWidget, 0, Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.titleLabel)
        layout.addWidget(self.descLabel)
        layout.addSpacing(8)
        layout.addLayout(self.btnRow)


class FluentComboSettingCard(SettingCard):
    """通用下拉选择 Fluent 设置卡片（直接读写回调，不强制绑定 QConfig 枚举）."""

    currentValueChanged = Signal(object)

    def __init__(
        self,
        icon,
        title: str,
        content: str,
        items: Sequence[tuple[str, object]],
        current_value: object,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(icon, title, content, parent)
        self.comboBox = ComboBox(self)
        self.comboBox.setMinimumWidth(180)
        self._values: list[object] = []

        selected_idx = 0
        for idx, (label, val) in enumerate(items):
            self.comboBox.addItem(label)
            self._values.append(val)
            if val == current_value:
                selected_idx = idx

        self.comboBox.setCurrentIndex(selected_idx)
        self.comboBox.currentIndexChanged.connect(self._on_changed)

        self.hBoxLayout.addWidget(self.comboBox, 0, Qt.AlignmentFlag.AlignRight)
        self.hBoxLayout.addSpacing(16)

    def _on_changed(self, index: int) -> None:
        if 0 <= index < len(self._values):
            self.currentValueChanged.emit(self._values[index])

    def setValue(self, value: object) -> None:
        if value in self._values:
            idx = self._values.index(value)
            self.comboBox.blockSignals(True)
            self.comboBox.setCurrentIndex(idx)
            self.comboBox.blockSignals(False)


class FluentSwitchSettingCard(SettingCard):
    """通用开关 Fluent 设置卡片."""

    checkedChanged = Signal(bool)

    def __init__(
        self,
        icon,
        title: str,
        content: str,
        checked: bool,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(icon, title, content, parent)
        self.switchButton = SwitchButton(self)
        self.switchButton.setOnText("开")
        self.switchButton.setOffText("关")
        self.switchButton.setChecked(checked)
        self.switchButton.checkedChanged.connect(self.checkedChanged.emit)

        self.hBoxLayout.addWidget(self.switchButton, 0, Qt.AlignmentFlag.AlignRight)
        self.hBoxLayout.addSpacing(16)

    def setChecked(self, checked: bool) -> None:
        self.switchButton.blockSignals(True)
        self.switchButton.setChecked(checked)
        self.switchButton.blockSignals(False)


class FluentDoubleSpinSettingCard(SettingCard):
    """浮点数数值 Fluent 设置卡片."""

    valueChanged = Signal(float)

    def __init__(
        self,
        icon,
        title: str,
        content: str,
        value: float,
        minimum: float = 0.0,
        maximum: float = 1.0,
        step: float = 0.05,
        decimals: int = 2,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(icon, title, content, parent)
        self.spinBox = DoubleSpinBox(self)
        self.spinBox.setRange(minimum, maximum)
        self.spinBox.setSingleStep(step)
        self.spinBox.setDecimals(decimals)
        self.spinBox.setValue(value)
        self.spinBox.setMinimumWidth(140)
        self.spinBox.valueChanged.connect(self.valueChanged.emit)

        self.hBoxLayout.addWidget(self.spinBox, 0, Qt.AlignmentFlag.AlignRight)
        self.hBoxLayout.addSpacing(16)


class FluentLineEditSettingCard(SettingCard):
    """文本输入 Fluent 设置卡片."""

    textCommitted = Signal(str)

    def __init__(
        self,
        icon,
        title: str,
        content: str,
        text: str = "",
        placeholder: str = "",
        is_password: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(icon, title, content, parent)
        self.lineEdit = LineEdit(self)
        self.lineEdit.setMinimumWidth(240)
        self.lineEdit.setText(text)
        self.lineEdit.setPlaceholderText(placeholder)
        if is_password:
            self.lineEdit.setEchoMode(LineEdit.EchoMode.Password)
        self.lineEdit.editingFinished.connect(lambda: self.textCommitted.emit(self.lineEdit.text().strip()))

        self.hBoxLayout.addWidget(self.lineEdit, 0, Qt.AlignmentFlag.AlignRight)
        self.hBoxLayout.addSpacing(16)


class CustomRegexDialog(MessageBoxBase):
    """自定义版权/演职员过滤正则编辑弹窗."""

    def __init__(self, patterns: Sequence[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.titleLabel = SubtitleLabel("自定义过滤规则", self)
        self.hintLabel = CaptionLabel("每行输入一条正则表达式，命中行将归类为演职员或版权声明信息", self)
        self.editor = PlainTextEdit(self)
        self.editor.setPlainText("\n".join(patterns))
        self.editor.setMinimumSize(460, 220)
        self.editor.setPlaceholderText("例如：\n^鸣谢[：:].*\n.*独家版权.*")

        self.viewLayout.addWidget(self.titleLabel)
        self.viewLayout.addWidget(self.hintLabel)
        self.viewLayout.addWidget(self.editor)

        self.yesButton.setText("保存")
        self.cancelButton.setText("取消")
        self.widget.setMinimumWidth(520)

    def getPatterns(self) -> list[str]:
        return [line.strip() for line in self.editor.toPlainText().splitlines() if line.strip()]


def make_transparent_scroll_style() -> str:
    return "QScrollArea { background-color: transparent; border: none; }"


def bind_theme_bg(widget: QWidget) -> None:
    """仅将目标页面容器自身背景设为透明，绝不级联覆盖子 Fluent 控件样式."""
    name = widget.objectName()
    if name:
        widget.setStyleSheet(f"#{name} {{ background-color: transparent; border: none; }}")
    qconfig.themeChanged.connect(lambda _: widget.update())
