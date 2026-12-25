"""同步音频播放与逐字/逐行变色歌词预览组件（支持 Enhanced LRC 与普通 LRC）."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QRectF, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QMouseEvent, QPainter
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    CaptionLabel,
    CardWidget,
    FluentIcon,
    Slider,
    SmoothScrollArea,
    TransparentToolButton,
    isDarkTheme,
    qconfig,
    themeColor,
)

from LDDC.common.logger import logger
from LDDC.gui.components.fluent_widgets import make_transparent_scroll_style

if TYPE_CHECKING:
    from collections.abc import Sequence


_LINE_TS_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:\.(\d{1,3}))?\]")
_WORD_TS_RE = re.compile(r"<(\d{1,3}):(\d{2})(?:\.(\d{1,3}))?>")
_META_TAG_RE = re.compile(r"^\[[a-zA-Z]{1,10}:[^\]]*\]$")


@dataclass(slots=True)
class PreviewWord:
    """歌词中单个逐字/逐词片段的起止时间与文本."""

    start_ms: int
    end_ms: int
    text: str


@dataclass(slots=True)
class PreviewLine:
    """同一时间点下的一条轨道行（原文、翻译或注音）."""

    text: str
    words: list[PreviewWord] = field(default_factory=list)
    is_verbatim: bool = False


@dataclass(slots=True)
class PreviewGroup:
    """共享同一句首时间戳的多轨歌词组."""

    start_ms: int
    end_ms: int
    lines: list[PreviewLine] = field(default_factory=list)


def _ts_to_ms(minutes: str, seconds: str, frac: str | None) -> int:
    ms = (int(minutes) * 60 + int(seconds)) * 1000
    if frac:
        if len(frac) == 1:
            ms += int(frac) * 100
        elif len(frac) == 2:
            ms += int(frac) * 10
        else:
            ms += int(frac[:3])
    return ms


def _parse_enhanced_body(body: str, line_start_ms: int) -> tuple[PreviewLine, int | None]:
    """解析单行增强型 LRC（兼容单时间戳与双时间戳）或普通 LRC 文本."""
    matches = list(_WORD_TS_RE.finditer(body))
    if not matches:
        clean = body.strip()
        return PreviewLine(text=clean, words=[PreviewWord(line_start_ms, line_start_ms, clean)], is_verbatim=False), None

    words: list[PreviewWord] = []
    explicit_end: int | None = None

    if matches[0].start() > 0:
        prefix_txt = body[: matches[0].start()]
        if prefix_txt.strip():
            first_ts = _ts_to_ms(matches[0].group(1), matches[0].group(2), matches[0].group(3))
            words.append(PreviewWord(line_start_ms, max(line_start_ms, first_ts), prefix_txt))

    for idx, m in enumerate(matches):
        w_start = _ts_to_ms(m.group(1), m.group(2), m.group(3))
        next_match = matches[idx + 1] if idx + 1 < len(matches) else None
        seg_text = body[m.end() : next_match.start()] if next_match is not None else body[m.end() :]
        if seg_text == "":
            if words and w_start >= words[-1].start_ms:
                words[-1].end_ms = w_start
            explicit_end = w_start if explicit_end is None else max(explicit_end, w_start)
            continue

        if next_match is not None:
            w_end = _ts_to_ms(next_match.group(1), next_match.group(2), next_match.group(3))
        else:
            w_end = w_start + max(180, len(seg_text.strip()) * 180)
        words.append(PreviewWord(w_start, max(w_start, w_end), seg_text))
        explicit_end = max(explicit_end or 0, max(w_start, w_end))

    if not words:
        clean = _WORD_TS_RE.sub("", body).strip()
        return PreviewLine(text=clean, words=[PreviewWord(line_start_ms, line_start_ms, clean)], is_verbatim=False), explicit_end

    full_text = "".join(w.text for w in words)
    return PreviewLine(text=full_text, words=words, is_verbatim=True), explicit_end


def parse_lrc_for_preview(lrc_text: str) -> list[PreviewGroup]:
    """将增强型 LRC 或普通 LRC 文本解析为按时间排序的多轨预览组."""
    if not lrc_text or not lrc_text.strip():
        return []

    raw_items: list[tuple[int, int, PreviewLine, int | None]] = []
    order_counter = 0

    for raw_line in lrc_text.splitlines():
        stripped = raw_line.strip()
        if not stripped or _META_TAG_RE.match(stripped):
            continue

        ts_list: list[int] = []
        pos = 0
        while True:
            m = _LINE_TS_RE.match(stripped, pos)
            if not m:
                break
            ts_list.append(_ts_to_ms(m.group(1), m.group(2), m.group(3)))
            pos = m.end()

        if not ts_list:
            continue

        body = stripped[pos:]
        if not body.strip():
            continue

        for line_start in ts_list:
            parsed_line, explicit_end = _parse_enhanced_body(body, line_start)
            if parsed_line.text.strip():
                raw_items.append((line_start, order_counter, parsed_line, explicit_end))
                order_counter += 1

    if not raw_items:
        return []

    raw_items.sort(key=lambda item: (item[0], item[1]))

    groups: list[PreviewGroup] = []
    for line_start, _, pline, explicit_end in raw_items:
        if groups and abs(groups[-1].start_ms - line_start) <= 25:
            grp = groups[-1]
            grp.lines.append(pline)
            if explicit_end is not None:
                grp.end_ms = max(grp.end_ms, explicit_end)
        else:
            groups.append(
                PreviewGroup(
                    start_ms=line_start,
                    end_ms=explicit_end if explicit_end is not None else line_start,
                    lines=[pline],
                ),
            )

    for idx, grp in enumerate(groups):
        next_start = groups[idx + 1].start_ms if idx + 1 < len(groups) else None
        if grp.end_ms <= grp.start_ms:
            grp.end_ms = next_start if (next_start is not None and next_start > grp.start_ms) else grp.start_ms + 4000
        elif next_start is not None and grp.end_ms > next_start + 500:
            grp.end_ms = max(grp.start_ms + 100, grp.end_ms)

        for pline in grp.lines:
            if not pline.is_verbatim and pline.words:
                pline.words[0].start_ms = grp.start_ms
                pline.words[0].end_ms = grp.end_ms

    return groups


def compute_group_playback(groups: Sequence[PreviewGroup], position_ms: int) -> tuple[int, list[list[float]]]:
    """根据当前播放进度（毫秒）计算激活组索引及组内每行逐字高亮进度 [0.0, 1.0]."""
    if not groups or position_ms < groups[0].start_ms:
        return -1, []

    lo, hi = 0, len(groups) - 1
    active_idx = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if groups[mid].start_ms <= position_ms:
            active_idx = mid
            lo = mid + 1
        else:
            hi = mid - 1

    grp = groups[active_idx]
    line_progress: list[list[float]] = []
    for pline in grp.lines:
        if not pline.is_verbatim:
            line_progress.append([1.0] * len(pline.words))
            continue
        word_prog: list[float] = []
        for w in pline.words:
            if position_ms <= w.start_ms:
                word_prog.append(0.0)
            elif w.end_ms <= w.start_ms or position_ms >= w.end_ms:
                word_prog.append(1.0)
            else:
                word_prog.append((position_ms - w.start_ms) / (w.end_ms - w.start_ms))
        line_progress.append(word_prog)
    return active_idx, line_progress


def _format_mmss(ms: int) -> str:
    sec = max(0, int(ms) // 1000)
    return f"{sec // 60:02d}:{sec % 60:02d}"


class _FFmpegWavTranscodeWorker(QThread):
    """当系统多媒体后端无法直接解码某些音频（如 APE/OGG/OPUS/部分 FLAC）时，后台转为临时 PCM WAV."""

    finished_transcode = Signal(object, object, str)  # original_path, wav_path | None, error_msg

    def __init__(self, source_path: Path, parent=None) -> None:
        super().__init__(parent)
        self._source_path = source_path

    def run(self) -> None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self.finished_transcode.emit(self._source_path, None, "未检测到 ffmpeg，无法转码预览该音频格式")
            return
        try:
            tmp_dir = Path(tempfile.gettempdir()) / "lddc_preview_cache"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            wav_path = tmp_dir / f"preview_{abs(hash((str(self._source_path), self._source_path.stat().st_mtime_ns)))}.wav"
            if not wav_path.is_file() or wav_path.stat().st_size == 0:
                proc = subprocess.run(
                    [
                        ffmpeg_bin,
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(self._source_path),
                        "-vn",
                        "-acodec",
                        "pcm_s16le",
                        "-ar",
                        "44100",
                        "-ac",
                        "2",
                        str(wav_path),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=45,
                )
                if proc.returncode != 0 or not wav_path.is_file():
                    err = (proc.stderr or "ffmpeg 转码失败").strip()[:160]
                    self.finished_transcode.emit(self._source_path, None, err)
                    return
            self.finished_transcode.emit(self._source_path, wav_path, "")
        except Exception as exc:
            self.finished_transcode.emit(self._source_path, None, str(exc))


@dataclass(slots=True)
class _WordBox:
    x: float
    width: float
    text: str
    word_index: int


@dataclass(slots=True)
class _VisualRow:
    y: float
    height: float
    line_index: int
    is_verbatim: bool
    is_primary: bool
    boxes: list[_WordBox]


@dataclass(slots=True)
class _GroupLayout:
    group_index: int
    top: float
    bottom: float
    rows: list[_VisualRow]


class _KaraokeLyricsCanvas(QWidget):
    """自绘平滑逐字变色歌词画布."""

    seekRequested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self._groups: list[PreviewGroup] = []
        self._layouts: list[_GroupLayout] = []
        self._active_index: int = -1
        self._active_progress: list[list[float]] = []
        self._hover_index: int = -1
        self._position_ms: int = 0
        self._layout_width: int = 0

        self._primary_font = QFont()
        self._primary_font.setPointSize(11)
        self._primary_active_font = QFont(self._primary_font)
        self._primary_active_font.setBold(True)
        self._sub_font = QFont()
        self._sub_font.setPointSize(9)

        qconfig.themeChanged.connect(self.update)
        qconfig.themeColorChanged.connect(self.update)

    def set_groups(self, groups: list[PreviewGroup]) -> None:
        self._groups = groups
        self._active_index = -1
        self._active_progress = []
        self._hover_index = -1
        self._rebuild_layout(force=True)
        self.set_position(self._position_ms)

    def set_position(self, position_ms: int) -> bool:
        """更新当前播放时间，返回激活行是否发生变化."""
        self._position_ms = max(0, int(position_ms))
        new_idx, new_prog = compute_group_playback(self._groups, self._position_ms)
        changed = new_idx != self._active_index
        self._active_index = new_idx
        self._active_progress = new_prog
        self.update()
        return changed

    def active_group_center_y(self) -> int | None:
        if 0 <= self._active_index < len(self._layouts):
            gl = self._layouts[self._active_index]
            return int((gl.top + gl.bottom) / 2)
        return None

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if abs(self.width() - self._layout_width) >= 6:
            self._rebuild_layout(force=True)

    def _rebuild_layout(self, *, force: bool = False) -> None:
        avail_w = max(180, self.width() - 32)
        if not force and avail_w == self._layout_width:
            return
        self._layout_width = self.width()
        self._layouts.clear()

        if not self._groups:
            self.setMinimumHeight(180)
            self.update()
            return

        fm_pri = QFontMetrics(self._primary_active_font)
        fm_sub = QFontMetrics(self._sub_font)
        pad_x = 14.0
        max_line_w = max(140.0, float(self.width()) - pad_x * 2 - 12.0)

        y = 14.0
        for g_idx, grp in enumerate(self._groups):
            top = y
            y += 8.0
            visual_rows: list[_VisualRow] = []

            for l_idx, pline in enumerate(grp.lines):
                is_primary = l_idx == 0
                fm = fm_pri if is_primary else fm_sub
                row_h = float(fm.height() + (6 if is_primary else 4))

                if pline.is_verbatim and pline.words:
                    cur_x = pad_x
                    cur_boxes: list[_WordBox] = []
                    for w_idx, word in enumerate(pline.words):
                        w_px = float(fm.horizontalAdvance(word.text))
                        if cur_boxes and cur_x + w_px > pad_x + max_line_w:
                            visual_rows.append(_VisualRow(y, row_h, l_idx, True, is_primary, cur_boxes))
                            y += row_h
                            cur_x = pad_x
                            cur_boxes = []
                        cur_boxes.append(_WordBox(cur_x, w_px, word.text, w_idx))
                        cur_x += w_px
                    if cur_boxes:
                        visual_rows.append(_VisualRow(y, row_h, l_idx, True, is_primary, cur_boxes))
                        y += row_h
                else:
                    text = pline.text
                    chunk = ""
                    for ch in text:
                        cand = chunk + ch
                        if chunk and float(fm.horizontalAdvance(cand)) > max_line_w:
                            w_px = float(fm.horizontalAdvance(chunk))
                            visual_rows.append(_VisualRow(y, row_h, l_idx, False, is_primary, [_WordBox(pad_x, w_px, chunk, 0)]))
                            y += row_h
                            chunk = ch
                        else:
                            chunk = cand
                    if chunk:
                        w_px = float(fm.horizontalAdvance(chunk))
                        visual_rows.append(_VisualRow(y, row_h, l_idx, False, is_primary, [_WordBox(pad_x, w_px, chunk, 0)]))
                        y += row_h

            y += 8.0
            self._layouts.append(_GroupLayout(g_idx, top, y, visual_rows))
            y += 6.0

        self.setMinimumHeight(max(220, int(y + 24)))
        self.update()

    def _hit_group(self, py: float) -> int:
        for gl in self._layouts:
            if gl.top <= py <= gl.bottom:
                return gl.group_index
        return -1

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        idx = self._hit_group(event.position().y())
        if idx != self._hover_index:
            self._hover_index = idx
            self.setCursor(Qt.CursorShape.PointingHandCursor if idx >= 0 else Qt.CursorShape.ArrowCursor)
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        if self._hover_index != -1:
            self._hover_index = -1
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            idx = self._hit_group(event.position().y())
            if 0 <= idx < len(self._groups):
                self.seekRequested.emit(self._groups[idx].start_ms)
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)

        dark = isDarkTheme()
        accent = themeColor()

        if not self._groups:
            painter.setPen(QColor(170, 170, 170) if dark else QColor(120, 120, 120))
            painter.setFont(self._sub_font)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "暂无带时间戳歌词，导入音频并生成歌词后可同步变色预览")
            painter.end()
            return

        clip_top = event.rect().top() - 20
        clip_bottom = event.rect().bottom() + 20

        inactive_pri = QColor(220, 220, 220, 170) if dark else QColor(45, 45, 45, 175)
        inactive_sub = QColor(185, 185, 185, 130) if dark else QColor(95, 95, 95, 155)
        active_base_pri = QColor(235, 235, 235, 175) if dark else QColor(60, 60, 60, 165)
        active_base_sub = QColor(200, 200, 200, 145) if dark else QColor(90, 90, 90, 155)

        active_bg = QColor(accent)
        active_bg.setAlpha(40 if dark else 22)
        hover_bg = QColor(255, 255, 255, 14) if dark else QColor(0, 0, 0, 10)

        for gl in self._layouts:
            if gl.bottom < clip_top or gl.top > clip_bottom:
                continue

            is_active = gl.group_index == self._active_index
            is_hover = gl.group_index == self._hover_index

            card_rect = QRectF(4.0, gl.top, max(40.0, float(self.width()) - 8.0), gl.bottom - gl.top)
            if is_active:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(active_bg)
                painter.drawRoundedRect(card_rect, 8.0, 8.0)
            elif is_hover:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(hover_bg)
                painter.drawRoundedRect(card_rect, 8.0, 8.0)

            for row in gl.rows:
                font = (self._primary_active_font if is_active else self._primary_font) if row.is_primary else self._sub_font
                painter.setFont(font)

                if not is_active:
                    painter.setPen(inactive_pri if row.is_primary else inactive_sub)
                    for box in row.boxes:
                        painter.drawText(
                            QRectF(box.x, row.y, box.width + 4.0, row.height),
                            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                            box.text,
                        )
                    continue

                if not row.is_verbatim:
                    painter.setPen(accent)
                    for box in row.boxes:
                        painter.drawText(
                            QRectF(box.x, row.y, box.width + 4.0, row.height),
                            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                            box.text,
                        )
                    continue

                prog_list = self._active_progress[row.line_index] if row.line_index < len(self._active_progress) else []
                base_color = active_base_pri if row.is_primary else active_base_sub

                for box in row.boxes:
                    prog = prog_list[box.word_index] if box.word_index < len(prog_list) else 0.0
                    rect = QRectF(box.x, row.y, box.width + 4.0, row.height)
                    if prog <= 0.0:
                        painter.setPen(base_color)
                        painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, box.text)
                    elif prog >= 1.0:
                        painter.setPen(accent)
                        painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, box.text)
                    else:
                        painter.setPen(base_color)
                        painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, box.text)
                        painter.save()
                        painter.setClipRect(QRectF(box.x, row.y, box.width * prog, row.height))
                        painter.setPen(accent)
                        painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, box.text)
                        painter.restore()

        painter.end()


class KaraokeLyricsView(SmoothScrollArea):
    """带平滑自动滚动的逐字变色歌词视图."""

    seekRequested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setStyleSheet(make_transparent_scroll_style())
        self.enableTransparentBackground()

        self.canvas = _KaraokeLyricsCanvas(self)
        self.canvas.seekRequested.connect(self.seekRequested.emit)
        self.setWidget(self.canvas)

        self._last_manual_scroll = 0.0
        self.verticalScrollBar().sliderPressed.connect(self._mark_manual_scroll)

    def _mark_manual_scroll(self) -> None:
        self._last_manual_scroll = time.monotonic()

    def wheelEvent(self, event) -> None:
        self._mark_manual_scroll()
        super().wheelEvent(event)

    def set_lyrics_text(self, lrc_text: str) -> list[PreviewGroup]:
        groups = parse_lrc_for_preview(lrc_text)
        self.canvas.set_groups(groups)
        return groups

    def set_position(self, position_ms: int, *, auto_scroll: bool = True) -> None:
        changed = self.canvas.set_position(position_ms)
        if changed and auto_scroll and (time.monotonic() - self._last_manual_scroll) > 2.2:
            self.scroll_to_active()

    def scroll_to_active(self) -> None:
        center_y = self.canvas.active_group_center_y()
        if center_y is None:
            return
        viewport_h = self.viewport().height()
        target = max(0, center_y - viewport_h // 2)
        bar = self.verticalScrollBar()
        bar.setValue(min(bar.maximum(), target))


class LyricsPreviewPlayer(QWidget):
    """音频播放器 + 同步逐字变色歌词预览一体化 Fluent 控件."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._audio_path: Path | None = None
        self._active_media_path: Path | None = None
        self._fallback_wav_path: Path | None = None
        self._fallback_attempted: bool = False
        self._transcode_worker: _FFmpegWavTranscodeWorker | None = None

        self._duration_ms: int = 0
        self._position_ms: int = 0
        self._dragging_slider: bool = False
        self._pending_play: bool = False
        self._pending_seek_ms: int | None = None
        self._muted: bool = False
        self._volume_pct: int = 90

        self._player = None
        self._audio_output = None
        self._media_devices = None
        self._multimedia_ready = False

        self._init_ui()
        self._init_media_backend()

        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(30)
        self._tick_timer.timeout.connect(self._on_tick)

    def _init_media_backend(self) -> None:
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaDevices, QMediaPlayer

            self._media_devices = QMediaDevices(self)
            self._media_devices.audioOutputsChanged.connect(self._sync_default_audio_device)

            default_dev = QMediaDevices.defaultAudioOutput()
            if not default_dev.isNull():
                self._audio_output = QAudioOutput(default_dev, self)
            else:
                self._audio_output = QAudioOutput(self)
            self._audio_output.setMuted(False)
            self._audio_output.setVolume(self._volume_pct / 100.0)

            self._player = QMediaPlayer(self)
            self._player.setAudioOutput(self._audio_output)
            self._player.durationChanged.connect(self._on_duration_changed)
            self._player.positionChanged.connect(self._on_position_changed)
            self._player.playbackStateChanged.connect(self._on_playback_state_changed)
            self._player.mediaStatusChanged.connect(self._on_media_status_changed)
            self._player.errorOccurred.connect(self._on_player_error)
            self._multimedia_ready = True
        except Exception as exc:
            logger.warning("初始化 QtMultimedia 播放器失败，降级为手动进度预览: %s", exc)
            self._player = None
            self._audio_output = None
            self._multimedia_ready = False
            self._set_audio_hint(f"音频后端不可用: {exc}")

    def _sync_default_audio_device(self) -> None:
        """跟随系统默认输出设备切换（如插拔耳机/音箱），避免切设备后无声."""
        if self._audio_output is None:
            return
        try:
            from PySide6.QtMultimedia import QMediaDevices

            default_dev = QMediaDevices.defaultAudioOutput()
            if not default_dev.isNull() and self._audio_output.device() != default_dev:
                self._audio_output.setDevice(default_dev)
                self._audio_output.setMuted(self._muted)
                self._audio_output.setVolume(0.0 if self._muted else self._volume_pct / 100.0)
        except Exception as exc:
            logger.debug("刷新默认音频输出设备失败: %s", exc)

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 4, 0, 0)
        root.setSpacing(6)

        self.lyricsView = KaraokeLyricsView(self)
        self.lyricsView.seekRequested.connect(self._on_lyric_clicked)
        root.addWidget(self.lyricsView, 1)

        self.audioHintLabel = CaptionLabel("", self)
        self.audioHintLabel.setVisible(False)
        root.addWidget(self.audioHintLabel)

        ctrl_card = CardWidget(self)
        ctrl_layout = QHBoxLayout(ctrl_card)
        ctrl_layout.setContentsMargins(10, 6, 12, 6)
        ctrl_layout.setSpacing(6)

        self.playBtn = TransparentToolButton(FluentIcon.PLAY, ctrl_card)
        self.playBtn.setToolTip("播放 / 暂停预览")
        self.playBtn.setEnabled(False)
        self.playBtn.clicked.connect(self.toggle_play)

        self.stopBtn = TransparentToolButton(FluentIcon.CLOSE, ctrl_card)
        self.stopBtn.setToolTip("停止并释放音频文件")
        self.stopBtn.setEnabled(False)
        self.stopBtn.clicked.connect(self.stop)

        self.posLabel = CaptionLabel("00:00", ctrl_card)
        self.posLabel.setMinimumWidth(38)
        self.posLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.seekSlider = Slider(Qt.Orientation.Horizontal, ctrl_card)
        self.seekSlider.setRange(0, 0)
        self.seekSlider.sliderPressed.connect(self._on_slider_pressed)
        self.seekSlider.sliderReleased.connect(self._on_slider_released)
        self.seekSlider.sliderMoved.connect(self._on_slider_moved)

        self.durLabel = CaptionLabel("00:00", ctrl_card)
        self.durLabel.setMinimumWidth(38)
        self.durLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.muteBtn = TransparentToolButton(FluentIcon.VOLUME, ctrl_card)
        self.muteBtn.setToolTip("静音 / 取消静音")
        self.muteBtn.clicked.connect(self._toggle_mute)

        self.volumeSlider = Slider(Qt.Orientation.Horizontal, ctrl_card)
        self.volumeSlider.setRange(0, 100)
        self.volumeSlider.setValue(self._volume_pct)
        self.volumeSlider.setFixedWidth(72)
        self.volumeSlider.setToolTip("预览音量")
        self.volumeSlider.valueChanged.connect(self._on_volume_changed)

        ctrl_layout.addWidget(self.playBtn)
        ctrl_layout.addWidget(self.stopBtn)
        ctrl_layout.addWidget(self.posLabel)
        ctrl_layout.addWidget(self.seekSlider, 1)
        ctrl_layout.addWidget(self.durLabel)
        ctrl_layout.addWidget(self.muteBtn)
        ctrl_layout.addWidget(self.volumeSlider)

        root.addWidget(ctrl_card)

    def _set_audio_hint(self, text: str) -> None:
        self.audioHintLabel.setText(text)
        self.audioHintLabel.setVisible(bool(text))

    def _toggle_mute(self) -> None:
        self._muted = not self._muted
        self.muteBtn.setIcon(FluentIcon.MUTE if self._muted else FluentIcon.VOLUME)
        if self._audio_output is not None:
            self._audio_output.setMuted(self._muted)
            self._audio_output.setVolume(0.0 if self._muted else self._volume_pct / 100.0)

    def _on_volume_changed(self, value: int) -> None:
        self._volume_pct = max(0, min(100, int(value)))
        if self._volume_pct > 0 and self._muted:
            self._muted = False
            self.muteBtn.setIcon(FluentIcon.VOLUME)
        elif self._volume_pct == 0:
            self.muteBtn.setIcon(FluentIcon.MUTE)
        if self._audio_output is not None:
            self._audio_output.setMuted(self._muted)
            self._audio_output.setVolume(0.0 if self._muted else self._volume_pct / 100.0)

    def _apply_media_source(self, media_path: Path) -> None:
        if self._player is None:
            return
        self._sync_default_audio_device()
        self._active_media_path = media_path
        self._player.setSource(QUrl.fromLocalFile(str(media_path)))

    def load_audio(self, path: Path | None, *, fallback_duration_ms: int | None = None) -> None:
        """绑定待预览的音频文件；切换曲目时自动停止上一首."""
        normalized = path if (path is not None and path.is_file()) else None
        source_loaded = self._player is not None and not self._player.source().isEmpty()
        if (
            normalized == self._audio_path
            and (normalized is None or source_loaded)
            and (fallback_duration_ms is None or self._duration_ms > 0)
        ):
            return

        self.stop()
        self._audio_path = normalized
        self._active_media_path = None
        self._fallback_wav_path = None
        self._fallback_attempted = False
        self._pending_play = False
        self._pending_seek_ms = None
        self._position_ms = 0
        self._duration_ms = max(0, int(fallback_duration_ms or 0))
        self.posLabel.setText("00:00")
        self.durLabel.setText(_format_mmss(self._duration_ms))
        self.seekSlider.setRange(0, self._duration_ms)
        self.seekSlider.setValue(0)
        self.lyricsView.set_position(0, auto_scroll=False)
        self._set_audio_hint("")

        if normalized is not None and self._player is not None:
            self._apply_media_source(normalized)
            self.playBtn.setEnabled(True)
            self.stopBtn.setEnabled(True)
        else:
            if self._player is not None:
                self._player.setSource(QUrl())
            self.playBtn.setEnabled(False)
            self.stopBtn.setEnabled(False)

    def release_audio(self, target_path: Path | None = None) -> None:
        """写入音频内嵌标签前释放底层媒体句柄，防止 Windows 文件占用报错."""
        if target_path is not None and self._audio_path is not None:
            try:
                if target_path.resolve() != self._audio_path.resolve():
                    return
            except OSError:
                if target_path != self._audio_path:
                    return
        self._pending_play = False
        self._pending_seek_ms = None
        if self._player is not None:
            self._player.stop()
            self._player.setSource(QUrl())
        self._active_media_path = None
        self._tick_timer.stop()
        self.playBtn.setIcon(FluentIcon.PLAY)

    def reload_current_audio(self) -> None:
        """写入完成后重新挂载当前音频源（保持暂停，随时可点播）."""
        if self._audio_path is not None and self._audio_path.is_file() and self._player is not None:
            if self._player.source().isEmpty():
                target = self._fallback_wav_path if (self._fallback_wav_path and self._fallback_wav_path.is_file()) else self._audio_path
                self._apply_media_source(target)
                self.playBtn.setEnabled(True)
                self.stopBtn.setEnabled(True)

    def set_lyrics_text(self, lrc_text: str) -> None:
        groups = self.lyricsView.set_lyrics_text(lrc_text)
        if groups and self._duration_ms == 0:
            est_dur = groups[-1].end_ms
            self.seekSlider.setRange(0, est_dur)
            self.durLabel.setText(_format_mmss(est_dur))
        self.lyricsView.set_position(self._position_ms, auto_scroll=False)

    def toggle_play(self) -> None:
        if self._player is None or self._audio_path is None:
            return
        from PySide6.QtMultimedia import QMediaPlayer

        self._sync_default_audio_device()
        if self._audio_output is not None:
            self._audio_output.setMuted(self._muted)
            self._audio_output.setVolume(0.0 if self._muted else self._volume_pct / 100.0)

        if self._player.source().isEmpty():
            target = self._fallback_wav_path if (self._fallback_wav_path and self._fallback_wav_path.is_file()) else self._audio_path
            self._pending_play = True
            if self._position_ms > 0:
                self._pending_seek_ms = self._position_ms
            self._apply_media_source(target)
            self._player.play()
            return

        if self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self._pending_play = False
            self._player.pause()
        else:
            status = self._player.mediaStatus()
            if status in (QMediaPlayer.MediaStatus.LoadingMedia, QMediaPlayer.MediaStatus.NoMedia):
                self._pending_play = True
                if self._position_ms > 0:
                    self._pending_seek_ms = self._position_ms
            self._player.play()

    def stop(self) -> None:
        self._tick_timer.stop()
        self._pending_play = False
        self._pending_seek_ms = None
        if self._player is not None:
            self._player.stop()
        self._position_ms = 0
        self.playBtn.setIcon(FluentIcon.PLAY)
        self.posLabel.setText("00:00")
        self.seekSlider.setValue(0)
        self.lyricsView.set_position(0, auto_scroll=False)

    def seek_to(self, position_ms: int, *, auto_play: bool = False) -> None:
        pos = max(0, int(position_ms))
        if self._duration_ms > 0:
            pos = min(pos, self._duration_ms)
        self._position_ms = pos
        self.posLabel.setText(_format_mmss(pos))
        if not self._dragging_slider:
            self.seekSlider.setValue(pos)
        self.lyricsView.set_position(pos, auto_scroll=True)

        if self._player is not None and self._audio_path is not None:
            from PySide6.QtMultimedia import QMediaPlayer

            if self._player.source().isEmpty():
                target = self._fallback_wav_path if (self._fallback_wav_path and self._fallback_wav_path.is_file()) else self._audio_path
                self._pending_seek_ms = pos
                self._pending_play = auto_play
                self._apply_media_source(target)
                if auto_play:
                    self._player.play()
                return

            status = self._player.mediaStatus()
            if status in (QMediaPlayer.MediaStatus.LoadingMedia, QMediaPlayer.MediaStatus.NoMedia):
                self._pending_seek_ms = pos
                if auto_play:
                    self._pending_play = True
            else:
                self._player.setPosition(pos)
                if auto_play:
                    self._player.play()

    def _on_media_status_changed(self, status) -> None:
        if self._player is None:
            return
        from PySide6.QtMultimedia import QMediaPlayer

        if status in (QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferedMedia):
            if self._pending_seek_ms is not None:
                pos = self._pending_seek_ms
                self._pending_seek_ms = None
                self._player.setPosition(pos)
            if self._pending_play:
                self._pending_play = False
                self._player.play()
            if not self._player.hasAudio() and self._audio_path is not None and not self._fallback_attempted:
                self._trigger_wav_fallback("音频流未能被当前解码器识别")
        elif status == QMediaPlayer.MediaStatus.InvalidMedia:
            self._trigger_wav_fallback("系统解码器不支持该音频格式")

    def _on_player_error(self, error, error_string: str) -> None:
        logger.warning("预览播放器解码失败 (%s): %s", error, error_string)
        self._trigger_wav_fallback(error_string or str(error))

    def _trigger_wav_fallback(self, reason: str) -> None:
        if self._audio_path is None or self._fallback_attempted:
            self._set_audio_hint(f"无法播放该音频: {reason}")
            return
        self._fallback_attempted = True
        self._set_audio_hint("正在通过 FFmpeg 兼容解码音频以恢复声音...")
        self._transcode_worker = _FFmpegWavTranscodeWorker(self._audio_path, parent=self)
        self._transcode_worker.finished_transcode.connect(self._on_wav_fallback_ready)
        self._transcode_worker.start()

    def _on_wav_fallback_ready(self, orig_path: Path, wav_path: Path | None, err_msg: str) -> None:
        if orig_path != self._audio_path:
            return
        if wav_path is None or not wav_path.is_file():
            self._set_audio_hint(f"预览音频解码失败: {err_msg}")
            return
        self._fallback_wav_path = wav_path
        self._set_audio_hint("")
        self._pending_play = True
        if self._position_ms > 0:
            self._pending_seek_ms = self._position_ms
        self._apply_media_source(wav_path)
        if self._player is not None:
            self._player.play()

    def _on_lyric_clicked(self, start_ms: int) -> None:
        self.seek_to(start_ms, auto_play=self._player is not None and self._audio_path is not None)

    def _on_duration_changed(self, duration_ms: int) -> None:
        if duration_ms > 0:
            self._duration_ms = int(duration_ms)
            self.seekSlider.setRange(0, self._duration_ms)
            self.durLabel.setText(_format_mmss(self._duration_ms))

    def _on_position_changed(self, position_ms: int) -> None:
        self._position_ms = int(position_ms)
        if not self._dragging_slider:
            self.seekSlider.setValue(self._position_ms)
        self.posLabel.setText(_format_mmss(self._position_ms))
        self.lyricsView.set_position(self._position_ms, auto_scroll=True)

    def _on_playback_state_changed(self, state) -> None:
        from PySide6.QtMultimedia import QMediaPlayer

        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self.playBtn.setIcon(FluentIcon.PAUSE if playing else FluentIcon.PLAY)
        if playing:
            self._tick_timer.start()
        else:
            self._tick_timer.stop()

    def _on_tick(self) -> None:
        if self._player is None:
            return
        pos = int(self._player.position())
        self._position_ms = pos
        if not self._dragging_slider:
            self.seekSlider.setValue(pos)
        self.posLabel.setText(_format_mmss(pos))
        self.lyricsView.set_position(pos, auto_scroll=True)

    def _on_slider_pressed(self) -> None:
        self._dragging_slider = True

    def _on_slider_moved(self, value: int) -> None:
        self._position_ms = int(value)
        self.posLabel.setText(_format_mmss(self._position_ms))
        self.lyricsView.set_position(self._position_ms, auto_scroll=False)

    def _on_slider_released(self) -> None:
        self._dragging_slider = False
        self.seek_to(self.seekSlider.value(), auto_play=False)

    def shutdown(self) -> None:
        self.release_audio()
        if self._transcode_worker is not None and self._transcode_worker.isRunning():
            self._transcode_worker.wait(1500)
