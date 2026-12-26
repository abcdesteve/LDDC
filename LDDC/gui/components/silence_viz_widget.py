"""静音片段分析与歌词蓝黄交替/红字错位可视化组件."""

from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QRectF, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QSplitter,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    CaptionLabel,
    CardWidget,
    ComboBox,
    TableWidget,
    isDarkTheme,
    qconfig,
    themeColor,
)

from LDDC.common.time import ms2formattime
from LDDC.core.smart.silence_visualizer import (
    CutHighlightRole,
    LineSilenceComparison,
    SilenceVisualizationReport,
    compare_lyrics_with_silence,
    format_intervals,
)

if TYPE_CHECKING:
    from LDDC.common.models import Lyrics
    from LDDC.core.smart.audio_analyzer import AudioAnalysis


def _fmt_ms(ms: int | None) -> str:
    if ms is None:
        return "--:--.--"
    return ms2formattime(max(0, int(ms)))


def render_colored_lyrics_html(
    report: SilenceVisualizationReport,
    *,
    dark: bool,
    only_misaligned: bool = False,
    selected_line_index: int = -1,
) -> str:
    """将对比报告渲染为蓝黄交替 + 红字错位高亮的富文本 HTML."""
    if not report.lines:
        hint_color = "#A6A6A6" if dark else "#707070"
        return f'<div style="color:{hint_color};padding:18px;text-align:center;">暂无可对比的带时间戳歌词，请先执行步骤 1 与步骤 4</div>'

    if dark:
        styles = {
            CutHighlightRole.BLUE: "color:#60A5FA;background:rgba(59,130,246,0.22);border-radius:3px;padding:1px 2px;",
            CutHighlightRole.YELLOW: "color:#FACC15;background:rgba(250,204,21,0.20);border-radius:3px;padding:1px 2px;",
            CutHighlightRole.RED: "color:#FFFFFF;background:#EF4444;font-weight:700;border-radius:3px;padding:1px 3px;",
        }
        ts_color = "#9CA3AF"
        sel_bg = "rgba(96,165,250,0.16)"
        row_border = "rgba(255,255,255,0.06)"
    else:
        styles = {
            CutHighlightRole.BLUE: "color:#1D4ED8;background:rgba(59,130,246,0.16);border-radius:3px;padding:1px 2px;",
            CutHighlightRole.YELLOW: "color:#92400E;background:rgba(250,204,21,0.34);border-radius:3px;padding:1px 2px;",
            CutHighlightRole.RED: "color:#FFFFFF;background:#DC2626;font-weight:700;border-radius:3px;padding:1px 3px;",
        }
        ts_color = "#6B7280"
        sel_bg = "rgba(37,99,235,0.10)"
        row_border = "rgba(0,0,0,0.06)"

    rows_html: list[str] = []
    for line in report.lines:
        if only_misaligned and not line.has_misalignment:
            continue

        spans: list[str] = []
        for tok in line.tokens:
            safe_txt = escape(tok.text).replace(" ", "&nbsp;")
            st = styles[tok.role]
            title_attr = f' title="{escape(tok.reason)}"' if tok.reason else ""
            spans.append(f'<span style="{st}"{title_attr}>{safe_txt}</span>')

        bg = f"background:{sel_bg};" if line.line_index == selected_line_index else ""
        ts_str = f"[{_fmt_ms(line.lyric_start_ms)}]"
        badge = ""
        if line.has_misalignment:
            badge_color = "#FCA5A5" if dark else "#DC2626"
            badge = f' <span style="font-size:11px;color:{badge_color};">({escape(line.status_text)})</span>'

        rows_html.append(
            f'<div style="padding:5px 8px;margin-bottom:3px;border-radius:6px;border-bottom:1px solid {row_border};{bg}">'
            f'<a href="line:{line.line_index}" style="text-decoration:none;color:{ts_color};font-family:Consolas,monospace;font-size:11px;">'
            f"{line.line_index + 1:02d} {ts_str}</a>&nbsp;&nbsp;"
            f'<span style="font-size:14px;line-height:1.7;">{"".join(spans)}</span>{badge}'
            f"</div>",
        )

    if not rows_html:
        ok_color = "#4ADE80" if dark else "#15803D"
        return f'<div style="color:{ok_color};padding:18px;text-align:center;">所有歌词行均与静音切分完美匹配，无错位字</div>'

    return "".join(rows_html)


class _SilenceTimelineCanvas(QWidget):
    """顶部音频响度 + 蓝黄有声段 + 静音区间 + 歌词起点时间轴总览条."""

    timeClicked = Signal(int)  # ms

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(74)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._analysis: AudioAnalysis | None = None
        self._report: SilenceVisualizationReport | None = None
        self._selected_line: LineSilenceComparison | None = None
        qconfig.themeChanged.connect(self.update)
        qconfig.themeColorChanged.connect(self.update)

    def set_data(self, analysis: AudioAnalysis | None, report: SilenceVisualizationReport | None) -> None:
        self._analysis = analysis
        self._report = report
        self._selected_line = None
        self.update()

    def set_selected_line(self, line: LineSilenceComparison | None) -> None:
        self._selected_line = line
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._analysis and self._analysis.duration_ms > 0:
            w = max(1.0, float(self.width() - 16))
            ratio = max(0.0, min(1.0, (event.position().x() - 8.0) / w))
            self.timeClicked.emit(int(round(ratio * self._analysis.duration_ms)))
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:
        _ = event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        dark = isDarkTheme()
        rect = self.rect().adjusted(4, 4, -4, -4)
        bg = QColor(36, 36, 36) if dark else QColor(246, 247, 249)
        border = QColor(255, 255, 255, 28) if dark else QColor(0, 0, 0, 22)
        painter.setBrush(bg)
        painter.setPen(QPen(border, 1))
        painter.drawRoundedRect(rect, 6, 6)

        if self._analysis is None or self._analysis.duration_ms <= 0:
            painter.setPen(QColor(160, 160, 160) if dark else QColor(120, 120, 120))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "执行步骤 4（音频响度与静音分析）后显示时间轴波形与切分区间")
            painter.end()
            return

        dur = float(self._analysis.duration_ms)
        inner = rect.adjusted(4, 4, -4, -4)
        ix, iy, iw, ih = float(inner.left()), float(inner.top()), float(inner.width()), float(inner.height())

        def _x_of(ms: int) -> float:
            return ix + max(0.0, min(1.0, ms / dur)) * iw

        # 1. 绘制静音底色与蓝黄交替有声段背景
        blue_fill = QColor(59, 130, 246, 58 if dark else 46)
        yellow_fill = QColor(250, 204, 21, 56 if dark else 74)
        silence_fill = QColor(255, 255, 255, 14) if dark else QColor(0, 0, 0, 16)

        painter.setPen(Qt.PenStyle.NoPen)
        for gs, ge in self._analysis.silence_gaps:
            x1, x2 = _x_of(gs), _x_of(ge)
            painter.setBrush(silence_fill)
            painter.drawRect(QRectF(x1, iy, max(1.0, x2 - x1), ih))

        for idx, (ss, se) in enumerate(self._analysis.speech_segments):
            x1, x2 = _x_of(ss), _x_of(se)
            painter.setBrush(blue_fill if idx % 2 == 0 else yellow_fill)
            painter.drawRect(QRectF(x1, iy, max(1.0, x2 - x1), ih))

        # 2. 绘制降采样后的 RMS 响度曲线
        rms = self._analysis.rms_db
        if len(rms) > 1:
            bins = min(int(iw), len(rms))
            if bins >= 2:
                indices = np.linspace(0, len(rms) - 1, bins).astype(int)
                sampled = rms[indices]
                lo = float(np.percentile(sampled, 5))
                hi = float(np.percentile(sampled, 98))
                span = max(hi - lo, 1.0)
                wave_pen = QPen(QColor(220, 220, 220, 140) if dark else QColor(60, 60, 60, 120), 1.1)
                painter.setPen(wave_pen)
                base_y = iy + ih - 12.0
                max_h = ih - 18.0
                for b in range(bins):
                    norm = max(0.0, min(1.0, (float(sampled[b]) - lo) / span))
                    px = ix + (b / max(1, bins - 1)) * iw
                    painter.drawLine(int(px), int(base_y), int(px), int(base_y - norm * max_h))

        # 3. 绘制歌词每行起点标记（正常为蓝/主题色，错位为亮红）
        if self._report is not None:
            ok_pen = QPen(QColor(34, 197, 94) if dark else QColor(22, 163, 74), 1.5)
            bad_pen = QPen(QColor(239, 68, 68), 2.0)
            for line in self._report.lines:
                lx = _x_of(line.lyric_start_ms)
                painter.setPen(bad_pen if line.has_misalignment else ok_pen)
                painter.drawLine(int(lx), int(iy + ih - 12), int(lx), int(iy + ih))

        # 4. 高亮当前选中的歌词行区间
        if self._selected_line is not None:
            sx1 = _x_of(self._selected_line.lyric_start_ms)
            sx2 = _x_of(self._selected_line.lyric_end_ms)
            accent = themeColor()
            sel_fill = QColor(accent)
            sel_fill.setAlpha(45)
            painter.setBrush(sel_fill)
            painter.setPen(QPen(accent, 1.5))
            painter.drawRect(QRectF(sx1, iy, max(3.0, sx2 - sx1), ih))

        painter.end()


class SilenceVisualizationWidget(QWidget):
    """开发调试页专用的静音切分与原歌词蓝黄/红字可视化对比视图."""

    seekRequested = Signal(int)  # 毫秒

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._analysis: AudioAnalysis | None = None
        self._report: SilenceVisualizationReport | None = None
        self._selected_line_index: int = -1
        self._view_mode: str = "all"  # all | misaligned | gaps

        self._init_ui()
        qconfig.themeChanged.connect(self._rerender_html)

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 4, 0, 0)
        root.setSpacing(8)

        # 顶部图例与筛选条
        top_row = QHBoxLayout()
        top_row.setSpacing(10)

        self.legendLabel = CaptionLabel(
            "蓝 / 黄交替：静音隔开的完美有声段   |   红底白字：切分错位或落入静音",
            self,
        )
        self.summaryLabel = CaptionLabel("尚未对比", self)

        self.filterCombo = ComboBox(self)
        self.filterCombo.addItem("全部歌词行")
        self.filterCombo.addItem("仅看错位行")
        self.filterCombo.addItem("静音区间明细")
        self.filterCombo.setFixedWidth(122)
        self.filterCombo.currentIndexChanged.connect(self._on_filter_changed)

        top_row.addWidget(self.legendLabel, 1)
        top_row.addWidget(self.summaryLabel)
        top_row.addWidget(self.filterCombo)
        root.addLayout(top_row)

        # 波形与静音/有声时间轴总览条
        self.timelineCanvas = _SilenceTimelineCanvas(self)
        self.timelineCanvas.timeClicked.connect(self._on_timeline_clicked)
        root.addWidget(self.timelineCanvas)

        # 上下可拖拽分栏：上方蓝黄/红字原歌词，下方歌词时间 vs 静音分析时间对照表
        self.splitter = QSplitter(Qt.Orientation.Vertical, self)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(6)

        lyrics_card = CardWidget(self.splitter)
        lc_layout = QVBoxLayout(lyrics_card)
        lc_layout.setContentsMargins(8, 8, 8, 8)
        self.lyricsBrowser = QTextBrowser(lyrics_card)
        self.lyricsBrowser.setOpenLinks(False)
        self.lyricsBrowser.setStyleSheet("QTextBrowser { background: transparent; border: none; }")
        self.lyricsBrowser.anchorClicked.connect(self._on_lyric_anchor_clicked)
        lc_layout.addWidget(self.lyricsBrowser, 1)
        self.splitter.addWidget(lyrics_card)

        # 下方时间对照表
        self.timeTable = TableWidget(self.splitter)
        self.timeTable.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.timeTable.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.timeTable.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.timeTable.verticalHeader().hide()
        self.timeTable.verticalHeader().setDefaultSectionSize(32)
        self.timeTable.setBorderVisible(False)
        self.timeTable.setBorderRadius(6)
        self.timeTable.setWordWrap(False)
        self.timeTable.setMinimumHeight(140)
        self.timeTable.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.timeTable.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.timeTable.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.timeTable.itemSelectionChanged.connect(self._on_table_row_selected)
        self.timeTable.cellDoubleClicked.connect(self._on_table_double_clicked)
        self.splitter.addWidget(self.timeTable)

        self.splitter.setSizes([240, 210])
        root.addWidget(self.splitter, 1)

        self._configure_line_table_headers()
        self.clear()

    def _configure_line_table_headers(self) -> None:
        self.timeTable.setColumnCount(7)
        self.timeTable.setHorizontalHeaderLabels(
            ["行号", "歌词内容", "歌词时间", "有声分析时间", "静音分析时间", "首句偏差", "切分状态"],
        )
        hdr = self.timeTable.horizontalHeader()
        hdr.setStretchLastSection(False)
        hdr.setMinimumSectionSize(42)
        for col, width in enumerate((46, 150, 128, 138, 138, 72, 165)):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self.timeTable.setColumnWidth(col, width)

    def _configure_gap_table_headers(self) -> None:
        self.timeTable.setColumnCount(5)
        self.timeTable.setHorizontalHeaderLabels(
            ["段号", "类型", "静音/有声分析时间", "时长(ms)", "对应歌词时间与内容"],
        )
        hdr = self.timeTable.horizontalHeader()
        hdr.setStretchLastSection(False)
        hdr.setMinimumSectionSize(44)
        for col, width in enumerate((48, 66, 146, 78, 280)):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self.timeTable.setColumnWidth(col, width)

    def clear(self) -> None:
        self._analysis = None
        self._report = None
        self._selected_line_index = -1
        self.summaryLabel.setText("尚未对比")
        self.timelineCanvas.set_data(None, None)
        self.lyricsBrowser.setHtml(
            '<div style="color:#888888;padding:18px;text-align:center;">'
            "请先在左侧执行「1. 读取音频与内嵌歌词」与「4. 音频响度与静音分析」"
            "</div>",
        )
        self.timeTable.setRowCount(0)

    def update_comparison(self, lyrics: Lyrics | None, analysis: AudioAnalysis | None) -> SilenceVisualizationReport | None:
        """根据最新歌词与响度分析刷新全部可视化视图."""
        self._analysis = analysis
        self._selected_line_index = -1
        if analysis is None:
            self.clear()
            return None

        report = compare_lyrics_with_silence(lyrics, analysis)
        self._report = report
        self.timelineCanvas.set_data(analysis, report)
        self.summaryLabel.setText(
            f"共 {report.total_lines} 行 · 错位 {report.misaligned_lines} 行({report.misaligned_tokens} 处) · "
            f"有声 {len(report.speech_segments)} 段 / 静音 {len(report.silence_gaps)} 段",
        )
        self._rerender_html()
        self._populate_table()
        return report

    def _on_filter_changed(self, index: int) -> None:
        self._view_mode = ("all", "misaligned", "gaps")[index] if 0 <= index < 3 else "all"
        self._rerender_html()
        self._populate_table()

    def _rerender_html(self) -> None:
        if self._report is None:
            return
        html = render_colored_lyrics_html(
            self._report,
            dark=isDarkTheme(),
            only_misaligned=(self._view_mode == "misaligned"),
            selected_line_index=self._selected_line_index,
        )
        self.lyricsBrowser.setHtml(html)

    def _populate_table(self) -> None:
        self.timeTable.setRowCount(0)
        if self._report is None:
            return

        if self._view_mode == "gaps":
            self._configure_gap_table_headers()
            self._populate_gap_rows()
            return

        self._configure_line_table_headers()
        mono = QFont("Consolas")
        mono.setPointSize(9)
        row_idx = 0
        for line in self._report.lines:
            if self._view_mode == "misaligned" and not line.has_misalignment:
                continue
            self.timeTable.insertRow(row_idx)
            lyric_span = f"{_fmt_ms(line.lyric_start_ms)}~{_fmt_ms(line.lyric_end_ms)}"
            speech_span = format_intervals(line.matched_speech_intervals, max_items=2)
            silence_span = format_intervals(line.overlapping_silence_gaps, max_items=2)
            offset_txt = f"{line.start_offset_ms:+d}ms" if line.start_offset_ms is not None else "-"

            vals = [
                f"{line.line_index + 1:02d}",
                line.text.strip(),
                lyric_span,
                speech_span,
                silence_span,
                offset_txt,
                line.status_text,
            ]
            for col, text in enumerate(vals):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, line.line_index)
                if col in (0, 5):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col in (2, 3, 4, 5):
                    item.setFont(mono)
                if line.has_misalignment and col in (0, 6):
                    item.setForeground(QColor("#EF4444"))
                self.timeTable.setItem(row_idx, col, item)
            row_idx += 1

    def _populate_gap_rows(self) -> None:
        if self._report is None:
            return
        mono = QFont("Consolas")
        mono.setPointSize(9)

        # 合并有声段与静音段按时间先后排列
        combined: list[tuple[int, int, str]] = [
            (s, e, "有声") for s, e in self._report.speech_segments
        ] + [
            (s, e, "静音") for s, e in self._report.silence_gaps
        ]
        combined.sort(key=lambda x: x[0])

        for row_idx, (s, e, kind) in enumerate(combined):
            self.timeTable.insertRow(row_idx)
            overlapping_lines = [
                f"#{ln.line_index + 1:02d}[{_fmt_ms(ln.lyric_start_ms)}]{ln.text.strip()[:12]}"
                for ln in self._report.lines
                if min(e, ln.lyric_end_ms) > max(s, ln.lyric_start_ms)
            ]
            lyric_desc = " / ".join(overlapping_lines[:3]) or "(无歌词重叠)"
            vals = [
                f"{row_idx + 1:02d}",
                kind,
                f"{_fmt_ms(s)}~{_fmt_ms(e)}",
                str(e - s),
                lyric_desc,
            ]
            for col, text in enumerate(vals):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, s)
                if col in (0, 1, 3):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col in (2, 3):
                    item.setFont(mono)
                if kind == "静音" and col == 1:
                    item.setForeground(QColor("#F59E0B"))
                self.timeTable.setItem(row_idx, col, item)

    def _select_line(self, line_index: int, *, emit_seek: bool = False) -> None:
        if self._report is None or not (0 <= line_index < len(self._report.lines)):
            return
        self._selected_line_index = line_index
        line = self._report.lines[line_index]
        self.timelineCanvas.set_selected_line(line)
        self._rerender_html()
        if emit_seek:
            self.seekRequested.emit(line.lyric_start_ms)

    def _on_lyric_anchor_clicked(self, url: QUrl) -> None:
        raw = url.toString()
        if raw.startswith("line:"):
            try:
                idx = int(raw.split(":", 1)[1])
            except ValueError:
                return
            self._select_line(idx, emit_seek=True)
            if self._view_mode != "gaps":
                for row in range(self.timeTable.rowCount()):
                    item = self.timeTable.item(row, 0)
                    if item is not None and item.data(Qt.ItemDataRole.UserRole) == idx:
                        self.timeTable.blockSignals(True)
                        self.timeTable.selectRow(row)
                        self.timeTable.scrollToItem(item)
                        self.timeTable.blockSignals(False)
                        break

    def _on_table_row_selected(self) -> None:
        rows = self.timeTable.selectionModel().selectedRows()
        if not rows or self._report is None:
            return
        item = self.timeTable.item(rows[0].row(), 0)
        if item is None:
            return
        val = item.data(Qt.ItemDataRole.UserRole)
        if self._view_mode == "gaps":
            if isinstance(val, int):
                self._on_timeline_clicked(val)
        elif isinstance(val, int):
            self._select_line(val, emit_seek=False)

    def _on_table_double_clicked(self, row: int, _col: int) -> None:
        item = self.timeTable.item(row, 0)
        if item is None or self._report is None:
            return
        val = item.data(Qt.ItemDataRole.UserRole)
        if self._view_mode == "gaps" and isinstance(val, int):
            self.seekRequested.emit(val)
        elif isinstance(val, int) and 0 <= val < len(self._report.lines):
            self.seekRequested.emit(self._report.lines[val].lyric_start_ms)

    def _on_timeline_clicked(self, ms: int) -> None:
        if self._report is None or not self._report.lines:
            self.seekRequested.emit(ms)
            return
        nearest = min(
            self._report.lines,
            key=lambda ln: 0 if ln.lyric_start_ms <= ms <= ln.lyric_end_ms else min(abs(ln.lyric_start_ms - ms), abs(ln.lyric_end_ms - ms)),
        )
        self._select_line(nearest.line_index, emit_seek=True)
