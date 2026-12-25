"""搜索与整理页面：在线搜词导出增强型 LRC + 独立 LRC 头尾版权清理与繁简转换工具."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QSplitter,
    QStackedWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CardWidget,
    ComboBox,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    PlainTextEdit,
    PrimaryPushButton,
    PushButton,
    SearchLineEdit,
    SegmentedWidget,
    StrongBodyLabel,
    SubtitleLabel,
    TableWidget,
)

from LDDC.common.data.config import cfg
from LDDC.common.models import Lyrics, SongInfo, Source
from LDDC.core.processor import (
    CreditCleanMode,
    LineCategory,
    ProcessOptions,
    ScriptConvertMode,
    ZhConvertMode,
    classify_lyric_texts,
    clean_lrc_text,
    collapse_double_enhanced_timestamps,
    convert_script_text,
    convert_zh_text,
    process_and_format_lyrics,
    strip_lrc_timestamps,
)
from LDDC.gui.components import bind_theme_bg
from LDDC.gui.workers import FetchLyricsWorker, OnlineSearchWorker

_SEARCH_SOURCES: list[tuple[str, tuple[Source, ...]]] = [
    ("聚合搜索", (Source.QM, Source.KG, Source.NE, Source.LRCLIB)),
    ("QQ 音乐", (Source.QM,)),
    ("酷狗音乐", (Source.KG,)),
    ("网易云音乐", (Source.NE,)),
    ("Lrclib", (Source.LRCLIB,)),
]

_CLEAN_ITEMS: list[tuple[str, CreditCleanMode]] = [
    ("不修改", CreditCleanMode.NONE),
    ("保留词曲编曲", CreditCleanMode.KEEP_CORE),
    ("仅保留歌词", CreditCleanMode.LYRICS_ONLY),
]

_ZH_ITEMS: list[tuple[str, ZhConvertMode]] = [
    ("不转换", ZhConvertMode.NONE),
    ("转为简体", ZhConvertMode.TO_SIMPLIFIED),
    ("转为繁体", ZhConvertMode.TO_TRADITIONAL),
]

_SCRIPT_ITEMS: list[tuple[str, ScriptConvertMode]] = [
    ("不转换", ScriptConvertMode.NONE),
    ("蒙文 西里尔→回鹘式", ScriptConvertMode.MONGOL_CYR_TO_TRAD),
    ("蒙文 回鹘式→西里尔", ScriptConvertMode.MONGOL_TRAD_TO_CYR),
    ("蒙文→拉丁注音", ScriptConvertMode.MONGOL_TO_LATIN),
    ("蒙文 拉丁注音→回鹘式(近似)", ScriptConvertMode.MONGOL_LATIN_TO_TRAD),
    ("蒙文 拉丁注音→西里尔(近似)", ScriptConvertMode.MONGOL_LATIN_TO_CYR),
    ("藏文→拉丁注音", ScriptConvertMode.TIBETAN_TO_PHONETIC),
    ("藏文→威利转写", ScriptConvertMode.TIBETAN_TO_WYLIE),
]


class SearchToolsPage(QWidget):
    """在线搜词与独立 LRC 清理转换工具页."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("searchToolsPage")
        bind_theme_bg(self)

        self._search_results: list[SongInfo] = []
        self._current_lyrics: Lyrics | None = None
        self._current_song: SongInfo | None = None
        self._search_worker: OnlineSearchWorker | None = None
        self._fetch_worker: FetchLyricsWorker | None = None

        self._init_ui()

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        top_row = QHBoxLayout()
        top_row.addWidget(SubtitleLabel("搜索与整理", self))
        top_row.addStretch(1)

        self.modePivot = SegmentedWidget(self)
        self.modePivot.setMinimumWidth(260)
        self.modePivot.addItem("search", "在线搜词", onClick=lambda: self.stack.setCurrentIndex(0))
        self.modePivot.addItem("cleaner", "LRC 清理与繁简", onClick=lambda: self.stack.setCurrentIndex(1))
        self.modePivot.setCurrentItem("search")
        top_row.addWidget(self.modePivot)
        root.addLayout(top_row)

        self.stack = QStackedWidget(self)
        self.stack.addWidget(self._build_search_tab())
        self.stack.addWidget(self._build_cleaner_tab())
        root.addWidget(self.stack, 1)

    # ---------- 子页 1：在线搜词 ----------

    def _build_search_tab(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        bar_card = CardWidget(page)
        bar_layout = QHBoxLayout(bar_card)
        bar_layout.setContentsMargins(14, 10, 14, 10)
        bar_layout.setSpacing(10)

        self.searchEdit = SearchLineEdit(bar_card)
        self.searchEdit.setPlaceholderText("输入歌名或歌手关键词")
        self.searchEdit.searchSignal.connect(self._on_search)
        self.searchEdit.returnPressed.connect(lambda: self._on_search(self.searchEdit.text()))

        self.sourceCombo = ComboBox(bar_card)
        for label, _ in _SEARCH_SOURCES:
            self.sourceCombo.addItem(label)
        self.sourceCombo.setMinimumWidth(130)

        self.searchBtn = PrimaryPushButton(FluentIcon.SEARCH, "搜索", bar_card)
        self.searchBtn.clicked.connect(lambda: self._on_search(self.searchEdit.text()))

        bar_layout.addWidget(self.searchEdit, 1)
        bar_layout.addWidget(self.sourceCombo)
        bar_layout.addWidget(self.searchBtn)
        layout.addWidget(bar_card)

        self.searchSplitter = QSplitter(Qt.Orientation.Horizontal, page)
        self.searchSplitter.setChildrenCollapsible(False)
        self.searchSplitter.setHandleWidth(8)

        left_card = CardWidget(self.searchSplitter)
        ll = QVBoxLayout(left_card)
        ll.setContentsMargins(10, 10, 10, 10)
        self.resultTable = TableWidget(left_card)
        self.resultTable.setColumnCount(5)
        self.resultTable.setHorizontalHeaderLabels(["歌名", "歌手", "专辑", "时长", "来源"])
        self.resultTable.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.resultTable.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.resultTable.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.resultTable.verticalHeader().hide()
        self.resultTable.verticalHeader().setDefaultSectionSize(34)
        self.resultTable.setBorderVisible(False)
        self.resultTable.setWordWrap(False)
        self.resultTable.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.resultTable.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.resultTable.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        hdr = self.resultTable.horizontalHeader()
        hdr.setStretchLastSection(False)
        hdr.setMinimumSectionSize(44)
        for col, width in enumerate((190, 110, 120, 68, 72)):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self.resultTable.setColumnWidth(col, width)
        self.resultTable.itemSelectionChanged.connect(self._on_result_selected)
        ll.addWidget(self.resultTable, 1)
        self.searchSplitter.addWidget(left_card)

        right_card = CardWidget(self.searchSplitter)
        rl = QVBoxLayout(right_card)
        rl.setContentsMargins(16, 14, 16, 14)
        rl.setSpacing(10)

        head = QHBoxLayout()
        self.searchPreviewTitle = StrongBodyLabel("增强型 LRC 预览", right_card)
        self.btnCopySearch = PushButton(FluentIcon.COPY, "复制", right_card)
        self.btnCopySearch.setEnabled(False)
        self.btnCopySearch.clicked.connect(self._on_copy_search_lrc)
        self.btnExportSearch = PrimaryPushButton(FluentIcon.SAVE, "导出 LRC", right_card)
        self.btnExportSearch.setEnabled(False)
        self.btnExportSearch.clicked.connect(self._on_export_search_lrc)
        head.addWidget(self.searchPreviewTitle, 1)
        head.addWidget(self.btnCopySearch)
        head.addWidget(self.btnExportSearch)
        rl.addLayout(head)

        self.searchPreviewEdit = PlainTextEdit(right_card)
        self.searchPreviewEdit.setPlaceholderText("选中左侧搜索结果后，将自动按当前头尾清理与繁简设置生成增强型 LRC")
        rl.addWidget(self.searchPreviewEdit, 1)

        self.searchHintLabel = CaptionLabel("", right_card)
        rl.addWidget(self.searchHintLabel)
        self.searchSplitter.addWidget(right_card)
        self.searchSplitter.setStretchFactor(0, 12)
        self.searchSplitter.setStretchFactor(1, 10)
        self.searchSplitter.setSizes([600, 500])

        layout.addWidget(self.searchSplitter, 1)
        return page

    def _on_search(self, keyword: str) -> None:
        kw = keyword.strip()
        if not kw:
            return
        if self._search_worker is not None and self._search_worker.isRunning():
            return
        self.searchBtn.setEnabled(False)
        self.searchHintLabel.setText("搜索中")
        sources = _SEARCH_SOURCES[self.sourceCombo.currentIndex()][1]
        self._search_worker = OnlineSearchWorker(kw, sources, parent=self)
        self._search_worker.finished_search.connect(self._on_search_finished)
        self._search_worker.start()

    def _on_search_finished(self, results: list[SongInfo], err: str) -> None:
        self.searchBtn.setEnabled(True)
        self._search_results = results
        self.resultTable.setRowCount(0)
        for song in results:
            row = self.resultTable.rowCount()
            self.resultTable.insertRow(row)
            vals = [
                song.full_title or song.title or "",
                song.str_artist or "-",
                song.album or "-",
                song.format_duration or "-",
                song.source.name,
            ]
            for col, text in enumerate(vals):
                item = QTableWidgetItem(text)
                if col >= 3:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.resultTable.setItem(row, col, item)
        self.searchHintLabel.setText(f"共找到 {len(results)} 条结果" if results else err)

    def _on_result_selected(self) -> None:
        rows = self.resultTable.selectionModel().selectedRows()
        if not rows:
            return
        idx = rows[0].row()
        if not (0 <= idx < len(self._search_results)):
            return
        song = self._search_results[idx]
        self._current_song = song
        self.searchPreviewTitle.setText(song.artist_title() or song.title or "歌词预览")
        self.searchHintLabel.setText("拉取歌词中")
        self.btnCopySearch.setEnabled(False)
        self.btnExportSearch.setEnabled(False)

        self._fetch_worker = FetchLyricsWorker(song, parent=self)
        self._fetch_worker.finished_fetch.connect(self._on_lyrics_fetched)
        self._fetch_worker.start()

    def _on_lyrics_fetched(self, lyrics: Lyrics | None, err: str) -> None:
        if lyrics is None:
            self._current_lyrics = None
            self.searchPreviewEdit.clear()
            self.searchHintLabel.setText(err or "获取歌词失败")
            return
        self._current_lyrics = lyrics
        self.rerender_search_preview()

    def rerender_search_preview(self) -> None:
        if self._current_lyrics is None:
            return
        opts = ProcessOptions(
            credit_clean_mode=CreditCleanMode.from_str(cfg["credit_clean_mode"]),
            custom_credit_patterns=tuple(cfg["custom_credit_patterns"] or ()),
            zh_convert_mode=ZhConvertMode.from_str(cfg["zh_convert_mode"]),
            ms_digits=int(cfg["lrc_ms_digit_count"]),
            include_id_tags=bool(cfg["lrc_include_id_tags"]),
            auto_translate_missing=bool(cfg["auto_translate_missing"]),
        )
        lrc_text, _, _ = process_and_format_lyrics(self._current_lyrics, opts)
        self.searchPreviewEdit.setPlainText(lrc_text)
        has_text = bool(lrc_text.strip())
        self.btnCopySearch.setEnabled(has_text)
        self.btnExportSearch.setEnabled(has_text)
        self.searchHintLabel.setText("已生成增强型 LRC" if has_text else "歌词为空")

    def _on_copy_search_lrc(self) -> None:
        text = self.searchPreviewEdit.toPlainText()
        if text:
            QApplication.clipboard().setText(text)
            InfoBar.success("已复制", "歌词已复制到剪贴板", duration=2000, parent=self, position=InfoBarPosition.TOP_RIGHT)

    def _on_export_search_lrc(self) -> None:
        text = self.searchPreviewEdit.toPlainText()
        if not text:
            return
        default_name = f"{self._current_song.artist_title()}.lrc" if self._current_song else "lyrics.lrc"
        for bad in '\\/:*?"<>|':
            default_name = default_name.replace(bad, "_")
        path_str, _ = QFileDialog.getSaveFileName(self, "导出 LRC 文件", default_name, "LRC 歌词 (*.lrc)")
        if path_str:
            Path(path_str).write_text(text, encoding="utf-8")
            InfoBar.success("导出成功", Path(path_str).name, duration=2200, parent=self, position=InfoBarPosition.TOP_RIGHT)

    # ---------- 子页 2：独立 LRC 清理与繁简转换 ----------

    def _build_cleaner_tab(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        bar_card = CardWidget(page)
        bl = QHBoxLayout(bar_card)
        bl.setContentsMargins(14, 10, 14, 10)
        bl.setSpacing(12)

        btn_load = PushButton(FluentIcon.FOLDER, "导入 LRC", bar_card)
        btn_load.clicked.connect(self._on_load_lrc_file)
        bl.addWidget(btn_load)

        bl.addWidget(BodyLabel("头尾整理", bar_card))
        self.toolCleanCombo = ComboBox(bar_card)
        for label, _ in _CLEAN_ITEMS:
            self.toolCleanCombo.addItem(label)
        self.toolCleanCombo.setCurrentIndex(1)
        self.toolCleanCombo.setMinimumWidth(132)
        self.toolCleanCombo.currentIndexChanged.connect(self._run_offline_cleaner)
        bl.addWidget(self.toolCleanCombo)

        bl.addWidget(BodyLabel("繁简转换", bar_card))
        self.toolZhCombo = ComboBox(bar_card)
        for label, _ in _ZH_ITEMS:
            self.toolZhCombo.addItem(label)
        self.toolZhCombo.setMinimumWidth(112)
        self.toolZhCombo.currentIndexChanged.connect(self._run_offline_cleaner)
        bl.addWidget(self.toolZhCombo)

        bl.addWidget(BodyLabel("文字转换", bar_card))
        self.toolScriptCombo = ComboBox(bar_card)
        for label, _ in _SCRIPT_ITEMS:
            self.toolScriptCombo.addItem(label)
        self.toolScriptCombo.setMinimumWidth(158)
        self.toolScriptCombo.currentIndexChanged.connect(self._run_offline_cleaner)
        bl.addWidget(self.toolScriptCombo)

        bl.addStretch(1)

        btn_copy = PushButton(FluentIcon.COPY, "复制结果", bar_card)
        btn_copy.clicked.connect(self._on_copy_cleaned)
        btn_save = PrimaryPushButton(FluentIcon.SAVE, "导出结果", bar_card)
        btn_save.clicked.connect(self._on_export_cleaned)
        bl.addWidget(btn_copy)
        bl.addWidget(btn_save)
        layout.addWidget(bar_card)

        split = QHBoxLayout()
        split.setSpacing(14)

        left_card = CardWidget(page)
        ll = QVBoxLayout(left_card)
        ll.setContentsMargins(14, 12, 14, 12)
        ll.setSpacing(8)
        ll.addWidget(StrongBodyLabel("原始歌词", left_card))
        self.rawLrcEdit = PlainTextEdit(left_card)
        self.rawLrcEdit.setPlaceholderText("粘贴任意 LRC 文本或点击上方导入本地 .lrc 文件")
        self.rawLrcEdit.textChanged.connect(self._run_offline_cleaner)
        ll.addWidget(self.rawLrcEdit, 1)
        split.addWidget(left_card, 1)

        right_card = CardWidget(page)
        rl = QVBoxLayout(right_card)
        rl.setContentsMargins(14, 12, 14, 12)
        rl.setSpacing(8)
        r_head = QHBoxLayout()
        r_head.addWidget(StrongBodyLabel("整理结果", right_card))
        r_head.addStretch(1)
        self.cleanStatsLabel = CaptionLabel("", right_card)
        r_head.addWidget(self.cleanStatsLabel)
        rl.addLayout(r_head)

        self.cleanedLrcEdit = PlainTextEdit(right_card)
        self.cleanedLrcEdit.setReadOnly(True)
        rl.addWidget(self.cleanedLrcEdit, 1)
        split.addWidget(right_card, 1)

        layout.addLayout(split, 1)
        return page

    def _on_load_lrc_file(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(self, "打开 LRC 歌词文件", "", "LRC 文件 (*.lrc *.txt);;所有文件 (*.*)")
        if not path_str:
            return
        try:
            text = Path(path_str).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = Path(path_str).read_text(encoding="gb18030", errors="replace")
        self.rawLrcEdit.setPlainText(text)

    def _run_offline_cleaner(self) -> None:
        raw = self.rawLrcEdit.toPlainText()
        if not raw.strip():
            self.cleanedLrcEdit.clear()
            self.cleanStatsLabel.setText("")
            return
        clean_mode = _CLEAN_ITEMS[self.toolCleanCombo.currentIndex()][1]
        zh_mode = _ZH_ITEMS[self.toolZhCombo.currentIndex()][1]
        script_mode = _SCRIPT_ITEMS[self.toolScriptCombo.currentIndex()][1]
        custom_pats = tuple(cfg["custom_credit_patterns"] or ())

        cleaned = clean_lrc_text(raw, mode=clean_mode, custom_patterns=custom_pats)
        cleaned = collapse_double_enhanced_timestamps(cleaned)
        converted = convert_zh_text(cleaned, mode=zh_mode)
        converted = convert_script_text(converted, mode=script_mode)
        self.cleanedLrcEdit.setPlainText(converted)

        plain_lines = [strip_lrc_timestamps(ln) for ln in raw.splitlines() if ln.strip()]
        cats = classify_lyric_texts(plain_lines, custom_patterns=custom_pats)
        core_n = sum(1 for c in cats if c == LineCategory.CORE_CREDIT)
        extra_n = sum(1 for c in cats if c == LineCategory.EXTRA_CREDIT)
        lyric_n = sum(1 for c in cats if c == LineCategory.LYRIC)
        self.cleanStatsLabel.setText(f"核心信息 {core_n} 行  过滤项 {extra_n} 行  正文 {lyric_n} 行")

    def _on_copy_cleaned(self) -> None:
        text = self.cleanedLrcEdit.toPlainText()
        if text:
            QApplication.clipboard().setText(text)
            InfoBar.success("已复制", "整理后的歌词已复制", duration=2000, parent=self, position=InfoBarPosition.TOP_RIGHT)

    def _on_export_cleaned(self) -> None:
        text = self.cleanedLrcEdit.toPlainText()
        if not text:
            return
        path_str, _ = QFileDialog.getSaveFileName(self, "导出整理后的 LRC", "cleaned.lrc", "LRC 歌词 (*.lrc)")
        if path_str:
            Path(path_str).write_text(text, encoding="utf-8")
            InfoBar.success("导出成功", Path(path_str).name, duration=2200, parent=self, position=InfoBarPosition.TOP_RIGHT)

    def shutdown(self) -> None:
        for worker in (self._search_worker, self._fetch_worker):
            if worker is not None and worker.isRunning():
                worker.wait(1000)
