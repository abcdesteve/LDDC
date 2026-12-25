"""工作台页面：音频导入（拖拽 / 文件 / 文件夹 / foobar2000）、批量处理、实时增强型 LRC 预览与候选切换."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QMimeData, Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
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
    Action,
    BodyLabel,
    CaptionLabel,
    CardWidget,
    CheckBox,
    ComboBox,
    CommandBar,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    ListWidget,
    PlainTextEdit,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    SegmentedWidget,
    StrongBodyLabel,
    SubtitleLabel,
    TableWidget,
    TransparentToolButton,
)

from LDDC.common.data.config import cfg
from LDDC.common.models import LyricsType, Source
from LDDC.core.processor import (
    CreditCleanMode,
    DetectedLanguage,
    ProcessOptions,
    ZhConvertMode,
    process_and_format_lyrics,
)
from LDDC.core.smart import (
    ASREngineType,
    MatchOrigin,
    OutputMode,
    PipelineConfig,
    SongProcessResult,
    describe_lyrics_timing_kind,
    save_processed_lyrics,
)
from LDDC.core.song_info import AUDIO_FORMATS
from LDDC.gui.components import (
    DropZoneCard,
    EmptyDropPlaceholder,
    LyricsPreviewPlayer,
    bind_theme_bg,
    clone_drop_mime,
    is_supported_drop_mime,
)
from LDDC.gui.workers import ProcessSongsWorker, ScanFilesWorker, TrackEntry

if TYPE_CHECKING:
    from collections.abc import Sequence


_OUTPUT_OPTIONS: list[tuple[str, OutputMode]] = [
    ("仅输出 LRC", OutputMode.LRC_ONLY),
    ("写入内嵌歌词", OutputMode.EMBED_ONLY),
    ("同时输出与内嵌", OutputMode.BOTH),
]

_CLEAN_OPTIONS: list[tuple[str, CreditCleanMode]] = [
    ("不修改", CreditCleanMode.NONE),
    ("保留词曲编曲", CreditCleanMode.KEEP_CORE),
    ("仅保留歌词", CreditCleanMode.LYRICS_ONLY),
]

_ZH_OPTIONS: list[tuple[str, ZhConvertMode]] = [
    ("不转换", ZhConvertMode.NONE),
    ("转为简体", ZhConvertMode.TO_SIMPLIFIED),
    ("转为繁体", ZhConvertMode.TO_TRADITIONAL),
]

_LANG_LABELS = {
    DetectedLanguage.CHINESE: "中文",
    DetectedLanguage.ENGLISH: "英文",
    DetectedLanguage.OTHER: "其他语种",
}


class WorkspacePage(QWidget):
    """主工作台：音频队列、智能逐字处理与增强型 LRC 实时预览."""

    configSynced = Signal()
    sendToDebugRequested = Signal(object)  # Path | None

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("workspacePage")
        self.setAcceptDrops(True)
        bind_theme_bg(self)

        self._entries: list[TrackEntry] = []
        self._scan_worker: ScanFilesWorker | None = None
        self._proc_worker: ProcessSongsWorker | None = None
        self._current_row: int = -1

        self._init_ui()
        self.sync_from_config()

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        # 顶部标题与操作命令栏
        header_row = QHBoxLayout()
        header_row.setSpacing(12)
        self.pageTitle = SubtitleLabel("工作台", self)
        header_row.addWidget(self.pageTitle)
        header_row.addSpacing(8)

        self.commandBar = CommandBar(self)
        self.commandBar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.actAddFiles = Action(FluentIcon.ADD, "添加文件", triggered=self._on_add_files)
        self.actScanFolder = Action(FluentIcon.FOLDER, "扫描文件夹", triggered=self._on_scan_folder)
        self.actRemoveSelected = Action(FluentIcon.DELETE, "移除选中", triggered=self._on_remove_selected)
        self.actClear = Action(FluentIcon.BROOM, "清空", triggered=self._on_clear_all)
        self.commandBar.addActions([self.actAddFiles, self.actScanFolder])
        self.commandBar.addSeparator()
        self.commandBar.addActions([self.actRemoveSelected, self.actClear])
        header_row.addWidget(self.commandBar, 1)

        self.startBtn = PrimaryPushButton(FluentIcon.PLAY, "开始处理", self)
        self.startBtn.clicked.connect(self._on_start_batch)
        self.stopBtn = PushButton(FluentIcon.PAUSE, "停止", self)
        self.stopBtn.setEnabled(False)
        self.stopBtn.clicked.connect(self._on_stop_batch)
        header_row.addWidget(self.startBtn)
        header_row.addWidget(self.stopBtn)
        root.addLayout(header_row)

        # 快捷处理参数条（Fluent CardWidget）
        options_card = CardWidget(self)
        opt_layout = QHBoxLayout(options_card)
        opt_layout.setContentsMargins(16, 10, 16, 10)
        opt_layout.setSpacing(16)

        opt_layout.addWidget(BodyLabel("输出方式", options_card))
        self.outputCombo = ComboBox(options_card)
        for label, _ in _OUTPUT_OPTIONS:
            self.outputCombo.addItem(label)
        self.outputCombo.setMinimumWidth(148)
        self.outputCombo.currentIndexChanged.connect(self._on_quick_option_changed)
        opt_layout.addWidget(self.outputCombo)

        self.preserveMtimeCheck = CheckBox("保留原修改日期", options_card)
        self.preserveMtimeCheck.stateChanged.connect(self._on_quick_option_changed)
        opt_layout.addWidget(self.preserveMtimeCheck)

        opt_layout.addSpacing(8)
        opt_layout.addWidget(BodyLabel("头尾整理", options_card))
        self.cleanCombo = ComboBox(options_card)
        for label, _ in _CLEAN_OPTIONS:
            self.cleanCombo.addItem(label)
        self.cleanCombo.setMinimumWidth(132)
        self.cleanCombo.currentIndexChanged.connect(self._on_preview_option_changed)
        opt_layout.addWidget(self.cleanCombo)

        opt_layout.addWidget(BodyLabel("繁简转换", options_card))
        self.zhCombo = ComboBox(options_card)
        for label, _ in _ZH_OPTIONS:
            self.zhCombo.addItem(label)
        self.zhCombo.setMinimumWidth(118)
        self.zhCombo.currentIndexChanged.connect(self._on_preview_option_changed)
        opt_layout.addWidget(self.zhCombo)

        opt_layout.addStretch(1)
        root.addWidget(options_card)

        # 主工作区：左侧任务队列 + 右侧实时预览与候选切换（支持自由拖拽分栏）
        self.bodySplitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.bodySplitter.setChildrenCollapsible(False)
        self.bodySplitter.setHandleWidth(8)

        # 左侧：拖拽卡片容器
        self.dropCard = DropZoneCard(self.bodySplitter)
        self.dropCard.mimeDropped.connect(self._on_mime_dropped)
        drop_layout = QVBoxLayout(self.dropCard)
        drop_layout.setContentsMargins(12, 12, 12, 12)
        drop_layout.setSpacing(10)

        self.queueStack = QStackedWidget(self.dropCard)

        # 空队列引导页
        self.emptyView = EmptyDropPlaceholder(self.dropCard)
        btn_pick_file = PrimaryPushButton(FluentIcon.ADD, "选择音频文件", self.emptyView)
        btn_pick_file.clicked.connect(self._on_add_files)
        btn_pick_dir = PushButton(FluentIcon.FOLDER, "扫描文件夹", self.emptyView)
        btn_pick_dir.clicked.connect(self._on_scan_folder)
        self.emptyView.btnRow.addWidget(btn_pick_file)
        self.emptyView.btnRow.addWidget(btn_pick_dir)
        self.queueStack.addWidget(self.emptyView)

        # 任务表格页
        self.table = TableWidget(self.dropCard)
        self.table.setColumnCount(6)
        self.table.setHorizontalHeaderLabels(["歌名", "歌手", "时长", "原歌词", "状态", "方式"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(36)
        self.table.setBorderVisible(False)
        self.table.setBorderRadius(6)
        self.table.setWordWrap(False)
        self.table.setAcceptDrops(False)  # 让外层 DropZoneCard 统一接管拖拽
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        header = self.table.horizontalHeader()
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(44)
        for col, width in enumerate((210, 110, 68, 68, 86, 68)):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self.table.setColumnWidth(col, width)
        self.table.itemSelectionChanged.connect(self._on_table_selection_changed)

        self.queueStack.addWidget(self.table)
        drop_layout.addWidget(self.queueStack, 1)

        # 底部进度条与简短状态
        progress_row = QHBoxLayout()
        progress_row.setSpacing(10)
        self.progressBar = ProgressBar(self.dropCard)
        self.progressBar.setRange(0, 100)
        self.progressBar.setValue(0)
        self.statusCaption = CaptionLabel("就绪", self.dropCard)
        self.statusCaption.setMinimumWidth(110)
        self.statusCaption.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        progress_row.addWidget(self.progressBar, 1)
        progress_row.addWidget(self.statusCaption)
        drop_layout.addLayout(progress_row)

        self.bodySplitter.addWidget(self.dropCard)

        # 右侧：选中曲目预览与候选管理面板
        preview_card = CardWidget(self.bodySplitter)
        preview_layout = QVBoxLayout(preview_card)
        preview_layout.setContentsMargins(16, 14, 16, 14)
        preview_layout.setSpacing(10)

        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        self.detailTitle = StrongBodyLabel("未选择曲目", preview_card)
        self.detailTitle.setWordWrap(False)
        title_row.addWidget(self.detailTitle, 1)

        self.btnSingleMatch = TransparentToolButton(FluentIcon.SYNC, preview_card)
        self.btnSingleMatch.setToolTip("匹配当前曲目")
        self.btnSingleMatch.setEnabled(False)
        self.btnSingleMatch.clicked.connect(self._on_match_current)

        self.btnSmartAlign = TransparentToolButton(FluentIcon.MICROPHONE, preview_card)
        self.btnSmartAlign.setToolTip("强制智能逐字对齐")
        self.btnSmartAlign.setEnabled(False)
        self.btnSmartAlign.clicked.connect(self._on_force_smart_current)

        self.btnSaveCurrent = TransparentToolButton(FluentIcon.SAVE, preview_card)
        self.btnSaveCurrent.setToolTip("保存当前歌词")
        self.btnSaveCurrent.setEnabled(False)
        self.btnSaveCurrent.clicked.connect(self._on_save_current)

        self.btnSendToDebug = TransparentToolButton(FluentIcon.DEVELOPER_TOOLS, preview_card)
        self.btnSendToDebug.setToolTip("发送到开发调试页分步排查")
        self.btnSendToDebug.setEnabled(False)
        self.btnSendToDebug.clicked.connect(self._on_send_to_debug)

        title_row.addWidget(self.btnSingleMatch)
        title_row.addWidget(self.btnSmartAlign)
        title_row.addWidget(self.btnSaveCurrent)
        title_row.addWidget(self.btnSendToDebug)
        preview_layout.addLayout(title_row)

        self.detailPivot = SegmentedWidget(preview_card)
        self.detailPivot.addItem("play", "播放预览", onClick=lambda: self.detailStack.setCurrentIndex(0))
        self.detailPivot.addItem("preview", "歌词文本", onClick=lambda: self.detailStack.setCurrentIndex(1))
        self.detailPivot.addItem("candidates", "候选版本", onClick=lambda: self.detailStack.setCurrentIndex(2))
        self.detailPivot.setCurrentItem("play")
        preview_layout.addWidget(self.detailPivot)

        self.detailStack = QStackedWidget(preview_card)

        # 子页 0：音频同步播放 + 逐字/逐行变色预览
        self.previewPlayer = LyricsPreviewPlayer(preview_card)
        self.detailStack.addWidget(self.previewPlayer)

        # 子页 1：增强型 LRC 预览与编辑
        preview_tab = QWidget(preview_card)
        pt_layout = QVBoxLayout(preview_tab)
        pt_layout.setContentsMargins(0, 4, 0, 0)
        pt_layout.setSpacing(8)

        self.lyricsEditor = PlainTextEdit(preview_tab)
        self.lyricsEditor.setAcceptDrops(False)
        self.lyricsEditor.setPlaceholderText("选择曲目并开始处理后，此处将显示生成的增强型 LRC 歌词，支持直接微调并保存")
        self.lyricsEditor.textChanged.connect(self._on_lyrics_editor_changed)
        pt_layout.addWidget(self.lyricsEditor, 1)

        footer_row = QHBoxLayout()
        footer_row.setSpacing(12)
        self.langLabel = CaptionLabel("", preview_tab)
        self.lineCountLabel = CaptionLabel("", preview_tab)
        footer_row.addWidget(self.langLabel)
        footer_row.addStretch(1)
        footer_row.addWidget(self.lineCountLabel)
        pt_layout.addLayout(footer_row)
        self.detailStack.addWidget(preview_tab)

        # 子页 2：爬取到的候选版本列表
        cand_tab = QWidget(preview_card)
        ct_layout = QVBoxLayout(cand_tab)
        ct_layout.setContentsMargins(0, 4, 0, 0)
        ct_layout.setSpacing(8)

        self.candList = ListWidget(cand_tab)
        self.candList.currentRowChanged.connect(self._on_candidate_selected)
        ct_layout.addWidget(self.candList, 1)

        cand_btn_row = QHBoxLayout()
        self.candScoreLabel = CaptionLabel("尚未检索候选版本", cand_tab)
        self.btnApplyCand = PushButton(FluentIcon.ACCEPT, "应用选中版本", cand_tab)
        self.btnApplyCand.setEnabled(False)
        self.btnApplyCand.clicked.connect(self._on_apply_candidate)
        cand_btn_row.addWidget(self.candScoreLabel, 1)
        cand_btn_row.addWidget(self.btnApplyCand)
        ct_layout.addLayout(cand_btn_row)
        self.detailStack.addWidget(cand_tab)

        preview_layout.addWidget(self.detailStack, 1)
        self.bodySplitter.addWidget(preview_card)
        self.bodySplitter.setStretchFactor(0, 13)
        self.bodySplitter.setStretchFactor(1, 10)
        self.bodySplitter.setSizes([640, 500])

        root.addWidget(self.bodySplitter, 1)

    def sync_from_config(self) -> None:
        """从全局配置同步快捷工具栏控件状态."""
        out_mode = OutputMode.from_str(cfg["output_mode"])
        clean_mode = CreditCleanMode.from_str(cfg["credit_clean_mode"])
        zh_mode = ZhConvertMode.from_str(cfg["zh_convert_mode"])

        for combo, options, target in (
            (self.outputCombo, _OUTPUT_OPTIONS, out_mode),
            (self.cleanCombo, _CLEAN_OPTIONS, clean_mode),
            (self.zhCombo, _ZH_OPTIONS, zh_mode),
        ):
            combo.blockSignals(True)
            for idx, (_, val) in enumerate(options):
                if val == target:
                    combo.setCurrentIndex(idx)
                    break
            combo.blockSignals(False)

        self.preserveMtimeCheck.blockSignals(True)
        self.preserveMtimeCheck.setChecked(bool(cfg["preserve_mtime"]))
        self.preserveMtimeCheck.blockSignals(False)

    def _on_quick_option_changed(self) -> None:
        out_mode = _OUTPUT_OPTIONS[self.outputCombo.currentIndex()][1]
        cfg["output_mode"] = out_mode.value
        cfg["preserve_mtime"] = self.preserveMtimeCheck.isChecked()
        self.configSynced.emit()

    def _on_preview_option_changed(self) -> None:
        clean_mode = _CLEAN_OPTIONS[self.cleanCombo.currentIndex()][1]
        zh_mode = _ZH_OPTIONS[self.zhCombo.currentIndex()][1]
        cfg["credit_clean_mode"] = clean_mode.value
        cfg["zh_convert_mode"] = zh_mode.value
        self.configSynced.emit()

        # 若当前选中曲目已有原始歌词结果，立即实时重渲染预览
        if 0 <= self._current_row < len(self._entries):
            entry = self._entries[self._current_row]
            if entry.result and entry.result.raw_lyrics is not None:
                self._rerender_entry(entry)
                self._refresh_detail_panel(self._current_row)

    def _build_pipeline_config(self, *, force_smart: bool = False) -> PipelineConfig:
        src_names: list[str] = cfg["multi_search_sources"] or ["QM", "KG", "NE", "LRCLIB"]
        sources = tuple(Source[name] for name in src_names if name in Source.__members__) or (
            Source.QM,
            Source.KG,
            Source.NE,
            Source.LRCLIB,
        )
        return PipelineConfig(
            sources=sources,
            output_mode=_OUTPUT_OPTIONS[self.outputCombo.currentIndex()][1],
            preserve_mtime=self.preserveMtimeCheck.isChecked(),
            credit_clean_mode=_CLEAN_OPTIONS[self.cleanCombo.currentIndex()][1],
            custom_credit_patterns=tuple(cfg["custom_credit_patterns"] or ()),
            zh_convert_mode=_ZH_OPTIONS[self.zhCombo.currentIndex()][1],
            ms_digits=int(cfg["lrc_ms_digit_count"]),
            include_id_tags=bool(cfg["lrc_include_id_tags"]),
            auto_translate_missing=bool(cfg["auto_translate_missing"]),
            smart_align_enabled=bool(cfg["smart_align_enabled"]),
            verify_threshold=float(cfg["smart_verify_threshold"]),
            asr_engine=ASREngineType.from_str(cfg["asr_engine"]),
            asr_fallback_enabled=bool(cfg["asr_fallback_enabled"]),
            whisper_model_size=str(cfg["whisper_model_size"]),
            whisper_device=str(cfg["whisper_device"]),
            whisper_compute_type=str(cfg["whisper_compute_type"]),
            whisper_hf_mirror=str(cfg["whisper_hf_mirror"]),
            whisper_model_dir=str(cfg["whisper_model_dir"]),
            force_smart_align=force_smart,
        )

    def _rerender_entry(self, entry: TrackEntry) -> None:
        if not entry.result or entry.result.raw_lyrics is None:
            return
        opts = ProcessOptions(
            credit_clean_mode=_CLEAN_OPTIONS[self.cleanCombo.currentIndex()][1],
            custom_credit_patterns=tuple(cfg["custom_credit_patterns"] or ()),
            zh_convert_mode=_ZH_OPTIONS[self.zhCombo.currentIndex()][1],
            ms_digits=int(cfg["lrc_ms_digit_count"]),
            include_id_tags=bool(cfg["lrc_include_id_tags"]),
            auto_translate_missing=bool(cfg["auto_translate_missing"]),
        )
        lrc_text, lang, processed = process_and_format_lyrics(entry.result.raw_lyrics, opts)
        entry.result.lrc_text = lrc_text
        entry.result.detected_language = lang
        entry.result.processed_lyrics = processed

    # ---------- 导入逻辑 ----------

    def _on_add_files(self) -> None:
        exts = " ".join(f"*.{ext}" for ext in AUDIO_FORMATS)
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "选择音频文件",
            "",
            f"音频文件 ({exts} *.cue);;所有文件 (*.*)",
        )
        if files:
            self._start_scan(paths=[Path(f) for f in files])

    def _on_scan_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择要扫描的音频文件夹")
        if folder:
            self._start_scan(paths=[Path(folder)])

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if is_supported_drop_mime(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if is_supported_drop_mime(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        src = event.mimeData()
        if not is_supported_drop_mime(src):
            event.ignore()
            return
        event.acceptProposedAction()
        self._on_mime_dropped(clone_drop_mime(src))

    def _on_mime_dropped(self, mime: QMimeData) -> None:
        self._start_scan(mime=mime)

    def _start_scan(self, *, paths: Sequence[Path] | None = None, mime: QMimeData | None = None) -> None:
        if self._scan_worker is not None and self._scan_worker.isRunning():
            InfoBar.warning("请稍候", "正在扫描前一批文件", parent=self, position=InfoBarPosition.TOP_RIGHT)
            return

        self.statusCaption.setText("扫描中")
        self._scan_worker = ScanFilesWorker(paths=paths, mime=mime, recursive=True, parent=self)
        self._scan_worker.progress.connect(self.statusCaption.setText)
        self._scan_worker.finished_scan.connect(self._on_scan_finished)
        self._scan_worker.start()

    def _on_scan_finished(self, new_entries: list[TrackEntry], errors: list[str]) -> None:
        existing_keys = {(e.song_info.path, e.song_info.id if e.song_info.from_cue else None) for e in self._entries}
        added = 0
        for entry in new_entries:
            key = (entry.song_info.path, entry.song_info.id if entry.song_info.from_cue else None)
            if entry.song_info.path is not None and key in existing_keys:
                continue
            existing_keys.add(key)
            self._entries.append(entry)
            self._append_table_row(entry)
            added += 1

        if self._entries:
            self.queueStack.setCurrentIndex(1)
        self.statusCaption.setText(f"共 {len(self._entries)} 首")

        if added > 0:
            InfoBar.success("导入完成", f"新增 {added} 首音频", duration=2500, parent=self, position=InfoBarPosition.TOP_RIGHT)
            if self._current_row < 0:
                self.table.selectRow(0)
        elif errors:
            InfoBar.warning("扫描存在错误", errors[0], duration=3500, parent=self, position=InfoBarPosition.TOP_RIGHT)
        else:
            InfoBar.info("未新增文件", "未发现新的音频文件", duration=2200, parent=self, position=InfoBarPosition.TOP_RIGHT)

    def _append_table_row(self, entry: TrackEntry) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        song = entry.song_info
        title = song.title or (song.path.stem if song.path else "未知曲目")
        artist = song.str_artist or "-"
        duration = song.format_duration or "-"
        emb_label = self._embedded_type_label(entry.embedded_type)

        values = [title, artist, duration, emb_label, entry.status_text, entry.origin_text]
        for col, text in enumerate(values):
            item = QTableWidgetItem(text)
            if col >= 2:
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(row, col, item)

    @staticmethod
    def _embedded_type_label(lyr_type: LyricsType | None) -> str:
        if lyr_type == LyricsType.VERBATIM:
            return "逐字"
        if lyr_type in (LyricsType.LINEBYLINE, LyricsType.PlainText):
            return "普通"
        return "无"

    def _on_remove_selected(self) -> None:
        if self._is_processing():
            return
        rows = sorted({idx.row() for idx in self.table.selectionModel().selectedRows()}, reverse=True)
        if not rows:
            return
        for r in rows:
            if 0 <= r < len(self._entries):
                self._entries.pop(r)
                self.table.removeRow(r)
        if not self._entries:
            self.queueStack.setCurrentIndex(0)
            self._current_row = -1
            self._clear_detail_panel()
        self.statusCaption.setText(f"共 {len(self._entries)} 首" if self._entries else "就绪")

    def _on_clear_all(self) -> None:
        if self._is_processing():
            return
        self._entries.clear()
        self.table.setRowCount(0)
        self.queueStack.setCurrentIndex(0)
        self._current_row = -1
        self._clear_detail_panel()
        self.progressBar.setValue(0)
        self.statusCaption.setText("就绪")

    # ---------- 批量与单曲处理 ----------

    def _is_processing(self) -> bool:
        return self._proc_worker is not None and self._proc_worker.isRunning()

    def _on_start_batch(self) -> None:
        if self._is_processing():
            return
        if not self._entries:
            InfoBar.warning("队列为空", "请先添加或拖入音频文件", duration=2200, parent=self, position=InfoBarPosition.TOP_RIGHT)
            return

        selected_rows = sorted({idx.row() for idx in self.table.selectionModel().selectedRows()})
        target_rows = selected_rows if len(selected_rows) > 1 else list(range(len(self._entries)))
        tasks = [(r, self._entries[r].song_info) for r in target_rows]
        self._launch_processing(tasks, force_smart=False)

    def _on_match_current(self) -> None:
        if self._is_processing() or not (0 <= self._current_row < len(self._entries)):
            return
        self._launch_processing([(self._current_row, self._entries[self._current_row].song_info)], force_smart=False)

    def _on_force_smart_current(self) -> None:
        if self._is_processing() or not (0 <= self._current_row < len(self._entries)):
            return
        entry = self._entries[self._current_row]
        if entry.embedded_type is None:
            InfoBar.warning("无法智能对齐", "该音频不含内嵌歌词，无法基于原歌词执行智能对齐", duration=3000, parent=self, position=InfoBarPosition.TOP_RIGHT)
            return
        self._launch_processing([(self._current_row, entry.song_info)], force_smart=True)

    def _launch_processing(self, tasks: list[tuple[int, object]], *, force_smart: bool) -> None:
        # 批处理写回内嵌歌词前释放播放预览句柄，防止 Windows 文件占用导致写入失败
        self.previewPlayer.release_audio()
        config = self._build_pipeline_config(force_smart=force_smart)
        self.startBtn.setEnabled(False)
        self.stopBtn.setEnabled(True)
        self.progressBar.setRange(0, max(len(tasks), 1))
        self.progressBar.setValue(0)
        self.statusCaption.setText(f"0 / {len(tasks)}")

        self._proc_worker = ProcessSongsWorker(tasks, config, auto_save=True, parent=self)
        self._proc_worker.row_status.connect(self._on_row_status)
        self._proc_worker.row_done.connect(self._on_row_done)
        self._proc_worker.progress_changed.connect(self._on_progress_changed)
        self._proc_worker.batch_finished.connect(self._on_batch_finished)
        self._proc_worker.start()

    def _on_stop_batch(self) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            self._proc_worker.cancel()
            self.stopBtn.setEnabled(False)
            self.statusCaption.setText("正在停止")

    def _on_row_status(self, row: int, status_text: str) -> None:
        if 0 <= row < len(self._entries):
            self._entries[row].status_text = status_text
            if item := self.table.item(row, 4):
                item.setText(status_text)

    def _on_row_done(self, row: int, res: SongProcessResult) -> None:
        if not (0 <= row < len(self._entries)):
            return
        entry = self._entries[row]
        entry.result = res

        if res.success:
            entry.status_text = "已完成"
            if res.origin in (MatchOrigin.CLOUD_VERBATIM, MatchOrigin.CLOUD_LINE, MatchOrigin.CLOUD_UNION_MERGED):
                entry.origin_text = "云端" if res.origin != MatchOrigin.CLOUD_UNION_MERGED else "并集"
            elif res.origin in (MatchOrigin.SMART_ASR_ALIGN, MatchOrigin.SMART_LOUDNESS_ALIGN):
                entry.origin_text = "智能"
            else:
                entry.origin_text = "-"
            if res.embedded_written:
                entry.embedded_type = LyricsType.VERBATIM
                if emb_item := self.table.item(row, 3):
                    emb_item.setText("逐字")
        else:
            entry.status_text = "失败"
            entry.origin_text = "-"

        if st_item := self.table.item(row, 4):
            st_item.setText(entry.status_text)
        if org_item := self.table.item(row, 5):
            org_item.setText(entry.origin_text)

        if row == self._current_row:
            self._refresh_detail_panel(row)

    def _on_progress_changed(self, done: int, total: int) -> None:
        self.progressBar.setRange(0, max(total, 1))
        self.progressBar.setValue(done)
        self.statusCaption.setText(f"{done} / {total}")

    def _on_batch_finished(self, success_count: int, fail_count: int) -> None:
        self.startBtn.setEnabled(True)
        self.stopBtn.setEnabled(False)
        self.previewPlayer.reload_current_audio()
        if fail_count == 0 and success_count > 0:
            InfoBar.success("处理完成", f"成功处理 {success_count} 首", duration=3000, parent=self, position=InfoBarPosition.TOP_RIGHT)
        elif success_count > 0:
            InfoBar.warning("处理结束", f"成功 {success_count} 首，失败 {fail_count} 首", duration=3500, parent=self, position=InfoBarPosition.TOP_RIGHT)
        elif fail_count > 0:
            InfoBar.error("处理失败", f"共 {fail_count} 首未能获取或对齐歌词", duration=3500, parent=self, position=InfoBarPosition.TOP_RIGHT)

    # ---------- 右侧详情预览与候选切换 ----------

    def _on_table_selection_changed(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            self._current_row = -1
            self._clear_detail_panel()
            return
        self._current_row = rows[0].row()
        self._refresh_detail_panel(self._current_row)

    def _clear_detail_panel(self) -> None:
        self.detailTitle.setText("未选择曲目")
        self.lyricsEditor.blockSignals(True)
        self.lyricsEditor.clear()
        self.lyricsEditor.blockSignals(False)
        self.previewPlayer.load_audio(None)
        self.previewPlayer.set_lyrics_text("")
        self.langLabel.setText("")
        self.lineCountLabel.setText("")
        self.candList.clear()
        self.candScoreLabel.setText("尚未检索候选版本")
        self.btnSingleMatch.setEnabled(False)
        self.btnSmartAlign.setEnabled(False)
        self.btnSaveCurrent.setEnabled(False)
        self.btnSendToDebug.setEnabled(False)
        self.btnApplyCand.setEnabled(False)

    def _on_lyrics_editor_changed(self) -> None:
        self.previewPlayer.set_lyrics_text(self.lyricsEditor.toPlainText())

    def _on_send_to_debug(self) -> None:
        if 0 <= self._current_row < len(self._entries):
            path = self._entries[self._current_row].song_info.path
            if path and path.is_file():
                self.previewPlayer.release_audio()
                self.sendToDebugRequested.emit(path)

    def _refresh_detail_panel(self, row: int) -> None:
        if not (0 <= row < len(self._entries)):
            self._clear_detail_panel()
            return
        entry = self._entries[row]
        song = entry.song_info
        title = song.artist_title() or (song.path.stem if song.path else "未知曲目")
        self.detailTitle.setText(title)
        self.btnSingleMatch.setEnabled(True)
        self.btnSmartAlign.setEnabled(entry.embedded_type is not None)
        self.btnSendToDebug.setEnabled(bool(song.path and song.path.is_file()))

        self.previewPlayer.load_audio(song.path, fallback_duration_ms=song.duration)

        res = entry.result
        display_text = ""
        if res and res.lrc_text:
            display_text = res.lrc_text
            self.btnSaveCurrent.setEnabled(True)
            if not res.success and res.message:
                self.langLabel.setText(res.message)
            else:
                lang_txt = _LANG_LABELS.get(res.detected_language, "") if res.detected_language else ""
                self.langLabel.setText(f"语种：{lang_txt}" if lang_txt else "")
            line_cnt = len([ln for ln in res.lrc_text.splitlines() if ln.strip()])
            self.lineCountLabel.setText(f"共 {line_cnt} 行")
        elif entry.embedded_text:
            display_text = entry.embedded_text
            self.btnSaveCurrent.setEnabled(True)
            self.langLabel.setText("当前显示原内嵌歌词")
            self.lineCountLabel.setText("")
        else:
            self.btnSaveCurrent.setEnabled(False)
            self.langLabel.setText(res.message if res and not res.success else "")
            self.lineCountLabel.setText("")

        self.lyricsEditor.blockSignals(True)
        self.lyricsEditor.setPlainText(display_text)
        self.lyricsEditor.blockSignals(False)
        self.previewPlayer.set_lyrics_text(display_text)

        # 刷新候选版本列表
        self.candList.clear()
        if res and res.candidates:
            for cand in res.candidates:
                name = cand.song_info.artist_title() or cand.song_info.title or "未知"
                src = cand.song_info.source.name
                kind = describe_lyrics_timing_kind(cand.lyrics)
                dur = cand.song_info.format_duration or "--:--"
                self.candList.addItem(f"[{src} · {kind}] {name}  {dur}")
            if 0 <= res.selected_candidate_index < len(res.candidates):
                self.candList.setCurrentRow(res.selected_candidate_index)
            self.btnApplyCand.setEnabled(True)
        else:
            self.candScoreLabel.setText("暂无候选版本")
            self.btnApplyCand.setEnabled(False)

    def _on_candidate_selected(self, idx: int) -> None:
        if not (0 <= self._current_row < len(self._entries)):
            return
        res = self._entries[self._current_row].result
        if not res or not (0 <= idx < len(res.candidates)):
            self.candScoreLabel.setText("")
            return
        cand = res.candidates[idx]
        kind = describe_lyrics_timing_kind(cand.lyrics)
        if cand.verification:
            v = cand.verification
            pct = int(round(v.total_score * 100))
            if v.orig_score is not None:
                track_txt = f"原文 {int(round(v.orig_score * 100))}%"
            elif v.roma_score is not None:
                track_txt = f"注音 {int(round(v.roma_score * 100))}%"
            elif v.cross_phonetic_score is not None:
                track_txt = f"跨轨 {int(round(v.cross_phonetic_score * 100))}%"
            else:
                track_txt = f"综合 {pct}%"
            ver_txt = "匹配通过" if v.is_match else v.reason
            self.candScoreLabel.setText(f"{kind} · {track_txt} · {ver_txt}")
        else:
            self.candScoreLabel.setText(f"{kind} · 元数据匹配分 {int(round(cand.meta_score))}")

    def _on_apply_candidate(self) -> None:
        if not (0 <= self._current_row < len(self._entries)):
            return
        entry = self._entries[self._current_row]
        res = entry.result
        idx = self.candList.currentRow()
        if not res or not (0 <= idx < len(res.candidates)):
            return
        cand = res.candidates[idx]
        res.raw_lyrics = cand.lyrics
        res.selected_candidate_index = idx
        res.success = True
        self._rerender_entry(entry)
        self.detailPivot.setCurrentItem("play")
        self.detailStack.setCurrentIndex(0)
        self._refresh_detail_panel(self._current_row)
        InfoBar.success("已切换版本", "预览已更新，可直接播放试听或点击保存写入文件", duration=2400, parent=self, position=InfoBarPosition.TOP_RIGHT)

    def _on_save_current(self) -> None:
        if not (0 <= self._current_row < len(self._entries)):
            return
        entry = self._entries[self._current_row]
        lrc_text = self.lyricsEditor.toPlainText()
        if not lrc_text.strip():
            return
        if not entry.song_info.path:
            InfoBar.warning("无法保存", "当前曲目没有关联本地文件路径", duration=2400, parent=self, position=InfoBarPosition.TOP_RIGHT)
            return

        self.previewPlayer.release_audio(entry.song_info.path)
        try:
            out_mode = _OUTPUT_OPTIONS[self.outputCombo.currentIndex()][1]
            lyrics_obj = entry.result.processed_lyrics if entry.result else None
            save_processed_lyrics(
                entry.song_info,
                lrc_text,
                lyrics_obj,
                output_mode=out_mode,
                preserve_mtime=self.preserveMtimeCheck.isChecked(),
            )
            if out_mode in (OutputMode.EMBED_ONLY, OutputMode.BOTH):
                entry.embedded_type = LyricsType.VERBATIM
                if emb_item := self.table.item(self._current_row, 3):
                    emb_item.setText("逐字")
            entry.status_text = "已保存"
            if st_item := self.table.item(self._current_row, 4):
                st_item.setText("已保存")
            InfoBar.success("保存成功", "歌词已按当前输出方式写入", duration=2200, parent=self, position=InfoBarPosition.TOP_RIGHT)
        except Exception as e:
            InfoBar.error("保存失败", str(e), duration=3500, parent=self, position=InfoBarPosition.TOP_RIGHT)
        finally:
            self.previewPlayer.reload_current_audio()

    def shutdown(self) -> None:
        self.previewPlayer.shutdown()
        for worker in (self._scan_worker, self._proc_worker):
            if worker is not None and worker.isRunning():
                worker.cancel()
                worker.wait(1500)
