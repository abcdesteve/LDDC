"""智能匹配分步开发调试页：按步骤独立触发并实时查看各阶段中间产物与播放同步预览."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QMimeData, Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent, QFont, QMouseEvent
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
    CheckBox,
    ComboBox,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    PlainTextEdit,
    PrimaryPushButton,
    PushButton,
    SegmentedWidget,
    SmoothScrollArea,
    StrongBodyLabel,
    SubtitleLabel,
    TableWidget,
    TransparentToolButton,
    themeColor,
)

from LDDC.common.data.config import cfg
from LDDC.common.models import Source
from LDDC.core.processor import CreditCleanMode, ProcessOptions, ZhConvertMode, process_and_format_lyrics
from LDDC.core.smart import (
    STEP_DESCRIPTIONS,
    STEP_ORDER,
    STEP_TITLES,
    ASREngineType,
    DebugStepId,
    OutputMode,
    PipelineConfig,
    SmartDebugSession,
    StepExecutionResult,
    describe_lyrics_timing_kind,
)
from LDDC.core.song_info import AUDIO_FORMATS
from LDDC.gui.components import (
    DropZoneCard,
    LyricsPreviewPlayer,
    SilenceVisualizationWidget,
    bind_theme_bg,
    clone_drop_mime,
    is_supported_drop_mime,
    make_transparent_scroll_style,
)
from LDDC.gui.workers import DebugStepWorker

_ASR_ENGINE_OPTIONS: list[tuple[str, ASREngineType]] = [
    ("必剪 (Bcut)", ASREngineType.BCUT),
    ("剪映 (Jianying)", ASREngineType.JIANYING),
    ("本地 Faster-Whisper", ASREngineType.WHISPER),
]


class _DebugStepCard(CardWidget):
    """单个调试步骤的 Fluent 触发与状态卡片."""

    runRequested = Signal(object)  # DebugStepId
    selected = Signal(object)  # DebugStepId

    def __init__(self, step: DebugStepId, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.step = step
        self._is_selected = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 10, 12, 10)
        layout.setSpacing(10)

        text_col = QVBoxLayout()
        text_col.setSpacing(3)

        top_line = QHBoxLayout()
        top_line.setSpacing(8)
        self.titleLabel = StrongBodyLabel(STEP_TITLES[step], self)
        self.statusLabel = CaptionLabel("未执行", self)
        top_line.addWidget(self.titleLabel, 1)
        top_line.addWidget(self.statusLabel)

        self.summaryLabel = CaptionLabel(STEP_DESCRIPTIONS[step], self)
        self.summaryLabel.setWordWrap(True)

        text_col.addLayout(top_line)
        text_col.addWidget(self.summaryLabel)
        layout.addLayout(text_col, 1)

        self.runBtn = PushButton(FluentIcon.PLAY, "执行", self)
        self.runBtn.setFixedWidth(84)
        self.runBtn.clicked.connect(lambda: self.runRequested.emit(self.step))
        layout.addWidget(self.runBtn, 0, Qt.AlignmentFlag.AlignVCenter)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.selected.emit(self.step)
        super().mousePressEvent(event)

    def set_selected(self, selected: bool) -> None:
        self._is_selected = selected
        if selected:
            color = themeColor().name()
            self.setStyleSheet(f"_DebugStepCard {{ border: 1.5px solid {color}; border-radius: 8px; }}")
        else:
            self.setStyleSheet("")

    def set_running(self) -> None:
        self.statusLabel.setText("运行中...")
        self.runBtn.setEnabled(False)

    def set_idle(self) -> None:
        self.statusLabel.setText("未执行")
        self.summaryLabel.setText(STEP_DESCRIPTIONS[self.step])
        self.runBtn.setText("执行")
        self.runBtn.setEnabled(True)

    def apply_result(self, res: StepExecutionResult) -> None:
        badge = f"完成 · {res.elapsed_ms}ms" if res.success else f"失败 · {res.elapsed_ms}ms"
        self.statusLabel.setText(badge)
        self.summaryLabel.setText(res.summary)
        self.runBtn.setText("重跑")
        self.runBtn.setEnabled(True)


class DevToolsPage(QWidget):
    """智能匹配开发调试页：7 个可独立触发的中间步骤 + 中间结果检查器 + 同步播放预览."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("devToolsPage")
        self.setAcceptDrops(True)
        bind_theme_bg(self)

        self.session = SmartDebugSession()
        self._worker: DebugStepWorker | None = None
        self._step_cards: dict[DebugStepId, _DebugStepCard] = {}
        self._selected_step: DebugStepId = DebugStepId.LOAD_EMBEDDED

        self._init_ui()
        self.sync_from_config()

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(12)

        # 顶部标题与主操作栏
        header = QHBoxLayout()
        header.setSpacing(10)
        header.addWidget(SubtitleLabel("智能匹配开发调试", self))
        header.addStretch(1)

        self.btnPickFile = PushButton(FluentIcon.FOLDER_ADD, "选择音频", self)
        self.btnPickFile.clicked.connect(self._on_pick_audio)

        self.btnRunAll = PrimaryPushButton(FluentIcon.PLAY, "运行全部步骤", self)
        self.btnRunAll.clicked.connect(self._on_run_all)

        self.btnReset = PushButton(FluentIcon.SYNC, "重置", self)
        self.btnReset.clicked.connect(self._on_reset)

        header.addWidget(self.btnPickFile)
        header.addWidget(self.btnRunAll)
        header.addWidget(self.btnReset)
        root.addLayout(header)

        # 音频拖放与调试参数条
        self.fileDropCard = DropZoneCard(self)
        self.fileDropCard.mimeDropped.connect(self._on_mime_dropped)
        bar_layout = QHBoxLayout(self.fileDropCard)
        bar_layout.setContentsMargins(14, 10, 14, 10)
        bar_layout.setSpacing(14)

        self.filePathLabel = BodyLabel("未选择音频（可点击“选择音频”、直接拖入文件，或在工作台发送到此页）", self.fileDropCard)
        bar_layout.addWidget(self.filePathLabel, 1)

        bar_layout.addWidget(CaptionLabel("ASR 引擎", self.fileDropCard))
        self.asrCombo = ComboBox(self.fileDropCard)
        for label, _ in _ASR_ENGINE_OPTIONS:
            self.asrCombo.addItem(label)
        self.asrCombo.setMinimumWidth(148)
        bar_layout.addWidget(self.asrCombo)

        self.fallbackCheck = CheckBox("允许降级", self.fileDropCard)
        self.fallbackCheck.setChecked(True)
        bar_layout.addWidget(self.fallbackCheck)

        self.useCrawledCheck = CheckBox("步骤 6 合并云端候选", self.fileDropCard)
        self.useCrawledCheck.setChecked(True)
        bar_layout.addWidget(self.useCrawledCheck)

        root.addWidget(self.fileDropCard)

        # 主体分栏：左侧 7 步触发器 + 右侧结果检查器与播放预览（支持拖拽调节宽窄）
        self.bodySplitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.bodySplitter.setChildrenCollapsible(False)
        self.bodySplitter.setHandleWidth(8)

        # 左侧步骤列表
        steps_scroll = SmoothScrollArea(self.bodySplitter)
        steps_scroll.setWidgetResizable(True)
        steps_scroll.setStyleSheet(make_transparent_scroll_style())
        steps_scroll.enableTransparentBackground()

        steps_container = QWidget(steps_scroll)
        bind_theme_bg(steps_container)
        steps_layout = QVBoxLayout(steps_container)
        steps_layout.setContentsMargins(0, 0, 6, 0)
        steps_layout.setSpacing(8)

        for step in STEP_ORDER:
            card = _DebugStepCard(step, steps_container)
            card.runRequested.connect(self._on_run_single_step)
            card.selected.connect(self._on_select_step)
            self._step_cards[step] = card
            steps_layout.addWidget(card)
        steps_layout.addStretch(1)
        steps_scroll.setWidget(steps_container)

        self.bodySplitter.addWidget(steps_scroll)

        # 右侧检查器卡片
        inspector_card = CardWidget(self.bodySplitter)
        insp_layout = QVBoxLayout(inspector_card)
        insp_layout.setContentsMargins(16, 14, 16, 14)
        insp_layout.setSpacing(10)

        insp_top = QHBoxLayout()
        self.inspectorTitle = StrongBodyLabel(STEP_TITLES[self._selected_step], inspector_card)
        self.inspectorMeta = CaptionLabel("未执行", inspector_card)
        self.btnCopyDetail = TransparentToolButton(FluentIcon.COPY, inspector_card)
        self.btnCopyDetail.setToolTip("复制当前步骤输出")
        self.btnCopyDetail.clicked.connect(self._on_copy_detail)
        insp_top.addWidget(self.inspectorTitle, 1)
        insp_top.addWidget(self.inspectorMeta)
        insp_top.addWidget(self.btnCopyDetail)
        insp_layout.addLayout(insp_top)

        self.inspectorPivot = SegmentedWidget(inspector_card)
        self.inspectorPivot.addItem("detail", "步骤详情", onClick=lambda: self.inspectorStack.setCurrentIndex(0))
        self.inspectorPivot.addItem("candidates", "候选校验表", onClick=lambda: self.inspectorStack.setCurrentIndex(1))
        self.inspectorPivot.addItem("silence_viz", "静音可视化", onClick=lambda: self.inspectorStack.setCurrentIndex(2))
        self.inspectorPivot.addItem("player", "播放预览", onClick=lambda: self.inspectorStack.setCurrentIndex(3))
        self.inspectorPivot.setCurrentItem("detail")
        insp_layout.addWidget(self.inspectorPivot)

        self.inspectorStack = QStackedWidget(inspector_card)

        # 子页 0：步骤详情文本
        self.detailEdit = PlainTextEdit(inspector_card)
        self.detailEdit.setReadOnly(True)
        self.detailEdit.setAcceptDrops(False)
        mono = QFont("Consolas")
        mono.setPointSize(9)
        self.detailEdit.setFont(mono)
        self.detailEdit.setPlaceholderText("点击左侧任意步骤的“执行”按钮，即可在此查看该步的详细中间产物")
        self.inspectorStack.addWidget(self.detailEdit)

        # 子页 1：候选校验对比表（上下可拖拽分栏 + 全部列宽可自由拖动）
        cand_page = QWidget(inspector_card)
        cand_layout = QVBoxLayout(cand_page)
        cand_layout.setContentsMargins(0, 4, 0, 0)
        cand_layout.setSpacing(6)

        self.candSplitter = QSplitter(Qt.Orientation.Vertical, cand_page)
        self.candSplitter.setChildrenCollapsible(False)
        self.candSplitter.setHandleWidth(6)

        self.candTable = TableWidget(self.candSplitter)
        self.candTable.setColumnCount(7)
        self.candTable.setHorizontalHeaderLabels(["音源", "类型", "曲目", "时长", "校验", "综合分", "说明"])
        self.candTable.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.candTable.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.candTable.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.candTable.verticalHeader().hide()
        self.candTable.verticalHeader().setDefaultSectionSize(34)
        self.candTable.setBorderVisible(False)
        self.candTable.setBorderRadius(6)
        self.candTable.setWordWrap(False)
        self.candTable.setMinimumHeight(160)
        self.candTable.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.candTable.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.candTable.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        hdr = self.candTable.horizontalHeader()
        hdr.setStretchLastSection(False)
        hdr.setMinimumSectionSize(44)
        for col, width in enumerate((56, 56, 175, 62, 56, 68, 160)):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self.candTable.setColumnWidth(col, width)
        self.candTable.itemSelectionChanged.connect(self._on_cand_row_changed)
        self.candSplitter.addWidget(self.candTable)

        cand_bottom = QWidget(self.candSplitter)
        cand_bottom_layout = QVBoxLayout(cand_bottom)
        cand_bottom_layout.setContentsMargins(0, 4, 0, 0)
        cand_bottom_layout.setSpacing(6)

        cand_action_row = QHBoxLayout()
        self.selectedCandLabel = CaptionLabel("当前步骤 6 合并候选：未选定", cand_bottom)
        self.btnUseCand = PushButton(FluentIcon.ACCEPT, "选为合并候选", cand_bottom)
        self.btnUseCand.setEnabled(False)
        self.btnUseCand.clicked.connect(self._on_choose_candidate)
        self.btnClearCand = PushButton(FluentIcon.CLOSE, "不使用候选", cand_bottom)
        self.btnClearCand.setEnabled(False)
        self.btnClearCand.clicked.connect(self._on_clear_candidate)
        cand_action_row.addWidget(self.selectedCandLabel, 1)
        cand_action_row.addWidget(self.btnUseCand)
        cand_action_row.addWidget(self.btnClearCand)
        cand_bottom_layout.addLayout(cand_action_row)

        self.candPreviewEdit = PlainTextEdit(cand_bottom)
        self.candPreviewEdit.setReadOnly(True)
        self.candPreviewEdit.setAcceptDrops(False)
        self.candPreviewEdit.setFont(mono)
        self.candPreviewEdit.setPlaceholderText("选中上方任意候选，可查看其原始歌词文本")
        cand_bottom_layout.addWidget(self.candPreviewEdit, 1)

        self.candSplitter.addWidget(cand_bottom)
        self.candSplitter.setSizes([260, 200])
        cand_layout.addWidget(self.candSplitter, 1)
        self.inspectorStack.addWidget(cand_page)

        # 子页 2：静音片段分析与原歌词蓝黄/红字可视化对比
        viz_page = QWidget(inspector_card)
        viz_layout = QVBoxLayout(viz_page)
        viz_layout.setContentsMargins(0, 4, 0, 0)
        viz_layout.setSpacing(6)

        viz_top = QHBoxLayout()
        viz_top.setSpacing(8)
        viz_top.addWidget(CaptionLabel("对比歌词", viz_page))
        self.vizSourceCombo = ComboBox(viz_page)
        self.vizSourceCombo.addItem("原内嵌歌词 (步骤 1)")
        self.vizSourceCombo.addItem("合并对齐歌词 (步骤 6)")
        self.vizSourceCombo.addItem("最终增强歌词 (步骤 7)")
        self.vizSourceCombo.addItem("选定云端候选 (步骤 2/3)")
        self.vizSourceCombo.setFixedWidth(180)
        self.vizSourceCombo.currentIndexChanged.connect(self._refresh_silence_visualization)
        viz_top.addWidget(self.vizSourceCombo)
        self.vizSourceHint = CaptionLabel("点击歌词/波形或双击下方表格可跳转听歌核对", viz_page)
        viz_top.addWidget(self.vizSourceHint, 1)
        viz_layout.addLayout(viz_top)

        self.silenceVizWidget = SilenceVisualizationWidget(viz_page)
        self.silenceVizWidget.seekRequested.connect(self._on_viz_seek_requested)
        viz_layout.addWidget(self.silenceVizWidget, 1)
        self.inspectorStack.addWidget(viz_page)

        # 子页 3：同步音频播放 + 逐字变色预览
        player_page = QWidget(inspector_card)
        player_layout = QVBoxLayout(player_page)
        player_layout.setContentsMargins(0, 4, 0, 0)
        player_layout.setSpacing(6)
        self.previewSourceLabel = CaptionLabel("当前预览：暂无歌词", player_page)
        player_layout.addWidget(self.previewSourceLabel)
        self.previewPlayer = LyricsPreviewPlayer(player_page)
        player_layout.addWidget(self.previewPlayer, 1)
        self.inspectorStack.addWidget(player_page)

        insp_layout.addWidget(self.inspectorStack, 1)
        self.bodySplitter.addWidget(inspector_card)
        self.bodySplitter.setStretchFactor(0, 11)
        self.bodySplitter.setStretchFactor(1, 13)
        self.bodySplitter.setSizes([470, 650])

        root.addWidget(self.bodySplitter, 1)
        self._on_select_step(DebugStepId.LOAD_EMBEDDED)

    def sync_from_config(self) -> None:
        """从全局配置同步默认 ASR 引擎与降级开关."""
        target = ASREngineType.from_str(cfg["asr_engine"])
        self.asrCombo.blockSignals(True)
        for idx, (_, eng) in enumerate(_ASR_ENGINE_OPTIONS):
            if eng == target:
                self.asrCombo.setCurrentIndex(idx)
                break
        self.asrCombo.blockSignals(False)
        self.fallbackCheck.setChecked(bool(cfg["asr_fallback_enabled"]))

    def load_audio_file(self, path: Path, *, auto_load_step1: bool = True) -> None:
        """载入待调试音频文件并重置会话，可选立即执行步骤 1."""
        if self._is_running():
            InfoBar.warning("正在运行中", "请等待当前调试步骤完成", duration=2200, parent=self, position=InfoBarPosition.TOP_RIGHT)
            return
        self.previewPlayer.release_audio()
        self.session.reset(path)
        self.filePathLabel.setText(str(path))
        for card in self._step_cards.values():
            card.set_idle()
        self.candTable.setRowCount(0)
        self.candPreviewEdit.clear()
        self.selectedCandLabel.setText("当前步骤 6 合并候选：未选定")
        self.btnUseCand.setEnabled(False)
        self.btnClearCand.setEnabled(False)
        self.previewPlayer.load_audio(path)
        self.previewPlayer.set_lyrics_text("")
        self.previewSourceLabel.setText("当前预览：暂无歌词")
        self.silenceVizWidget.clear()
        self._refresh_inspector()
        if auto_load_step1 and path.is_file():
            self._launch_steps([DebugStepId.LOAD_EMBEDDED])

    def _on_pick_audio(self) -> None:
        exts = " ".join(f"*.{ext}" for ext in AUDIO_FORMATS)
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择要调试的音频文件",
            "",
            f"音频文件 ({exts});;所有文件 (*.*)",
        )
        if file_path:
            self.load_audio_file(Path(file_path), auto_load_step1=True)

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
        for url in mime.urls():
            local = url.toLocalFile()
            if local:
                p = Path(local)
                if p.is_file() and p.suffix.lower().lstrip(".") in AUDIO_FORMATS:
                    self.load_audio_file(p, auto_load_step1=True)
                    return

    def _build_pipeline_config(self) -> PipelineConfig:
        src_names: list[str] = cfg["multi_search_sources"] or ["QM", "KG", "NE", "LRCLIB"]
        sources = tuple(Source[name] for name in src_names if name in Source.__members__) or (
            Source.QM,
            Source.KG,
            Source.NE,
            Source.LRCLIB,
        )
        return PipelineConfig(
            sources=sources,
            output_mode=OutputMode.from_str(cfg["output_mode"]),
            preserve_mtime=bool(cfg["preserve_mtime"]),
            credit_clean_mode=CreditCleanMode.from_str(cfg["credit_clean_mode"]),
            custom_credit_patterns=tuple(cfg["custom_credit_patterns"] or ()),
            zh_convert_mode=ZhConvertMode.from_str(cfg["zh_convert_mode"]),
            ms_digits=int(cfg["lrc_ms_digit_count"]),
            include_id_tags=bool(cfg["lrc_include_id_tags"]),
            auto_translate_missing=bool(cfg["auto_translate_missing"]),
            smart_align_enabled=bool(cfg["smart_align_enabled"]),
            verify_threshold=float(cfg["smart_verify_threshold"]),
            asr_engine=_ASR_ENGINE_OPTIONS[self.asrCombo.currentIndex()][1],
            asr_fallback_enabled=self.fallbackCheck.isChecked(),
            whisper_model_size=str(cfg["whisper_model_size"]),
            whisper_device=str(cfg["whisper_device"]),
            whisper_compute_type=str(cfg["whisper_compute_type"]),
            whisper_hf_mirror=str(cfg["whisper_hf_mirror"]),
            whisper_model_dir=str(cfg["whisper_model_dir"]),
        )

    def _is_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def _set_controls_busy(self, busy: bool) -> None:
        self.btnPickFile.setEnabled(not busy)
        self.btnRunAll.setEnabled(not busy)
        self.btnReset.setEnabled(not busy)
        for card in self._step_cards.values():
            card.runBtn.setEnabled(not busy)

    def _on_run_single_step(self, step: DebugStepId) -> None:
        if self._is_running():
            return
        if self.session.audio_path is None:
            InfoBar.warning("未选择音频", "请先选择或拖入本地音频文件", duration=2200, parent=self, position=InfoBarPosition.TOP_RIGHT)
            return
        self._on_select_step(step)
        self._launch_steps([step])

    def _on_run_all(self) -> None:
        if self._is_running():
            return
        if self.session.audio_path is None:
            InfoBar.warning("未选择音频", "请先选择或拖入本地音频文件", duration=2200, parent=self, position=InfoBarPosition.TOP_RIGHT)
            return
        self._launch_steps(list(STEP_ORDER))

    def _on_reset(self) -> None:
        if self._is_running():
            return
        cur_path = self.session.audio_path
        self.session.reset(cur_path)
        for card in self._step_cards.values():
            card.set_idle()
        self.candTable.setRowCount(0)
        self.candPreviewEdit.clear()
        self.selectedCandLabel.setText("当前步骤 6 合并候选：未选定")
        self.btnUseCand.setEnabled(False)
        self.btnClearCand.setEnabled(False)
        self.previewPlayer.set_lyrics_text("")
        self.previewSourceLabel.setText("当前预览：暂无歌词")
        self.silenceVizWidget.clear()
        self._refresh_inspector()

    def _launch_steps(self, steps: list[DebugStepId]) -> None:
        self._set_controls_busy(True)
        config = self._build_pipeline_config()
        engine_override = _ASR_ENGINE_OPTIONS[self.asrCombo.currentIndex()][1]
        self._worker = DebugStepWorker(
            self.session,
            steps,
            config,
            audio_path=self.session.audio_path,
            use_crawled_candidate=self.useCrawledCheck.isChecked(),
            engine_override=engine_override,
            fallback_enabled=self.fallbackCheck.isChecked(),
            parent=self,
        )
        self._worker.step_started.connect(self._on_step_started)
        self._worker.step_finished.connect(self._on_step_finished)
        self._worker.all_finished.connect(self._on_all_finished)
        self._worker.start()

    def _on_step_started(self, step: DebugStepId) -> None:
        self._step_cards[step].set_running()
        self._on_select_step(step)

    def _on_step_finished(self, res: StepExecutionResult) -> None:
        self._step_cards[res.step].apply_result(res)
        if res.step in (DebugStepId.CLOUD_SEARCH, DebugStepId.VERIFY_MATCH):
            self._refresh_candidate_table()
        if res.step in (
            DebugStepId.LOAD_EMBEDDED,
            DebugStepId.VERIFY_MATCH,
            DebugStepId.MERGE_ALIGN,
            DebugStepId.POST_PROCESS,
        ):
            self._refresh_playback_preview()
        if res.step in (
            DebugStepId.LOAD_EMBEDDED,
            DebugStepId.AUDIO_LOUDNESS,
            DebugStepId.VERIFY_MATCH,
            DebugStepId.MERGE_ALIGN,
            DebugStepId.POST_PROCESS,
        ):
            self._refresh_silence_visualization()
        if res.step == self._selected_step:
            self._refresh_inspector()

    def _on_all_finished(self) -> None:
        self._set_controls_busy(False)
        self._refresh_inspector()
        self._refresh_playback_preview()
        self._refresh_silence_visualization()

    def _on_select_step(self, step: DebugStepId) -> None:
        self._selected_step = step
        for sid, card in self._step_cards.items():
            card.set_selected(sid == step)
        self._refresh_inspector()

    def _refresh_inspector(self) -> None:
        step = self._selected_step
        self.inspectorTitle.setText(STEP_TITLES[step])
        res = self.session.step_results.get(step)
        if res is None:
            self.inspectorMeta.setText("未执行")
            self.detailEdit.setPlainText(f"{STEP_DESCRIPTIONS[step]}\n\n点击左侧该步骤的“执行”按钮以查看结果。")
        else:
            status = "完成" if res.success else "失败"
            self.inspectorMeta.setText(f"{status} · {res.elapsed_ms}ms")
            self.detailEdit.setPlainText(res.detail_text)

    def _refresh_candidate_table(self) -> None:
        cands = self.session.candidates
        self.candTable.setRowCount(0)
        for idx, cand in enumerate(cands):
            self.candTable.insertRow(idx)
            si = cand.song_info
            kind = describe_lyrics_timing_kind(cand.lyrics)
            if cand.verification:
                v = cand.verification
                ver_txt = "通过" if v.is_match else "拒绝"
                score_txt = f"{v.total_score:.3f}"
                reason_txt = f"{v.reason} (排名 {cand.final_score:.3f})"
            else:
                ver_txt = "未校验"
                score_txt = f"{cand.meta_score:.1f}"
                reason_txt = f"{'/'.join(cand.tags_summary)} (排名 {cand.final_score:.3f})"

            vals = [
                si.source.name,
                kind,
                si.artist_title() or si.title or "未知",
                si.format_duration or "--:--",
                ver_txt,
                score_txt,
                reason_txt,
            ]
            for col, text in enumerate(vals):
                item = QTableWidgetItem(text)
                if col in (0, 1, 3, 4, 5):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.candTable.setItem(idx, col, item)

        self.btnUseCand.setEnabled(bool(cands))
        self.btnClearCand.setEnabled(bool(cands))
        self._update_selected_cand_caption()
        if 0 <= self.session.selected_candidate_index < len(cands):
            self.candTable.selectRow(self.session.selected_candidate_index)

    def _update_selected_cand_caption(self) -> None:
        cand = self.session.get_selected_candidate()
        if cand is None:
            self.selectedCandLabel.setText("当前步骤 6 合并候选：不使用云端候选")
        else:
            si = cand.song_info
            self.selectedCandLabel.setText(
                f"当前步骤 6 合并候选：#{self.session.selected_candidate_index + 1} [{si.source.name}] {si.title or ''}",
            )

    def _on_cand_row_changed(self) -> None:
        rows = self.candTable.selectionModel().selectedRows()
        if not rows:
            self.candPreviewEdit.clear()
            return
        idx = rows[0].row()
        if 0 <= idx < len(self.session.candidates):
            cand = self.session.candidates[idx]
            lrc_text, _, _ = process_and_format_lyrics(
                cand.lyrics,
                ProcessOptions(credit_clean_mode=CreditCleanMode.NONE),
            )
            self.candPreviewEdit.setPlainText(lrc_text)

    def _on_choose_candidate(self) -> None:
        rows = self.candTable.selectionModel().selectedRows()
        if not rows:
            return
        idx = rows[0].row()
        self.session.set_selected_candidate(idx)
        self._update_selected_cand_caption()
        self._refresh_playback_preview()
        self._refresh_silence_visualization()
        InfoBar.success("已切换合并候选", f"步骤 6 将使用候选 #{idx + 1}", duration=2200, parent=self, position=InfoBarPosition.TOP_RIGHT)

    def _on_clear_candidate(self) -> None:
        self.session.set_selected_candidate(-1)
        self._update_selected_cand_caption()
        self._refresh_playback_preview()
        self._refresh_silence_visualization()
        InfoBar.info("已清除合并候选", "步骤 6 将仅使用原内嵌歌词与音频对齐", duration=2200, parent=self, position=InfoBarPosition.TOP_RIGHT)

    def _pick_viz_lyrics(self):
        idx = self.vizSourceCombo.currentIndex()
        cand = self.session.get_selected_candidate()
        choices = [
            self.session.embedded_lyrics,
            self.session.merged_lyrics,
            self.session.final_lyrics,
            cand.lyrics if cand is not None else None,
        ]
        chosen = choices[idx] if 0 <= idx < len(choices) else None
        if chosen is not None:
            return chosen
        for item in choices:
            if item is not None:
                return item
        return None

    def _refresh_silence_visualization(self) -> None:
        if self.session.audio_analysis is None:
            self.silenceVizWidget.clear()
            return
        self.silenceVizWidget.update_comparison(self._pick_viz_lyrics(), self.session.audio_analysis)

    def _on_viz_seek_requested(self, ms: int) -> None:
        self.previewPlayer.seek_to(ms, auto_play=True)

    def _refresh_playback_preview(self) -> None:
        dur = self.session.song_info.duration if self.session.song_info else None
        self.previewPlayer.load_audio(self.session.audio_path, fallback_duration_ms=dur)
        lrc_text, label = self.session.get_best_preview_lrc()
        self.previewPlayer.set_lyrics_text(lrc_text)
        self.previewSourceLabel.setText(f"当前预览：{label}" if label else "当前预览：暂无歌词")

    def _on_copy_detail(self) -> None:
        txt = self.detailEdit.toPlainText()
        if txt:
            QApplication.clipboard().setText(txt)
            InfoBar.success("已复制", "当前步骤诊断内容已复制到剪贴板", duration=1800, parent=self, position=InfoBarPosition.TOP_RIGHT)

    def shutdown(self) -> None:
        self.previewPlayer.shutdown()
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(1500)
