"""设置页面：基于 Fluent SettingCardGroup 的统一配置中心."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    CheckBox,
    FluentIcon,
    HyperlinkCard,
    InfoBar,
    InfoBarPosition,
    PushSettingCard,
    SettingCard,
    SettingCardGroup,
    SmoothScrollArea,
    SubtitleLabel,
    Theme,
    setTheme,
)

from LDDC.common.data.config import cfg
from LDDC.common.version import __version__
from LDDC.gui.components import (
    CustomRegexDialog,
    FluentComboSettingCard,
    FluentDoubleSpinSettingCard,
    FluentLineEditSettingCard,
    FluentSwitchSettingCard,
    bind_theme_bg,
    make_transparent_scroll_style,
)


class _SourcesSettingCard(SettingCard):
    """歌词源多选设置卡片."""

    sourcesChanged = Signal(list)

    def __init__(self, enabled_sources: list[str], parent: QWidget | None = None) -> None:
        super().__init__(FluentIcon.GLOBE, "歌词源", "勾选参与自动搜索与校验的歌词平台", parent)
        self._checks: dict[str, CheckBox] = {}
        row = QHBoxLayout()
        row.setSpacing(14)
        for code, label in (("QM", "QQ 音乐"), ("KG", "酷狗"), ("NE", "网易云"), ("LRCLIB", "Lrclib")):
            cb = CheckBox(label, self)
            cb.setChecked(code in enabled_sources)
            cb.stateChanged.connect(self._emit_sources)
            self._checks[code] = cb
            row.addWidget(cb)
        self.hBoxLayout.addLayout(row)
        self.hBoxLayout.addSpacing(16)

    def _emit_sources(self) -> None:
        chosen = [code for code, cb in self._checks.items() if cb.isChecked()]
        if not chosen:
            chosen = ["QM"]
            self._checks["QM"].blockSignals(True)
            self._checks["QM"].setChecked(True)
            self._checks["QM"].blockSignals(False)
        self.sourcesChanged.emit(chosen)


class SettingsPage(SmoothScrollArea):
    """Fluent Design 设置中心."""

    settingsChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("settingsPage")
        self.setWidgetResizable(True)
        self.setStyleSheet(make_transparent_scroll_style())

        self.container = QWidget(self)
        self.container.setObjectName("settingsContainer")
        bind_theme_bg(self.container)
        self.setWidget(self.container)
        self.enableTransparentBackground()

        self._init_ui()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self.container)
        layout.setContentsMargins(28, 20, 28, 32)
        layout.setSpacing(20)

        layout.addWidget(SubtitleLabel("设置", self.container))

        # 1. 输出与文件
        out_group = SettingCardGroup("输出与文件", self.container)

        self.outputModeCard = FluentComboSettingCard(
            FluentIcon.SAVE,
            "默认输出方式",
            "选择生成增强型 LRC 后的默认保存目标",
            [
                ("仅输出同名 LRC", "lrc_only"),
                ("写入音频内嵌歌词", "embed_only"),
                ("同时输出与内嵌", "both"),
            ],
            cfg["output_mode"],
            out_group,
        )
        self.outputModeCard.currentValueChanged.connect(lambda v: self._set_cfg("output_mode", v))

        self.preserveMtimeCard = FluentSwitchSettingCard(
            FluentIcon.HISTORY,
            "保留音频原修改日期",
            "写入内嵌歌词后还原文件修改时间，避免打乱播放器按日期排序",
            bool(cfg["preserve_mtime"]),
            out_group,
        )
        self.preserveMtimeCard.checkedChanged.connect(lambda v: self._set_cfg("preserve_mtime", v))

        self.id3VersionCard = FluentComboSettingCard(
            FluentIcon.TAG,
            "ID3 标签版本",
            "MP3 与 WAV 写入内嵌歌词时使用的 ID3 版本",
            [("ID3v2.3", "v2.3"), ("ID3v2.4", "v2.4")],
            cfg["ID3_version"],
            out_group,
        )
        self.id3VersionCard.currentValueChanged.connect(lambda v: self._set_cfg("ID3_version", v))

        self.msDigitsCard = FluentComboSettingCard(
            FluentIcon.STOP_WATCH,
            "时间戳毫秒精度",
            "增强型 LRC 时间戳保留的小数位数",
            [("两位毫秒", 2), ("三位毫秒", 3)],
            int(cfg["lrc_ms_digit_count"]),
            out_group,
        )
        self.msDigitsCard.currentValueChanged.connect(lambda v: self._set_cfg("lrc_ms_digit_count", int(v)))

        self.idTagCard = FluentSwitchSettingCard(
            FluentIcon.DOCUMENT,
            "输出 LRC 元数据标签",
            "在导出的 LRC 头部保留歌名、歌手、专辑等方括号标签",
            bool(cfg["lrc_include_id_tags"]),
            out_group,
        )
        self.idTagCard.checkedChanged.connect(lambda v: self._set_cfg("lrc_include_id_tags", v))

        out_group.addSettingCard(self.outputModeCard)
        out_group.addSettingCard(self.preserveMtimeCard)
        out_group.addSettingCard(self.id3VersionCard)
        out_group.addSettingCard(self.msDigitsCard)
        out_group.addSettingCard(self.idTagCard)
        layout.addWidget(out_group)

        # 2. 歌词整理与语言
        clean_group = SettingCardGroup("歌词整理与语言", self.container)

        self.cleanModeCard = FluentComboSettingCard(
            FluentIcon.FILTER,
            "版权与演职员整理模式",
            "控制歌词头尾演职员及著作权声明的保留程度",
            [
                ("不修改", "none"),
                ("保留歌名与词曲编曲", "keep_core"),
                ("仅保留正文歌词", "lyrics_only"),
            ],
            cfg["credit_clean_mode"],
            clean_group,
        )
        self.cleanModeCard.currentValueChanged.connect(lambda v: self._set_cfg("credit_clean_mode", v))

        self.zhModeCard = FluentComboSettingCard(
            FluentIcon.LANGUAGE,
            "繁简转换",
            "导出歌词时自动执行 OpenCC 繁简转换",
            [
                ("不转换", "none"),
                ("转为简体中文", "to_simplified"),
                ("转为繁体中文", "to_traditional"),
            ],
            cfg["zh_convert_mode"],
            clean_group,
        )
        self.zhModeCard.currentValueChanged.connect(lambda v: self._set_cfg("zh_convert_mode", v))

        self.customRegexCard = PushSettingCard(
            "编辑规则",
            FluentIcon.EDIT,
            "自定义过滤规则",
            "补充额外的正则表达式，用于匹配特殊版权或演职员行",
            clean_group,
        )
        self.customRegexCard.clicked.connect(self._on_edit_custom_regex)

        self.autoTranslateCard = FluentSwitchSettingCard(
            FluentIcon.CHAT,
            "缺失翻译自动补全",
            "外语歌词未附带翻译时自动调用翻译接口生成",
            bool(cfg["auto_translate_missing"]),
            clean_group,
        )
        self.autoTranslateCard.checkedChanged.connect(lambda v: self._set_cfg("auto_translate_missing", v))

        self.translateSourceCard = FluentComboSettingCard(
            FluentIcon.CLOUD,
            "翻译服务源",
            "自动补全翻译时使用的在线接口",
            [("Bing 翻译", "BING"), ("Google 翻译", "GOOGLE"), ("OpenAI 兼容接口", "OPENAI")],
            cfg["translate_source"],
            clean_group,
        )
        self.translateSourceCard.currentValueChanged.connect(lambda v: self._set_cfg("translate_source", v))

        clean_group.addSettingCard(self.cleanModeCard)
        clean_group.addSettingCard(self.zhModeCard)
        clean_group.addSettingCard(self.customRegexCard)
        clean_group.addSettingCard(self.autoTranslateCard)
        clean_group.addSettingCard(self.translateSourceCard)
        layout.addWidget(clean_group)

        # 3. 智能逐字处理与语音识别
        smart_group = SettingCardGroup("智能逐字处理", self.container)

        self.smartEnableCard = FluentSwitchSettingCard(
            FluentIcon.ROBOT,
            "启用智能逐字对齐",
            "音频已有内嵌歌词且爬取版本均不匹配时，自动分析音频并生成逐字时间戳",
            bool(cfg["smart_align_enabled"]),
            smart_group,
        )
        self.smartEnableCard.checkedChanged.connect(lambda v: self._set_cfg("smart_align_enabled", v))

        self.asrEngineCard = FluentComboSettingCard(
            FluentIcon.MICROPHONE,
            "语音识别引擎",
            "选择用于智能对齐的云端免费接口或本地离线模型",
            [
                ("必剪云端", "bcut"),
                ("剪映云端", "jianying"),
                ("本地 Faster-Whisper", "whisper"),
            ],
            cfg["asr_engine"],
            smart_group,
        )
        self.asrEngineCard.currentValueChanged.connect(lambda v: self._set_cfg("asr_engine", v))

        self.asrFallbackCard = FluentSwitchSettingCard(
            FluentIcon.SYNC,
            "识别失败自动回退",
            "首选云端接口受限或失败时，自动切换备选引擎或响度静音对齐",
            bool(cfg["asr_fallback_enabled"]),
            smart_group,
        )
        self.asrFallbackCard.checkedChanged.connect(lambda v: self._set_cfg("asr_fallback_enabled", v))

        self.whisperModelCard = FluentComboSettingCard(
            FluentIcon.APPLICATION,
            "本地 Whisper 模型规格",
            "模型越大识别越准，首次使用将自动下载对应权重",
            [
                ("tiny", "tiny"),
                ("base", "base"),
                ("small", "small"),
                ("medium", "medium"),
                ("large-v3", "large-v3"),
            ],
            cfg["whisper_model_size"],
            smart_group,
        )
        self.whisperModelCard.currentValueChanged.connect(lambda v: self._set_cfg("whisper_model_size", v))

        self.whisperDeviceCard = FluentComboSettingCard(
            FluentIcon.DEVELOPER_TOOLS,
            "本地模型计算设备",
            "优先使用显卡加速，无独立显卡时自动回落至 CPU",
            [("自动选择", "auto"), ("CPU", "cpu"), ("CUDA 显卡", "cuda")],
            cfg["whisper_device"],
            smart_group,
        )
        self.whisperDeviceCard.currentValueChanged.connect(lambda v: self._set_cfg("whisper_device", v))

        self.whisperMirrorCard = FluentLineEditSettingCard(
            FluentIcon.LINK,
            "HuggingFace 镜像地址",
            "下载模型时使用的地址，留空则使用默认站点",
            str(cfg["whisper_hf_mirror"]),
            placeholder="https://hf-mirror.com",
            parent=smart_group,
        )
        self.whisperMirrorCard.textCommitted.connect(lambda v: self._set_cfg("whisper_hf_mirror", v))

        self.whisperModelDirCard = FluentLineEditSettingCard(
            FluentIcon.FOLDER,
            "本地模型目录",
            "填写模型文件所在目录或现有模型缓存目录",
            str(cfg["whisper_model_dir"]),
            parent=smart_group,
        )
        self.whisperModelDirCard.textCommitted.connect(lambda v: self._set_cfg("whisper_model_dir", v))

        self.verifyThresholdCard = FluentDoubleSpinSettingCard(
            FluentIcon.CHECKBOX,
            "歌词版本匹配阈值",
            "爬取歌词与原内嵌歌词的最低综合匹配度，低于此值将转入智能处理",
            float(cfg["smart_verify_threshold"]),
            minimum=0.30,
            maximum=0.90,
            step=0.05,
            decimals=2,
            parent=smart_group,
        )
        self.verifyThresholdCard.valueChanged.connect(lambda v: self._set_cfg("smart_verify_threshold", round(v, 2)))

        smart_group.addSettingCard(self.smartEnableCard)
        smart_group.addSettingCard(self.asrEngineCard)
        smart_group.addSettingCard(self.asrFallbackCard)
        smart_group.addSettingCard(self.whisperModelCard)
        smart_group.addSettingCard(self.whisperDeviceCard)
        smart_group.addSettingCard(self.whisperMirrorCard)
        smart_group.addSettingCard(self.whisperModelDirCard)
        smart_group.addSettingCard(self.verifyThresholdCard)
        layout.addWidget(smart_group)

        # 4. 搜索源、OpenAI 与外观
        misc_group = SettingCardGroup("歌词源与外观", self.container)

        self.sourcesCard = _SourcesSettingCard(list(cfg["multi_search_sources"] or ["QM", "KG", "NE", "LRCLIB"]), misc_group)
        self.sourcesCard.sourcesChanged.connect(lambda v: self._set_cfg("multi_search_sources", v))

        self.themeCard = FluentComboSettingCard(
            FluentIcon.BRUSH,
            "应用主题",
            "切换明暗外观样式",
            [("跟随系统", "auto"), ("浅色", "light"), ("深色", "dark")],
            cfg["color_scheme"],
            misc_group,
        )
        self.themeCard.currentValueChanged.connect(self._on_theme_changed)

        self.openaiUrlCard = FluentLineEditSettingCard(
            FluentIcon.LINK,
            "OpenAI 接口地址",
            "仅在翻译服务源设为 OpenAI 兼容接口时生效",
            str(cfg["openai_base_url"]),
            placeholder="https://api.openai.com/v1",
            parent=misc_group,
        )
        self.openaiUrlCard.textCommitted.connect(lambda v: self._set_cfg("openai_base_url", v))

        self.openaiKeyCard = FluentLineEditSettingCard(
            FluentIcon.VPN,
            "OpenAI API Key",
            "用于调用兼容接口的密钥",
            str(cfg["openai_api_key"]),
            placeholder="sk-...",
            is_password=True,
            parent=misc_group,
        )
        self.openaiKeyCard.textCommitted.connect(lambda v: self._set_cfg("openai_api_key", v))

        self.aboutCard = HyperlinkCard(
            "https://github.com/abcdesteve/LDDC",
            "打开项目仓库",
            FluentIcon.INFO,
            "关于 LDDC",
            f"当前版本 {__version__}",
            misc_group,
        )

        misc_group.addSettingCard(self.sourcesCard)
        misc_group.addSettingCard(self.themeCard)
        misc_group.addSettingCard(self.openaiUrlCard)
        misc_group.addSettingCard(self.openaiKeyCard)
        misc_group.addSettingCard(self.aboutCard)
        layout.addWidget(misc_group)
        layout.addStretch(1)

    def sync_from_config(self) -> None:
        self.outputModeCard.setValue(cfg["output_mode"])
        self.preserveMtimeCard.setChecked(bool(cfg["preserve_mtime"]))
        self.cleanModeCard.setValue(cfg["credit_clean_mode"])
        self.zhModeCard.setValue(cfg["zh_convert_mode"])

    def _set_cfg(self, key: str, value) -> None:
        cfg[key] = value
        self.settingsChanged.emit()

    def _on_theme_changed(self, mode: str) -> None:
        cfg["color_scheme"] = mode
        if mode == "light":
            setTheme(Theme.LIGHT)
        elif mode == "dark":
            setTheme(Theme.DARK)
        else:
            setTheme(Theme.AUTO)

    def _on_edit_custom_regex(self) -> None:
        dlg = CustomRegexDialog(cfg["custom_credit_patterns"] or [], self.window())
        if dlg.exec():
            patterns = dlg.getPatterns()
            self._set_cfg("custom_credit_patterns", patterns)
            InfoBar.success("规则已更新", f"当前生效 {len(patterns)} 条自定义规则", duration=2200, parent=self, position=InfoBarPosition.TOP_RIGHT)
