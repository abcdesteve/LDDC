"""自定义 Fluent 组件包."""

from LDDC.gui.components.fluent_widgets import (
    CustomRegexDialog,
    DropZoneCard,
    EmptyDropPlaceholder,
    FluentComboSettingCard,
    FluentDoubleSpinSettingCard,
    FluentLineEditSettingCard,
    FluentSwitchSettingCard,
    bind_theme_bg,
    make_transparent_scroll_style,
)
from LDDC.gui.components.karaoke_preview import (
    KaraokeLyricsView,
    LyricsPreviewPlayer,
    PreviewGroup,
    PreviewLine,
    PreviewWord,
    compute_group_playback,
    parse_lrc_for_preview,
)

__all__ = [
    "CustomRegexDialog",
    "DropZoneCard",
    "EmptyDropPlaceholder",
    "FluentComboSettingCard",
    "FluentDoubleSpinSettingCard",
    "FluentLineEditSettingCard",
    "FluentSwitchSettingCard",
    "KaraokeLyricsView",
    "LyricsPreviewPlayer",
    "PreviewGroup",
    "PreviewLine",
    "PreviewWord",
    "bind_theme_bg",
    "compute_group_playback",
    "make_transparent_scroll_style",
    "parse_lrc_for_preview",
]
