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
    clone_drop_mime,
    is_supported_drop_mime,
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
from LDDC.gui.components.silence_viz_widget import (
    SilenceVisualizationWidget,
    render_colored_lyrics_html,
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
    "SilenceVisualizationWidget",
    "bind_theme_bg",
    "clone_drop_mime",
    "compute_group_playback",
    "is_supported_drop_mime",
    "make_transparent_scroll_style",
    "parse_lrc_for_preview",
    "render_colored_lyrics_html",
]
