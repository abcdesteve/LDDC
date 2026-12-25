"""歌词后处理引擎：版权清理、繁简转换、增强型 LRC 格式化."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from LDDC.core.processor.cleaner import (
    CreditCleanMode,
    LineCategory,
    classify_lyric_texts,
    clean_lrc_text,
    clean_lyrics_object,
    get_body_lyric_lines,
    strip_lrc_timestamps,
)
from LDDC.core.processor.converter_zh import ZhConvertMode, convert_zh_lyrics, convert_zh_text
from LDDC.core.processor.enhanced_lrc import (
    DetectedLanguage,
    collapse_double_enhanced_timestamps,
    detect_lyrics_language,
    detect_text_language,
    format_enhanced_lrc,
    target_langs_for_language,
)

from LDDC.core.processor.script_converter import (
    ScriptConvertMode,
    convert_script_text,
    cyrillic_to_traditional_mongolian,
    latin_to_cyrillic_mongolian,
    latin_to_traditional_mongolian,
    mongolian_to_latin,
    tibetan_to_phonetic,
    tibetan_to_wylie,
    traditional_to_cyrillic_mongolian,
)
from LDDC.core.processor.track_classifier import (
    TrackScript,
    classify_lrc_tracks,
    classify_track_script,
    is_romanization_text,
)
if TYPE_CHECKING:
    from collections.abc import Sequence

    from LDDC.common.models import Lyrics


@dataclass(frozen=True, slots=True)
class ProcessOptions:
    credit_clean_mode: CreditCleanMode = CreditCleanMode.KEEP_CORE
    custom_credit_patterns: tuple[str, ...] = ()
    zh_convert_mode: ZhConvertMode = ZhConvertMode.NONE
    ms_digits: int = 2
    include_id_tags: bool = False
    offset: int = 0
    auto_translate_missing: bool = False


def process_and_format_lyrics(
    lyrics: Lyrics,
    options: ProcessOptions | None = None,
    force_langs: Sequence[str] | None = None,
) -> tuple[str, DetectedLanguage, Lyrics]:
    """执行完整后处理管线：头尾清理 -> 可选翻译补全 -> 繁简转换 -> 增强型 LRC 导出."""
    opts = options or ProcessOptions()
    processed = clean_lyrics_object(
        lyrics,
        mode=opts.credit_clean_mode,
        custom_patterns=opts.custom_credit_patterns,
    )

    detected = detect_lyrics_language(processed, custom_patterns=opts.custom_credit_patterns)
    if opts.auto_translate_missing and detected != DetectedLanguage.CHINESE and "ts" not in processed and "LDDC_ts" not in processed:
        try:
            from LDDC.core.api.translate import translate_lyrics

            processed["LDDC_ts"] = translate_lyrics(processed)
        except Exception:
            pass

    processed = convert_zh_lyrics(processed, mode=opts.zh_convert_mode)
    lrc_text, detected = format_enhanced_lrc(
        processed,
        ms_digits=opts.ms_digits,
        include_id_tags=opts.include_id_tags,
        offset=opts.offset,
        force_langs=force_langs,
        custom_credit_patterns=opts.custom_credit_patterns,
    )
    return lrc_text, detected, processed


__all__ = [
    "CreditCleanMode",
    "DetectedLanguage",
    "LineCategory",
    "ProcessOptions",
    "ScriptConvertMode",
    "TrackScript",
    "ZhConvertMode",
    "classify_lrc_tracks",
    "classify_lyric_texts",
    "classify_track_script",
    "clean_lrc_text",
    "clean_lyrics_object",
    "collapse_double_enhanced_timestamps",
    "convert_script_text",
    "convert_zh_lyrics",
    "convert_zh_text",
    "cyrillic_to_traditional_mongolian",
    "detect_lyrics_language",
    "detect_text_language",
    "format_enhanced_lrc",
    "get_body_lyric_lines",
    "is_romanization_text",
    "latin_to_cyrillic_mongolian",
    "latin_to_traditional_mongolian",
    "mongolian_to_latin",
    "process_and_format_lyrics",
    "strip_lrc_timestamps",
    "target_langs_for_language",
    "tibetan_to_phonetic",
    "tibetan_to_wylie",
    "traditional_to_cyrillic_mongolian",
]
