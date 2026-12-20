"""基于 OpenCC 的歌词繁简转换模块."""

from __future__ import annotations

import copy
from enum import Enum
from functools import lru_cache

from LDDC.common.models import Lyrics, LyricsData, LyricsLine, LyricsWord


class ZhConvertMode(Enum):
    """繁简转换模式."""

    NONE = "none"  # 不转换
    TO_SIMPLIFIED = "to_simplified"  # 转为简体
    TO_TRADITIONAL = "to_traditional"  # 转为繁体

    @classmethod
    def from_str(cls, value: str | ZhConvertMode) -> ZhConvertMode:
        if isinstance(value, cls):
            return value
        for item in cls:
            if item.value == value:
                return item
        return cls.NONE


@lru_cache(maxsize=4)
def _get_opencc(config_name: str):
    from opencc import OpenCC

    return OpenCC(config_name)


def convert_zh_text(text: str, mode: ZhConvertMode | str = ZhConvertMode.NONE) -> str:
    """对纯文本或 LRC 文本执行繁简转换."""
    conv_mode = ZhConvertMode.from_str(mode)
    if conv_mode == ZhConvertMode.NONE or not text:
        return text

    config_name = "t2s" if conv_mode == ZhConvertMode.TO_SIMPLIFIED else "s2t"
    converter = _get_opencc(config_name)
    return converter.convert(text)


def convert_zh_lyrics(lyrics: Lyrics, mode: ZhConvertMode | str = ZhConvertMode.NONE) -> Lyrics:
    """对 Lyrics 对象执行繁简转换（仅转换原文与翻译，不改动注音 roma）."""
    conv_mode = ZhConvertMode.from_str(mode)
    result = copy.deepcopy(lyrics)
    if conv_mode == ZhConvertMode.NONE:
        return result

    config_name = "t2s" if conv_mode == ZhConvertMode.TO_SIMPLIFIED else "s2t"
    converter = _get_opencc(config_name)

    for lang in ("orig", "ts", "LDDC_ts", "orig_lrc"):
        if lang not in result:
            continue
        new_lines = LyricsData([])
        for line in result[lang]:
            new_words = [LyricsWord(w.start, w.end, converter.convert(w.text)) for w in line.words]
            new_lines.append(LyricsLine(line.start, line.end, new_words))
        result[lang] = new_lines

    for tag_key in ("ti", "ar", "al", "au"):
        if tag_key in result.tags and result.tags[tag_key]:
            result.tags[tag_key] = converter.convert(result.tags[tag_key])

    return result
