"""语言检测与增强型 LRC（Enhanced LRC）格式化模块.

输出规范：
- 原文：增强型逐字格式 `[00:32.44]<00:32.44>字1<00:32.94>字2...<00:36.44>`
- 翻译/注音：使用与原文相同的行首时间戳 `[00:32.44]文本`，不做逐字标注
- 语言策略：
  - 中文歌词：仅输出原文
  - 英文歌词：原文 + 翻译
  - 非中英文歌词：原文 -> 翻译 -> 注音
"""

from __future__ import annotations

import re
from enum import Enum
from typing import TYPE_CHECKING

from LDDC.common.models import Lyrics, LyricsLine, LyricsType
from LDDC.common.time import ms2formattime, ms2roundedtime
from LDDC.common.utils import has_content
from LDDC.core.algorithm import find_closest_match
from LDDC.core.processor.cleaner import get_body_lyric_lines

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


class DetectedLanguage(Enum):
    CHINESE = "chinese"
    ENGLISH = "english"
    OTHER = "other"


_HAN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u31f0-\u31ff]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af\u1100-\u11ff]")
_TIBETAN_RE = re.compile(r"[\u0f00-\u0fff]")
_OTHER_SCRIPT_RE = re.compile(r"[\u0400-\u04ff\u0600-\u06ff\u0e00-\u0e7f\u0900-\u097f\u0370-\u03ff]")
_LATIN_ASCII_RE = re.compile(r"[A-Za-z]")
_LATIN_EXT_RE = re.compile(r"[À-ÖØ-öø-ÿĀ-ž]")
_DOUBLE_ENHANCED_TS_RE = re.compile(r"<\d{1,3}:\d{2}(?:\.\d{1,3})?>(?=<\d{1,3}:\d{2}(?:\.\d{1,3})?>)")


def collapse_double_enhanced_timestamps(lrc_text: str) -> str:
    """将增强型 LRC 中相邻的双时间戳 `<结束><下字开始>` 合并为连续单时间戳 `<下字开始>`."""
    if not lrc_text or "<" not in lrc_text:
        return lrc_text
    return _DOUBLE_ENHANCED_TS_RE.sub("", lrc_text)


def detect_text_language(text: str) -> DetectedLanguage:
    """根据字符分布自动判断歌词主体语种（中文 / 英文 / 其他）."""
    han = len(_HAN_RE.findall(text))
    kana = len(_KANA_RE.findall(text))
    hangul = len(_HANGUL_RE.findall(text))
    tibetan = len(_TIBETAN_RE.findall(text))
    other_script = len(_OTHER_SCRIPT_RE.findall(text))
    latin_ascii = len(_LATIN_ASCII_RE.findall(text))
    latin_ext = len(_LATIN_EXT_RE.findall(text))

    total = han + kana + hangul + tibetan + other_script + latin_ascii + latin_ext
    if total == 0:
        return DetectedLanguage.OTHER

    # 日文（含假名）、韩文、藏文、俄/阿/泰/梵等 -> 非中英文
    if kana >= 3 or (kana > 0 and kana / total >= 0.04):
        return DetectedLanguage.OTHER
    if hangul >= 3 or (hangul > 0 and hangul / total >= 0.05):
        return DetectedLanguage.OTHER
    if tibetan >= 3 or (tibetan > 0 and tibetan / total >= 0.05):
        return DetectedLanguage.OTHER
    if other_script >= 3 or (other_script > 0 and other_script / total >= 0.05):
        return DetectedLanguage.OTHER

    # 含较多欧洲重音字母（法/德/西/越等）视为非中英文
    if latin_ext >= 4 and (latin_ext / max(latin_ascii + latin_ext, 1)) >= 0.04:
        return DetectedLanguage.OTHER

    # 中文占主导（排除日文假名后）
    if han >= 4 and han / total >= 0.25:
        return DetectedLanguage.CHINESE

    # 英文占主导
    if latin_ascii >= 8 and latin_ascii / total >= 0.65:
        return DetectedLanguage.ENGLISH

    if han > latin_ascii and han > 0:
        return DetectedLanguage.CHINESE
    if latin_ascii > 0:
        return DetectedLanguage.ENGLISH
    return DetectedLanguage.OTHER


def detect_lyrics_language(lyrics: Lyrics, custom_patterns: Sequence[str] | None = None) -> DetectedLanguage:
    """基于正文歌词（剔除版权头尾信息后）判断歌曲语种."""
    orig_lines = lyrics.get("orig") or []
    body_lines = get_body_lyric_lines(orig_lines, custom_patterns=custom_patterns)
    sample_text = "\n".join("".join(w.text for w in line.words) for line in body_lines)
    return detect_text_language(sample_text)


def target_langs_for_language(detected: DetectedLanguage) -> list[str]:
    """根据语种返回目标输出语言轨顺序."""
    if detected == DetectedLanguage.CHINESE:
        return ["orig"]
    if detected == DetectedLanguage.ENGLISH:
        return ["orig", "ts"]
    return ["orig", "ts", "roma"]


def _format_orig_enhanced_line(
    line: LyricsLine,
    line_start: int | None,
    line_end: int | None,
    ms_fmt: Callable[[int], str],
    is_verbatim: bool,
) -> str:
    """格式化原文行：若含逐字时间则输出平滑连续的单时间戳增强型 LRC，避免 `<结束><开始>` 双标签卡顿."""
    prefix = f"[{ms_fmt(line_start)}]" if line_start is not None else ""
    non_empty_words = [w for w in line.words if w.text != ""]
    plain_text = "".join(w.text for w in non_empty_words)

    has_word_ts = is_verbatim and any(w.start is not None or w.end is not None for w in non_empty_words)
    if not has_word_ts:
        return f"{prefix}{plain_text}"

    parts: list[str] = [prefix]
    last_start: int | None = None
    last_end: int | None = None

    for word in non_empty_words:
        w_start = word.start
        if w_start is None:
            w_start = last_end if last_end is not None else line_start
        if w_start is not None:
            if line_start is not None:
                w_start = max(w_start, line_start)
            if last_start is not None:
                w_start = max(w_start, last_start)
            parts.append(f"<{ms_fmt(w_start)}>")
            last_start = w_start

        parts.append(word.text)
        if word.end is not None:
            last_end = word.end

    # 仅在整行末尾追加一次结束时间戳，中间字与字之间直接以下一字开始时间戳平滑衔接
    final_end = last_end if last_end is not None else line_end
    if final_end is not None:
        if last_start is not None:
            final_end = max(final_end, last_start)
        elif line_start is not None:
            final_end = max(final_end, line_start)
        parts.append(f"<{ms_fmt(final_end)}>")

    return "".join(parts)


def _format_plain_synced_line(line: LyricsLine, line_start: int | None, ms_fmt: Callable[[int], str]) -> str:
    """翻译/注音行：使用与原文相同的行首时间戳，不做逐字标注."""
    text = "".join(w.text for w in line.words if w.text != "").strip()
    if not has_content(text):
        return ""
    prefix = f"[{ms_fmt(line_start)}]" if line_start is not None else ""
    return f"{prefix}{text}"


def format_enhanced_lrc(
    lyrics: Lyrics,
    *,
    ms_digits: int = 2,
    include_id_tags: bool = False,
    offset: int = 0,
    force_langs: Sequence[str] | None = None,
    custom_credit_patterns: Sequence[str] | None = None,
) -> tuple[str, DetectedLanguage]:
    """将 Lyrics 对象格式化为符合规范的增强型 LRC 字符串.

    Returns:
        (lrc_text, detected_language)
    """
    ms_fmt = ms2roundedtime if ms_digits == 2 else ms2formattime
    detected = detect_lyrics_language(lyrics, custom_patterns=custom_credit_patterns)

    lyrics_dict = lyrics.add_offset(offset=offset)
    if "LDDC_ts" in lyrics_dict:
        lyrics_dict["ts"] = lyrics_dict.pop("LDDC_ts")

    desired_langs = list(force_langs) if force_langs is not None else target_langs_for_language(detected)
    available_langs = [lang for lang in desired_langs if lang in lyrics_dict and lyrics_dict[lang]]
    if "orig" not in available_langs and "orig" in lyrics_dict and lyrics_dict["orig"]:
        available_langs.insert(0, "orig")

    if not available_langs or "orig" not in lyrics_dict:
        return "", detected

    orig_lines = lyrics_dict["orig"]
    langs_mapping = {
        lang: find_closest_match(
            data1=orig_lines,
            data2=lyrics_dict[lang],
            data3=lyrics_dict.get("orig_lrc"),
            source=lyrics.source,
        )
        for lang in available_langs
        if lang != "orig"
    }

    is_verbatim = lyrics.types.get("orig") == LyricsType.VERBATIM or any(
        len(line.words) > 1 and any(w.start is not None for w in line.words)
        for line in orig_lines
    )

    out_lines: list[str] = []
    if include_id_tags and lyrics.tags:
        for key in ("ti", "ar", "al", "au", "by", "offset"):
            val = lyrics.tags.get(key)
            if val:
                out_lines.append(f"[{key}:{val}]")
        if out_lines:
            out_lines.append("")

    for orig_i, orig_line in enumerate(orig_lines):
        orig_plain = "".join(w.text for w in orig_line.words if w.text != "")
        if not has_content(orig_plain):
            continue

        line_start = (
            orig_line.words[0].start
            if orig_line.words and orig_line.words[0].start is not None
            else orig_line.start
        )
        line_end = (
            orig_line.words[-1].end
            if orig_line.words and orig_line.words[-1].end is not None
            else orig_line.end
        )

        # 按所需顺序依次输出：orig -> ts -> roma（视语种而定）
        for lang in available_langs:
            if lang == "orig":
                out_lines.append(_format_orig_enhanced_line(orig_line, line_start, line_end, ms_fmt, is_verbatim))
            else:
                mapped_i = langs_mapping[lang].get(orig_i)
                if mapped_i is None:
                    continue
                sub_line = lyrics_dict[lang][mapped_i]
                formatted = _format_plain_synced_line(sub_line, line_start, ms_fmt)
                if formatted:
                    out_lines.append(formatted)

    return "\n".join(out_lines), detected
