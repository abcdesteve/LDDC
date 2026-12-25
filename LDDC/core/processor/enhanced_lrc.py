"""语言检测与增强型 LRC（Enhanced LRC）格式化模块.

输出规范：
- 原文（orig）：平滑单时间戳增强型逐字格式 `[00:32.44]<00:32.44>字1<00:32.94>字2...<00:36.44>`
- 注音（roma）：同样采用平滑单时间戳增强型逐字格式 `[00:32.44]<00:32.44>khyö <00:32.94>rang ...<00:36.44>`
- 翻译（ts）：使用与主轨道相同的行首时间戳 `[00:32.44]文本`，不做逐字标注
- 支持所有 5 种轨道组合（仅原文 / 原文+翻译 / 原文+翻译+注音 / 仅注音 / 注音+翻译）
- 语言策略：
  - 中文歌词：仅输出原文
  - 英文歌词：原文 + 翻译
  - 非中英文（含仅注音/注音+翻译）：按存在的轨道依次输出 原文 -> 翻译 -> 注音
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from enum import Enum
from typing import TYPE_CHECKING

from LDDC.common.models import Lyrics, LyricsLine, LyricsType
from LDDC.common.time import ms2formattime, ms2roundedtime
from LDDC.common.utils import has_content
from LDDC.core.algorithm import find_closest_match
from LDDC.core.processor.cleaner import get_body_lyric_lines
from LDDC.core.processor.track_classifier import TrackScript, classify_track_script, is_romanization_text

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
_MONGOLIAN_TRAD_RE = re.compile(r"[\u1800-\u18af]")
_OTHER_SCRIPT_RE = re.compile(r"[\u0400-\u04ff\u0600-\u06ff\u0e00-\u0e7f\u0900-\u097f\u0370-\u03ff]")
_LATIN_ASCII_RE = re.compile(r"[A-Za-z]")
_LATIN_EXT_RE = re.compile(r"[À-ÖØ-öø-ÿĀ-ž]")
_DOUBLE_ENHANCED_TS_RE = re.compile(r"<\d{1,3}:\d{2}(?:\.\d{1,3})?>(?=<\d{1,3}:\d{2}(?:\.\d{1,3})?>)")
_DEDUP_NORM_RE = re.compile(r"[\s\W_]+", re.UNICODE)


def _norm_for_dedup(text: str) -> str:
    return _DEDUP_NORM_RE.sub("", text).lower()


def _tracks_identical_text(lines_a: Sequence[LyricsLine], lines_b: Sequence[LyricsLine]) -> bool:
    na = _norm_for_dedup("".join("".join(w.text for w in ln.words) for ln in lines_a))
    nb = _norm_for_dedup("".join("".join(w.text for w in ln.words) for ln in lines_b))
    if not na or not nb:
        return False
    return na == nb or SequenceMatcher(None, na, nb).ratio() >= 0.88


def collapse_double_enhanced_timestamps(lrc_text: str) -> str:
    """将增强型 LRC 中相邻的双时间戳 `<结束><下字开始>` 合并为连续单时间戳 `<下字开始>`."""
    if not lrc_text or "<" not in lrc_text:
        return lrc_text
    return _DOUBLE_ENHANCED_TS_RE.sub("", lrc_text)


def detect_text_language(text: str) -> DetectedLanguage:
    """根据字符分布与罗马音识别算法自动判断歌词主体语种（中文 / 英文 / 其他）."""
    han = len(_HAN_RE.findall(text))
    kana = len(_KANA_RE.findall(text))
    hangul = len(_HANGUL_RE.findall(text))
    tibetan = len(_TIBETAN_RE.findall(text))
    mongol_trad = len(_MONGOLIAN_TRAD_RE.findall(text))
    other_script = len(_OTHER_SCRIPT_RE.findall(text))
    latin_ascii = len(_LATIN_ASCII_RE.findall(text))
    latin_ext = len(_LATIN_EXT_RE.findall(text))

    total = han + kana + hangul + tibetan + mongol_trad + other_script + latin_ascii + latin_ext
    if total == 0:
        return DetectedLanguage.OTHER

    # 日文（含假名）、韩文、藏文、传统蒙文、西里尔/俄/阿/泰/梵等 -> 非中英文
    if kana >= 2 or (kana > 0 and kana / total >= 0.03):
        return DetectedLanguage.OTHER
    if hangul >= 2 or (hangul > 0 and hangul / total >= 0.05):
        return DetectedLanguage.OTHER
    if tibetan >= 2 or (tibetan > 0 and tibetan / total >= 0.05):
        return DetectedLanguage.OTHER
    if mongol_trad >= 2 or (mongol_trad > 0 and mongol_trad / total >= 0.05):
        return DetectedLanguage.OTHER
    if other_script >= 3 or (other_script > 0 and other_script / total >= 0.05):
        return DetectedLanguage.OTHER

    # 含较多欧洲重音字母（法/德/西/越/藏蒙转写等）视为非中英文
    if latin_ext >= 3 and (latin_ext / max(latin_ascii + latin_ext, 1)) >= 0.03:
        return DetectedLanguage.OTHER

    # 中文占主导（排除日文假名后）
    if han >= 4 and han / total >= 0.25:
        return DetectedLanguage.CHINESE

    # 拉丁文本必须通过注音识别校验，防止把罗马音误判为英文原文
    if latin_ascii >= 4 and latin_ascii / total >= 0.55:
        is_roma, _, _ = is_romanization_text(text)
        return DetectedLanguage.OTHER if is_roma else DetectedLanguage.ENGLISH

    if han > latin_ascii and han > 0:
        return DetectedLanguage.CHINESE
    if latin_ascii > 0:
        is_roma, _, _ = is_romanization_text(text)
        return DetectedLanguage.OTHER if is_roma else DetectedLanguage.ENGLISH
    return DetectedLanguage.OTHER


def detect_lyrics_language(lyrics: Lyrics, custom_patterns: Sequence[str] | None = None) -> DetectedLanguage:
    """基于主轨道正文歌词（剔除版权头尾信息后）判断歌曲语种."""
    orig_lines = lyrics.get("orig") or []
    if orig_lines:
        body_lines = get_body_lyric_lines(orig_lines, custom_patterns=custom_patterns)
        # 若只有 orig 且其实际为罗马音，归类为 OTHER
        if classify_track_script(body_lines) == TrackScript.ROMANIZATION:
            return DetectedLanguage.OTHER
        sample_text = "\n".join("".join(w.text for w in line.words) for line in body_lines)
        return detect_text_language(sample_text)

    # 无 orig 但有 roma（如仅注音 / 注音+翻译）-> 属于非中英文外语歌曲
    if lyrics.get("roma"):
        return DetectedLanguage.OTHER
    return DetectedLanguage.OTHER


def target_langs_for_language(detected: DetectedLanguage, available_keys: Sequence[str] = ()) -> list[str]:
    """根据语种与可用轨道返回目标输出语言轨顺序."""
    if detected == DetectedLanguage.CHINESE and "orig" in available_keys:
        return ["orig"]
    if detected == DetectedLanguage.ENGLISH and "orig" in available_keys:
        return ["orig", "ts"]
    return ["orig", "ts", "roma"]


def _format_verbatim_enhanced_line(
    line: LyricsLine,
    line_start: int | None,
    line_end: int | None,
    ms_fmt: Callable[[int], str],
    is_verbatim: bool,
) -> str:
    """格式化逐字轨道（原文 orig 或注音 roma）：平滑连续单时间戳，避免 `<结束><开始>` 双标签卡顿."""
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
    """翻译行（ts）：使用与主轨道相同的行首时间戳，不做逐字标注."""
    text = "".join(w.text for w in line.words if w.text != "").strip()
    if not has_content(text):
        return ""
    prefix = f"[{ms_fmt(line_start)}]" if line_start is not None else ""
    return f"{prefix}{text}"


def _track_is_verbatim(lyrics: Lyrics, key: str, lines: Sequence[LyricsLine]) -> bool:
    if lyrics.types.get(key) == LyricsType.VERBATIM:
        return True
    return any(len(line.words) > 1 and any(w.start is not None for w in line.words) for line in lines)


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

    规则：
    - 原文（orig）与注音（roma）均输出平滑单时间戳逐字标注；
    - 翻译（ts）不逐字，使用与主轨道相同的行首时间戳；
    - 兼容缺失 orig 的轨道组合（如仅注音、注音+翻译），自动以 roma 作为主时间锚轨。

    Returns:
        (lrc_text, detected_language)
    """
    ms_fmt = ms2roundedtime if ms_digits == 2 else ms2formattime
    detected = detect_lyrics_language(lyrics, custom_patterns=custom_credit_patterns)

    lyrics_dict = lyrics.add_offset(offset=offset)
    if "LDDC_ts" in lyrics_dict:
        lyrics_dict["ts"] = lyrics_dict.pop("LDDC_ts")

    present_keys = [k for k in ("orig", "ts", "roma") if k in lyrics_dict and lyrics_dict[k]]
    if not present_keys:
        return "", detected

    desired_langs = list(force_langs) if force_langs is not None else target_langs_for_language(detected, present_keys)
    available_langs = [lang for lang in desired_langs if lang in lyrics_dict and lyrics_dict[lang]]
    if not available_langs:
        available_langs = present_keys

    # 若原文(orig)与注音(roma)内容实质相同（例如仅抓到蒙语/外语拉丁注音），
    # 省略重复的注音轨，将保留的一轨当作原文输出
    if (
        "orig" in available_langs
        and "roma" in available_langs
        and _tracks_identical_text(lyrics_dict["orig"], lyrics_dict["roma"])
    ):
        orig_v = _track_is_verbatim(lyrics, "orig", lyrics_dict["orig"])
        roma_v = _track_is_verbatim(lyrics, "roma", lyrics_dict["roma"])
        if roma_v and not orig_v:
            lyrics_dict["orig"] = lyrics_dict["roma"]
            lyrics.types["orig"] = LyricsType.VERBATIM
        available_langs = [lang for lang in available_langs if lang != "roma"]

    # 选择主锚点轨道：优先 orig，无 orig 时以 roma（或第一个可用轨）作为主锚点
    primary_key = "orig" if "orig" in available_langs else ("roma" if "roma" in available_langs else available_langs[0])
    primary_lines = lyrics_dict[primary_key]

    langs_mapping = {
        lang: find_closest_match(
            data1=primary_lines,
            data2=lyrics_dict[lang],
            data3=lyrics_dict.get("orig_lrc") if primary_key == "orig" else None,
            source=lyrics.source,
        )
        for lang in available_langs
        if lang != primary_key
    }

    verbatim_flags = {
        lang: _track_is_verbatim(lyrics, lang, lyrics_dict[lang])
        for lang in available_langs
        if lang in ("orig", "roma")
    }

    out_lines: list[str] = []
    if include_id_tags and lyrics.tags:
        for key in ("ti", "ar", "al", "au", "by", "offset"):
            val = lyrics.tags.get(key)
            if val:
                out_lines.append(f"[{key}:{val}]")
        if out_lines:
            out_lines.append("")

    for pri_i, pri_line in enumerate(primary_lines):
        pri_plain = "".join(w.text for w in pri_line.words if w.text != "")
        if not has_content(pri_plain):
            continue

        line_start = (
            pri_line.words[0].start
            if pri_line.words and pri_line.words[0].start is not None
            else pri_line.start
        )
        line_end = (
            pri_line.words[-1].end
            if pri_line.words and pri_line.words[-1].end is not None
            else pri_line.end
        )

        # 按输出顺序依次输出：orig (逐字) -> ts (不逐字) -> roma (逐字)
        orig_norm_line = _norm_for_dedup(pri_plain) if primary_key == "orig" else ""
        for lang in available_langs:
            if lang == primary_key:
                cur_line = pri_line
            else:
                mapped_i = langs_mapping[lang].get(pri_i)
                if mapped_i is None:
                    continue
                cur_line = lyrics_dict[lang][mapped_i]

            if lang == "roma" and orig_norm_line:
                roma_plain = "".join(w.text for w in cur_line.words if w.text != "")
                if _norm_for_dedup(roma_plain) == orig_norm_line:
                    continue

            if lang == "ts":
                formatted = _format_plain_synced_line(cur_line, line_start, ms_fmt)
                if formatted:
                    out_lines.append(formatted)
            else:
                # orig 和 roma 均走逐字增强型格式化
                sub_end = (
                    cur_line.words[-1].end
                    if cur_line.words and cur_line.words[-1].end is not None
                    else (cur_line.end or line_end)
                )
                formatted = _format_verbatim_enhanced_line(
                    cur_line,
                    line_start,
                    sub_end,
                    ms_fmt,
                    verbatim_flags.get(lang, False),
                )
                if has_content(formatted):
                    out_lines.append(formatted)

    return "\n".join(out_lines), detected
