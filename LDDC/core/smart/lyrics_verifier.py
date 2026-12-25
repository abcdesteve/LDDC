"""内嵌歌词与多源爬取候选歌词的严格多版本一致性校验器.

核心原则：
1. 分轨计算匹配度（orig 对 orig、roma 对 roma、必要时 orig 离线转写对 roma），
   绝不把翻译（ts）混入内容匹配度，避免译文差异干扰或伪造匹配。
2. 严格防范多版本错配（不同前奏长度、不同旋律循环/副歌重复次数、不同歌曲总时长）：
   只要时间轴、行数结构、总时长或正文内容对不上，就一票否决、宁可不用。
"""

from __future__ import annotations

import re
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

from pypinyin import Style, lazy_pinyin

from LDDC.common.exceptions import LyricsNotFoundError
from LDDC.common.logger import logger
from LDDC.common.models import Lyrics, LyricsData, LyricsLine, LyricsType, LyricsWord, SearchType, SongInfo, Source
from LDDC.core.algorithm import calculate_artist_score, calculate_title_score, text_difference
from LDDC.core.api.lyrics import get_lyrics, search
from LDDC.core.parser.lrc import lrc2mdata
from LDDC.core.parser.utils import judge_lyrics_type
from LDDC.core.processor.cleaner import get_body_lyric_lines
from LDDC.core.processor.converter_zh import ZhConvertMode, convert_zh_text
from LDDC.core.processor.script_converter import mongolian_to_latin, tibetan_to_phonetic
from LDDC.core.processor.track_classifier import TrackScript, classify_track_script

if TYPE_CHECKING:
    from collections.abc import Sequence


_PUNCT_SPACE_RE = re.compile(r"[\s\W_]+", re.UNICODE)
_TIBETAN_RE = re.compile(r"[\u0f00-\u0fff]")
_MONGOL_OR_CYR_RE = re.compile(r"[\u1800-\u18af\u0400-\u04ff]")
_HAN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")


@dataclass(slots=True)
class VerificationResult:
    """单条候选歌词与原内嵌歌词的分轨多维度校验结果."""

    is_match: bool
    total_score: float
    content_score: float
    first_ts_diff_ms: int | None
    range_score: float
    is_verbatim: bool
    reason: str = ""
    # 分轨精细指标（不含翻译 ts 干扰）
    orig_score: float | None = None
    roma_score: float | None = None
    cross_phonetic_score: float | None = None
    matched_track_pair: str = "none"
    median_line_diff_ms: int | None = None
    p90_line_diff_ms: int | None = None
    end_ts_diff_ms: int | None = None  # 两条轨道最后一句的起始时间差
    line_count_ratio: float = 0.0
    duration_diff_ms: int | None = None


@dataclass(slots=True)
class CandidateMatch:
    """候选歌曲及其歌词与校验分数."""

    song_info: SongInfo
    lyrics: Lyrics
    meta_score: float
    verification: VerificationResult | None = None
    final_score: float = 0.0
    tags_summary: list[str] = field(default_factory=list)


def parse_embedded_lyrics(raw_text: str, song_info: SongInfo) -> Lyrics:
    """将音频内嵌歌词文本（普通 LRC / 增强型 LRC / 纯文本）解析为分轨准确的 Lyrics 对象.

    自动区分 仅原文 / 原文+翻译 / 原文+翻译+注音 / 仅注音 / 注音+翻译。
    """
    lyrics = Lyrics(song_info)
    if not raw_text or not raw_text.strip():
        lyrics["orig"] = LyricsData([])
        lyrics.types["orig"] = LyricsType.PlainText
        return lyrics

    has_lrc_ts = bool(re.search(r"^\s*\[\d{1,3}:\d{2}(?:\.\d{1,3})?\]", raw_text, flags=re.MULTILINE))
    if has_lrc_ts:
        tags, mdata = lrc2mdata(raw_text, source=Source.Local)
        lyrics.tags = tags
        lyrics.set_data(mdata)
        for lang, data in mdata.items():
            lyrics.types[lang] = judge_lyrics_type(data)
        if not lyrics:
            lyrics["orig"] = LyricsData([])
            lyrics.types["orig"] = LyricsType.PlainText
        return lyrics

    # 纯文本歌词（无时间戳）：同样区分是否为纯注音
    lines = LyricsData(
        [
            LyricsLine(None, None, [LyricsWord(None, None, line.strip())])
            for line in raw_text.splitlines()
            if line.strip()
        ],
    )
    script = classify_track_script(lines)
    key = "roma" if script == TrackScript.ROMANIZATION else "orig"
    lyrics[key] = lines
    lyrics.types[key] = LyricsType.PlainText
    return lyrics


def _normalize_for_compare(text: str) -> str:
    simplified = convert_zh_text(text, ZhConvertMode.TO_SIMPLIFIED)
    return _PUNCT_SPACE_RE.sub("", simplified).lower()


def _transliterate_orig_to_latin(text: str) -> tuple[str, bool]:
    """尝试将非拉丁原文离线转写为拉丁拼音/注音，返回 (转写结果, 是否成功支持离线转写)."""
    if _TIBETAN_RE.search(text):
        return tibetan_to_phonetic(text), True
    if _MONGOL_OR_CYR_RE.search(text):
        return mongolian_to_latin(text), True
    if _HAN_RE.search(text) and not _KANA_RE.search(text):
        return "".join(lazy_pinyin(text, style=Style.NORMAL)), True
    return "", False


def _line_start(line: LyricsLine) -> int | None:
    return line.start if line.start is not None else (line.words[0].start if line.words else None)


def is_lyrics_verbatim(lyrics: Lyrics | None) -> bool:
    """判断歌词的原文或注音轨道是否具备真实逐字时间戳（排除仅单行异常拆词的误判）."""
    if not lyrics:
        return False
    for key in ("orig", "roma"):
        lines = lyrics.get(key)
        if not lines:
            continue
        non_empty = [ln for ln in lines if "".join(w.text for w in ln.words).strip()]
        if not non_empty:
            continue
        timed_multi = sum(
            1
            for ln in non_empty
            if len(ln.words) > 1 and any(w.start is not None or w.end is not None for w in ln.words)
        )
        if len(non_empty) <= 3:
            if timed_multi >= 1:
                return True
        elif timed_multi >= max(2, int(len(non_empty) * 0.25)):
            return True
    return False


def describe_lyrics_timing_kind(lyrics: Lyrics | None) -> str:
    """返回歌词时间轴粒度标签：逐字 / 逐行 / 纯文本."""
    if not lyrics:
        return "纯文本"
    if is_lyrics_verbatim(lyrics):
        return "逐字"
    for key in ("orig", "roma"):
        lines = lyrics.get(key) or []
        if any(_line_start(ln) is not None for ln in lines):
            return "逐行"
    return "纯文本"


def score_and_tag_candidate(
    cand: CandidateMatch,
    *,
    embedded_lyrics: Lyrics | None,
    verify_threshold: float = 0.60,
    custom_credit_patterns: Sequence[str] | None = None,
) -> CandidateMatch:
    """统一计算候选歌词的类型标签、严格版本校验分与综合排名分（兼顾逐字与非逐字歌词）."""
    lyr = cand.lyrics
    timing_kind = describe_lyrics_timing_kind(lyr)
    is_verbatim = timing_kind == "逐字"
    has_timestamps = timing_kind != "纯文本"
    has_ts = bool(lyr.get("ts"))
    has_roma = bool(lyr.get("roma"))

    tags: list[str] = [cand.song_info.source.name, timing_kind]
    if has_ts:
        tags.append("翻译")
    if has_roma:
        tags.append("注音")
    cand.tags_summary = tags

    has_embedded_vocal = bool(embedded_lyrics and (embedded_lyrics.get("orig") or embedded_lyrics.get("roma")))
    if has_embedded_vocal and embedded_lyrics is not None:
        ver = verify_lyrics_match(
            embedded_lyrics,
            lyr,
            threshold=verify_threshold,
            custom_credit_patterns=custom_credit_patterns,
        )
        cand.verification = ver
        # 校验分保持纯版本匹配度；逐字仅作为温和加分项，避免低匹配逐字覆盖高匹配逐行歌词
        verbatim_bonus = 0.06 if is_verbatim else (0.0 if has_timestamps else -0.15)
        track_bonus = (0.03 if has_ts else 0.0) + (0.03 if has_roma else 0.0)
        cand.final_score = round(ver.total_score + verbatim_bonus + track_bonus + (cand.meta_score / 1000.0), 4)
    else:
        cand.verification = None
        verbatim_bonus = 8.0 if is_verbatim else (0.0 if has_timestamps else -25.0)
        track_bonus = (3.0 if has_ts else 0.0) + (2.0 if has_roma else 0.0)
        cand.final_score = round((cand.meta_score + verbatim_bonus + track_bonus) / 100.0, 4)
    return cand


def rank_candidates(candidates: list[CandidateMatch]) -> list[CandidateMatch]:
    """按匹配通过性、综合排名分排序（不再让低分逐字硬覆盖高分逐行歌词）."""
    candidates.sort(
        key=lambda c: (
            bool(c.verification.is_match) if c.verification else (describe_lyrics_timing_kind(c.lyrics) != "纯文本"),
            c.final_score,
            is_lyrics_verbatim(c.lyrics),
        ),
        reverse=True,
    )
    return candidates


def _extract_timing_stats(lines: Sequence[LyricsLine]) -> tuple[int | None, int | None]:
    starts = [start for line in lines if (start := _line_start(line)) is not None]
    return (starts[0], starts[-1]) if starts else (None, None)


def _compare_text_tracks(
    lines_a: Sequence[LyricsLine],
    lines_b: Sequence[LyricsLine],
    *,
    transliterate_a: bool = False,
    transliterate_b: bool = False,
) -> tuple[float, float, list[tuple[int, int]]]:
    """计算两条同语种（或离线转写后）正文轨道的双向相似度与顺序配对行索引.

    Returns:
        (content_score, line_count_ratio, matched_pairs)
    """
    raw_a = ["".join(w.text for w in ln.words).strip() for ln in lines_a]
    raw_b = ["".join(w.text for w in ln.words).strip() for ln in lines_b]

    if transliterate_a:
        norm_a = [_normalize_for_compare(_transliterate_orig_to_latin(t)[0]) for t in raw_a]
    else:
        norm_a = [_normalize_for_compare(t) for t in raw_a]

    if transliterate_b:
        norm_b = [_normalize_for_compare(_transliterate_orig_to_latin(t)[0]) for t in raw_b]
    else:
        norm_b = [_normalize_for_compare(t) for t in raw_b]

    valid_a = [(i, s) for i, s in enumerate(norm_a) if s]
    valid_b = [(j, s) for j, s in enumerate(norm_b) if s]
    if not valid_a or not valid_b:
        return 0.0, 0.0, []

    na, nb = len(valid_a), len(valid_b)
    line_count_ratio = min(na, nb) / max(na, nb)

    joined_a = "".join(s for _, s in valid_a)
    joined_b = "".join(s for _, s in valid_b)
    global_ratio = SequenceMatcher(None, joined_a, joined_b).ratio()

    # 双向行覆盖率（防止副歌多重复 1~2 遍的加长版靠单向覆盖蒙混过关）
    def _one_way_cov(src: list[tuple[int, str]], dst: list[tuple[int, str]]) -> float:
        hits = 0
        for _, sa in src:
            best = 0.0
            for _, sb in dst:
                if sa == sb:
                    best = 1.0
                    break
                r = SequenceMatcher(None, sa, sb).ratio()
                if r > best:
                    best = r
            if best >= 0.62:
                hits += 1
        return hits / len(src)

    cov_ab = _one_way_cov(valid_a, valid_b)
    cov_ba = _one_way_cov(valid_b, valid_a)
    bi_cov = min(cov_ab, cov_ba)

    # 顺序行配对（用于后续逐行时间轴漂移校验）
    matched_pairs: list[tuple[int, int]] = []
    b_cursor = 0
    for idx_a, sa in valid_a:
        best_j = -1
        best_sim = 0.0
        search_end = min(len(valid_b), b_cursor + 6)
        for pos_b in range(b_cursor, search_end):
            idx_b, sb = valid_b[pos_b]
            sim = 1.0 if sa == sb else SequenceMatcher(None, sa, sb).ratio()
            if sim > best_sim:
                best_sim = sim
                best_j = pos_b
        if best_j >= 0 and best_sim >= 0.55:
            matched_pairs.append((idx_a, valid_b[best_j][0]))
            b_cursor = best_j + 1

    content_score = 0.45 * global_ratio + 0.40 * bi_cov + 0.15 * line_count_ratio
    return content_score, line_count_ratio, matched_pairs


def _check_timing_alignment(
    body_a: Sequence[LyricsLine],
    body_b: Sequence[LyricsLine],
    matched_pairs: Sequence[tuple[int, int]],
) -> tuple[float, int | None, int | None, int | None, int | None, str]:
    """严格检查两条轨道的时间轴一致性（前奏差、逐行中位/P90 漂移、尾句差）."""
    first_a, last_a = _extract_timing_stats(body_a)
    first_b, last_b = _extract_timing_stats(body_b)

    if first_a is not None and first_b is None:
        return 0.0, None, None, None, None, "候选歌词缺少时间戳，无法校验版本时间轴"
    if first_a is None or first_b is None or last_a is None or last_b is None:
        return 1.0, None, None, None, None, ""

    first_diff = abs(first_a - first_b)
    last_start_diff = abs(last_a - last_b)

    # 逐行配对时间差：若缺乏文本配对（如无离线转写的日韩跨轨），按相同索引抽样比对
    pairs = list(matched_pairs)
    if not pairs and len(body_a) == len(body_b):
        pairs = [(i, i) for i in range(len(body_a))]

    line_diffs: list[int] = []
    for ia, ib in pairs:
        sa = _line_start(body_a[ia])
        sb = _line_start(body_b[ib])
        if sa is not None and sb is not None:
            line_diffs.append(abs(sa - sb))

    median_diff: int | None = int(round(statistics.median(line_diffs))) if line_diffs else first_diff
    if line_diffs:
        sorted_d = sorted(line_diffs)
        p90_idx = min(len(sorted_d) - 1, int(round(0.9 * (len(sorted_d) - 1))))
        p90_diff: int | None = sorted_d[p90_idx]
    else:
        p90_diff = max(first_diff, last_start_diff)

    # 严格一票否决规则（针对不同前奏长度、不同间奏、不同旋律循环次数）
    reject_reason = ""
    if first_diff > 3500:
        reject_reason = f"前奏/首句时间偏差过大 ({first_diff}ms)"
    elif median_diff is not None and median_diff > 2500:
        reject_reason = f"整体时间轴偏移过大 (中位 {median_diff}ms)"
    elif p90_diff is not None and p90_diff > 4500:
        reject_reason = f"后半段存在明显时间轴漂移或循环次数差异 (P90 {p90_diff}ms)"
    elif last_start_diff > 5000:
        reject_reason = f"尾句时间偏差过大 ({last_start_diff}ms)"

    first_score = 1.0 if first_diff <= 1000 else max(0.0, 1.0 - (first_diff - 1000) / 3500.0)
    med_score = 1.0 if (median_diff or 0) <= 800 else max(0.0, 1.0 - ((median_diff or 0) - 800) / 2500.0)
    p90_score = 1.0 if (p90_diff or 0) <= 1500 else max(0.0, 1.0 - ((p90_diff or 0) - 1500) / 4000.0)
    end_score = 1.0 if last_start_diff <= 1800 else max(0.0, 1.0 - (last_start_diff - 1800) / 4500.0)
    range_score = 0.30 * first_score + 0.30 * med_score + 0.25 * p90_score + 0.15 * end_score

    return range_score, first_diff, median_diff, p90_diff, last_start_diff, reject_reason


def verify_lyrics_match(
    embedded: Lyrics,
    candidate: Lyrics,
    threshold: float = 0.60,
    custom_credit_patterns: Sequence[str] | None = None,
) -> VerificationResult:
    """严格比较音频原有内嵌歌词与候选爬取歌词，判断是否对应同一版本.

    - 仅在 orig / roma（及跨轨离线转写）上评估，绝不把翻译 ts 混入内容匹配度；
    - 严查总时长、前奏首句时间差、逐行中位/P90 漂移、尾句时间差及行数循环比例，
      任何一项对不上直接拒绝，宁可不用也不错配。
    """
    cand_is_verbatim = is_lyrics_verbatim(candidate)

    emb_orig = get_body_lyric_lines(embedded.get("orig") or [], custom_patterns=custom_credit_patterns) if embedded.get("orig") else []
    cand_orig = get_body_lyric_lines(candidate.get("orig") or [], custom_patterns=custom_credit_patterns) if candidate.get("orig") else []
    emb_roma = get_body_lyric_lines(embedded.get("roma") or [], custom_patterns=custom_credit_patterns) if embedded.get("roma") else []
    cand_roma = get_body_lyric_lines(candidate.get("roma") or [], custom_patterns=custom_credit_patterns) if candidate.get("roma") else []

    # 0. 总时长一致性硬检验（防同一首歌 Radio Edit / Live / Extended 加长版）
    emb_dur = embedded.info.songinfo.duration
    cand_dur = candidate.info.songinfo.duration
    dur_diff: int | None = abs(emb_dur - cand_dur) if (emb_dur and cand_dur) else None
    if dur_diff is not None and dur_diff > 5000:
        return VerificationResult(
            is_match=False,
            total_score=0.0,
            content_score=0.0,
            first_ts_diff_ms=None,
            range_score=0.0,
            is_verbatim=cand_is_verbatim,
            reason=f"歌曲时长差异过大 ({dur_diff}ms)",
            duration_diff_ms=dur_diff,
        )

    orig_score: float | None = None
    roma_score: float | None = None
    cross_score: float | None = None

    primary_a: list[LyricsLine] = []
    primary_b: list[LyricsLine] = []
    best_pairs: list[tuple[int, int]] = []
    best_line_ratio = 0.0
    matched_pair_name = "none"

    # 1. 分轨比对（完全排除翻译 ts）
    if emb_orig and cand_orig:
        orig_score, ratio_o, pairs_o = _compare_text_tracks(emb_orig, cand_orig)
        primary_a, primary_b = emb_orig, cand_orig
        best_pairs, best_line_ratio = pairs_o, ratio_o
        matched_pair_name = "orig-orig"

    if emb_roma and cand_roma:
        roma_score, ratio_r, pairs_r = _compare_text_tracks(emb_roma, cand_roma)
        if orig_score is None:
            primary_a, primary_b = emb_roma, cand_roma
            best_pairs, best_line_ratio = pairs_r, ratio_r
            matched_pair_name = "roma-roma"

    # 2. 若双方无共同的 orig 或 roma，但一侧仅有 roma、另一侧仅有 orig -> 跨轨离线转写/时间对齐评估
    if orig_score is None and roma_score is None:
        if emb_roma and cand_orig:
            sample_cand = " ".join("".join(w.text for w in ln.words) for ln in cand_orig[:4])
            _, can_trans = _transliterate_orig_to_latin(sample_cand)
            if can_trans:
                cross_score, best_line_ratio, best_pairs = _compare_text_tracks(emb_roma, cand_orig, transliterate_b=True)
            else:
                # 日/韩等无法直接离线转写但有完整时间轴时，先按行数与时间结构严格校验
                best_line_ratio = min(len(emb_roma), len(cand_orig)) / max(len(emb_roma), len(cand_orig))
                cross_score = best_line_ratio * 0.80 if best_line_ratio >= 0.85 else 0.0
            primary_a, primary_b = emb_roma, cand_orig
            matched_pair_name = "roma-orig"
        elif emb_orig and cand_roma:
            sample_emb = " ".join("".join(w.text for w in ln.words) for ln in emb_orig[:4])
            _, can_trans = _transliterate_orig_to_latin(sample_emb)
            if can_trans:
                cross_score, best_line_ratio, best_pairs = _compare_text_tracks(emb_orig, cand_roma, transliterate_a=True)
            else:
                best_line_ratio = min(len(emb_orig), len(cand_roma)) / max(len(emb_orig), len(cand_roma))
                cross_score = best_line_ratio * 0.80 if best_line_ratio >= 0.85 else 0.0
            primary_a, primary_b = emb_orig, cand_roma
            matched_pair_name = "orig-roma"

    if not primary_a or not primary_b:
        return VerificationResult(
            is_match=False,
            total_score=0.0,
            content_score=0.0,
            first_ts_diff_ms=None,
            range_score=0.0,
            is_verbatim=cand_is_verbatim,
            reason="无可比对的原文或注音轨道",
            duration_diff_ms=dur_diff,
        )

    # 3. 确定最终内容分（仅基于 orig / roma / 跨轨转写，不含 ts）
    if orig_score is not None and roma_score is not None:
        content_score = 0.70 * orig_score + 0.30 * roma_score
    elif orig_score is not None:
        content_score = orig_score
    elif roma_score is not None:
        content_score = roma_score
    else:
        content_score = cross_score or 0.0

    # 4. 严格时间轴校验（前奏、中位/P90 漂移、尾句）
    range_score, first_diff, median_diff, p90_diff, end_diff, timing_reject = _check_timing_alignment(
        primary_a,
        primary_b,
        best_pairs,
    )

    has_timing = first_diff is not None
    total_score = (0.55 * content_score + 0.45 * range_score) if (has_timing or timing_reject) else content_score

    # 5. 一票否决门限检查（对不上就绝不采用）
    reason = "版本匹配"
    is_match = total_score >= threshold

    # 跨轨无离线转写时必须具备严格对齐的时间轴，绝不允许无时间戳瞎猜匹配
    if matched_pair_name in ("roma-orig", "orig-roma") and not has_timing and (cross_score or 0.0) < 0.65:
        is_match = False
        reason = "跨轨缺少时间轴与转写依据"
    elif content_score < 0.48:
        is_match = False
        reason = "歌词正文差异过大"
    elif max(len(primary_a), len(primary_b)) >= 4 and best_line_ratio < 0.78:
        is_match = False
        reason = "行数或旋律循环段落不一致"
    elif timing_reject:
        is_match = False
        reason = timing_reject
    elif not is_match:
        reason = "综合匹配度低于阈值"

    return VerificationResult(
        is_match=is_match,
        total_score=round(total_score, 4),
        content_score=round(content_score, 4),
        first_ts_diff_ms=first_diff,
        range_score=round(range_score, 4),
        is_verbatim=cand_is_verbatim,
        reason=reason,
        orig_score=round(orig_score, 4) if orig_score is not None else None,
        roma_score=round(roma_score, 4) if roma_score is not None else None,
        cross_phonetic_score=round(cross_score, 4) if cross_score is not None else None,
        matched_track_pair=matched_pair_name,
        median_line_diff_ms=median_diff,
        p90_line_diff_ms=p90_diff,
        end_ts_diff_ms=end_diff,
        line_count_ratio=round(best_line_ratio, 4),
        duration_diff_ms=dur_diff,
    )


def _score_metadata(local_info: SongInfo, result: SongInfo, keyword: str, is_filename_kw: bool) -> float:
    # 严格时长过滤：相差超过 5 秒直接判为不同时长版本（不采用）
    if local_info.duration and result.duration and abs(local_info.duration - result.duration) > 5000:
        return 0.0

    if not is_filename_kw and local_info.title:
        title_score = calculate_title_score(local_info.title or "", result.title or "")
        album_score = (
            max(text_difference(local_info.album.lower(), result.album.lower()) * 100, 0.0)
            if local_info.album and result.album
            else None
        )
        artist_score = (
            calculate_artist_score(str(local_info.artist), str(result.artist))
            if local_info.artist and result.artist
            else None
        )

        if artist_score is not None:
            if album_score is not None:
                score = max(
                    title_score * 0.5 + artist_score * 0.5,
                    title_score * 0.5 + artist_score * 0.35 + album_score * 0.15,
                )
            else:
                score = title_score * 0.5 + artist_score * 0.5
        elif album_score is not None:
            score = max(title_score * 0.7 + album_score * 0.3, title_score * 0.8)
        else:
            score = title_score

        if title_score < 30:
            score = max(0.0, score - 35.0)
    else:
        score = max(
            text_difference(keyword, result.title or "") * 100,
            text_difference(keyword, f"{result.artist!s} - {result.title}") * 100,
            text_difference(keyword, f"{result.title} - {result.artist!s}") * 100,
        )

    if local_info.duration and result.duration:
        diff = abs(local_info.duration - result.duration)
        if diff > 3000:
            score = max(0.0, score - 15.0)

    return score


def fetch_and_verify_candidates(
    song_info: SongInfo,
    *,
    embedded_lyrics: Lyrics | None = None,
    sources: Sequence[Source] = (Source.QM, Source.KG, Source.NE, Source.LRCLIB),
    max_per_source: int = 3,
    min_meta_score: float = 45.0,
    verify_threshold: float = 0.60,
    custom_credit_patterns: Sequence[str] | None = None,
) -> list[CandidateMatch]:
    """跨多个歌词源并发拉取多个候选版本，并在存在内嵌歌词时逐个分轨校验匹配度."""
    is_filename_kw = False
    if song_info.title and song_info.title.strip():
        primary_kw = song_info.artist_title() if song_info.artist else song_info.title
        fallback_kw = song_info.title if song_info.artist else None
    elif song_info.path:
        primary_kw = song_info.path.stem
        fallback_kw = None
        is_filename_kw = True
    else:
        return []

    def _search_source(src: Source) -> list[tuple[float, SongInfo]]:
        scored: list[tuple[float, SongInfo]] = []
        try:
            results = search(src, primary_kw, SearchType.SONG)
        except Exception as e:
            logger.debug("搜索源 %s 失败 (%s): %s", src.name, primary_kw, e)
            results = []

        for item in results:
            sc = _score_metadata(song_info, item, primary_kw, is_filename_kw)
            if sc >= min_meta_score:
                scored.append((sc, item))

        if not scored and fallback_kw:
            try:
                results = search(src, fallback_kw, SearchType.SONG)
                for item in results:
                    sc = _score_metadata(song_info, item, fallback_kw, False)
                    if sc >= min_meta_score:
                        scored.append((sc, item))
            except Exception as e:
                logger.debug("回退搜索源 %s 失败 (%s): %s", src.name, fallback_kw, e)

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:max_per_source]

    scored_songs: list[tuple[float, SongInfo]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(len(sources), 4))) as pool:
        futs = [pool.submit(_search_source, src) for src in sources]
        for fut in as_completed(futs):
            try:
                scored_songs.extend(fut.result())
            except Exception:
                continue

    if not scored_songs:
        return []

    candidates: list[CandidateMatch] = []
    has_embedded_vocal = bool(embedded_lyrics and (embedded_lyrics.get("orig") or embedded_lyrics.get("roma")))

    def _fetch_one(meta_score: float, cand_info: SongInfo) -> CandidateMatch | None:
        try:
            lyr = get_lyrics(cand_info)
        except (LyricsNotFoundError, Exception):
            return None

        cand = CandidateMatch(
            song_info=cand_info,
            lyrics=lyr,
            meta_score=meta_score,
        )
        return score_and_tag_candidate(
            cand,
            embedded_lyrics=embedded_lyrics if has_embedded_vocal else None,
            verify_threshold=verify_threshold,
            custom_credit_patterns=custom_credit_patterns,
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_fetch_one, sc, info) for sc, info in scored_songs]
        for fut in as_completed(futs):
            try:
                res = fut.result()
                if res is not None:
                    candidates.append(res)
            except Exception:
                continue

    return rank_candidates(candidates)
