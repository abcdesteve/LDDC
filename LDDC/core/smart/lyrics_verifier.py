"""内嵌歌词与多源爬取候选歌词的版本一致性校验器."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

from LDDC.common.exceptions import LyricsNotFoundError
from LDDC.common.logger import logger
from LDDC.common.models import Lyrics, LyricsData, LyricsLine, LyricsType, LyricsWord, SearchType, SongInfo, Source
from LDDC.core.algorithm import calculate_artist_score, calculate_title_score, text_difference
from LDDC.core.api.lyrics import get_lyrics, search
from LDDC.core.parser.lrc import lrc2mdata
from LDDC.core.parser.utils import judge_lyrics_type
from LDDC.core.processor.cleaner import get_body_lyric_lines
from LDDC.core.processor.converter_zh import ZhConvertMode, convert_zh_text

if TYPE_CHECKING:
    from collections.abc import Sequence


_PUNCT_SPACE_RE = re.compile(r"[\s\W_]+", re.UNICODE)


@dataclass(slots=True)
class VerificationResult:
    """单条候选歌词与原内嵌歌词的一致性评估结果."""

    is_match: bool
    total_score: float
    content_score: float
    first_ts_diff_ms: int | None
    range_score: float
    is_verbatim: bool
    reason: str = ""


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
    """将音频内嵌歌词文本（普通 LRC / 增强型 LRC / 纯文本）解析为 Lyrics 对象."""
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
        if "orig" not in lyrics:
            lyrics["orig"] = LyricsData([])
            lyrics.types["orig"] = LyricsType.PlainText
        return lyrics

    # 纯文本歌词（无时间戳）
    lines = LyricsData(
        [
            LyricsLine(None, None, [LyricsWord(None, None, line.strip())])
            for line in raw_text.splitlines()
            if line.strip()
        ],
    )
    lyrics["orig"] = lines
    lyrics.types["orig"] = LyricsType.PlainText
    return lyrics


def _normalize_for_compare(text: str) -> str:
    simplified = convert_zh_text(text, ZhConvertMode.TO_SIMPLIFIED)
    return _PUNCT_SPACE_RE.sub("", simplified).lower()


def _extract_timing_stats(lines: Sequence[LyricsLine]) -> tuple[int | None, int | None]:
    starts: list[int] = []
    ends: list[int] = []
    for line in lines:
        s = line.words[0].start if line.words and line.words[0].start is not None else line.start
        e = line.words[-1].end if line.words and line.words[-1].end is not None else (line.end or s)
        if s is not None:
            starts.append(s)
        if e is not None:
            ends.append(e)
    if not starts:
        return None, None
    return min(starts), max(ends) if ends else max(starts)


def verify_lyrics_match(
    embedded: Lyrics,
    candidate: Lyrics,
    threshold: float = 0.55,
    custom_credit_patterns: Sequence[str] | None = None,
) -> VerificationResult:
    """比较音频原有内嵌歌词与候选爬取歌词，判断是否对应同一版本.

    比较维度：
    1. 歌词正文内容相似度（全篇序列相似度 + 行级覆盖率，自动简繁归一、去标点）
    2. 首句正文歌词出现时间差
    3. 歌词整体时间戳跨度与起止范围一致性
    """
    emb_orig = embedded.get("orig") or []
    cand_orig = candidate.get("orig") or []
    is_verbatim = candidate.types.get("orig") == LyricsType.VERBATIM

    if not emb_orig or not cand_orig:
        return VerificationResult(
            is_match=False,
            total_score=0.0,
            content_score=0.0,
            first_ts_diff_ms=None,
            range_score=0.0,
            is_verbatim=is_verbatim,
            reason="歌词正文为空",
        )

    emb_body = get_body_lyric_lines(emb_orig, custom_patterns=custom_credit_patterns)
    cand_body = get_body_lyric_lines(cand_orig, custom_patterns=custom_credit_patterns)

    emb_norm_lines = [_normalize_for_compare("".join(w.text for w in line.words)) for line in emb_body]
    cand_norm_lines = [_normalize_for_compare("".join(w.text for w in line.words)) for line in cand_body]
    emb_norm_lines = [s for s in emb_norm_lines if s]
    cand_norm_lines = [s for s in cand_norm_lines if s]

    if not emb_norm_lines or not cand_norm_lines:
        return VerificationResult(
            is_match=False,
            total_score=0.0,
            content_score=0.0,
            first_ts_diff_ms=None,
            range_score=0.0,
            is_verbatim=is_verbatim,
            reason="有效正文不足",
        )

    # 1. 内容相似度：全篇序列相似度 + 行级匹配覆盖率
    emb_joined = "".join(emb_norm_lines)
    cand_joined = "".join(cand_norm_lines)
    global_ratio = SequenceMatcher(None, emb_joined, cand_joined).ratio()

    matched_lines = 0
    for e_line in emb_norm_lines:
        best_line_sim = 0.0
        for c_line in cand_norm_lines:
            if e_line == c_line:
                best_line_sim = 1.0
                break
            sim = SequenceMatcher(None, e_line, c_line).ratio()
            if sim > best_line_sim:
                best_line_sim = sim
        if best_line_sim >= 0.65:
            matched_lines += 1
    line_coverage = matched_lines / len(emb_norm_lines)
    content_score = 0.55 * global_ratio + 0.45 * line_coverage

    # 2. 首句正文出现时间 & 整体时间戳范围
    emb_first, emb_last = _extract_timing_stats(emb_body)
    cand_first, cand_last = _extract_timing_stats(cand_body)

    first_ts_diff_ms: int | None = None
    first_ts_score = 1.0
    range_score = 1.0

    if emb_first is not None and cand_first is not None:
        first_ts_diff_ms = abs(emb_first - cand_first)
        if first_ts_diff_ms <= 1500:
            first_ts_score = 1.0
        elif first_ts_diff_ms >= 15000:
            first_ts_score = 0.0
        else:
            first_ts_score = max(0.0, 1.0 - (first_ts_diff_ms - 1500) / 13500.0)

        emb_span = max((emb_last or emb_first) - emb_first, 1)
        cand_span = max((cand_last or cand_first) - cand_first, 1)
        span_diff = abs(emb_span - cand_span)
        span_ratio_score = max(0.0, 1.0 - span_diff / max(emb_span, cand_span, 10000))

        end_diff = abs((emb_last or emb_first) - (cand_last or cand_first))
        end_score = 1.0 if end_diff <= 3000 else max(0.0, 1.0 - (end_diff - 3000) / 20000.0)
        range_score = 0.5 * span_ratio_score + 0.5 * end_score

        total_score = 0.55 * content_score + 0.25 * first_ts_score + 0.20 * range_score
    else:
        # 原内嵌歌词为无时间戳纯文本，主要依赖内容一致性
        total_score = content_score

    # 严格防误匹配门限
    reason = "版本匹配"
    is_match = total_score >= threshold
    if content_score < 0.35:
        is_match = False
        reason = "歌词内容差异过大"
    elif first_ts_diff_ms is not None and first_ts_diff_ms > 15000:
        is_match = False
        reason = "首句时间偏差过大"
    elif not is_match:
        reason = "综合匹配度低于阈值"

    return VerificationResult(
        is_match=is_match,
        total_score=round(total_score, 4),
        content_score=round(content_score, 4),
        first_ts_diff_ms=first_ts_diff_ms,
        range_score=round(range_score, 4),
        is_verbatim=is_verbatim,
        reason=reason,
    )


def _score_metadata(local_info: SongInfo, result: SongInfo, keyword: str, is_filename_kw: bool) -> float:
    if local_info.duration and result.duration and abs(local_info.duration - result.duration) > 8000:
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

    # 时长越接近加分
    if local_info.duration and result.duration:
        diff = abs(local_info.duration - result.duration)
        if diff > 4000:
            score = max(0.0, score - 15.0)

    return score


def fetch_and_verify_candidates(
    song_info: SongInfo,
    *,
    embedded_lyrics: Lyrics | None = None,
    sources: Sequence[Source] = (Source.QM, Source.KG, Source.NE, Source.LRCLIB),
    max_per_source: int = 3,
    min_meta_score: float = 45.0,
    verify_threshold: float = 0.55,
    custom_credit_patterns: Sequence[str] | None = None,
) -> list[CandidateMatch]:
    """跨多个歌词源并发拉取多个候选版本，并在存在内嵌歌词时逐个校验匹配度."""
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

    # 并发拉取候选歌词
    candidates: list[CandidateMatch] = []

    def _fetch_one(meta_score: float, cand_info: SongInfo) -> CandidateMatch | None:
        try:
            lyr = get_lyrics(cand_info)
        except (LyricsNotFoundError, Exception):
            return None

        ver: VerificationResult | None = None
        is_verbatim = lyr.types.get("orig") == LyricsType.VERBATIM
        has_ts = "ts" in lyr and bool(lyr["ts"])
        has_roma = "roma" in lyr and bool(lyr["roma"])

        tags: list[str] = [cand_info.source.name]
        if is_verbatim:
            tags.append("逐字")
        if has_ts:
            tags.append("翻译")
        if has_roma:
            tags.append("注音")

        if embedded_lyrics is not None and embedded_lyrics.get("orig"):
            ver = verify_lyrics_match(
                embedded_lyrics,
                lyr,
                threshold=verify_threshold,
                custom_credit_patterns=custom_credit_patterns,
            )
            # 最终排序分：版本匹配分主导，逐字歌词给予优先加成
            bonus = 0.08 if is_verbatim else 0.0
            final_score = ver.total_score + bonus + (meta_score / 1000.0)
        else:
            bonus = (12.0 if is_verbatim else 0.0) + (4.0 if has_ts else 0.0) + (2.0 if has_roma else 0.0)
            final_score = (meta_score + bonus) / 100.0

        return CandidateMatch(
            song_info=cand_info,
            lyrics=lyr,
            meta_score=meta_score,
            verification=ver,
            final_score=final_score,
            tags_summary=tags,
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

    # 优先将通过校验的逐字版本排在最前
    candidates.sort(
        key=lambda c: (
            bool(c.verification.is_match) if c.verification else True,
            c.lyrics.types.get("orig") == LyricsType.VERBATIM,
            c.final_score,
        ),
        reverse=True,
    )
    return candidates
