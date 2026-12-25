"""智能匹配分步调试引擎：将完整匹配/对齐管线拆分为 7 个可独立触发并查看中间结果的步骤."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from LDDC.common.exceptions import LyricsNotFoundError
from LDDC.common.logger import logger
from LDDC.common.models import Lyrics, LyricsLine, LyricsType, SearchType, SongInfo, Source
from LDDC.common.time import ms2formattime
from LDDC.core.api.lyrics import get_lyrics, search
from LDDC.core.processor import (
    CreditCleanMode,
    DetectedLanguage,
    ProcessOptions,
    TrackScript,
    classify_track_script,
    detect_lyrics_language,
    process_and_format_lyrics,
)
from LDDC.core.smart.asr_engines import (
    ASREngineError,
    ASREngineType,
    ASRResult,
    create_asr_engine,
    transcribe_audio_with_fallback,
)
from LDDC.core.smart.audio_analyzer import AudioAnalysis, analyze_audio_loudness
from LDDC.core.smart.lyrics_merger import MergeReport, merge_lyrics_union
from LDDC.core.smart.lyrics_verifier import (
    CandidateMatch,
    _score_metadata,
    parse_embedded_lyrics,
    verify_lyrics_match,
)
from LDDC.core.smart.pipeline import PipelineConfig
from LDDC.core.song_info import get_audio_file_infos, inspect_embedded_lyrics

if TYPE_CHECKING:
    from collections.abc import Sequence


class DebugStepId(Enum):
    """智能匹配开发调试的 7 个独立步骤."""

    LOAD_EMBEDDED = "load_embedded"
    CLOUD_SEARCH = "cloud_search"
    VERIFY_MATCH = "verify_match"
    AUDIO_LOUDNESS = "audio_loudness"
    RUN_ASR = "run_asr"
    MERGE_ALIGN = "merge_align"
    POST_PROCESS = "post_process"


STEP_ORDER: tuple[DebugStepId, ...] = (
    DebugStepId.LOAD_EMBEDDED,
    DebugStepId.CLOUD_SEARCH,
    DebugStepId.VERIFY_MATCH,
    DebugStepId.AUDIO_LOUDNESS,
    DebugStepId.RUN_ASR,
    DebugStepId.MERGE_ALIGN,
    DebugStepId.POST_PROCESS,
)

STEP_TITLES: dict[DebugStepId, str] = {
    DebugStepId.LOAD_EMBEDDED: "1. 读取音频与内嵌歌词",
    DebugStepId.CLOUD_SEARCH: "2. 云端搜索与候选抓取",
    DebugStepId.VERIFY_MATCH: "3. 严格版本校验",
    DebugStepId.AUDIO_LOUDNESS: "4. 音频响度与静音分析",
    DebugStepId.RUN_ASR: "5. 语音识别 (ASR)",
    DebugStepId.MERGE_ALIGN: "6. 逐字对齐与并集合并",
    DebugStepId.POST_PROCESS: "7. 后处理与增强 LRC 输出",
}

STEP_DESCRIPTIONS: dict[DebugStepId, str] = {
    DebugStepId.LOAD_EMBEDDED: "读取音频标签、内嵌原歌词与轨道/罗马音分类",
    DebugStepId.CLOUD_SEARCH: "按配置音源搜索歌曲，打分过滤并拉取候选歌词",
    DebugStepId.VERIFY_MATCH: "逐一校验候选歌词与内嵌歌词的版本与时间轴一致性",
    DebugStepId.AUDIO_LOUDNESS: "提取音频 RMS 响度包络、有声片段与静音间隔",
    DebugStepId.RUN_ASR: "调用云端/本地 ASR 引擎识别带时间戳的人声词流",
    DebugStepId.MERGE_ALIGN: "合并原歌词与选定候选轨道并执行逐字时间对齐",
    DebugStepId.POST_PROCESS: "执行头尾版权清理、繁简转换与单时间戳增强 LRC 格式化",
}


@dataclass(slots=True)
class RawSearchHit:
    """云端搜索原始命中项及元数据打分."""

    source: Source
    keyword_used: str
    song_info: SongInfo
    meta_score: float
    accepted: bool
    reject_reason: str = ""


@dataclass(slots=True)
class StepExecutionResult:
    """单个调试步骤的执行结果与可读诊断报告."""

    step: DebugStepId
    success: bool
    elapsed_ms: int
    summary: str
    detail_text: str
    error: str = ""


@dataclass
class SmartDebugSession:
    """保存跨 7 个步骤的全部中间产物，支持任意步骤单独触发与重复调试."""

    audio_path: Path | None = None
    song_info: SongInfo | None = None
    embedded_raw: str | None = None
    embedded_type: LyricsType | None = None
    embedded_lyrics: Lyrics | None = None
    embedded_track_scripts: dict[str, TrackScript] = field(default_factory=dict)

    search_keywords: list[str] = field(default_factory=list)
    search_errors: list[str] = field(default_factory=list)
    raw_search_hits: list[RawSearchHit] = field(default_factory=list)
    candidates: list[CandidateMatch] = field(default_factory=list)
    selected_candidate_index: int = -1

    audio_analysis: AudioAnalysis | None = None
    asr_result: ASRResult | None = None
    asr_error: str = ""

    merged_lyrics: Lyrics | None = None
    merge_report: MergeReport | None = None

    final_lrc_text: str = ""
    final_lyrics: Lyrics | None = None
    detected_language: DetectedLanguage | None = None

    step_results: dict[DebugStepId, StepExecutionResult] = field(default_factory=dict)

    def reset(self, audio_path: Path | None = None) -> None:
        """清空所有中间状态，可选绑定新的音频文件路径."""
        self.audio_path = audio_path
        self.song_info = None
        self.embedded_raw = None
        self.embedded_type = None
        self.embedded_lyrics = None
        self.embedded_track_scripts.clear()
        self.search_keywords.clear()
        self.search_errors.clear()
        self.raw_search_hits.clear()
        self.candidates.clear()
        self.selected_candidate_index = -1
        self.audio_analysis = None
        self.asr_result = None
        self.asr_error = ""
        self.merged_lyrics = None
        self.merge_report = None
        self.final_lrc_text = ""
        self.final_lyrics = None
        self.detected_language = None
        self.step_results.clear()

    def set_selected_candidate(self, index: int) -> None:
        """手动指定用于步骤 6 合并的候选版本索引（-1 表示不使用云端候选）."""
        if -1 <= index < len(self.candidates):
            self.selected_candidate_index = index

    def get_selected_candidate(self) -> CandidateMatch | None:
        if 0 <= self.selected_candidate_index < len(self.candidates):
            return self.candidates[self.selected_candidate_index]
        return None

    def get_best_preview_lrc(self) -> tuple[str, str]:
        """返回当前最适合在播放器中预览的 LRC 文本及来源说明."""
        if self.final_lrc_text.strip():
            return self.final_lrc_text, "步骤 7 最终增强 LRC"
        if self.merged_lyrics is not None:
            lrc, _, _ = process_and_format_lyrics(
                self.merged_lyrics,
                ProcessOptions(credit_clean_mode=CreditCleanMode.NONE),
            )
            if lrc.strip():
                return lrc, "步骤 6 合并对齐产物"
        cand = self.get_selected_candidate()
        if cand is not None:
            lrc, _, _ = process_and_format_lyrics(
                cand.lyrics,
                ProcessOptions(credit_clean_mode=CreditCleanMode.NONE),
            )
            if lrc.strip():
                return lrc, f"候选 [{cand.song_info.source.name}] {cand.song_info.title or ''}"
        if self.embedded_raw and self.embedded_raw.strip():
            return self.embedded_raw, "步骤 1 原音频内嵌歌词"
        return "", ""


def _fmt_ms(ms: int | None) -> str:
    if ms is None:
        return "--:--.--"
    return ms2formattime(max(0, int(ms)))


def _format_lyrics_snippet(lyrics: Lyrics | None, max_lines: int = 12) -> str:
    if not lyrics:
        return "(无)"
    blocks: list[str] = []
    for key in ("orig", "ts", "roma"):
        data = lyrics.get(key)
        if not data:
            continue
        ltype = lyrics.types.get(key, LyricsType.LINEBYLINE).name
        blocks.append(f"  [{key}] ({ltype}, {len(data)} 行)")
        for idx, line in enumerate(data[:max_lines]):
            txt = "".join(w.text for w in line.words)
            ts = _fmt_ms(line.start)
            extra = f" ({len(line.words)} 词)" if len(line.words) > 1 else ""
            blocks.append(f"    {idx + 1:02d}. [{ts}] {txt}{extra}")
        if len(data) > max_lines:
            blocks.append(f"    ... 其余 {len(data) - max_lines} 行已省略")
    return "\n".join(blocks) if blocks else "(无轨道内容)"


def _format_line_preview(line: LyricsLine) -> str:
    if len(line.words) <= 1:
        return f"[{_fmt_ms(line.start)}] {''.join(w.text for w in line.words)}"
    parts = [f"[{_fmt_ms(line.start)}]"]
    for w in line.words:
        parts.append(f"<{_fmt_ms(w.start)}>{w.text}")
    if line.words[-1].end is not None:
        parts.append(f"<{_fmt_ms(line.words[-1].end)}>")
    return "".join(parts)


def run_step_load_embedded(session: SmartDebugSession, audio_path: Path | None = None) -> StepExecutionResult:
    """步骤 1：读取音频文件元数据与内嵌歌词，并分类轨道脚本."""
    t0 = time.perf_counter()
    target = audio_path or session.audio_path
    if target is None or not target.is_file():
        res = StepExecutionResult(
            step=DebugStepId.LOAD_EMBEDDED,
            success=False,
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
            summary="未选择有效音频文件",
            detail_text="请先选择或拖入本地音频文件。",
            error="未选择有效音频文件",
        )
        session.step_results[DebugStepId.LOAD_EMBEDDED] = res
        return res

    if session.audio_path != target:
        session.reset(target)
    else:
        session.audio_path = target

    try:
        songs = get_audio_file_infos(target)
        song_info = songs[0] if songs else SongInfo(Source.Local, title=target.stem, path=target)
        if song_info.path is None:
            song_info.path = target
        emb_raw, emb_type = inspect_embedded_lyrics(target)
        emb_lyrics = parse_embedded_lyrics(emb_raw, song_info) if emb_raw else None

        scripts: dict[str, TrackScript] = {}
        if emb_lyrics:
            for key in ("orig", "ts", "roma"):
                if emb_lyrics.get(key):
                    scripts[key] = classify_track_script(emb_lyrics[key])

        session.song_info = song_info
        session.embedded_raw = emb_raw
        session.embedded_type = emb_type
        session.embedded_lyrics = emb_lyrics
        session.embedded_track_scripts = scripts

        emb_lang = detect_lyrics_language(emb_lyrics) if emb_lyrics else None
        tracks_str = ", ".join(
            f"{k}({emb_lyrics.types.get(k, LyricsType.LINEBYLINE).name}/{scripts.get(k, TrackScript.EMPTY).value})"
            for k in ("orig", "ts", "roma")
            if emb_lyrics and emb_lyrics.get(k)
        )
        emb_type_name = emb_type.name if emb_type else "未知"
        emb_summary = "无内嵌歌词" if not emb_lyrics else f"内嵌 {emb_type_name} ({tracks_str})"
        summary = f"{song_info.title or target.stem} | {emb_summary}"

        lines = [
            f"文件: {target}",
            f"标题: {song_info.title or '(空)'}",
            f"歌手: {song_info.str_artist or '(空)'}",
            f"专辑: {song_info.album or '(空)'}",
            f"时长: {song_info.format_duration or '未知'} ({song_info.duration} ms)",
            f"内嵌歌词类型: {emb_type.name if emb_type else '无'}",
            f"检测语种: {emb_lang.value if emb_lang else '未知'}",
            f"解析轨道: {tracks_str or '无'}",
            "",
            "--- 解析后轨道预览 ---",
            _format_lyrics_snippet(emb_lyrics, max_lines=15),
        ]
        res = StepExecutionResult(
            step=DebugStepId.LOAD_EMBEDDED,
            success=True,
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
            summary=summary,
            detail_text="\n".join(lines),
        )
    except Exception as exc:
        logger.exception("步骤 1 读取音频失败")
        res = StepExecutionResult(
            step=DebugStepId.LOAD_EMBEDDED,
            success=False,
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
            summary=f"读取失败: {exc}",
            detail_text=f"异常详情:\n{exc}",
            error=str(exc),
        )

    session.step_results[DebugStepId.LOAD_EMBEDDED] = res
    return res


def run_step_cloud_search(
    session: SmartDebugSession,
    config: PipelineConfig,
    *,
    max_per_source: int = 3,
    min_meta_score: float = 45.0,
) -> StepExecutionResult:
    """步骤 2：执行多源云端搜索、元数据打分过滤并拉取候选歌词."""
    t0 = time.perf_counter()
    if session.song_info is None:
        res = StepExecutionResult(
            step=DebugStepId.CLOUD_SEARCH,
            success=False,
            elapsed_ms=0,
            summary="请先执行步骤 1 读取音频信息",
            detail_text="缺少 song_info，请先执行“1. 读取音频与内嵌歌词”。",
            error="缺少前置步骤 1",
        )
        session.step_results[DebugStepId.CLOUD_SEARCH] = res
        return res

    song_info = session.song_info
    is_filename_kw = False
    if song_info.title and song_info.title.strip():
        primary_kw = song_info.artist_title() if song_info.artist else song_info.title
        fallback_kw = song_info.title if song_info.artist else None
    elif song_info.path:
        primary_kw = song_info.path.stem
        fallback_kw = None
        is_filename_kw = True
    else:
        res = StepExecutionResult(
            step=DebugStepId.CLOUD_SEARCH,
            success=False,
            elapsed_ms=0,
            summary="歌曲缺少标题与文件名",
            detail_text="无法构建搜索关键词。",
            error="无法构建搜索关键词",
        )
        session.step_results[DebugStepId.CLOUD_SEARCH] = res
        return res

    session.search_keywords = [kw for kw in (primary_kw, fallback_kw) if kw]
    session.search_errors.clear()
    session.raw_search_hits.clear()
    session.candidates.clear()
    session.selected_candidate_index = -1

    def _search_one(src: Source) -> tuple[list[RawSearchHit], list[tuple[float, SongInfo]], list[str]]:
        hits: list[RawSearchHit] = []
        accepted: list[tuple[float, SongInfo]] = []
        errs: list[str] = []

        def _collect(kw: str, filename_mode: bool) -> None:
            try:
                results = search(src, kw, SearchType.SONG)
            except Exception as exc:
                errs.append(f"{src.name}({kw}): {exc}")
                return
            for item in results:
                sc = _score_metadata(song_info, item, kw, filename_mode)
                reason = ""
                if song_info.duration and item.duration and abs(song_info.duration - item.duration) > 5000:
                    reason = f"时长差 {abs(song_info.duration - item.duration)}ms > 5000ms"
                elif sc < min_meta_score:
                    reason = f"元数据分 {sc:.1f} < {min_meta_score:.1f}"
                ok = sc >= min_meta_score
                hits.append(RawSearchHit(source=src, keyword_used=kw, song_info=item, meta_score=sc, accepted=ok, reject_reason=reason))
                if ok:
                    accepted.append((sc, item))

        _collect(primary_kw, is_filename_kw)
        if not accepted and fallback_kw:
            _collect(fallback_kw, False)

        accepted.sort(key=lambda x: x[0], reverse=True)
        return hits, accepted[:max_per_source], errs

    scored_songs: list[tuple[float, SongInfo]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(len(config.sources), 4))) as pool:
        futs = [pool.submit(_search_one, src) for src in config.sources]
        for fut in as_completed(futs):
            try:
                hits, acc, errs = fut.result()
                session.raw_search_hits.extend(hits)
                scored_songs.extend(acc)
                session.search_errors.extend(errs)
            except Exception as exc:
                session.search_errors.append(str(exc))

    def _fetch_one(meta_score: float, cand_info: SongInfo) -> tuple[CandidateMatch | None, str]:
        try:
            lyr = get_lyrics(cand_info)
        except (LyricsNotFoundError, Exception) as exc:
            return None, f"{cand_info.source.name}/{cand_info.title}: {exc}"

        is_verbatim = lyr.types.get("orig") == LyricsType.VERBATIM or lyr.types.get("roma") == LyricsType.VERBATIM
        has_ts = bool(lyr.get("ts"))
        has_roma = bool(lyr.get("roma"))
        tags: list[str] = [cand_info.source.name]
        if is_verbatim:
            tags.append("逐字")
        if has_ts:
            tags.append("翻译")
        if has_roma:
            tags.append("注音")
        bonus = (12.0 if is_verbatim else 0.0) + (4.0 if has_ts else 0.0) + (2.0 if has_roma else 0.0)
        final_score = (meta_score + bonus) / 100.0
        return (
            CandidateMatch(
                song_info=cand_info,
                lyrics=lyr,
                meta_score=meta_score,
                verification=None,
                final_score=final_score,
                tags_summary=tags,
            ),
            "",
        )

    candidates: list[CandidateMatch] = []
    if scored_songs:
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_fetch_one, sc, info) for sc, info in scored_songs]
            for fut in as_completed(futs):
                try:
                    cand, err = fut.result()
                    if cand is not None:
                        candidates.append(cand)
                    elif err:
                        session.search_errors.append(err)
                except Exception as exc:
                    session.search_errors.append(str(exc))

    candidates.sort(
        key=lambda c: (
            c.lyrics.types.get("orig") == LyricsType.VERBATIM or c.lyrics.types.get("roma") == LyricsType.VERBATIM,
            c.final_score,
        ),
        reverse=True,
    )
    session.candidates = candidates
    if candidates:
        session.selected_candidate_index = 0

    lines = [
        f"搜索音源: {', '.join(s.name for s in config.sources)}",
        f"搜索关键词: {' / '.join(session.search_keywords)}",
        f"原始搜索命中: {len(session.raw_search_hits)} 条，通过元数据过滤并抓回歌词: {len(candidates)} 条",
        "",
        "--- 已抓回候选歌词列表 ---",
    ]
    if candidates:
        for idx, cand in enumerate(candidates):
            si = cand.song_info
            track_desc = "/".join(
                f"{k}({cand.lyrics.types.get(k, LyricsType.LINEBYLINE).name}:{len(cand.lyrics[k])}行)"
                for k in ("orig", "ts", "roma")
                if cand.lyrics.get(k)
            )
            lines.append(
                f"#{idx + 1} [{si.source.name}] {si.artist_title() or si.title} | 时长 {si.format_duration or '--:--'} "
                f"| 元数据分 {cand.meta_score:.1f} | 轨道: {track_desc or '空'}",
            )
    else:
        lines.append("(无可用候选歌词)")

    if session.raw_search_hits:
        lines.extend(["", "--- 原始命中打分（前 15 条）---"])
        for hit in sorted(session.raw_search_hits, key=lambda h: h.meta_score, reverse=True)[:15]:
            si = hit.song_info
            flag = "通过" if hit.accepted else f"过滤({hit.reject_reason})"
            lines.append(
                f"  [{hit.source.name}] {si.artist_title() or si.title} ({si.format_duration or '--:--'}) "
                f"-> {hit.meta_score:.1f} [{flag}]",
            )

    if session.search_errors:
        lines.extend(["", "--- 音源报错/提示 ---", *[f"  - {e}" for e in session.search_errors[:10]]])

    res = StepExecutionResult(
        step=DebugStepId.CLOUD_SEARCH,
        success=True,
        elapsed_ms=int((time.perf_counter() - t0) * 1000),
        summary=f"命中 {len(session.raw_search_hits)} 条，拉取候选 {len(candidates)} 份",
        detail_text="\n".join(lines),
    )
    session.step_results[DebugStepId.CLOUD_SEARCH] = res
    return res


def run_step_verify_match(session: SmartDebugSession, config: PipelineConfig) -> StepExecutionResult:
    """步骤 3：对已拉取的候选歌词逐一执行严格多版本校验，并排序选出推荐候选."""
    t0 = time.perf_counter()
    if not session.candidates:
        res = StepExecutionResult(
            step=DebugStepId.VERIFY_MATCH,
            success=False,
            elapsed_ms=0,
            summary="无候选歌词可校验（请先执行步骤 2）",
            detail_text="当前候选列表为空，请先执行“2. 云端搜索与候选抓取”。",
            error="候选列表为空",
        )
        session.step_results[DebugStepId.VERIFY_MATCH] = res
        return res

    emb = session.embedded_lyrics
    has_embedded_vocal = bool(emb and (emb.get("orig") or emb.get("roma")))

    for cand in session.candidates:
        is_verbatim = cand.lyrics.types.get("orig") == LyricsType.VERBATIM or cand.lyrics.types.get("roma") == LyricsType.VERBATIM
        has_ts = bool(cand.lyrics.get("ts"))
        has_roma = bool(cand.lyrics.get("roma"))
        if has_embedded_vocal and emb is not None:
            ver = verify_lyrics_match(
                emb,
                cand.lyrics,
                threshold=config.verify_threshold,
                custom_credit_patterns=config.custom_credit_patterns,
            )
            cand.verification = ver
            bonus = (0.08 if is_verbatim else 0.0) + (0.03 if has_ts else 0.0) + (0.03 if has_roma else 0.0)
            cand.final_score = ver.total_score + bonus + (cand.meta_score / 1000.0)
        else:
            cand.verification = None
            bonus = (12.0 if is_verbatim else 0.0) + (4.0 if has_ts else 0.0) + (2.0 if has_roma else 0.0)
            cand.final_score = (cand.meta_score + bonus) / 100.0

    session.candidates.sort(
        key=lambda c: (
            bool(c.verification.is_match) if c.verification else True,
            c.lyrics.types.get("orig") == LyricsType.VERBATIM or c.lyrics.types.get("roma") == LyricsType.VERBATIM,
            c.final_score,
        ),
        reverse=True,
    )

    matched_indices = [
        idx for idx, c in enumerate(session.candidates) if (c.verification.is_match if c.verification else True)
    ]
    if matched_indices:
        session.selected_candidate_index = matched_indices[0]
    else:
        session.selected_candidate_index = -1

    lines = [
        f"校验模式: {'严格对比内嵌歌词（不含翻译算分）' if has_embedded_vocal else '无内嵌歌词（仅按元数据与逐字优先级排序）'}",
        f"匹配阈值: {config.verify_threshold:.2f}",
        f"通过校验: {len(matched_indices)} / {len(session.candidates)}",
        f"自动选定候选: {'#' + str(session.selected_candidate_index + 1) if session.selected_candidate_index >= 0 else '无（全部被拒绝，建议走智能对齐）'}",
        "",
        "--- 逐项校验明细 ---",
    ]
    for idx, cand in enumerate(session.candidates):
        si = cand.song_info
        tags = "/".join(cand.tags_summary)
        if cand.verification:
            v = cand.verification
            status = "PASS" if v.is_match else "REJECT"
            lines.append(
                f"#{idx + 1} [{status}] [{tags}] {si.artist_title() or si.title}\n"
                f"    原因: {v.reason} | 配对轨: {v.matched_track_pair} | 综合分: {v.total_score:.4f} "
                f"(正文 {v.content_score:.4f}, 时间 {v.range_score:.4f})\n"
                f"    分轨分: orig={v.orig_score}, roma={v.roma_score}, cross={v.cross_phonetic_score} | 行比={v.line_count_ratio:.4f}\n"
                f"    时间差(ms): 首句={v.first_ts_diff_ms}, 中位={v.median_line_diff_ms}, P90={v.p90_line_diff_ms}, "
                f"尾句起点={v.end_ts_diff_ms}, 时长差={v.duration_diff_ms}",
            )
        else:
            lines.append(
                f"#{idx + 1} [NO-EMB] [{tags}] {si.artist_title() or si.title} | 元数据分={cand.meta_score:.1f} | 综合={cand.final_score:.4f}",
            )

    summary = (
        f"通过 {len(matched_indices)}/{len(session.candidates)} 份"
        if has_embedded_vocal
        else f"无内嵌歌词，已按元数据排序 {len(session.candidates)} 份"
    )
    res = StepExecutionResult(
        step=DebugStepId.VERIFY_MATCH,
        success=True,
        elapsed_ms=int((time.perf_counter() - t0) * 1000),
        summary=summary,
        detail_text="\n".join(lines),
    )
    session.step_results[DebugStepId.VERIFY_MATCH] = res
    return res


def run_step_audio_loudness(session: SmartDebugSession) -> StepExecutionResult:
    """步骤 4：执行音频响度包络与静音间隔分析."""
    t0 = time.perf_counter()
    if session.audio_path is None or not session.audio_path.is_file():
        res = StepExecutionResult(
            step=DebugStepId.AUDIO_LOUDNESS,
            success=False,
            elapsed_ms=0,
            summary="缺少本地音频文件（请先执行步骤 1）",
            detail_text="请先选择音频文件并执行步骤 1。",
            error="缺少音频文件",
        )
        session.step_results[DebugStepId.AUDIO_LOUDNESS] = res
        return res

    try:
        analysis = analyze_audio_loudness(session.audio_path)
        session.audio_analysis = analysis
        rms = analysis.rms_db
        p15 = float(np.percentile(rms, 15)) if len(rms) else 0.0
        p50 = float(np.percentile(rms, 50)) if len(rms) else 0.0
        p90 = float(np.percentile(rms, 90)) if len(rms) else 0.0
        active_ratio = float(np.mean(analysis.active_mask) * 100.0) if len(analysis.active_mask) else 0.0

        lines = [
            f"采样率: {analysis.sample_rate} Hz | 帧移: {analysis.hop_ms:.1f} ms | 总帧数: {len(rms)}",
            f"音频时长: {_fmt_ms(analysis.duration_ms)} ({analysis.duration_ms} ms)",
            f"响度分位 (dB): P15={p15:.1f}, 中位={p50:.1f}, P90={p90:.1f}",
            f"活跃语音帧占比: {active_ratio:.1f}%",
            f"活跃片段数: {len(analysis.speech_segments)} | 静音间隙数: {len(analysis.silence_gaps)}",
            "",
            "--- 有声片段（前 25 段）---",
        ]
        for idx, (s, e) in enumerate(analysis.speech_segments[:25], start=1):
            lines.append(f"  {idx:02d}. [{_fmt_ms(s)} -> {_fmt_ms(e)}] ({e - s} ms)")
        if len(analysis.speech_segments) > 25:
            lines.append(f"  ... 其余 {len(analysis.speech_segments) - 25} 段已省略")

        if analysis.silence_gaps:
            lines.extend(["", "--- 静音间隔（前 15 段）---"])
            for idx, (s, e) in enumerate(analysis.silence_gaps[:15], start=1):
                lines.append(f"  {idx:02d}. [{_fmt_ms(s)} -> {_fmt_ms(e)}] ({e - s} ms)")

        res = StepExecutionResult(
            step=DebugStepId.AUDIO_LOUDNESS,
            success=True,
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
            summary=f"时长 {_fmt_ms(analysis.duration_ms)} | 有声 {len(analysis.speech_segments)} 段 / 静音 {len(analysis.silence_gaps)} 段",
            detail_text="\n".join(lines),
        )
    except Exception as exc:
        logger.exception("步骤 4 音频响度分析失败")
        res = StepExecutionResult(
            step=DebugStepId.AUDIO_LOUDNESS,
            success=False,
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
            summary=f"响度分析失败: {exc}",
            detail_text=f"异常详情:\n{exc}",
            error=str(exc),
        )

    session.step_results[DebugStepId.AUDIO_LOUDNESS] = res
    return res


def run_step_asr(
    session: SmartDebugSession,
    config: PipelineConfig,
    *,
    engine_override: ASREngineType | None = None,
    fallback_enabled: bool | None = None,
) -> StepExecutionResult:
    """步骤 5：执行语音识别（支持指定单引擎或启用多引擎降级）."""
    t0 = time.perf_counter()
    if session.audio_path is None or not session.audio_path.is_file():
        res = StepExecutionResult(
            step=DebugStepId.RUN_ASR,
            success=False,
            elapsed_ms=0,
            summary="缺少本地音频文件（请先执行步骤 1）",
            detail_text="请先选择音频文件并执行步骤 1。",
            error="缺少音频文件",
        )
        session.step_results[DebugStepId.RUN_ASR] = res
        return res

    ref_lyr = None
    cand = session.get_selected_candidate()
    if cand and cand.lyrics.get("orig"):
        ref_lyr = cand.lyrics
    elif session.embedded_lyrics:
        ref_lyr = session.embedded_lyrics
    lang_hint = detect_lyrics_language(ref_lyr, custom_patterns=config.custom_credit_patterns).value if ref_lyr else None

    primary = engine_override or config.asr_engine
    use_fallback = config.asr_fallback_enabled if fallback_enabled is None else fallback_enabled

    try:
        if use_fallback:
            asr_res = transcribe_audio_with_fallback(
                session.audio_path,
                primary_engine=primary,
                fallback_enabled=True,
                language_hint=lang_hint,
                whisper_model_size=config.whisper_model_size,
                whisper_device=config.whisper_device,
                whisper_compute_type=config.whisper_compute_type,
                whisper_hf_mirror=config.whisper_hf_mirror,
                whisper_model_dir=config.whisper_model_dir,
            )
        else:
            engine = create_asr_engine(
                primary,
                whisper_model_size=config.whisper_model_size,
                whisper_device=config.whisper_device,
                whisper_compute_type=config.whisper_compute_type,
                whisper_hf_mirror=config.whisper_hf_mirror,
                whisper_model_dir=config.whisper_model_dir,
            )
            asr_res = engine.transcribe(session.audio_path, language_hint=lang_hint)

        session.asr_result = asr_res
        session.asr_error = ""

        lines = [
            f"请求引擎: {primary.value} (自动降级: {'开' if use_fallback else '关'})",
            f"实际生效引擎: {asr_res.engine}",
            f"语种提示: {lang_hint or '自动'}",
            f"识别词数: {len(asr_res.words)}",
            "",
            "--- 带时间戳词流（前 120 词）---",
        ]
        for idx, w in enumerate(asr_res.words[:120], start=1):
            lines.append(f"  {idx:03d}. [{_fmt_ms(w.start_ms)} - {_fmt_ms(w.end_ms)}] {w.text}")
        if len(asr_res.words) > 120:
            lines.append(f"  ... 其余 {len(asr_res.words) - 120} 词已省略")

        res = StepExecutionResult(
            step=DebugStepId.RUN_ASR,
            success=True,
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
            summary=f"引擎 {asr_res.engine} | 识别 {len(asr_res.words)} 词",
            detail_text="\n".join(lines),
        )
    except ASREngineError as exc:
        session.asr_result = None
        session.asr_error = str(exc)
        res = StepExecutionResult(
            step=DebugStepId.RUN_ASR,
            success=False,
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
            summary=f"ASR 失败（步骤 6 可降级纯响度对齐）",
            detail_text=f"请求引擎: {primary.value} (自动降级: {'开' if use_fallback else '关'})\n错误信息:\n{exc}",
            error=str(exc),
        )
    except Exception as exc:
        logger.exception("步骤 5 ASR 执行异常")
        session.asr_result = None
        session.asr_error = str(exc)
        res = StepExecutionResult(
            step=DebugStepId.RUN_ASR,
            success=False,
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
            summary=f"ASR 异常: {exc}",
            detail_text=f"异常详情:\n{exc}",
            error=str(exc),
        )

    session.step_results[DebugStepId.RUN_ASR] = res
    return res


def run_step_merge_align(
    session: SmartDebugSession,
    *,
    use_crawled_candidate: bool = True,
) -> StepExecutionResult:
    """步骤 6：合并内嵌歌词与选定云端候选的轨道并集，并结合响度/ASR 执行逐字对齐."""
    t0 = time.perf_counter()
    emb = session.embedded_lyrics
    cand = session.get_selected_candidate() if use_crawled_candidate else None
    crawled = cand.lyrics if cand is not None else None

    if emb is None and crawled is None:
        res = StepExecutionResult(
            step=DebugStepId.MERGE_ALIGN,
            success=False,
            elapsed_ms=0,
            summary="缺少可合并歌词（无内嵌歌词且未选定云端候选）",
            detail_text="请先执行步骤 1 读取内嵌歌词，或在步骤 2/3 中选定一份云端候选歌词。",
            error="缺少输入歌词",
        )
        session.step_results[DebugStepId.MERGE_ALIGN] = res
        return res

    asr_words = session.asr_result.words if session.asr_result else None
    asr_engine_name = session.asr_result.engine if session.asr_result else ("loudness" if session.audio_analysis else "none")

    try:
        merged, report = merge_lyrics_union(
            emb,
            crawled,
            audio_analysis=session.audio_analysis,
            asr_words=asr_words,
            asr_engine_name=asr_engine_name,
        )
        session.merged_lyrics = merged
        session.merge_report = report

        lines = [
            f"输入内嵌歌词: {'有 (' + '/'.join(k for k in ('orig', 'ts', 'roma') if emb and emb.get(k)) + ')' if emb else '无'}",
            f"输入云端候选: {f'[{cand.song_info.source.name}] {cand.song_info.title}' if cand else '未使用'}",
            f"音频响度分析: {'已提供' if session.audio_analysis else '未运行（不执行响度分配）'}",
            f"ASR 词流: {f'{len(asr_words)} 词 ({asr_engine_name})' if asr_words else '无'}",
            "",
            "--- 并集合并报告 (MergeReport) ---",
            f"最终轨道: {', '.join(report.tracks_present) or '无'}",
            f"轨道来源: {report.track_sources}",
            f"原文逐字: {report.orig_verbatim} | 注音逐字: {report.roma_verbatim} | 翻译逐行: {report.ts_plain}",
            f"触发智能逐字对齐: {report.used_smart_align}",
        ]
        if report.alignment_stats is not None:
            st = report.alignment_stats
            lines.extend([
                "",
                "--- 逐字对齐统计 (AlignmentStats) ---",
                f"引擎: {st.asr_engine} | 总词元: {st.total_tokens} | 命中率: {st.match_rate * 100:.1f}%",
                f"ASR 锚定命中: {st.asr_matched} | 前后锚点插值: {st.anchor_inferred} | 响度静音辅助: {st.loudness_assisted}",
            ])

        lines.extend(["", "--- 合并对齐结果预览（前 15 行）---"])
        for key in ("orig", "roma", "ts"):
            data = merged.get(key)
            if not data:
                continue
            lines.append(f"[{key}] ({merged.types.get(key, LyricsType.LINEBYLINE).name}, {len(data)} 行)")
            for idx, ln in enumerate(data[:15], start=1):
                lines.append(f"  {idx:02d}. {_format_line_preview(ln)}")
            if len(data) > 15:
                lines.append(f"  ... 其余 {len(data) - 15} 行已省略")

        summary = (
            f"轨道 {'+'.join(report.tracks_present) or '空'} | "
            f"{'智能对齐' if report.used_smart_align else '直接合并'} | "
            f"orig逐字={report.orig_verbatim}"
        )
        res = StepExecutionResult(
            step=DebugStepId.MERGE_ALIGN,
            success=True,
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
            summary=summary,
            detail_text="\n".join(lines),
        )
    except Exception as exc:
        logger.exception("步骤 6 合并对齐失败")
        res = StepExecutionResult(
            step=DebugStepId.MERGE_ALIGN,
            success=False,
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
            summary=f"合并对齐失败: {exc}",
            detail_text=f"异常详情:\n{exc}",
            error=str(exc),
        )

    session.step_results[DebugStepId.MERGE_ALIGN] = res
    return res


def run_step_post_process(session: SmartDebugSession, config: PipelineConfig) -> StepExecutionResult:
    """步骤 7：执行版权头尾整理、语种判断、繁简转换与单时间戳增强 LRC 格式化."""
    t0 = time.perf_counter()
    source_lyrics = session.merged_lyrics
    source_label = "步骤 6 合并对齐产物"
    if source_lyrics is None:
        cand = session.get_selected_candidate()
        if cand is not None:
            source_lyrics = cand.lyrics
            source_label = f"步骤 2/3 选定候选 [{cand.song_info.source.name}]"
        elif session.embedded_lyrics is not None:
            source_lyrics = session.embedded_lyrics
            source_label = "步骤 1 原内嵌歌词"

    if source_lyrics is None:
        res = StepExecutionResult(
            step=DebugStepId.POST_PROCESS,
            success=False,
            elapsed_ms=0,
            summary="缺少待格式化歌词（请先执行前置步骤）",
            detail_text="无可用的合并歌词、候选歌词或内嵌歌词。",
            error="缺少输入歌词",
        )
        session.step_results[DebugStepId.POST_PROCESS] = res
        return res

    try:
        proc_opts = ProcessOptions(
            credit_clean_mode=config.credit_clean_mode,
            custom_credit_patterns=config.custom_credit_patterns,
            zh_convert_mode=config.zh_convert_mode,
            ms_digits=config.ms_digits,
            include_id_tags=config.include_id_tags,
            auto_translate_missing=config.auto_translate_missing,
        )
        lrc_text, detected_lang, processed = process_and_format_lyrics(source_lyrics, proc_opts)
        session.final_lrc_text = lrc_text
        session.final_lyrics = processed
        session.detected_language = detected_lang

        non_empty_lines = [ln for ln in lrc_text.splitlines() if ln.strip()]
        header = [
            f"输入来源: {source_label}",
            f"识别语种: {detected_lang.value} | 头尾模式: {config.credit_clean_mode.value} | 繁简: {config.zh_convert_mode.value}",
            f"毫秒位数: {config.ms_digits} | 输出行数: {len(non_empty_lines)}",
            "",
            "--- 最终增强型 LRC ---",
            lrc_text,
        ]
        res = StepExecutionResult(
            step=DebugStepId.POST_PROCESS,
            success=True,
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
            summary=f"语种 {detected_lang.value} | 输出 {len(non_empty_lines)} 行增强 LRC",
            detail_text="\n".join(header),
        )
    except Exception as exc:
        logger.exception("步骤 7 后处理失败")
        res = StepExecutionResult(
            step=DebugStepId.POST_PROCESS,
            success=False,
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
            summary=f"后处理失败: {exc}",
            detail_text=f"异常详情:\n{exc}",
            error=str(exc),
        )

    session.step_results[DebugStepId.POST_PROCESS] = res
    return res


def run_debug_step(
    session: SmartDebugSession,
    step: DebugStepId,
    config: PipelineConfig,
    *,
    audio_path: Path | None = None,
    use_crawled_candidate: bool = True,
    engine_override: ASREngineType | None = None,
    fallback_enabled: bool | None = None,
) -> StepExecutionResult:
    """统一调度单个调试步骤."""
    if step == DebugStepId.LOAD_EMBEDDED:
        return run_step_load_embedded(session, audio_path=audio_path)
    if step == DebugStepId.CLOUD_SEARCH:
        return run_step_cloud_search(session, config)
    if step == DebugStepId.VERIFY_MATCH:
        return run_step_verify_match(session, config)
    if step == DebugStepId.AUDIO_LOUDNESS:
        return run_step_audio_loudness(session)
    if step == DebugStepId.RUN_ASR:
        return run_step_asr(session, config, engine_override=engine_override, fallback_enabled=fallback_enabled)
    if step == DebugStepId.MERGE_ALIGN:
        return run_step_merge_align(session, use_crawled_candidate=use_crawled_candidate)
    if step == DebugStepId.POST_PROCESS:
        return run_step_post_process(session, config)
    msg = f"未知调试步骤: {step}"
    raise ValueError(msg)
