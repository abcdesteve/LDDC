"""单曲端到端歌词获取、严格多版本校验、轨道并集合并、智能逐字升级与写入管线."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

from LDDC.common.logger import logger
from LDDC.common.models import Lyrics, LyricsType, SongInfo, Source
from LDDC.core.processor import (
    CreditCleanMode,
    DetectedLanguage,
    ProcessOptions,
    ZhConvertMode,
    process_and_format_lyrics,
)
from LDDC.core.smart.aligner import AlignmentStats
from LDDC.core.smart.asr_engines import DEFAULT_WHISPER_HF_MIRROR, ASREngineError, ASREngineType, ASRWord, transcribe_audio_with_fallback
from LDDC.core.smart.audio_analyzer import AudioAnalysis, analyze_audio_loudness
from LDDC.core.smart.lyrics_merger import MergeReport, merge_lyrics_union
from LDDC.core.smart.lyrics_verifier import CandidateMatch, fetch_and_verify_candidates, parse_embedded_lyrics
from LDDC.core.song_info import inspect_embedded_lyrics, write_lyrics

if TYPE_CHECKING:
    from collections.abc import Callable


class OutputMode(Enum):
    LRC_ONLY = "lrc_only"  # 仅输出同名 .lrc 文件
    EMBED_ONLY = "embed_only"  # 直接写入音频内嵌歌词
    BOTH = "both"  # 同时输出 .lrc 并写入内嵌歌词

    @classmethod
    def from_str(cls, value: str | OutputMode) -> OutputMode:
        if isinstance(value, cls):
            return value
        for item in cls:
            if item.value == value:
                return item
        return cls.EMBED_ONLY


class MatchOrigin(Enum):
    CLOUD_VERBATIM = "cloud_verbatim"
    CLOUD_LINE = "cloud_line"
    CLOUD_UNION_MERGED = "cloud_union_merged"
    SMART_ASR_ALIGN = "smart_asr_align"
    SMART_LOUDNESS_ALIGN = "smart_loudness_align"
    FAILED = "failed"


@dataclass(slots=True)
class PipelineConfig:
    sources: tuple[Source, ...] = (Source.QM, Source.KG, Source.NE, Source.LRCLIB)
    output_mode: OutputMode = OutputMode.EMBED_ONLY
    preserve_mtime: bool = True
    credit_clean_mode: CreditCleanMode = CreditCleanMode.KEEP_CORE
    custom_credit_patterns: tuple[str, ...] = ()
    zh_convert_mode: ZhConvertMode = ZhConvertMode.NONE
    ms_digits: int = 2
    include_id_tags: bool = False
    auto_translate_missing: bool = False
    smart_align_enabled: bool = True
    verify_threshold: float = 0.60
    asr_engine: ASREngineType = ASREngineType.BCUT
    asr_fallback_enabled: bool = True
    whisper_model_size: str = "small"
    whisper_device: str = "auto"
    whisper_compute_type: str = "int8"
    force_smart_align: bool = False
    whisper_hf_mirror: str = DEFAULT_WHISPER_HF_MIRROR
    whisper_model_dir: str = ""


@dataclass(slots=True)
class SongProcessResult:
    song_info: SongInfo
    success: bool
    origin: MatchOrigin
    lrc_text: str = ""
    raw_lyrics: Lyrics | None = None
    processed_lyrics: Lyrics | None = None
    detected_language: DetectedLanguage | None = None
    candidates: list[CandidateMatch] = field(default_factory=list)
    selected_candidate_index: int = -1
    alignment_stats: AlignmentStats | None = None
    merge_report: MergeReport | None = None
    saved_lrc_path: Path | None = None
    embedded_written: bool = False
    message: str = ""


def save_processed_lyrics(
    song_info: SongInfo,
    lrc_text: str,
    lyrics_obj: Lyrics | None,
    *,
    output_mode: OutputMode,
    preserve_mtime: bool = True,
) -> tuple[Path | None, bool]:
    """按指定输出模式保存同名 .lrc 和/或写入音频内嵌歌词（可选保留原修改时间）."""
    if not song_info.path:
        msg = "歌曲缺少本地文件路径，无法保存"
        raise ValueError(msg)

    lrc_path: Path | None = None
    embedded_ok = False

    if output_mode in (OutputMode.LRC_ONLY, OutputMode.BOTH):
        lrc_path = song_info.path.with_suffix(".lrc")
        lrc_path.write_text(lrc_text, encoding="utf-8")

    if output_mode in (OutputMode.EMBED_ONLY, OutputMode.BOTH) and not song_info.from_cue:
        write_lyrics(song_info.path, lrc_text, lyrics=lyrics_obj, preserve_mtime=preserve_mtime)
        embedded_ok = True

    return lrc_path, embedded_ok


def _run_audio_asr_analysis(
    song_info: SongInfo,
    reference_lyrics: Lyrics,
    config: PipelineConfig,
    status_cb: Callable[[str], None] | None = None,
) -> tuple[AudioAnalysis, list[ASRWord], str, MatchOrigin]:
    if not song_info.path or not song_info.path.is_file():
        msg = "智能对齐需要本地音频文件"
        raise FileNotFoundError(msg)

    if status_cb:
        status_cb("分析音频响度")
    audio_analysis = analyze_audio_loudness(song_info.path)

    from LDDC.core.processor.enhanced_lrc import detect_lyrics_language

    lang_hint = detect_lyrics_language(reference_lyrics, custom_patterns=config.custom_credit_patterns).value

    asr_words: list[ASRWord] = []
    engine_used = "loudness"
    origin = MatchOrigin.SMART_LOUDNESS_ALIGN

    if status_cb:
        status_cb("语音识别中")
    try:
        asr_res = transcribe_audio_with_fallback(
            song_info.path,
            primary_engine=config.asr_engine,
            fallback_enabled=config.asr_fallback_enabled,
            language_hint=lang_hint,
            whisper_model_size=config.whisper_model_size,
            whisper_device=config.whisper_device,
            whisper_compute_type=config.whisper_compute_type,
            whisper_hf_mirror=config.whisper_hf_mirror,
            whisper_model_dir=config.whisper_model_dir,
        )
        asr_words = asr_res.words
        engine_used = asr_res.engine
        if asr_words:
            origin = MatchOrigin.SMART_ASR_ALIGN
    except ASREngineError as e:
        logger.warning("ASR 识别不可用，降级为纯响度静音对齐: %s", e)

    return audio_analysis, asr_words, engine_used, origin


def run_smart_alignment_for_song(
    song_info: SongInfo,
    embedded_lyrics: Lyrics,
    config: PipelineConfig,
    status_cb: Callable[[str], None] | None = None,
    matched_crawled: Lyrics | None = None,
) -> tuple[Lyrics, AlignmentStats | None, MatchOrigin, MergeReport]:
    """对音频执行响度分析 + ASR，并将原有与爬取（若通过严格校验）并集升级为逐字增强歌词."""
    ref_lyr = matched_crawled if (matched_crawled and matched_crawled.get("orig")) else embedded_lyrics
    audio_analysis, asr_words, engine_used, origin = _run_audio_asr_analysis(
        song_info,
        ref_lyr,
        config,
        status_cb=status_cb,
    )
    if status_cb:
        status_cb("逐字对齐中")
    merged, report = merge_lyrics_union(
        embedded_lyrics,
        matched_crawled,
        audio_analysis=audio_analysis,
        asr_words=asr_words,
        asr_engine_name=engine_used,
    )
    return merged, report.alignment_stats, origin, report


def _has_verbatim_vocal(lyrics: Lyrics | None) -> bool:
    if not lyrics:
        return False
    return lyrics.types.get("orig") == LyricsType.VERBATIM or lyrics.types.get("roma") == LyricsType.VERBATIM


def process_audio_song(
    song_info: SongInfo,
    config: PipelineConfig,
    *,
    auto_save: bool = True,
    status_cb: Callable[[str], None] | None = None,
) -> SongProcessResult:
    """执行单首音频歌曲的完整歌词获取、严格版本校验、并集合并、智能升级与保存管线."""
    embedded_raw: str | None = None
    embedded_lyrics: Lyrics | None = None
    if song_info.path and song_info.path.is_file():
        embedded_raw, _ = inspect_embedded_lyrics(song_info.path)
        if embedded_raw:
            embedded_lyrics = parse_embedded_lyrics(embedded_raw, song_info)

    has_embedded_vocal = bool(embedded_lyrics and (embedded_lyrics.get("orig") or embedded_lyrics.get("roma")))
    candidates: list[CandidateMatch] = []
    verified_crawled: Lyrics | None = None
    chosen_lyrics: Lyrics | None = None
    chosen_idx = -1
    origin = MatchOrigin.FAILED
    align_stats: AlignmentStats | None = None
    merge_report: MergeReport | None = None

    # 1. 云端多源爬取与严格多版本校验（防前奏差 / 循环次数差 / 时长差，且不混入翻译算分）
    if not config.force_smart_align:
        if status_cb:
            status_cb("搜索歌词中")
        candidates = fetch_and_verify_candidates(
            song_info,
            embedded_lyrics=embedded_lyrics if has_embedded_vocal else None,
            sources=config.sources,
            verify_threshold=config.verify_threshold,
            custom_credit_patterns=config.custom_credit_patterns,
        )

        if candidates:
            if has_embedded_vocal and embedded_lyrics is not None:
                # 严格过滤：只采纳通过版本一致性校验的候选，对不上绝不用！
                verified = [(idx, c) for idx, c in enumerate(candidates) if c.verification and c.verification.is_match]
                if verified:
                    # 优先选带逐字的已校验版本
                    verified_verbatim = [(idx, c) for idx, c in verified if _has_verbatim_vocal(c.lyrics)]
                    chosen_idx, best = verified_verbatim[0] if verified_verbatim else verified[0]
                    verified_crawled = best.lyrics

                    # 若双方至少有一侧已有逐字时间轴，直接做全轨道并集合并（并投影让 orig 与 roma 均逐字）
                    if _has_verbatim_vocal(verified_crawled) or _has_verbatim_vocal(embedded_lyrics):
                        chosen_lyrics, merge_report = merge_lyrics_union(embedded_lyrics, verified_crawled)
                        origin = MatchOrigin.CLOUD_UNION_MERGED
                    elif not config.smart_align_enabled:
                        chosen_lyrics, merge_report = merge_lyrics_union(embedded_lyrics, verified_crawled)
                        origin = MatchOrigin.CLOUD_LINE
            else:
                # 原音频无内嵌歌词：取时长匹配的最佳云端候选，并确保 orig & roma 同步逐字
                chosen_idx = 0
                best = candidates[0]
                if _has_verbatim_vocal(best.lyrics):
                    chosen_lyrics, merge_report = merge_lyrics_union(None, best.lyrics)
                    origin = MatchOrigin.CLOUD_VERBATIM
                elif config.smart_align_enabled and song_info.path and song_info.path.is_file():
                    try:
                        chosen_lyrics, align_stats, origin, merge_report = run_smart_alignment_for_song(
                            song_info,
                            best.lyrics,
                            config,
                            status_cb=status_cb,
                        )
                    except Exception:
                        chosen_lyrics, merge_report = merge_lyrics_union(None, best.lyrics)
                        origin = MatchOrigin.CLOUD_LINE
                else:
                    chosen_lyrics, merge_report = merge_lyrics_union(None, best.lyrics)
                    origin = MatchOrigin.CLOUD_LINE

    # 2. 若云端无匹配版本（全部拒绝）或双方均无逐字 -> 启动音频智能逐字对齐（并合并已校验的轨道并集）
    if chosen_lyrics is None and has_embedded_vocal and embedded_lyrics is not None and config.smart_align_enabled:
        try:
            chosen_lyrics, align_stats, origin, merge_report = run_smart_alignment_for_song(
                song_info,
                embedded_lyrics,
                config,
                status_cb=status_cb,
                matched_crawled=verified_crawled,
            )
        except Exception as e:
            logger.exception("智能对齐失败: %s", song_info.path)
            return SongProcessResult(
                song_info=song_info,
                success=False,
                origin=MatchOrigin.FAILED,
                candidates=candidates,
                message=f"智能对齐失败: {e}",
            )

    if chosen_lyrics is None:
        return SongProcessResult(
            song_info=song_info,
            success=False,
            origin=MatchOrigin.FAILED,
            candidates=candidates,
            message="未找到版本匹配的歌词",
        )

    # 3. 后处理：0/1/2 版权整理 + 可选翻译 + 繁简转换 + 平滑单时间戳增强型 LRC 输出
    if status_cb:
        status_cb("整理歌词中")
    proc_opts = ProcessOptions(
        credit_clean_mode=config.credit_clean_mode,
        custom_credit_patterns=config.custom_credit_patterns,
        zh_convert_mode=config.zh_convert_mode,
        ms_digits=config.ms_digits,
        include_id_tags=config.include_id_tags,
        auto_translate_missing=config.auto_translate_missing,
    )
    lrc_text, detected_lang, processed_lyrics = process_and_format_lyrics(chosen_lyrics, proc_opts)

    saved_lrc_path: Path | None = None
    embedded_written = False
    save_error = ""
    if auto_save and song_info.path:
        if status_cb:
            status_cb("写入歌词中")
        try:
            saved_lrc_path, embedded_written = save_processed_lyrics(
                song_info,
                lrc_text,
                processed_lyrics,
                output_mode=config.output_mode,
                preserve_mtime=config.preserve_mtime,
            )
        except Exception as e:
            logger.exception("写入歌词失败: %s", song_info.path)
            err_str = str(e)
            if isinstance(e, PermissionError) or "Permission denied" in err_str or "Errno 13" in err_str:
                save_error = "音频文件被占用或只读，请先在播放器停止播放后再点击保存"
            else:
                save_error = f"写入失败: {err_str}"

    return SongProcessResult(
        song_info=song_info,
        success=not bool(save_error),
        origin=origin,
        lrc_text=lrc_text,
        raw_lyrics=chosen_lyrics,
        processed_lyrics=processed_lyrics,
        detected_language=detected_lang,
        candidates=candidates,
        selected_candidate_index=chosen_idx,
        alignment_stats=align_stats,
        merge_report=merge_report,
        saved_lrc_path=saved_lrc_path,
        embedded_written=embedded_written,
        message=save_error or "已完成",
    )
