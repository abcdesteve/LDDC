"""歌词智能处理子包：版本验证、音频响度静音分析、多引擎 ASR 与逐字对齐管线."""

from LDDC.core.smart.aligner import AlignmentStats, align_lyrics_to_audio, tokenize_lyric_line
from LDDC.core.smart.asr_engines import (
    ASREngineError,
    ASREngineType,
    ASRResult,
    ASRWord,
    BcutASREngine,
    JianyingASREngine,
    LocalWhisperASREngine,
    create_asr_engine,
    transcribe_audio_with_fallback,
)
from LDDC.core.smart.audio_analyzer import AudioAnalysis, analyze_audio_loudness, analyze_pcm_loudness
from LDDC.core.smart.lyrics_merger import MergeReport, merge_lyrics_union, project_verbatim_timestamps
from LDDC.core.smart.lyrics_verifier import (
    CandidateMatch,
    VerificationResult,
    fetch_and_verify_candidates,
    parse_embedded_lyrics,
    verify_lyrics_match,
)
from LDDC.core.smart.pipeline import (
    MatchOrigin,
    OutputMode,
    PipelineConfig,
    SongProcessResult,
    process_audio_song,
    run_smart_alignment_for_song,
    save_processed_lyrics,
)

__all__ = [
    "ASREngineError",
    "ASREngineType",
    "ASRResult",
    "ASRWord",
    "AlignmentStats",
    "AudioAnalysis",
    "BcutASREngine",
    "CandidateMatch",
    "JianyingASREngine",
    "LocalWhisperASREngine",
    "MatchOrigin",
    "MergeReport",
    "OutputMode",
    "PipelineConfig",
    "SongProcessResult",
    "VerificationResult",
    "align_lyrics_to_audio",
    "analyze_audio_loudness",
    "analyze_pcm_loudness",
    "create_asr_engine",
    "fetch_and_verify_candidates",
    "merge_lyrics_union",
    "parse_embedded_lyrics",
    "process_audio_song",
    "project_verbatim_timestamps",
    "run_smart_alignment_for_song",
    "save_processed_lyrics",
    "tokenize_lyric_line",
    "transcribe_audio_with_fallback",
    "verify_lyrics_match",
]
