"""静音片段分析与歌词时间轴可视化对比引擎.

将 AudioAnalysis（有声片段 speech_segments / 静音间隔 silence_gaps）与歌词（逐字或逐行）
逐词/逐字比对：
- 完美落在有声片段内且由静音自然隔开的段落，按蓝/黄交替着色（BLUE / YELLOW）；
- 落在静音段内、被静音从字中切开、或句首明显偏离有声起点的字词，标记为错位（RED）；
- 输出每行歌词时间与静音/有声分析时间的对照明细，供开发调试页可视化展示。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from LDDC.common.models import Lyrics, LyricsData, LyricsLine, LyricsType
from LDDC.common.time import ms2formattime

if TYPE_CHECKING:
    from collections.abc import Sequence

    from LDDC.core.smart.audio_analyzer import AudioAnalysis


class CutHighlightRole(Enum):
    """可视化着色角色."""

    BLUE = "blue"  # 完美切割：偶数有声段（蓝色）
    YELLOW = "yellow"  # 完美切割：奇数有声段（黄色）
    RED = "red"  # 错位切割 / 落入静音段（红色）


@dataclass(slots=True)
class TokenSilenceCheck:
    """单个字/词与音频静音分析的比对结果."""

    text: str
    start_ms: int
    end_ms: int
    role: CutHighlightRole
    segment_index: int  # 所属有声段索引（未命中时为 -1）
    misaligned: bool = False
    reason: str = ""
    silence_interval: tuple[int, int] | None = None
    speech_interval: tuple[int, int] | None = None


@dataclass(slots=True)
class LineSilenceComparison:
    """单行歌词与静音分析的对照摘要与逐字着色结果."""

    line_index: int
    text: str
    lyric_start_ms: int
    lyric_end_ms: int
    is_verbatim: bool
    tokens: list[TokenSilenceCheck] = field(default_factory=list)
    matched_speech_intervals: list[tuple[int, int]] = field(default_factory=list)
    overlapping_silence_gaps: list[tuple[int, int]] = field(default_factory=list)
    start_offset_ms: int | None = None  # 歌词句首 - 对应有声段起点
    has_misalignment: bool = False
    status_text: str = "完美切割"


@dataclass(slots=True)
class SilenceVisualizationReport:
    """整首歌曲的静音分析与歌词可视化对比报告."""

    track_key: str
    total_lines: int = 0
    total_tokens: int = 0
    perfect_tokens: int = 0
    misaligned_tokens: int = 0
    misaligned_lines: int = 0
    speech_segments: list[tuple[int, int]] = field(default_factory=list)
    silence_gaps: list[tuple[int, int]] = field(default_factory=list)
    lines: list[LineSilenceComparison] = field(default_factory=list)
    duration_ms: int = 0


_NATURAL_BREAK_RE = re.compile(r"[\s,，。、；;！？!?·\-—/]+")
_PUNCT_ONLY_RE = re.compile(r"^[\s,，。、；;！？!?·\-—/\"'“”‘’()（）\[\]【】《》]+$")


def _fmt_ms(ms: int | None) -> str:
    if ms is None:
        return "--:--.--"
    return ms2formattime(max(0, int(ms)))


def format_intervals(intervals: Sequence[tuple[int, int]], max_items: int = 3) -> str:
    """将时间区间列表格式化为可读字符串."""
    if not intervals:
        return "-"
    shown = [f"{_fmt_ms(s)}~{_fmt_ms(e)}" for s, e in intervals[:max_items]]
    if len(intervals) > max_items:
        shown.append(f"...(+{len(intervals) - max_items})")
    return ", ".join(shown)


def _overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def _line_start(line: LyricsLine) -> int | None:
    if line.start is not None:
        return line.start
    if line.words and line.words[0].start is not None:
        return line.words[0].start
    return None


def _line_end(line: LyricsLine) -> int | None:
    if line.words and line.words[-1].end is not None:
        return line.words[-1].end
    return line.end


def _pick_target_track(lyrics: Lyrics | None) -> tuple[str, LyricsData] | tuple[None, None]:
    if not lyrics:
        return None, None
    for key in ("orig", "roma"):
        data = lyrics.get(key)
        if data:
            return key, data
    return None, None


def _find_containing_silence(ms: int, silence_gaps: Sequence[tuple[int, int]]) -> tuple[int, int] | None:
    for gs, ge in silence_gaps:
        if gs <= ms < ge:
            return (gs, ge)
        if gs > ms:
            break
    return None


def _find_nearest_speech_segment(
    start_ms: int,
    end_ms: int,
    speech_segments: Sequence[tuple[int, int]],
) -> tuple[int, tuple[int, int] | None]:
    """寻找与 [start_ms, end_ms] 重叠最大（或最接近 start_ms）的有声片段索引与区间."""
    if not speech_segments:
        return -1, None

    best_idx = -1
    best_ov = 0
    for idx, (ss, se) in enumerate(speech_segments):
        ov = _overlap(start_ms, end_ms, ss, se)
        if ov > best_ov:
            best_ov = ov
            best_idx = idx
    if best_idx >= 0:
        return best_idx, speech_segments[best_idx]

    # 无重叠时找距离 start_ms 最近的有声段
    nearest_idx = min(
        range(len(speech_segments)),
        key=lambda i: min(abs(speech_segments[i][0] - start_ms), abs(speech_segments[i][1] - start_ms)),
    )
    return nearest_idx, speech_segments[nearest_idx]


def _role_for_segment(seg_idx: int) -> CutHighlightRole:
    return CutHighlightRole.BLUE if (seg_idx >= 0 and seg_idx % 2 == 0) else CutHighlightRole.YELLOW


def _evaluate_verbatim_word(
    text: str,
    ws: int,
    we: int,
    speech_segments: Sequence[tuple[int, int]],
    silence_gaps: Sequence[tuple[int, int]],
    *,
    is_line_first: bool,
    boundary_tol_ms: int = 120,
) -> TokenSilenceCheck:
    """评估单个带逐字时间戳词元是否被静音完美切割或错位."""
    dur = max(1, we - ws)
    seg_idx, seg_iv = _find_nearest_speech_segment(ws, we, speech_segments)
    base_role = _role_for_segment(seg_idx if seg_idx >= 0 else 0)

    if not text.strip() or _PUNCT_ONLY_RE.fullmatch(text):
        return TokenSilenceCheck(
            text=text,
            start_ms=ws,
            end_ms=we,
            role=base_role,
            segment_index=seg_idx,
            misaligned=False,
            speech_interval=seg_iv,
        )

    # 统计该词与各静音段的重叠情况
    overlapping_gaps: list[tuple[int, int, int]] = []
    total_silence_ov = 0
    for gs, ge in silence_gaps:
        if ge <= ws:
            continue
        if gs >= we:
            break
        ov = _overlap(ws, we, gs, ge)
        if ov > 0:
            overlapping_gaps.append((gs, ge, ov))
            total_silence_ov += ov

    # 1. 整个字大部分落在静音段内
    if total_silence_ov >= max(boundary_tol_ms, int(dur * 0.60)):
        main_gap = max(overlapping_gaps, key=lambda x: x[2])
        return TokenSilenceCheck(
            text=text,
            start_ms=ws,
            end_ms=we,
            role=CutHighlightRole.RED,
            segment_index=seg_idx,
            misaligned=True,
            reason=f"该字落入静音段 ({_fmt_ms(main_gap[0])}~{_fmt_ms(main_gap[1])})",
            silence_interval=(main_gap[0], main_gap[1]),
            speech_interval=seg_iv,
        )

    # 2. 静音从字中间切开（前后均有有效发声，且静音段覆盖超过阈值）
    for gs, ge, ov in overlapping_gaps:
        lead_speech = gs - ws
        trail_speech = we - ge
        if lead_speech >= 80 and trail_speech >= 80 and ov >= boundary_tol_ms:
            return TokenSilenceCheck(
                text=text,
                start_ms=ws,
                end_ms=we,
                role=CutHighlightRole.RED,
                segment_index=seg_idx,
                misaligned=True,
                reason=f"静音切入字中 ({_fmt_ms(gs)}~{_fmt_ms(ge)})",
                silence_interval=(gs, ge),
                speech_interval=seg_iv,
            )

    # 3. 字首（尤其是句首）显著提前进入静音段（静音持续超过阈值后才进入人声）
    start_gap = _find_containing_silence(ws, silence_gaps)
    if start_gap is not None:
        lead_sil = min(we, start_gap[1]) - ws
        thresh = 160 if is_line_first else 180
        if lead_sil >= thresh:
            return TokenSilenceCheck(
                text=text,
                start_ms=ws,
                end_ms=we,
                role=CutHighlightRole.RED,
                segment_index=seg_idx,
                misaligned=True,
                reason=f"起唱落入静音段 {lead_sil}ms ({_fmt_ms(start_gap[0])}~{_fmt_ms(start_gap[1])})",
                silence_interval=start_gap,
                speech_interval=seg_iv,
            )

    # 正常情况：如果字首在有声段内，即使尾部略触碰静音（如单时间戳折叠后的句间停顿），仍属于完美切割
    # 以字首落点的有声段确定蓝/黄颜色，保证静音前后严格交替
    start_seg_idx, start_seg_iv = _find_nearest_speech_segment(ws, min(we, ws + 80), speech_segments)
    chosen_idx = start_seg_idx if start_seg_idx >= 0 else seg_idx
    chosen_iv = start_seg_iv if start_seg_idx >= 0 else seg_iv
    return TokenSilenceCheck(
        text=text,
        start_ms=ws,
        end_ms=we,
        role=_role_for_segment(chosen_idx if chosen_idx >= 0 else 0),
        segment_index=chosen_idx,
        misaligned=False,
        speech_interval=chosen_iv,
    )


def _evaluate_plain_line(
    line_text: str,
    ls: int,
    le: int,
    speech_segments: Sequence[tuple[int, int]],
    silence_gaps: Sequence[tuple[int, int]],
) -> list[TokenSilenceCheck]:
    """对普通逐行 LRC 估算静音切分位置：完美切割处蓝黄交替，切在无分隔字中或句首落静音则标红."""
    if not line_text:
        return []

    # 查找本行时间窗口 [ls, le] 内所有活跃有声段（排除尾随到下一行前的纯静音）
    window_segs: list[tuple[int, tuple[int, int]]] = []
    for idx, (ss, se) in enumerate(speech_segments):
        if se <= ls:
            continue
        if ss >= le:
            break
        ov_s = max(ls, ss)
        ov_e = min(le, se)
        if ov_e - ov_s >= 80:
            window_segs.append((idx, (ov_s, ov_e)))

    # 若整行时间窗口内完全没有有声段 -> 整行标红
    if not window_segs:
        gap = _find_containing_silence(ls, silence_gaps)
        return [
            TokenSilenceCheck(
                text=line_text,
                start_ms=ls,
                end_ms=le,
                role=CutHighlightRole.RED,
                segment_index=-1,
                misaligned=True,
                reason="整行时间窗内未检测到人声（落入静音）",
                silence_interval=gap,
            ),
        ]

    # 检查句首是否严重落入静音段（超前于首个有声段起点 > 250ms）
    first_seg_idx, (first_s, _) = window_segs[0]
    start_gap = _find_containing_silence(ls, silence_gaps)
    start_misaligned = start_gap is not None and (first_s - ls) >= 250

    # 如果窗口内只有一个有声段：整行同色（除首字可能因起唱错位标红）
    if len(window_segs) == 1:
        seg_idx, seg_iv = window_segs[0]
        base_role = _role_for_segment(seg_idx)
        if start_misaligned:
            return [
                TokenSilenceCheck(
                    text=line_text[0],
                    start_ms=ls,
                    end_ms=first_s,
                    role=CutHighlightRole.RED,
                    segment_index=seg_idx,
                    misaligned=True,
                    reason=f"句首落入静音段，早于人声 {first_s - ls}ms",
                    silence_interval=start_gap,
                    speech_interval=seg_iv,
                ),
                *(
                    [
                        TokenSilenceCheck(
                            text=line_text[1:],
                            start_ms=first_s,
                            end_ms=seg_iv[1],
                            role=base_role,
                            segment_index=seg_idx,
                            misaligned=False,
                            speech_interval=seg_iv,
                        ),
                    ]
                    if len(line_text) > 1
                    else []
                ),
            ]
        return [
            TokenSilenceCheck(
                text=line_text,
                start_ms=ls,
                end_ms=seg_iv[1],
                role=base_role,
                segment_index=seg_idx,
                misaligned=False,
                speech_interval=seg_iv,
            ),
        ]

    # 窗口内存在多个被静音隔开的有声段 -> 按各段有声时长比例将本行字符切分并交替着色
    seg_durs = [max(1, iv[1] - iv[0]) for _, iv in window_segs]
    total_voiced = sum(seg_durs)
    n_chars = len(line_text)
    tokens: list[TokenSilenceCheck] = []

    # 查找句内所有自然分隔位置（空格/标点）
    break_positions = {m.start() for m in _NATURAL_BREAK_RE.finditer(line_text)} | {
        m.end() for m in _NATURAL_BREAK_RE.finditer(line_text)
    }

    cum = 0
    char_cursor = 0
    for k, (seg_idx, seg_iv) in enumerate(window_segs):
        role = _role_for_segment(seg_idx)
        if k == len(window_segs) - 1:
            end_pos = n_chars
        else:
            cum += seg_durs[k]
            raw_cut = max(char_cursor + 1, min(n_chars - 1, int(round(n_chars * cum / total_voiced))))
            # 若附近 1 字内存在空格/标点，视作完美自然切分点；否则标红切分边界处的那个字
            snapped = None
            for delta in (0, -1, 1):
                cand = raw_cut + delta
                if char_cursor < cand < n_chars and cand in break_positions:
                    snapped = cand
                    break
            end_pos = snapped if snapped is not None else raw_cut

        chunk = line_text[char_cursor:end_pos]
        if chunk:
            if k == 0 and start_misaligned:
                tokens.append(
                    TokenSilenceCheck(
                        text=chunk[0],
                        start_ms=ls,
                        end_ms=first_s,
                        role=CutHighlightRole.RED,
                        segment_index=seg_idx,
                        misaligned=True,
                        reason=f"句首落入静音段，早于人声 {first_s - ls}ms",
                        silence_interval=start_gap,
                        speech_interval=seg_iv,
                    ),
                )
                chunk = chunk[1:]

            if k < len(window_segs) - 1 and end_pos not in break_positions and chunk:
                # 静音切在连续文字中：前段正常着色，边界处最后一个字标红提示错位切割
                gap_s = seg_iv[1]
                gap_e = window_segs[k + 1][1][0]
                if len(chunk) > 1:
                    tokens.append(
                        TokenSilenceCheck(
                            text=chunk[:-1],
                            start_ms=seg_iv[0],
                            end_ms=seg_iv[1],
                            role=role,
                            segment_index=seg_idx,
                            misaligned=False,
                            speech_interval=seg_iv,
                        ),
                    )
                tokens.append(
                    TokenSilenceCheck(
                        text=chunk[-1],
                        start_ms=seg_iv[0],
                        end_ms=gap_e,
                        role=CutHighlightRole.RED,
                        segment_index=seg_idx,
                        misaligned=True,
                        reason=f"句内静音 ({_fmt_ms(gap_s)}~{_fmt_ms(gap_e)}) 落于无分隔字中",
                        silence_interval=(gap_s, gap_e),
                        speech_interval=seg_iv,
                    ),
                )
            elif chunk:
                tokens.append(
                    TokenSilenceCheck(
                        text=chunk,
                        start_ms=seg_iv[0],
                        end_ms=seg_iv[1],
                        role=role,
                        segment_index=seg_idx,
                        misaligned=False,
                        speech_interval=seg_iv,
                    ),
                )
        char_cursor = end_pos

    return tokens


def compare_lyrics_with_silence(
    lyrics: Lyrics | None,
    audio_analysis: AudioAnalysis,
    *,
    boundary_tol_ms: int = 120,
) -> SilenceVisualizationReport:
    """将歌词时间轴与 AudioAnalysis 的有声/静音片段逐行逐字对比，生成可视化着色报告."""
    speech_segments = list(audio_analysis.speech_segments)
    silence_gaps = list(audio_analysis.silence_gaps)
    track_key, track_lines = _pick_target_track(lyrics)

    report = SilenceVisualizationReport(
        track_key=track_key or "none",
        speech_segments=speech_segments,
        silence_gaps=silence_gaps,
        duration_ms=audio_analysis.duration_ms,
    )
    if not track_lines:
        return report

    # 过滤掉无时间戳或空行，同时保留行序
    timed_lines: list[tuple[int, LyricsLine, int, int | None]] = []
    for line in track_lines:
        txt = "".join(w.text for w in line.words).strip()
        ls = _line_start(line)
        if not txt or ls is None:
            continue
        timed_lines.append((len(timed_lines), line, ls, _line_end(line)))

    if not timed_lines:
        return report

    for pos, (line_idx, line, ls, raw_le) in enumerate(timed_lines):
        next_ls = timed_lines[pos + 1][2] if pos + 1 < len(timed_lines) else audio_analysis.duration_ms
        le = raw_le if (raw_le is not None and raw_le > ls) else max(ls + 300, next_ls)
        line_text = "".join(w.text for w in line.words)

        non_empty_words = [w for w in line.words if w.text != ""]
        is_verbatim = (
            lyrics is not None
            and lyrics.types.get(track_key or "orig") == LyricsType.VERBATIM
            and len(non_empty_words) > 1
            and any(w.start is not None for w in non_empty_words)
        )

        tokens: list[TokenSilenceCheck] = []
        if is_verbatim:
            first_seen = False
            for w_idx, w in enumerate(non_empty_words):
                ws = w.start if w.start is not None else ls
                if w.end is not None and w.end > ws:
                    we = w.end
                elif w_idx + 1 < len(non_empty_words) and non_empty_words[w_idx + 1].start is not None:
                    we = max(ws + 20, non_empty_words[w_idx + 1].start)
                else:
                    we = max(ws + 20, le)
                is_first = not first_seen and bool(w.text.strip())
                if is_first:
                    first_seen = True
                tokens.append(
                    _evaluate_verbatim_word(
                        w.text,
                        ws,
                        we,
                        speech_segments,
                        silence_gaps,
                        is_line_first=is_first,
                        boundary_tol_ms=boundary_tol_ms,
                    ),
                )
        else:
            tokens = _evaluate_plain_line(line_text, ls, le, speech_segments, silence_gaps)

        # 汇总本行对应的有声段、静音段及句首时间差
        matched_speech: list[tuple[int, int]] = []
        seen_s: set[tuple[int, int]] = set()
        for ss, se in speech_segments:
            if _overlap(ls, le, ss, se) >= 60 and (ss, se) not in seen_s:
                seen_s.add((ss, se))
                matched_speech.append((ss, se))

        ov_gaps = [(gs, ge) for gs, ge in silence_gaps if _overlap(ls, le, gs, ge) >= 60]

        _, nearest_seg = _find_nearest_speech_segment(ls, min(le, ls + 200), speech_segments)
        start_offset = (ls - nearest_seg[0]) if nearest_seg is not None else None

        bad_tokens = [t for t in tokens if t.misaligned]
        has_mis = bool(bad_tokens)
        if has_mis:
            bad_chars = "".join(t.text.strip() for t in bad_tokens)[:8]
            status_text = f"错位({bad_chars}): {bad_tokens[0].reason}"
        else:
            distinct_segs = len({t.segment_index for t in tokens if t.segment_index >= 0})
            status_text = f"完美切割 ({distinct_segs} 段)" if distinct_segs > 1 else "完美切割"

        report.lines.append(
            LineSilenceComparison(
                line_index=line_idx,
                text=line_text,
                lyric_start_ms=ls,
                lyric_end_ms=le,
                is_verbatim=is_verbatim,
                tokens=tokens,
                matched_speech_intervals=matched_speech,
                overlapping_silence_gaps=ov_gaps,
                start_offset_ms=start_offset,
                has_misalignment=has_mis,
                status_text=status_text,
            ),
        )
        report.total_lines += 1
        report.total_tokens += len(tokens)
        report.misaligned_tokens += len(bad_tokens)
        report.perfect_tokens += len(tokens) - len(bad_tokens)
        if has_mis:
            report.misaligned_lines += 1

    return report
