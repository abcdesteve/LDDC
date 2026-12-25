"""原有歌词与爬取歌词的全轨道并集合并引擎.

支持原有歌词与爬取歌词各自为以下任意 5 种组合（共 5×5 = 25 种排列组合）：
- 仅原文 ({orig})
- 原文 + 翻译 ({orig, ts})
- 原文 + 翻译 + 注音 ({orig, ts, roma})
- 仅注音 ({roma})
- 注音 + 翻译 ({roma, ts})

最终输出保障：
1. 轨道集合为两者的精确并集（orig / ts / roma 只要任意一侧存在即保留）；
2. 原文（orig）与注音（roma）均输出逐字时间戳（优先保留已有逐字，其次跨轨投影或音频智能对齐）；
3. 翻译（ts）不逐字，仅保留与主轨道同步的行级时间戳。
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

from LDDC.common.models import Lyrics, LyricsData, LyricsLine, LyricsType, LyricsWord, Source
from LDDC.core.algorithm import find_closest_match
from LDDC.core.processor.track_classifier import TrackScript, classify_track_script
from LDDC.core.smart.aligner import AlignmentStats, align_lyrics_to_audio, tokenize_lyric_line

if TYPE_CHECKING:
    from collections.abc import Sequence

    from LDDC.core.smart.asr_engines import ASRWord
    from LDDC.core.smart.audio_analyzer import AudioAnalysis


@dataclass(slots=True)
class MergeReport:
    """并集合并结果诊断信息."""

    tracks_present: tuple[str, ...] = ()
    track_sources: dict[str, str] = field(default_factory=dict)
    orig_verbatim: bool = False
    roma_verbatim: bool = False
    ts_plain: bool = True
    used_smart_align: bool = False
    alignment_stats: AlignmentStats | None = None


def _is_track_verbatim(lyrics: Lyrics | None, key: str) -> bool:
    if not lyrics or key not in lyrics or not lyrics[key]:
        return False
    if lyrics.types.get(key) == LyricsType.VERBATIM:
        return True
    return any(len(line.words) > 1 and any(w.start is not None for w in line.words) for line in lyrics[key])


def _line_has_timing(lines: Sequence[LyricsLine]) -> bool:
    return any(
        line.start is not None or (line.words and line.words[0].start is not None)
        for line in lines
    )


def _line_bounds(line: LyricsLine, fallback_end: int | None = None) -> tuple[int, int]:
    s = line.words[0].start if line.words and line.words[0].start is not None else (line.start or 0)
    e = line.words[-1].end if line.words and line.words[-1].end is not None else (line.end or fallback_end or (s + 2000))
    return s, max(s + 50, e)


def _strip_track_to_plain_lines(lines: Sequence[LyricsLine]) -> LyricsData:
    """将翻译轨道归一化为纯逐行格式（移除任何逐字时间戳）."""
    out = LyricsData([])
    for line in lines:
        text = "".join(w.text for w in line.words if w.text != "").strip()
        if not text:
            continue
        s = line.words[0].start if line.words and line.words[0].start is not None else line.start
        e = line.words[-1].end if line.words and line.words[-1].end is not None else line.end
        out.append(LyricsLine(start=s, end=e, words=[LyricsWord(start=s, end=e, text=text)]))
    return out


def _align_secondary_track_lines(
    primary_lines: LyricsData,
    secondary_lines: LyricsData,
    source: Source | None = None,
) -> LyricsData:
    """将次要轨道按时间或行序对齐到主轨道的行时间戳，保证并集合并后每句时间戳精准对应."""
    if not primary_lines or not secondary_lines:
        return LyricsData(list(secondary_lines))

    # 若双方都有时间戳，按最近时间戳匹配；若一方无时间戳且行数接近，按顺序对齐
    if _line_has_timing(primary_lines) and _line_has_timing(secondary_lines):
        mapping = find_closest_match(data1=primary_lines, data2=secondary_lines, source=source)
    else:
        n = min(len(primary_lines), len(secondary_lines))
        mapping = {i: i for i in range(n)}

    aligned = LyricsData([])
    for pri_i, pri_line in enumerate(primary_lines):
        sec_i = mapping.get(pri_i)
        if sec_i is None or not (0 <= sec_i < len(secondary_lines)):
            continue
        sec_line = secondary_lines[sec_i]
        pri_s = pri_line.words[0].start if pri_line.words and pri_line.words[0].start is not None else pri_line.start
        pri_e = pri_line.words[-1].end if pri_line.words and pri_line.words[-1].end is not None else pri_line.end

        # 若次要轨道本身已经是逐字且时间与主轨非常接近，保留其逐字结构并微调起止
        if len(sec_line.words) > 1 and any(w.start is not None for w in sec_line.words):
            sec_s = sec_line.words[0].start if sec_line.words[0].start is not None else sec_line.start
            shift = (pri_s - sec_s) if (pri_s is not None and sec_s is not None and abs(pri_s - sec_s) <= 2500) else 0
            if shift != 0:
                new_words = [
                    LyricsWord(
                        max(0, w.start + shift) if w.start is not None else pri_s,
                        max(0, w.end + shift) if w.end is not None else pri_e,
                        w.text,
                    )
                    for w in sec_line.words
                ]
            else:
                new_words = list(sec_line.words)
            aligned.append(LyricsLine(start=pri_s, end=pri_e, words=new_words))
        else:
            text = "".join(w.text for w in sec_line.words if w.text != "")
            aligned.append(LyricsLine(start=pri_s, end=pri_e, words=[LyricsWord(start=pri_s, end=pri_e, text=text)]))

    return aligned if aligned else LyricsData(list(secondary_lines))


def project_verbatim_timestamps(
    ref_lines: LyricsData,
    target_lines: LyricsData,
    source: Source | None = None,
) -> LyricsData:
    """将参考逐字轨道（如逐字 orig）的字/词级时间戳精准投影到目标轨道（如逐行 roma，或反之）."""
    if not target_lines:
        return LyricsData([])

    mapping = (
        find_closest_match(data1=target_lines, data2=ref_lines, source=source)
        if (_line_has_timing(target_lines) and _line_has_timing(ref_lines))
        else {i: i for i in range(min(len(target_lines), len(ref_lines)))}
    )

    projected = LyricsData([])
    for t_idx, t_line in enumerate(target_lines):
        raw_text = "".join(w.text for w in t_line.words if w.text != "")
        if not raw_text.strip():
            continue

        tokens = tokenize_lyric_line(raw_text)
        ref_idx = mapping.get(t_idx)
        ref_line = ref_lines[ref_idx] if (ref_idx is not None and 0 <= ref_idx < len(ref_lines)) else None

        next_start = None
        if t_idx + 1 < len(target_lines):
            nxt = target_lines[t_idx + 1]
            next_start = nxt.words[0].start if nxt.words and nxt.words[0].start is not None else nxt.start

        if ref_line is not None and ref_line.words:
            ref_words = [w for w in ref_line.words if w.text != ""]
            line_s, line_e = _line_bounds(ref_line, fallback_end=next_start)
        else:
            ref_words = []
            line_s, line_e = _line_bounds(t_line, fallback_end=next_start)

        out_words: list[LyricsWord] = []
        n_tok = len(tokens)

        if n_tok == 0:
            projected.append(LyricsLine(start=line_s, end=line_e, words=[LyricsWord(line_s, line_e, raw_text)]))
            continue

        # 情况 1：目标词数与参考逐字词数完全一致（如藏/汉/日/韩逐音节注音）-> 直接 1 对 1 继承精确时间戳
        if ref_words and len(ref_words) == n_tok and all(w.start is not None for w in ref_words):
            prev_end = line_s
            for idx, (tok, rw) in enumerate(zip(tokens, ref_words, strict=True)):
                ws = rw.start if rw.start is not None else prev_end
                if idx + 1 < n_tok and ref_words[idx + 1].start is not None:
                    we = ref_words[idx + 1].start
                else:
                    we = rw.end if rw.end is not None else line_e
                ws = max(ws, prev_end) if out_words else ws
                we = max(ws + 20, we)
                out_words.append(LyricsWord(start=ws, end=we, text=tok.display))
                prev_end = we
        else:
            # 情况 2：词数不同 -> 按音节权重在参考逐字时间轴上连续插值映射
            if ref_words and any(w.start is not None for w in ref_words):
                # 用参考词的累计字符进度构建分段线性时间函数
                ref_spans: list[tuple[int, int, float]] = []
                for idx, rw in enumerate(ref_words):
                    rs = rw.start if rw.start is not None else (ref_spans[-1][1] if ref_spans else line_s)
                    re_t = (
                        rw.end
                        if rw.end is not None
                        else (ref_words[idx + 1].start if idx + 1 < len(ref_words) and ref_words[idx + 1].start is not None else line_e)
                    )
                    ref_spans.append((rs, max(rs + 20, re_t), max(len(rw.text.strip()), 1)))
                total_ref_w = sum(x[2] for x in ref_spans) or 1.0

                def _ratio_to_ms(ratio: float) -> int:
                    target_w = ratio * total_ref_w
                    acc = 0.0
                    for rs, re_t, rw_w in ref_spans:
                        if acc + rw_w >= target_w or rw_w <= 0:
                            local = (target_w - acc) / max(rw_w, 1e-6)
                            return int(round(rs + max(0.0, min(1.0, local)) * (re_t - rs)))
                        acc += rw_w
                    return ref_spans[-1][1]
            else:
                span = max(line_e - line_s, n_tok * 30)

                def _ratio_to_ms(ratio: float) -> int:
                    return line_s + int(round(ratio * span))

            tok_weights = [max(t.weight, 0.2) for t in tokens]
            total_tw = sum(tok_weights) or 1.0
            acc_w = 0.0
            prev_end = line_s
            for tok, tw in zip(tokens, tok_weights, strict=True):
                ws = _ratio_to_ms(acc_w / total_tw)
                acc_w += tw
                we = _ratio_to_ms(acc_w / total_tw)
                if out_words and ws < prev_end:
                    ws = prev_end
                we = max(ws + 20, we)
                out_words.append(LyricsWord(start=ws, end=we, text=tok.display))
                prev_end = we

        projected.append(LyricsLine(start=out_words[0].start, end=out_words[-1].end, words=out_words))

    return projected


def _fallback_line_verbatim(lines: LyricsData) -> LyricsData:
    """在完全没有参考逐字轨道也没有音频分析时的保底行内逐字切分."""
    return project_verbatim_timestamps(LyricsData([]), lines)


_NORM_COMPARE_RE = re.compile(r"[\s\W_]+", re.UNICODE)


def _normalize_track_text(lines: Sequence[LyricsLine]) -> str:
    joined = "".join("".join(w.text for w in ln.words) for ln in lines)
    return _NORM_COMPARE_RE.sub("", joined).lower()


def _tracks_text_equivalent(lines_a: Sequence[LyricsLine], lines_b: Sequence[LyricsLine]) -> bool:
    """判断两条轨道（如 orig 与 roma）正文是否实质相同，防止同一注音被重复输出两次."""
    norm_a = _normalize_track_text(lines_a)
    norm_b = _normalize_track_text(lines_b)
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True
    return SequenceMatcher(None, norm_a, norm_b).ratio() >= 0.88


def _rehome_misfiled_romanization(
    embedded: Lyrics | None,
    crawled: Lyrics | None,
) -> tuple[Lyrics | None, Lyrics | None]:
    """若一侧有真实非拉丁原文而另一侧误把拉丁注音放进了 orig，先归位到 roma，确保并集合并完整."""
    if not embedded or not crawled:
        return embedded, crawled

    emb_orig = embedded.get("orig")
    crw_orig = crawled.get("orig")
    if not emb_orig or not crw_orig:
        return embedded, crawled

    emb_script = classify_track_script(emb_orig)
    crw_script = classify_track_script(crw_orig)

    if emb_script == TrackScript.NON_LATIN_OTHER and crw_script == TrackScript.ROMANIZATION and not crawled.get("roma"):
        fixed_crw = copy.deepcopy(crawled)
        fixed_crw["roma"] = fixed_crw.pop("orig")
        fixed_crw.types["roma"] = fixed_crw.types.pop("orig", LyricsType.LINEBYLINE)
        return embedded, fixed_crw

    if crw_script == TrackScript.NON_LATIN_OTHER and emb_script == TrackScript.ROMANIZATION and not embedded.get("roma"):
        fixed_emb = copy.deepcopy(embedded)
        fixed_emb["roma"] = fixed_emb.pop("orig")
        fixed_emb.types["roma"] = fixed_emb.types.pop("orig", LyricsType.LINEBYLINE)
        return fixed_emb, crawled

    return embedded, crawled


def merge_lyrics_union(
    embedded: Lyrics | None,
    crawled: Lyrics | None,
    *,
    audio_analysis: AudioAnalysis | None = None,
    asr_words: Sequence[ASRWord] | None = None,
    asr_engine_name: str = "none",
) -> tuple[Lyrics, MergeReport]:
    """合并原有歌词与爬取歌词的轨道并集，并确保 orig 与 roma 均为逐字、ts 为纯逐行.

    覆盖全部 5 × 5 = 25 种轨道排列组合：
    {orig}, {orig, ts}, {orig, ts, roma}, {roma}, {roma, ts} × 自身。
    """
    base_info = (crawled.info if crawled is not None else embedded.info) if (crawled or embedded) else None
    if base_info is None:
        msg = "embedded 和 crawled 不能同时为空"
        raise ValueError(msg)

    embedded, crawled = _rehome_misfiled_romanization(embedded, crawled)

    merged = Lyrics(base_info)
    if crawled and crawled.tags:
        merged.tags.update(crawled.tags)
    if embedded and embedded.tags:
        for k, v in embedded.tags.items():
            merged.tags.setdefault(k, v)

    report = MergeReport()
    picked_tracks: dict[str, LyricsData] = {}
    picked_verbatim: dict[str, bool] = {}

    # 1. 对每个轨道 (orig / roma / ts) 取两者并集并择优
    for key in ("orig", "roma", "ts"):
        emb_data = embedded.get(key) if (embedded and embedded.get(key)) else None
        crw_data = crawled.get(key) if (crawled and crawled.get(key)) else None

        if emb_data is None and crw_data is None:
            continue

        if emb_data is not None and crw_data is None:
            picked_tracks[key] = copy.deepcopy(emb_data)
            picked_verbatim[key] = _is_track_verbatim(embedded, key)
            report.track_sources[key] = "embedded"
        elif crw_data is not None and emb_data is None:
            picked_tracks[key] = copy.deepcopy(crw_data)
            picked_verbatim[key] = _is_track_verbatim(crawled, key)
            report.track_sources[key] = "crawled"
        else:
            assert emb_data is not None and crw_data is not None
            emb_v = _is_track_verbatim(embedded, key)
            crw_v = _is_track_verbatim(crawled, key)

            if key in ("orig", "roma"):
                # 逐字优先：谁逐字选谁；若都逐字或都不逐字，优先选带时间轴且完整的爬取版
                if crw_v and not emb_v:
                    chosen, chosen_v, src_lbl = crw_data, True, "crawled"
                elif emb_v and not crw_v:
                    chosen, chosen_v, src_lbl = emb_data, True, "embedded"
                elif _line_has_timing(crw_data) and (not _line_has_timing(emb_data) or len(crw_data) >= int(len(emb_data) * 0.85)):
                    chosen, chosen_v, src_lbl = crw_data, crw_v, "crawled"
                else:
                    chosen, chosen_v, src_lbl = emb_data, emb_v, "embedded"
            else:
                # 翻译轨道不需要逐字：优先选行数更完整的一侧
                if len(crw_data) >= len(emb_data):
                    chosen, chosen_v, src_lbl = crw_data, False, "crawled"
                else:
                    chosen, chosen_v, src_lbl = emb_data, False, "embedded"

            picked_tracks[key] = copy.deepcopy(chosen)
            picked_verbatim[key] = chosen_v
            report.track_sources[key] = src_lbl

    if not picked_tracks:
        return merged, report

    # 若 orig 与 roma 正文实质相同（例如云端把蒙语拉丁注音放进 orig、本地或云端同时存在同文 roma），
    # 去掉重复的 roma，仅保留质量更高的一份作为 orig，避免同一句歌词输出两遍
    if "orig" in picked_tracks and "roma" in picked_tracks and _tracks_text_equivalent(picked_tracks["orig"], picked_tracks["roma"]):
        orig_v = picked_verbatim.get("orig", False)
        roma_v = picked_verbatim.get("roma", False)
        if roma_v and not orig_v:
            picked_tracks["orig"] = picked_tracks["roma"]
            picked_verbatim["orig"] = True
            report.track_sources["orig"] = report.track_sources.get("roma", report.track_sources.get("orig", "merged"))
        picked_tracks.pop("roma", None)
        picked_verbatim.pop("roma", None)
        report.track_sources.pop("roma", None)

    # 2. 确定时间基准主轨（优先逐字 orig -> 逐字 roma -> 带时间 orig -> 带时间 roma -> 其他）
    if "orig" in picked_tracks and picked_verbatim.get("orig"):
        anchor_key = "orig"
    elif "roma" in picked_tracks and picked_verbatim.get("roma"):
        anchor_key = "roma"
    elif "orig" in picked_tracks:
        anchor_key = "orig"
    elif "roma" in picked_tracks:
        anchor_key = "roma"
    else:
        anchor_key = next(iter(picked_tracks))

    anchor_lines = picked_tracks[anchor_key]

    # 若主轨本身还没有逐字时间戳，先升级主轨
    if anchor_key in ("orig", "roma") and not picked_verbatim.get(anchor_key):
        temp = Lyrics(base_info)
        temp[anchor_key] = anchor_lines
        temp.types[anchor_key] = LyricsType.LINEBYLINE if _line_has_timing(anchor_lines) else LyricsType.PlainText
        if audio_analysis is not None:
            aligned_temp, stats = align_lyrics_to_audio(
                temp,
                audio_analysis,
                asr_words=asr_words,
                target_track=anchor_key,
                asr_engine_name=asr_engine_name,
            )
            anchor_lines = aligned_temp[anchor_key]
            report.used_smart_align = True
            report.alignment_stats = stats
        else:
            anchor_lines = _fallback_line_verbatim(anchor_lines)
        picked_tracks[anchor_key] = anchor_lines
        picked_verbatim[anchor_key] = True

    merged[anchor_key] = anchor_lines
    merged.types[anchor_key] = LyricsType.VERBATIM if anchor_key in ("orig", "roma") else LyricsType.LINEBYLINE

    # 3. 处理其余并集轨道：对齐时间轴，并保证 orig / roma 都逐字、ts 不逐字
    for key in ("orig", "roma", "ts"):
        if key == anchor_key or key not in picked_tracks:
            continue
        sec_lines = _align_secondary_track_lines(anchor_lines, picked_tracks[key], source=merged.source)

        if key == "ts":
            merged["ts"] = _strip_track_to_plain_lines(sec_lines)
            merged.types["ts"] = LyricsType.LINEBYLINE
        else:
            # orig 或 roma：如果尚未逐字，直接从已逐字的主轨投影逐字时间戳
            if not picked_verbatim.get(key):
                sec_lines = project_verbatim_timestamps(anchor_lines, sec_lines, source=merged.source)
            merged[key] = sec_lines
            merged.types[key] = LyricsType.VERBATIM

    report.tracks_present = tuple(k for k in ("orig", "ts", "roma") if k in merged and merged[k])
    report.orig_verbatim = merged.types.get("orig") == LyricsType.VERBATIM if "orig" in merged else False
    report.roma_verbatim = merged.types.get("roma") == LyricsType.VERBATIM if "roma" in merged else False
    report.ts_plain = merged.types.get("ts") != LyricsType.VERBATIM if "ts" in merged else True
    return merged, report
