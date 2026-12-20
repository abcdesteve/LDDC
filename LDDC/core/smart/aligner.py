"""基于拼音/音近模糊匹配 + 锚点插值 + 响度静音辅助的逐字歌词对齐引擎.

核心策略：
1. 中文单字转无声调拼音，并对常见歌唱识别混淆音（平翘舌、前后鼻音、n/l、f/h）做模糊归一化匹配。
2. 英文单词转音近编码 + 字符编辑距离融合打分，兼容歌唱连读与近音错认。
3. 动态规划（DP）在行时间窗约束下完成原歌词与 ASR 逐字序列的最优对齐：
   - 命中锚点：直接使用 ASR 的逐字起止时间戳；
   - 少量连续失配（前后均有锚点夹逼）：由前后锚点时间边界推断失配字的时间戳；
   - 较多连续失配或缺乏锚点：调用音频响度与静音间隔分析，将失配字贴合到有声段与音节起音峰。
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from typing import TYPE_CHECKING

from pypinyin import Style, lazy_pinyin

from LDDC.common.models import Lyrics, LyricsData, LyricsLine, LyricsType, LyricsWord

if TYPE_CHECKING:
    from collections.abc import Sequence

    from LDDC.core.smart.asr_engines import ASRWord
    from LDDC.core.smart.audio_analyzer import AudioAnalysis


_HAN_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_EN_WORD_RE = re.compile(r"[A-Za-z0-9À-ÖØ-öø-ÿĀ-ž']+")
# 将一行歌词切分为：(主词/单字/藏语音节, 紧随其后的空格或标点后缀)
# 支持汉字、假名、韩文音节、藏语音节、西里尔、传统蒙文及带重音拉丁罗马音（如 khyö, nga'i）
_LYRIC_UNIT_RE = re.compile(
    r"("
    r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]|"
    r"[\u0f40-\u0fbc]+|"
    r"[A-Za-z0-9À-ÖØ-öø-ÿĀ-ž\u0400-\u04ff\u1820-\u1877']+"
    r")"
    r"([^\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af\u0f40-\u0fbcA-Za-z0-9À-ÖØ-öø-ÿĀ-ž\u0400-\u04ff\u1820-\u1877']*)",
)
_LEADING_NON_WORD_RE = re.compile(
    r"^([^\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af\u0f40-\u0fbcA-Za-z0-9À-ÖØ-öø-ÿĀ-ž\u0400-\u04ff\u1820-\u1877']+)",
)


@dataclass(slots=True)
class AlignmentStats:
    total_tokens: int = 0
    asr_matched: int = 0
    anchor_inferred: int = 0
    loudness_assisted: int = 0
    asr_engine: str = "none"

    @property
    def match_rate(self) -> float:
        return self.asr_matched / self.total_tokens if self.total_tokens > 0 else 0.0


@dataclass(slots=True)
class _LyricToken:
    core: str  # 用于对齐的核心汉字或英文词
    display: str  # 还原到 LRC 里的原样文本（含附带标点/空格）
    is_cjk: bool
    key: str  # 拼音或小写词
    fuzzy_key: str  # 模糊拼音或英文音近编码
    weight: float  # 估算音节权重（用于响度分配）


@dataclass(slots=True)
class _ASRToken:
    word: ASRWord
    is_cjk: bool
    key: str
    fuzzy_key: str


@lru_cache(maxsize=8192)
def _char_to_pinyin(ch: str) -> tuple[str, str]:
    py_list = lazy_pinyin(ch, style=Style.NORMAL, errors="ignore")
    py = py_list[0].lower() if py_list else ch.lower()
    fuzzy = py
    # 歌唱语音识别高频混淆音归一化
    for src, dst in (("zh", "z"), ("ch", "c"), ("sh", "s")):
        if fuzzy.startswith(src):
            fuzzy = dst + fuzzy[len(src) :]
            break
    if fuzzy.startswith("l"):
        fuzzy = "n" + fuzzy[1:]
    elif fuzzy.startswith("f"):
        fuzzy = "h" + fuzzy[1:]
    for src, dst in (("ing", "in"), ("eng", "en"), ("ang", "an"), ("iang", "ian"), ("uang", "uan")):
        if fuzzy.endswith(src):
            fuzzy = fuzzy[: -len(src)] + dst
            break
    return py, fuzzy


@lru_cache(maxsize=8192)
def _english_phonetic_key(word: str) -> str:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""
    # 轻量级英文音近归一化（兼容歌唱连读与近音识别）
    replacements = (
        ("ph", "f"),
        ("ght", "t"),
        ("kn", "n"),
        ("wr", "r"),
        ("ck", "k"),
        ("qu", "k"),
        ("tion", "shn"),
        ("sion", "shn"),
        ("ch", "c"),
        ("sh", "s"),
        ("th", "t"),
        ("wh", "w"),
        ("ee", "i"),
        ("oo", "u"),
        ("ea", "i"),
        ("ou", "u"),
        ("ai", "a"),
        ("ay", "a"),
        ("c", "k"),
        ("q", "k"),
        ("x", "ks"),
        ("z", "s"),
        ("v", "f"),
        ("y", "i"),
    )
    for src, dst in replacements:
        w = w.replace(src, dst)
    # 合并重复字母
    dedup = re.sub(r"(.)\1+", r"\1", w)
    if len(dedup) > 3 and dedup.endswith("e"):
        dedup = dedup[:-1]
    return dedup


def _estimate_english_syllables(word: str) -> float:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 1.0
    groups = re.findall(r"[aeiouy]+", w)
    count = len(groups)
    if w.endswith("e") and count > 1:
        count -= 1
    return float(max(1, count))


def tokenize_lyric_line(text: str) -> list[_LyricToken]:
    """将一行歌词拆分为对齐单元，同时完整保留原有标点与空格."""
    tokens: list[_LyricToken] = []
    if not text:
        return tokens

    leading = ""
    if m := _LEADING_NON_WORD_RE.match(text):
        leading = m.group(1)

    for idx, match in enumerate(_LYRIC_UNIT_RE.finditer(text)):
        core, trailing = match.group(1), match.group(2)
        display = (leading if idx == 0 else "") + core + trailing
        is_cjk = bool(_HAN_CHAR_RE.fullmatch(core))
        if is_cjk:
            py, fuzzy = _char_to_pinyin(core)
            tokens.append(_LyricToken(core=core, display=display, is_cjk=True, key=py, fuzzy_key=fuzzy, weight=1.0))
        else:
            low = core.lower()
            phon = _english_phonetic_key(low)
            syl = _estimate_english_syllables(low)
            tokens.append(_LyricToken(core=core, display=display, is_cjk=False, key=low, fuzzy_key=phon, weight=syl))

    if not tokens and text.strip():
        tokens.append(_LyricToken(core=text.strip(), display=text, is_cjk=False, key=text.strip().lower(), fuzzy_key="", weight=1.0))

    return tokens


def _prepare_asr_tokens(asr_words: Sequence[ASRWord]) -> list[_ASRToken]:
    out: list[_ASRToken] = []
    for w in asr_words:
        txt = w.text.strip()
        if not txt:
            continue
        if _HAN_CHAR_RE.fullmatch(txt):
            py, fuzzy = _char_to_pinyin(txt)
            out.append(_ASRToken(word=w, is_cjk=True, key=py, fuzzy_key=fuzzy))
        elif _EN_WORD_RE.search(txt):
            low = re.sub(r"[^a-z0-9']", "", txt.lower())
            if low:
                out.append(_ASRToken(word=w, is_cjk=False, key=low, fuzzy_key=_english_phonetic_key(low)))
    return out


def token_similarity(lyr: _LyricToken, asr: _ASRToken) -> float:
    """计算单个歌词单元与 ASR 单元的拼音/音近相似度（0.0 ~ 1.0）."""
    if lyr.core.lower() == asr.word.text.strip().lower():
        return 1.0

    if lyr.is_cjk and asr.is_cjk:
        if lyr.key == asr.key:
            return 0.96
        if lyr.fuzzy_key == asr.fuzzy_key:
            return 0.88
        # 短音节（<=2字母）不做宽泛字符编辑匹配，避免 "ne" 与 "n" 之类误匹配
        if len(lyr.fuzzy_key) <= 2 or len(asr.fuzzy_key) <= 2:
            # 仅当韵母元音完全一致且长度相等时给中等分
            v1 = re.sub(r"[^aeiouüv]", "", lyr.fuzzy_key)
            v2 = re.sub(r"[^aeiouüv]", "", asr.fuzzy_key)
            return 0.55 if (v1 and v1 == v2) else 0.0
        ratio = SequenceMatcher(None, lyr.fuzzy_key, asr.fuzzy_key).ratio()
        if len(lyr.fuzzy_key) >= 3 and len(asr.fuzzy_key) >= 3 and lyr.fuzzy_key[-2:] == asr.fuzzy_key[-2:]:
            ratio = max(ratio, 0.72)
        return ratio

    if not lyr.is_cjk and not asr.is_cjk:
        if lyr.key == asr.key:
            return 1.0
        if lyr.fuzzy_key and lyr.fuzzy_key == asr.fuzzy_key:
            return 0.88
        raw_ratio = SequenceMatcher(None, lyr.key, asr.key).ratio()
        phon_ratio = SequenceMatcher(None, lyr.fuzzy_key, asr.fuzzy_key).ratio() if lyr.fuzzy_key and asr.fuzzy_key else 0.0
        return max(raw_ratio, phon_ratio * 0.95)

    return 0.0


def _dp_align_window(
    lyric_tokens: Sequence[_LyricToken],
    asr_tokens: Sequence[_ASRToken],
    match_threshold: float = 0.58,
) -> list[int | None]:
    """动态规划序列对齐，返回每个 lyric_token 匹配到的 asr_tokens 下标（或 None）."""
    n = len(lyric_tokens)
    m = len(asr_tokens)
    if n == 0 or m == 0:
        return [None] * n

    # 预计算相似度矩阵
    sim = [[token_similarity(lyric_tokens[i], asr_tokens[j]) for j in range(m)] for i in range(n)]

    # Needleman-Wunsch 变体（允许 ASR 前后自由跳过无关杂音/邻句词）
    gap_lyric = -0.25  # 歌词漏匹配惩罚
    gap_asr = -0.08  # ASR 多余词跳过惩罚（较轻，允许窗内包含前后句）

    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]  # 1: diag, 2: up (skip lyric), 3: left (skip asr)

    for i in range(1, n + 1):
        dp[i][0] = i * gap_lyric
        bt[i][0] = 2
    for j in range(1, m + 1):
        dp[0][j] = 0.0  # 自由前导跳过 ASR
        bt[0][j] = 3

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = sim[i - 1][j - 1]
            # 只有超过阈值才给正分，低于阈值给负分避免硬凑
            pair_score = (s * 1.4) if s >= match_threshold else (s - 0.85)
            cand_diag = dp[i - 1][j - 1] + pair_score
            cand_up = dp[i - 1][j] + gap_lyric
            cand_left = dp[i][j - 1] + gap_asr

            if cand_diag >= cand_up and cand_diag >= cand_left:
                dp[i][j] = cand_diag
                bt[i][j] = 1
            elif cand_up >= cand_left:
                dp[i][j] = cand_up
                bt[i][j] = 2
            else:
                dp[i][j] = cand_left
                bt[i][j] = 3

    # 自由尾随跳过 ASR：在最后一行取最大值回溯
    best_j = max(range(m + 1), key=lambda j: dp[n][j])
    mapping: list[int | None] = [None] * n
    i, j = n, best_j
    while i > 0 and j > 0:
        move = bt[i][j]
        if move == 1:
            if sim[i - 1][j - 1] >= match_threshold:
                mapping[i - 1] = j - 1
            i -= 1
            j -= 1
        elif move == 2:
            i -= 1
        else:
            j -= 1

    return mapping


def align_lyrics_to_audio(
    embedded_lyrics: Lyrics,
    audio_analysis: AudioAnalysis,
    asr_words: Sequence[ASRWord] | None = None,
    *,
    target_track: str = "orig",
    asr_engine_name: str = "none",
    window_pad_ms: int = 3500,
    match_threshold: float = 0.58,
) -> tuple[Lyrics, AlignmentStats]:
    """将已有歌词指定轨道（orig 或 roma）结合 ASR 与音频响度/静音分析升级为逐字增强型歌词."""
    result = copy.deepcopy(embedded_lyrics)
    orig_lines = result.get(target_track) or []
    stats = AlignmentStats(asr_engine=asr_engine_name)

    if not orig_lines:
        return result, stats

    asr_tokens = _prepare_asr_tokens(asr_words or [])
    duration_ms = audio_analysis.duration_ms or embedded_lyrics.get_duration() or 180_000

    # 检查原歌词是否已有行级时间戳
    has_line_ts = any(
        line.start is not None or (line.words and line.words[0].start is not None)
        for line in orig_lines
    )

    # 先确定每一行的起止时间窗口 [line_start, line_end]
    line_windows: list[tuple[int, int]] = []
    if has_line_ts:
        starts: list[int | None] = []
        ends: list[int | None] = []
        for line in orig_lines:
            s = line.words[0].start if line.words and line.words[0].start is not None else line.start
            e = line.words[-1].end if line.words and line.words[-1].end is not None else line.end
            starts.append(s)
            ends.append(e)

        for idx in range(len(orig_lines)):
            s = starts[idx]
            if s is None:
                s = ends[idx - 1] if idx > 0 and ends[idx - 1] is not None else (0 if idx == 0 else line_windows[-1][1])
            e = ends[idx]
            if e is None:
                next_s = next((starts[k] for k in range(idx + 1, len(orig_lines)) if starts[k] is not None), None)
                e = next_s if next_s is not None and next_s > s else min(duration_ms, s + 5000)
            e = max(e, s + 200)
            line_windows.append((s, e))
    else:
        # 纯文本歌词无行时间戳：若 ASR 存在，用全局对齐先估行窗；否则用音频静音分句
        line_weights = [max(len("".join(w.text for w in line.words).strip()), 1) for line in orig_lines]
        line_windows = audio_analysis.segment_lines_by_silence(line_weights)

    new_orig_lines = LyricsData([])
    asr_cursor = 0

    for line_idx, (line, (win_start, win_end)) in enumerate(zip(orig_lines, line_windows, strict=True)):
        raw_text = "".join(w.text for w in line.words)
        if not raw_text.strip():
            continue

        tokens = tokenize_lyric_line(raw_text)
        n_tok = len(tokens)
        stats.total_tokens += n_tok

        # 在当前行时间窗内截取候选 ASR 片段
        window_asr: list[_ASRToken] = []
        window_indices: list[int] = []
        if asr_tokens:
            search_start = max(0, win_start - window_pad_ms)
            search_end = min(duration_ms, win_end + window_pad_ms)
            for idx in range(asr_cursor, len(asr_tokens)):
                aw = asr_tokens[idx].word
                if aw.end_ms < search_start:
                    continue
                if aw.start_ms > search_end:
                    break
                window_asr.append(asr_tokens[idx])
                window_indices.append(idx)

        mapping = _dp_align_window(tokens, window_asr, match_threshold=match_threshold) if window_asr else [None] * n_tok

        # 1. 先填入所有 ASR 命中的锚点时间戳
        assigned: list[tuple[int, int] | None] = [None] * n_tok
        last_global_asr_idx = asr_cursor
        for i, mapped_local in enumerate(mapping):
            if mapped_local is not None:
                aw = window_asr[mapped_local].word
                # 若原行有时间戳，防止极端漂移超出邻行范围
                if has_line_ts:
                    clamp_lo = max(0, win_start - 1500)
                    clamp_hi = min(duration_ms, win_end + 1500)
                    if aw.end_ms < clamp_lo or aw.start_ms > clamp_hi:
                        continue
                assigned[i] = (aw.start_ms, max(aw.start_ms + 30, aw.end_ms))
                stats.asr_matched += 1
                last_global_asr_idx = max(last_global_asr_idx, window_indices[mapped_local])

        # 更新单调指针（留少量余量防止跨句边界遗漏）
        if last_global_asr_idx > asr_cursor:
            asr_cursor = max(asr_cursor, last_global_asr_idx - 2)

        # 2. 对未命中的连续失配区间进行填补：
        #    - 短失配（1~2字且前后均有锚点、跨度合理）-> 前后锚点直接夹逼推断
        #    - 多字失配或无锚点边界 -> 响度与静音间隔辅助切分
        i = 0
        while i < n_tok:
            if assigned[i] is not None:
                i += 1
                continue
            j = i
            while j < n_tok and assigned[j] is None:
                j += 1
            gap_count = j - i
            prev_anchor = assigned[i - 1] if i > 0 else None
            next_anchor = assigned[j] if j < n_tok else None

            gap_start = prev_anchor[1] if prev_anchor is not None else win_start
            gap_end = next_anchor[0] if next_anchor is not None else win_end
            if gap_end <= gap_start + gap_count * 25:
                gap_end = max(win_end, gap_start + gap_count * 120)

            weights = [tokens[k].weight for k in range(i, j)]
            use_direct_infer = (
                prev_anchor is not None
                and next_anchor is not None
                and gap_count <= 2
                and (gap_end - gap_start) <= 2200
            )

            if use_direct_infer:
                # 前后字都匹配上：直接由前后锚点夹逼推断中间失配字的时间戳
                total_w = sum(weights)
                acc = 0.0
                span = max(gap_end - gap_start, gap_count * 30)
                for offset, w in enumerate(weights):
                    s = gap_start + int(round(span * acc / total_w))
                    acc += w
                    e = gap_start + int(round(span * acc / total_w))
                    assigned[i + offset] = (s, max(s + 25, e))
                stats.anchor_inferred += gap_count
            else:
                # 较多失配或缺少边界锚点：结合响度包络、静音跳过与音节起音峰确定逐字时间
                alloc = audio_analysis.allocate_syllable_timestamps(gap_start, gap_end, gap_count, weights=weights)
                for offset, (s, e) in enumerate(alloc):
                    assigned[i + offset] = (s, e)
                stats.loudness_assisted += gap_count

            i = j

        # 3. 单调递增整理，确保时间不倒流且不越过下一行起点
        next_line_start = line_windows[line_idx + 1][0] if line_idx + 1 < len(line_windows) else duration_ms
        words_out: list[LyricsWord] = []
        prev_end = 0
        for tok, ts_pair in zip(tokens, assigned, strict=True):
            assert ts_pair is not None
            s, e = ts_pair
            if words_out and s < prev_end:
                s = prev_end
            if e <= s:
                e = s + 30
            if has_line_ts and next_line_start > s and e > next_line_start:
                e = max(s + 20, next_line_start)
            words_out.append(LyricsWord(start=s, end=e, text=tok.display))
            prev_end = e

        final_line_start = words_out[0].start if words_out else win_start
        final_line_end = words_out[-1].end if words_out else win_end
        new_orig_lines.append(LyricsLine(start=final_line_start, end=final_line_end, words=words_out))

    result[target_track] = new_orig_lines
    result.types[target_track] = LyricsType.VERBATIM
    return result, stats
