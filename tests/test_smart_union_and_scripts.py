"""全离线合成样例测试（绕过全部外部 API）：
1. 原有歌词 × 爬取歌词 5×5 = 25 种轨道排列组合并集合并 + 原文/注音均逐字、翻译不逐字；
2. 罗马音/注音 vs 英文原文分类器；
3. 分轨匹配度（排除翻译 ts 干扰）与严格多版本（不同前奏 / 循环次数 / 中段间奏 / 时长）拒绝校验；
4. 离线蒙文（西里尔 ↔ 回鹘式 / 拉丁注音）与藏文（威利 / 拉丁注音）规则转换。
"""

from __future__ import annotations

import itertools
import re

import numpy as np
import pytest

from LDDC.common.models import Lyrics, LyricsData, LyricsLine, LyricsType, LyricsWord, SongInfo, Source
from LDDC.core.processor import (
    DetectedLanguage,
    ScriptConvertMode,
    TrackScript,
    classify_track_script,
    convert_script_text,
    cyrillic_to_traditional_mongolian,
    detect_text_language,
    format_enhanced_lrc,
    is_romanization_text,
    latin_to_cyrillic_mongolian,
    latin_to_traditional_mongolian,
    mongolian_to_latin,
    tibetan_to_phonetic,
    tibetan_to_wylie,
    traditional_to_cyrillic_mongolian,
)
from LDDC.core.smart import (
    analyze_pcm_loudness,
    merge_lyrics_union,
    parse_embedded_lyrics,
    verify_lyrics_match,
)
from LDDC.core.smart.lyrics_verifier import _check_timing_alignment

# 5 种目标轨道组合
TRACK_COMBOS: list[tuple[str, tuple[str, ...]]] = [
    ("orig_only", ("orig",)),
    ("orig_ts", ("orig", "ts")),
    ("orig_ts_roma", ("orig", "ts", "roma")),
    ("roma_only", ("roma",)),
    ("roma_ts", ("roma", "ts")),
]

# 合成的藏语样例歌词（4 句，每句含原文、中文翻译、拉丁注音及起止时间戳）
_SYNTH_LINES = [
    (
        1000,
        4200,
        [("ཁྱོད་", 1000, 1400), ("རང་", 1400, 1800), ("ངའི་", 1800, 2200), ("ནང་", 2200, 2600), ("མི་", 2600, 3000), ("ལ་", 3000, 3400), ("གྱུར་", 3400, 3800), ("བ་།", 3800, 4200)],
        "小黄你被我捡回家",
        "khyö rang nga'i nang mi la gyur wa",
    ),
    (
        5000,
        7800,
        [("ཉི་", 5000, 5400), ("མ་", 5400, 5800), ("དང་", 5800, 6200), ("ཟླ་", 6200, 6600), ("བ་", 6600, 7000), ("ཤར་", 7000, 7400), ("སོང་", 7400, 7800)],
        "太阳和月亮升起来了",
        "nyi ma dang da wa shar song",
    ),
    (
        8600,
        11400,
        [("སེམས་", 8600, 9000), ("པ་", 9000, 9400), ("དགའ་", 9400, 9800), ("པོ་", 9800, 10200), ("བྱུང་", 10200, 10800), ("སོང་", 10800, 11400)],
        "心里感到好开心",
        "sem pa ga po jung song",
    ),
    (
        12200,
        15000,
        [("རི་", 12200, 12600), ("བོ་", 12600, 13000), ("མཐོན་", 13000, 13500), ("པོ་", 13500, 14000), ("འདི་", 14000, 14500), ("ལ་", 14500, 15000)],
        "在这座高山之上",
        "ri wo thön po di la",
    ),
]


def _make_synth_audio_analysis():
    sr = 16000
    pcm = np.zeros(sr * 17, dtype=np.float32)
    for s_ms, e_ms, _, _, _ in _SYNTH_LINES:
        s_i = int(sr * s_ms / 1000)
        e_i = int(sr * e_ms / 1000)
        t = np.linspace(0, (e_ms - s_ms) / 1000.0, e_i - s_i, endpoint=False)
        pcm[s_i:e_i] = 0.3 * np.sin(2 * np.pi * 320 * t)
    return analyze_pcm_loudness(pcm, sample_rate=sr)


def _fmt_ts(ms: int) -> str:
    m, rem = divmod(ms, 60000)
    s, rem_ms = divmod(rem, 1000)
    return f"{m:02d}:{s:02d}.{rem_ms // 10:02d}"


def _build_embedded_lrc_text(tracks: tuple[str, ...]) -> str:
    """生成原始内嵌普通逐行 LRC 文本（模拟真实用户文件，经 parse_embedded_lyrics 自动分轨）."""
    lines: list[str] = []
    for s_ms, _e_ms, orig_words, ts_text, roma_text in _SYNTH_LINES:
        ts_str = _fmt_ts(s_ms)
        if "orig" in tracks:
            lines.append(f"[{ts_str}]{''.join(w for w, _, _ in orig_words)}")
        if "ts" in tracks:
            lines.append(f"[{ts_str}]{ts_text}")
        if "roma" in tracks:
            lines.append(f"[{ts_str}]{roma_text}")
    return "\n".join(lines)


def _build_crawled_lyrics(tracks: tuple[str, ...], *, verbatim_orig: bool = True, verbatim_roma: bool = False) -> Lyrics:
    """绕过外部 API，构造合成爬取歌词对象（可选 orig 逐字、roma 逐行等真实平台场景）."""
    info = SongInfo(Source.QM, title="小黄", duration=16000)
    lyr = Lyrics(info)
    if "orig" in tracks:
        if verbatim_orig:
            lyr["orig"] = LyricsData(
                [LyricsLine(s, e, [LyricsWord(ws, we, wt) for wt, ws, we in words]) for s, e, words, _, _ in _SYNTH_LINES],
            )
            lyr.types["orig"] = LyricsType.VERBATIM
        else:
            lyr["orig"] = LyricsData(
                [LyricsLine(s, e, [LyricsWord(s, e, "".join(wt for wt, _, _ in words))]) for s, e, words, _, _ in _SYNTH_LINES],
            )
            lyr.types["orig"] = LyricsType.LINEBYLINE
    if "ts" in tracks:
        lyr["ts"] = LyricsData([LyricsLine(s, e, [LyricsWord(s, e, ts)]) for s, e, _, ts, _ in _SYNTH_LINES])
        lyr.types["ts"] = LyricsType.LINEBYLINE
    if "roma" in tracks:
        if verbatim_roma:
            roma_lines = LyricsData([])
            for s, e, words, _, roma_txt in _SYNTH_LINES:
                toks = roma_txt.split(" ")
                rw = []
                for idx, tok in enumerate(toks):
                    ws = words[idx][1] if idx < len(words) else s
                    we = words[idx][2] if idx < len(words) else e
                    rw.append(LyricsWord(ws, we, tok + (" " if idx < len(toks) - 1 else "")))
                roma_lines.append(LyricsLine(s, e, rw))
            lyr["roma"] = roma_lines
            lyr.types["roma"] = LyricsType.VERBATIM
        else:
            lyr["roma"] = LyricsData([LyricsLine(s, e, [LyricsWord(s, e, roma)]) for s, e, _, _, roma in _SYNTH_LINES])
            lyr.types["roma"] = LyricsType.LINEBYLINE
    return lyr


_ENHANCED_TAG_RE = re.compile(r"<\d{2}:\d{2}\.\d{2}>")


class TestAll25TrackCombinations:
    """完整测试 5×5 = 25 种原有歌词 × 爬取歌词排列组合."""

    @pytest.mark.parametrize(
        ("emb_name", "emb_tracks", "crw_name", "crw_tracks"),
        [(en, et, cn, ct) for (en, et), (cn, ct) in itertools.product(TRACK_COMBOS, TRACK_COMBOS)],
        ids=[f"emb[{en}]__crw[{cn}]" for (en, _), (cn, _) in itertools.product(TRACK_COMBOS, TRACK_COMBOS)],
    )
    def test_25_combinations_union_and_verbatim_rules(
        self,
        emb_name: str,
        emb_tracks: tuple[str, ...],
        crw_name: str,
        crw_tracks: tuple[str, ...],
    ) -> None:
        _ = emb_name, crw_name
        local_info = SongInfo(Source.Local, title="小黄", duration=16000)
        embedded = parse_embedded_lyrics(_build_embedded_lrc_text(emb_tracks), local_info)
        # 1. 验证 parse_embedded_lyrics 自动识别出的轨道与预期 100% 一致
        assert set(embedded.keys()) == set(emb_tracks)

        crawled = _build_crawled_lyrics(crw_tracks, verbatim_orig=("orig" in crw_tracks), verbatim_roma=False)

        # 2. 同版本校验必须通过（且不依赖翻译 ts）
        ver = verify_lyrics_match(embedded, crawled)
        assert ver.is_match, f"同版本应通过校验，实际拒绝原因: {ver.reason} (ver={ver})"

        # 3. 并集合并（必要时用离线合成音频响度分析兜底）
        audio_analysis = _make_synth_audio_analysis()
        merged, report = merge_lyrics_union(embedded, crawled, audio_analysis=audio_analysis)

        expected_union = set(emb_tracks) | set(crw_tracks)
        assert set(report.tracks_present) == expected_union

        # 4. 原文与注音都必须逐字，翻译必须不逐字
        if "orig" in expected_union:
            assert report.orig_verbatim
            assert merged.types["orig"] == LyricsType.VERBATIM
        if "roma" in expected_union:
            assert report.roma_verbatim
            assert merged.types["roma"] == LyricsType.VERBATIM
        if "ts" in expected_union:
            assert report.ts_plain
            assert merged.types["ts"] != LyricsType.VERBATIM

        # 5. 格式化输出检查：无双时间戳 ><、原文与注音均带 <>、翻译无 <>
        lrc_text, detected_lang = format_enhanced_lrc(merged)
        assert detected_lang == DetectedLanguage.OTHER
        assert "><" not in lrc_text

        out_lines = [ln for ln in lrc_text.splitlines() if ln.strip()]
        assert len(out_lines) == len(_SYNTH_LINES) * len(expected_union)

        expected_order = [k for k in ("orig", "ts", "roma") if k in expected_union]
        step = len(expected_order)
        for line_i in range(len(_SYNTH_LINES)):
            group = out_lines[line_i * step : (line_i + 1) * step]
            # 同句所有轨道行首时间戳必须完全相同
            prefixes = [g[:10] for g in group]
            assert len(set(prefixes)) == 1
            for track_key, formatted_line in zip(expected_order, group, strict=True):
                has_angle_tags = bool(_ENHANCED_TAG_RE.search(formatted_line))
                if track_key in ("orig", "roma"):
                    assert has_angle_tags, f"{track_key} 行必须包含逐字时间戳: {formatted_line}"
                else:
                    assert not has_angle_tags, f"翻译行 ts 不应包含逐字时间戳: {formatted_line}"


class TestRomanizationVsEnglishClassifier:
    def test_distinguishes_romanization_from_english(self) -> None:
        roma_samples = [
            "khyö rang nga'i nang mi la gyur wa\nnyi ma dang da wa shar song",
            "sain bainuu minii mongol tenger gazar khair setgel",
            "kimi no na wa yume no naka de hikari wo sagashite iru",
            "saranghae neo eopsi jigeum eodi isseo gomawo",
            "guo le hua qi cai suan guo man zhi di feng qi shi",
        ]
        for sample in roma_samples:
            is_roma, score, reason = is_romanization_text(sample)
            assert is_roma, f"应识别为注音/罗马音，却判为英文: {sample} (score={score}, {reason})"
            assert detect_text_language(sample) == DetectedLanguage.OTHER

        english_samples = [
            "When you feel alone in the dark tonight\nHold my hand and never let me go",
            "I know that we could shine so bright\nThrough all the memories we keep inside our heart",
            "Don't say goodbye before the morning light\nYou're everything I've ever wanted in my life",
        ]
        for sample in english_samples:
            is_roma, score, reason = is_romanization_text(sample)
            assert not is_roma, f"应识别为英文原文，却误判为注音: {sample} (score={score}, {reason})"
            assert detect_text_language(sample) == DetectedLanguage.ENGLISH

    def test_single_and_dual_track_script_classification(self) -> None:
        lines = [LyricsLine(0, 1000, [LyricsWord(0, 1000, "khyö rang nga'i nang mi la gyur wa")])]
        assert classify_track_script(lines) == TrackScript.ROMANIZATION


class TestStrictMultiVersionAndNoTranslationLeak:
    @pytest.mark.parametrize("swap_tracks", [False, True])
    def test_plain_and_verbatim_match_last_start_despite_held_note(self, swap_tracks: bool) -> None:
        info = SongInfo(Source.Local, duration=284000)
        plain = parse_embedded_lyrics("[00:00.00]走过长长的街\n[04:28.03]都有你打马走过", info)
        verbatim = parse_embedded_lyrics(
            "[00:00.00]<00:00.00>走过<00:01.00>长长的街<00:02.00>\n"
            "[04:28.03]<04:28.03>都<04:28.94>有<04:29.23>你<04:30.37>打<04:30.83>马"
            "<04:31.48>走<04:37.13>过<04:43.97>",
            info,
        )
        assert plain.types["orig"] == LyricsType.LINEBYLINE
        assert verbatim.types["orig"] == LyricsType.VERBATIM
        assert plain["orig"][-1].start == verbatim["orig"][-1].start == 268030
        assert plain["orig"][-1].end is None
        assert verbatim["orig"][-1].words[-1].end == 283970

        result = verify_lyrics_match(verbatim, plain) if swap_tracks else verify_lyrics_match(plain, verbatim)
        assert result.is_match
        assert result.range_score == 1.0
        assert result.first_ts_diff_ms == result.median_line_diff_ms == result.p90_line_diff_ms == result.end_ts_diff_ms == 0

    @pytest.mark.parametrize(
        ("difference", "reason", "metric", "expected"),
        [
            ("intro", "前奏", "first_ts_diff_ms", 3501),
            ("interlude", "P90", "p90_line_diff_ms", 4501),
            ("last_start", "尾句", "end_ts_diff_ms", 5001),
            ("duration", "时长", "duration_diff_ms", 5001),
            ("extra_chorus_block", "循环", "line_count_ratio", 0.7692),
        ],
    )
    def test_rejects_smallest_excess_drift_and_extra_chorus_block(
        self, difference: str, reason: str, metric: str, expected: int | float,
    ) -> None:
        plain = Lyrics(SongInfo(Source.Local, duration=110000))
        candidate = Lyrics(SongInfo(Source.QM, duration=115001 if difference == "duration" else 110000))
        plain["orig"] = LyricsData([
            LyricsLine(i * 4000, None, [LyricsWord(i * 4000, None, f"长街回声{i}归来")])
            for i in range(20)
        ])
        candidate["orig"] = LyricsData([])
        for i, line in enumerate(plain["orig"]):
            shift = 0
            if difference == "intro":
                shift = 3501
            elif difference == "interlude" and i >= 10:
                shift = 4501
            elif difference == "last_start" and i == 19:
                shift = 5001
            elif difference == "extra_chorus_block" and i >= 11:
                shift = 24000
            start = i * 4000 + shift
            end = start + 1000
            candidate["orig"].append(LyricsLine(start, end, [LyricsWord(start, end, line.words[0].text)]))
        if difference == "extra_chorus_block":
            for index, line in enumerate(plain["orig"][5:11], start=11):
                start = index * 4000
                end = start + 1000
                candidate["orig"].insert(index, LyricsLine(start, end, [LyricsWord(start, end, line.words[0].text)]))

        result = verify_lyrics_match(plain, candidate)
        assert not result.is_match
        assert reason in result.reason
        assert getattr(result, metric) == expected

    def test_tolerates_one_extra_verbatim_line_with_aligned_timestamps(self) -> None:
        plain_lines = [f"[00:{i * 2:02d}.00]长街回声{i}归来" for i in range(20)]
        verbatim_lines = [
            f"[00:{i * 2:02d}.00]<00:{i * 2:02d}.00>长街<00:{i * 2:02d}.50>回声{i}归来<00:{i * 2 + 1:02d}.00>"
            for i in range(20)
        ]
        verbatim_lines.insert(5, "[00:09.10]<00:09.10>啦<00:09.40>啦<00:09.80>")
        plain = parse_embedded_lyrics("\n".join(plain_lines), SongInfo(Source.Local, duration=41000))
        verbatim = parse_embedded_lyrics("\n".join(verbatim_lines), SongInfo(Source.QM, duration=41000))

        assert plain.types["orig"] == LyricsType.LINEBYLINE
        assert verbatim.types["orig"] == LyricsType.VERBATIM
        assert len(plain["orig"]) == 20
        assert len(verbatim["orig"]) == 21
        result = verify_lyrics_match(plain, verbatim)
        assert result.is_match
        assert result.line_count_ratio == 0.9524
        assert result.p90_line_diff_ms == result.end_ts_diff_ms == 0

    def test_p90_includes_tail_start_drift_when_no_lines_pair(self) -> None:
        plain = [LyricsLine(start, None, [LyricsWord(start, None, "歌词")]) for start in (0, 10000)]
        candidate = [LyricsLine(start, None, [LyricsWord(start, None, "歌词")]) for start in (0, 8000, 14800)]
        _, first_diff, median_diff, p90_diff, tail_diff, reason = _check_timing_alignment(plain, candidate, [])
        assert first_diff == median_diff == 0
        assert p90_diff == tail_diff == 4800
        assert "P90" in reason

    def test_translation_differences_do_not_affect_match_score(self) -> None:
        emb = _build_crawled_lyrics(("orig", "ts"), verbatim_orig=False)
        cand = _build_crawled_lyrics(("orig", "ts"), verbatim_orig=True)
        # 故意把候选版本的中文翻译改成截然不同的译文
        cand["ts"] = LyricsData(
            [LyricsLine(s, e, [LyricsWord(s, e, f"完全不同风格的另一版译文{i}")]) for i, (s, e, _, _, _) in enumerate(_SYNTH_LINES)],
        )
        ver = verify_lyrics_match(emb, cand)
        assert ver.is_match
        assert ver.orig_score is not None and ver.orig_score >= 0.99

    def test_rejects_different_intro_chorus_repeat_interlude_and_duration(self) -> None:
        base_info = SongInfo(Source.Local, title="小黄", duration=16000)
        embedded = parse_embedded_lyrics(_build_embedded_lrc_text(("orig", "ts")), base_info)

        # 1. 前奏长了 6 秒 -> 拒绝
        shifted_intro = Lyrics(SongInfo(Source.QM, title="小黄 (前奏加长版)", duration=16000))
        shifted_intro["orig"] = LyricsData(
            [LyricsLine(s + 6000, e + 6000, [LyricsWord(s + 6000, e + 6000, "".join(w for w, _, _ in words))]) for s, e, words, _, _ in _SYNTH_LINES],
        )
        ver_intro = verify_lyrics_match(embedded, shifted_intro)
        assert not ver_intro.is_match
        assert "前奏" in ver_intro.reason

        # 2. 副歌多循环了一倍（4 行变 8 行，尾句偏移）-> 拒绝
        extra_repeat = Lyrics(SongInfo(Source.QM, title="小黄 (Live 加长版)", duration=16000))
        dup_lines = [
            LyricsLine(s, e, [LyricsWord(s, e, "".join(w for w, _, _ in words))]) for s, e, words, _, _ in _SYNTH_LINES
        ] + [
            LyricsLine(s + 16000, e + 16000, [LyricsWord(s + 16000, e + 16000, "".join(w for w, _, _ in words))]) for s, e, words, _, _ in _SYNTH_LINES
        ]
        extra_repeat["orig"] = LyricsData(dup_lines)
        ver_repeat = verify_lyrics_match(embedded, extra_repeat)
        assert not ver_repeat.is_match

        # 3. 前半段一样但中间多了一段 8 秒间奏（后半段整体漂移 8 秒）-> 拒绝
        mid_interlude = Lyrics(SongInfo(Source.QM, title="小黄 (间奏不同版)", duration=16000))
        mid_lines = []
        for idx, (s, e, words, _, _) in enumerate(_SYNTH_LINES):
            shift = 8000 if idx >= 2 else 0
            mid_lines.append(LyricsLine(s + shift, e + shift, [LyricsWord(s + shift, e + shift, "".join(w for w, _, _ in words))]))
        mid_interlude["orig"] = LyricsData(mid_lines)
        ver_mid = verify_lyrics_match(embedded, mid_interlude)
        assert not ver_mid.is_match

        # 4. 歌曲总时长相差 25 秒 -> 直接拒绝
        diff_duration = _build_crawled_lyrics(("orig", "ts"), verbatim_orig=True)
        diff_duration.info = diff_duration.info.__class__(
            source=Source.QM,
            songinfo=SongInfo(Source.QM, title="小黄", duration=41000),
        )
        ver_dur = verify_lyrics_match(embedded, diff_duration)
        assert not ver_dur.is_match
        assert "时长" in ver_dur.reason


class TestOfflineScriptConverters:
    def test_mongolian_cyrillic_traditional_and_latin(self) -> None:
        cyr = "би монгол хүн тэнгэр газар хайр дуу"
        trad = cyrillic_to_traditional_mongolian(cyr)
        assert "ᠮᠣᠩᠭᠣᠯ" in trad
        assert "ᠲᠩᠷᠢ" in trad
        assert "ᠬᠠᠶᠢᠷ᠎ᠠ" in trad

        back_cyr = traditional_to_cyrillic_mongolian(trad)
        assert back_cyr == cyr

        latin = mongolian_to_latin("сайн байна монгол")
        assert latin == "sain baina mongol"

        # 验证带 LRC 时间戳的转换不会破坏时间戳
        lrc_in = "[00:12.34]би монгол хүн"
        lrc_out = convert_script_text(lrc_in, ScriptConvertMode.MONGOL_CYR_TO_TRAD)
        assert lrc_out.startswith("[00:12.34]")
        assert "ᠮᠣᠩᠭᠣᠯ" in lrc_out

    def test_tibetan_wylie_and_phonetic(self) -> None:
        tib = "ཁྱོད་རང་ངའི་ནང་མི་ལ་གྱུར་བ་།"
        wylie = tibetan_to_wylie(tib)
        assert "khyod" in wylie
        assert "rang" in wylie
        assert "nang" in wylie

        phonetic = tibetan_to_phonetic(tib)
        for token in ("khyö", "rang", "nga'i", "nang", "mi", "la", "wa"):
            assert token in phonetic, f"预期藏语注音包含 {token}，实际输出: {phonetic}"

    def test_mongolian_latin_romanization_dedup_rehome_and_offline_hudum(self) -> None:
        # 1. 蒙语拉丁注音不能误判为英文
        sample = "sumeih zeregleend gegee anirlaad"
        is_roma, score, _ = is_romanization_text(sample)
        assert is_roma, f"蒙语拉丁注音应判为注音 (score={score})"
        assert detect_text_language(sample) == DetectedLanguage.OTHER

        # 2. 原文与注音同为蒙语拉丁注音时，合并与导出均自动去重，不输出两遍
        emb = parse_embedded_lyrics(
            "[00:16.48]sumeih zeregleend gegee anirlaad\n[00:16.48]朦胧的迷雾中闪耀着光芒",
            SongInfo(Source.Local, title="蒙语样例", duration=30000),
        )
        assert set(emb.keys()) == {"roma", "ts"}

        crawled = Lyrics(SongInfo(Source.QM, title="蒙语样例", duration=30000))
        crawled["orig"] = LyricsData([
            LyricsLine(
                16480,
                24030,
                [
                    LyricsWord(16480, 17320, "sumeih "),
                    LyricsWord(17320, 20650, "zeregleend "),
                    LyricsWord(20650, 21840, "gegee "),
                    LyricsWord(21840, 24030, "anirlaad"),
                ],
            ),
        ])
        crawled.types["orig"] = LyricsType.VERBATIM
        crawled["ts"] = LyricsData([LyricsLine(16480, 24030, [LyricsWord(16480, 24030, "朦胧的迷雾中闪耀着光芒")])])
        crawled.types["ts"] = LyricsType.LINEBYLINE

        merged, report = merge_lyrics_union(emb, crawled)
        assert set(merged.keys()) == {"orig", "ts"}
        assert "roma" not in merged
        assert report.orig_verbatim is True

        lrc_out, lang = format_enhanced_lrc(merged)
        assert lang == DetectedLanguage.OTHER
        out_lines = [ln for ln in lrc_out.splitlines() if ln.strip()]
        assert len(out_lines) == 2
        assert out_lines[0] == "[00:16.48]<00:16.48>sumeih <00:17.32>zeregleend <00:20.65>gegee <00:21.84>anirlaad<00:24.03>"
        assert out_lines[1] == "[00:16.48]朦胧的迷雾中闪耀着光芒"

        # 3. 若内嵌是真实西里尔蒙文原文，而云端误把拉丁注音放在 orig，合并时应归位成 orig + roma + ts
        emb_cyr = parse_embedded_lyrics(
            "[00:16.48]сүмэйх зэрэглээнд гэгээ анирлаад\n[00:16.48]朦胧的迷雾中闪耀着光芒",
            SongInfo(Source.Local, title="蒙语样例", duration=30000),
        )
        assert set(emb_cyr.keys()) == {"orig", "ts"}
        merged_full, report_full = merge_lyrics_union(emb_cyr, crawled)
        assert set(merged_full.keys()) == {"orig", "ts", "roma"}
        assert report_full.orig_verbatim and report_full.roma_verbatim

        # 4. 离线蒙语拉丁注音 -> 西里尔 / 回鹘式传统蒙文，且安全保留逐字 <mm:ss.xx> 标签
        cyr = latin_to_cyrillic_mongolian(sample)
        assert "гэгээ" in cyr and "анирлаад" in cyr
        hudum = latin_to_traditional_mongolian(sample)
        assert any("\u1820" <= ch <= "\u1877" for ch in hudum)

        enhanced_in = "[00:16.48]<00:16.48>sumeih <00:17.32>zeregleend <00:20.65>gegee <00:21.84>anirlaad<00:24.03>"
        converted = convert_script_text(enhanced_in, ScriptConvertMode.MONGOL_LATIN_TO_TRAD)
        assert converted.startswith("[00:16.48]<00:16.48>")
        assert "<00:17.32>" in converted and "<00:20.65>" in converted and converted.endswith("<00:24.03>")
        assert any("\u1820" <= ch <= "\u1877" for ch in converted)
