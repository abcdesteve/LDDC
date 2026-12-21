"""全面测试改造后的核心引擎与 Fluent UI."""

from __future__ import annotations

import os
import struct
import wave
from pathlib import Path

import numpy as np
import pytest

from LDDC.common.models import Lyrics, LyricsData, LyricsLine, LyricsType, LyricsWord, SongInfo, Source
from LDDC.core.processor import (
    CreditCleanMode,
    DetectedLanguage,
    LineCategory,
    ProcessOptions,
    ZhConvertMode,
    classify_lyric_texts,
    clean_lrc_text,
    clean_lyrics_object,
    collapse_double_enhanced_timestamps,
    convert_zh_lyrics,
    convert_zh_text,
    detect_text_language,
    format_enhanced_lrc,
    process_and_format_lyrics,
)
from LDDC.core.smart import (
    ASRWord,
    OutputMode,
    align_lyrics_to_audio,
    analyze_pcm_loudness,
    parse_embedded_lyrics,
    save_processed_lyrics,
    verify_lyrics_match,
)
from LDDC.core.song_info import inspect_embedded_lyrics, parse_drop_infos, read_lyrics, write_lyrics


def _make_sample_wav(path: Path, duration_sec: float = 2.0, sr: int = 16000) -> None:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    sig = (0.25 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(sig.tobytes())


class TestCreditCleaner:
    SAMPLE = [
        ("[00:00.00]主角 (《主角》电视剧主题曲) - 王菲", 1),
        ("[00:02.67]词：赖婷", 1),
        ("[00:03.38]曲：范炜", 1),
        ("[00:04.09]编曲：范炜", 1),
        ("[00:04.98]和声：王娅丁/王子旭/吴磊", 2),
        ("[00:07.29]人声录音师：吴澎", 2),
        ("[00:08.72]人声录音棚：薛峰工作室", 2),
        ("[00:10.68]花脸：李云", 2),
        ("[00:11.57]板胡：侯伟", 2),
        ("[00:12.46]和声/戏曲录音师：王子旭", 2),
        ("[00:14.59]和声/戏曲录音棚：西安时间领域录音棚", 2),
        ("[00:17.80]弦乐：国际首席爱乐乐团", 2),
        ("[00:19.76]弦乐监制：李朋", 2),
        ("[00:21.00]弦乐录音师：王昆", 2),
        ("[00:22.43]弦乐录音棚：北京2946录音棚", 2),
        ("[00:24.56]混音/母带工程师：吴澎", 2),
        ("[00:26.52]制作统筹：吴澎", 2),
        ("[00:27.77]制作人：孙浩", 2),
        ("[00:28.84]监制：孙浩", 2),
        ("[00:28.94]【未经著作权人许可不得翻唱翻录或使用】", 2),
        ("[00:29.10]QQ音乐享有歌词的著作权", 2),
        ("[00:29.73]过了花期 才算果满枝低", 0),
    ]

    def test_sample_classification_and_three_modes(self) -> None:
        raw_lrc = "\n".join(line for line, _ in self.SAMPLE)

        # 1. 不修改（保留 0 + 1 + 2）
        keep_all = clean_lrc_text(raw_lrc, CreditCleanMode.NONE)
        assert len(keep_all.splitlines()) == len(self.SAMPLE)

        # 2. 保留核心信息与正文（保留 0 + 1）
        keep_core = clean_lrc_text(raw_lrc, CreditCleanMode.KEEP_CORE).splitlines()
        assert len(keep_core) == 5
        assert "王菲" in keep_core[0]
        assert "词：赖婷" in keep_core[1]
        assert "曲：范炜" in keep_core[2]
        assert "编曲：范炜" in keep_core[3]
        assert "过了花期" in keep_core[4]

        # 3. 仅保留歌词（保留 0）
        lyrics_only = clean_lrc_text(raw_lrc, CreditCleanMode.LYRICS_ONLY).splitlines()
        assert lyrics_only == ["[00:29.73]过了花期 才算果满枝低"]

    def test_broad_copyright_and_unknown_instrument_rules(self) -> None:
        lines = [
            "夜曲 - 周杰伦",
            "作词：方文山",
            "作曲：周杰伦",
            "马头琴：张三",
            "三味线：李四",
            "（禁止一切商业用途及未经授权翻录）",
            "Copyright © 2026 Example Music All Rights Reserved",
            "一群嗜血的蚂蚁 被腐肉所吸引",
            "出品方：杰威尔音乐",
        ]
        cats = classify_lyric_texts(lines)
        assert [c.value for c in cats] == [1, 1, 1, 2, 2, 2, 2, 0, 2]

    def test_custom_regex_and_synced_lyrics_object_clean(self) -> None:
        lyr = Lyrics(SongInfo(Source.QM, title="demo"))
        lyr["orig"] = LyricsData(
            [
                LyricsLine(0, 1000, [LyricsWord(0, 1000, "特别鸣谢：某某")]),
                LyricsLine(2000, 5000, [LyricsWord(2000, 5000, "Hello world")]),
            ],
        )
        lyr["ts"] = LyricsData(
            [
                LyricsLine(0, 1000, [LyricsWord(0, 1000, "Special thanks")]),
                LyricsLine(2000, 5000, [LyricsWord(2000, 5000, "你好世界")]),
            ],
        )
        cleaned = clean_lyrics_object(lyr, CreditCleanMode.LYRICS_ONLY, custom_patterns=[r"^特别鸣谢"])
        assert len(cleaned["orig"]) == 1
        assert len(cleaned["ts"]) == 1
        assert cleaned["orig"][0].words[0].text == "Hello world"
        assert cleaned["ts"][0].words[0].text == "你好世界"


class TestEnhancedLRCAndZhConvert:
    def test_tibetan_other_language_order_and_verbatim_orig_roma_plain_ts(self) -> None:
        lyr = Lyrics(SongInfo(Source.QM, title="tibetan"))
        lyr["orig"] = LyricsData(
            [
                LyricsLine(
                    32440,
                    36440,
                    [
                        LyricsWord(32440, 32940, "ཁྱོད་"),
                        LyricsWord(32940, 33440, "རང་"),
                        LyricsWord(33440, 33940, "ངའི་"),
                        LyricsWord(33940, 34440, "ནང་"),
                        LyricsWord(34440, 34940, "མི་"),
                        LyricsWord(34940, 35440, "ལ་"),
                        LyricsWord(35440, 35940, "གྱུར་"),
                        LyricsWord(35940, 36440, "བ་།"),
                    ],
                ),
            ],
        )
        lyr["ts"] = LyricsData([LyricsLine(32440, 36440, [LyricsWord(32440, 36440, "小黄你被我捡回家")])])
        lyr["roma"] = LyricsData(
            [
                LyricsLine(
                    32440,
                    36440,
                    [
                        LyricsWord(32440, 32940, "khyö "),
                        LyricsWord(32940, 33440, "rang "),
                        LyricsWord(33440, 33940, "nga'i "),
                        LyricsWord(33940, 34440, "nang "),
                        LyricsWord(34440, 34940, "mi "),
                        LyricsWord(34940, 35440, "la "),
                        LyricsWord(35440, 35940, "gyur "),
                        LyricsWord(35940, 36440, "wa"),
                    ],
                ),
            ],
        )
        lyr.types["orig"] = LyricsType.VERBATIM
        lyr.types["roma"] = LyricsType.VERBATIM

        out, lang = format_enhanced_lrc(lyr)
        assert lang == DetectedLanguage.OTHER
        assert out.splitlines() == [
            "[00:32.44]<00:32.44>ཁྱོད་<00:32.94>རང་<00:33.44>ངའི་<00:33.94>ནང་<00:34.44>མི་<00:34.94>ལ་<00:35.44>གྱུར་<00:35.94>བ་།<00:36.44>",
            "[00:32.44]小黄你被我捡回家",
            "[00:32.44]<00:32.44>khyö <00:32.94>rang <00:33.44>nga'i <00:33.94>nang <00:34.44>mi <00:34.94>la <00:35.44>gyur <00:35.94>wa<00:36.44>",
        ]

    def test_chinese_outputs_orig_only_and_english_outputs_orig_plus_ts(self) -> None:
        # 中文：只保留原文
        zh_lyr = Lyrics(SongInfo(Source.QM, title="zh"))
        zh_lyr["orig"] = LyricsData([LyricsLine(1000, 3000, [LyricsWord(1000, 2000, "过了"), LyricsWord(2000, 3000, "花期")])])
        zh_lyr["ts"] = LyricsData([LyricsLine(1000, 3000, [LyricsWord(1000, 3000, "Past bloom")])])
        zh_lyr["roma"] = LyricsData([LyricsLine(1000, 3000, [LyricsWord(1000, 3000, "guo le hua qi")])])
        zh_lyr.types["orig"] = LyricsType.VERBATIM
        zh_out, zh_lang = format_enhanced_lrc(zh_lyr)
        assert zh_lang == DetectedLanguage.CHINESE
        assert len(zh_out.splitlines()) == 1
        assert "<00:01.00>过了<00:02.00>花期<00:03.00>" in zh_out

        # 英文：原文 + 翻译（忽略注音）
        en_lyr = Lyrics(SongInfo(Source.QM, title="en"))
        en_lyr["orig"] = LyricsData(
            [LyricsLine(1000, 3000, [LyricsWord(1000, 1800, "Hello "), LyricsWord(1800, 3000, "wonderful world")])],
        )
        en_lyr["ts"] = LyricsData([LyricsLine(1000, 3000, [LyricsWord(1000, 3000, "你好美妙的世界")])])
        en_lyr["roma"] = LyricsData([LyricsLine(1000, 3000, [LyricsWord(1000, 3000, "he-lo")])])
        en_lyr.types["orig"] = LyricsType.VERBATIM
        en_out, en_lang = format_enhanced_lrc(en_lyr)
        assert en_lang == DetectedLanguage.ENGLISH
        assert en_out.splitlines() == [
            "[00:01.00]<00:01.00>Hello <00:01.80>wonderful world<00:03.00>",
            "[00:01.00]你好美妙的世界",
        ]

    def test_japanese_detected_as_other_and_zh_convert_preserves_roma(self) -> None:
        assert detect_text_language("君の名は 夢灯籠") == DetectedLanguage.OTHER
        assert convert_zh_text("經過了花期", ZhConvertMode.TO_SIMPLIFIED) == "经过了花期"
        assert convert_zh_text("经过了花期", ZhConvertMode.TO_TRADITIONAL) == "經過了花期"

        lyr = Lyrics(SongInfo(Source.QM, title="ja"))
        lyr["orig"] = LyricsData([LyricsLine(1000, 2000, [LyricsWord(1000, 2000, "夢灯籠の夜")])])
        lyr["ts"] = LyricsData([LyricsLine(1000, 2000, [LyricsWord(1000, 2000, "夢燈籠之夜")])])
        lyr["roma"] = LyricsData([LyricsLine(1000, 2000, [LyricsWord(1000, 2000, "yume tourou no yoru")])])
        converted = convert_zh_lyrics(lyr, ZhConvertMode.TO_SIMPLIFIED)
        assert converted["ts"][0].words[0].text == "梦灯笼之夜"
        assert converted["roma"][0].words[0].text == "yume tourou no yoru"

    def test_single_timestamp_no_double_gap_tags(self) -> None:
        # 构造存在明显字间空隙（end < next_start）的逐字歌词，验证导出为平滑单时间戳
        lyr = Lyrics(SongInfo(Source.KG, title="北方的狼"))
        lyr["orig"] = LyricsData(
            [
                LyricsLine(
                    195840,
                    200040,
                    [
                        LyricsWord(195840, 196040, "走"),
                        LyricsWord(196320, 196520, "在"),
                        LyricsWord(197640, 197840, "无"),
                        LyricsWord(198120, 198320, "垠"),
                        LyricsWord(198720, 198960, "的"),
                        LyricsWord(199040, 199240, "旷"),
                        LyricsWord(199440, 199680, "野"),
                        LyricsWord(199760, 200040, "中"),
                    ],
                ),
            ],
        )
        lyr.types["orig"] = LyricsType.VERBATIM
        out, _ = format_enhanced_lrc(lyr)
        assert "><" not in out
        assert out == "[03:15.84]<03:15.84>走<03:16.32>在<03:17.64>无<03:18.12>垠<03:18.72>的<03:19.04>旷<03:19.44>野<03:19.76>中<03:20.04>"

        # 离线整理工具同样折叠已有双时间戳 LRC
        raw_double = (
            "[03:08.42]<03:08.42>我<03:08.62><03:08.66>是<03:08.86><03:08.98>一<03:09.18>"
            "<03:09.58>匹<03:09.78><03:10.26>来<03:10.50><03:10.54>自<03:10.78><03:10.82>北"
            "<03:11.02><03:11.46>方<03:11.66><03:12.06>的<03:12.34><03:12.58>狼<03:12.86>"
        )
        collapsed = collapse_double_enhanced_timestamps(raw_double)
        assert collapsed == (
            "[03:08.42]<03:08.42>我<03:08.66>是<03:08.98>一<03:09.58>匹<03:10.26>来"
            "<03:10.54>自<03:10.82>北<03:11.46>方<03:12.06>的<03:12.58>狼<03:12.86>"
        )


class TestAudioIOAndFoobarDrop:
    def test_write_wav_lyrics_preserves_mtime_and_lrc_output(self, tmp_path: Path) -> None:
        wav_path = tmp_path / "sample.wav"
        _make_sample_wav(wav_path)

        # 手动设定一个较早的历史修改时间
        old_ts = 1_700_000_000_000_000_000
        os.utime(wav_path, ns=(old_ts, old_ts))
        before_mtime = os.stat(wav_path).st_mtime_ns

        enhanced = "[00:00.50]<00:00.50>测<00:00.80>试<00:01.20>"
        write_lyrics(wav_path, enhanced, preserve_mtime=True)

        after_mtime = os.stat(wav_path).st_mtime_ns
        assert after_mtime == before_mtime
        assert read_lyrics(wav_path) == enhanced
        text, lyr_type = inspect_embedded_lyrics(wav_path)
        assert text == enhanced
        assert lyr_type == LyricsType.VERBATIM

        # 测试 BOTH 输出模式生成同名 .lrc
        song = SongInfo(Source.Local, title="sample", path=wav_path)
        lrc_path, emb_ok = save_processed_lyrics(song, enhanced, None, output_mode=OutputMode.BOTH, preserve_mtime=True)
        assert emb_ok
        assert lrc_path == wav_path.with_suffix(".lrc")
        assert lrc_path.read_text(encoding="utf-8") == enhanced
        assert os.stat(wav_path).st_mtime_ns == before_mtime

    def test_foobar2000_mime_drop_parser(self, tmp_path: Path) -> None:
        from PySide6.QtCore import QByteArray, QMimeData

        wav_path = tmp_path / "fb_track.wav"
        _make_sample_wav(wav_path)

        raw_uri = f"file://{wav_path}".encode("utf-8")
        payload = struct.pack("<II", 0, len(raw_uri)) + raw_uri
        mime = QMimeData()
        mime.setData('application/x-qt-windows-mime;value="foobar2000_playable_location_format"', QByteArray(payload))
        mime.setText("Artist - [Album #01] fb_track")

        songs = parse_drop_infos(mime, first=False)
        assert len(songs) == 1
        assert songs[0].path == wav_path


class TestSmartVerifierAndAligner:
    def test_lyrics_version_verification(self) -> None:
        info = SongInfo(Source.Local, title="主角")
        embedded = parse_embedded_lyrics(
            "[00:29.73]过了花期 才算果满枝低\n[00:35.20]风起时谁记得你",
            info,
        )
        good_cand = parse_embedded_lyrics(
            "[00:00.00]主角 - 王菲\n[00:29.90]<00:29.90>過<00:30.30>了<00:30.60>花<00:31.00>期 <00:31.50>才算果滿枝低<00:34.50>\n[00:35.10]<00:35.10>風起時誰記得你<00:39.00>",
            SongInfo(Source.QM, title="主角"),
        )
        live_shifted = parse_embedded_lyrics(
            "[00:55.00]过了花期 才算果满枝低\n[01:01.00]风起时谁记得你",
            SongInfo(Source.QM, title="主角 Live"),
        )
        wrong_song = parse_embedded_lyrics(
            "[00:29.73]完全不相干的另一首歌词\n[00:35.20]随便写的一句话",
            SongInfo(Source.QM, title="其他"),
        )

        r_good = verify_lyrics_match(embedded, good_cand)
        r_live = verify_lyrics_match(embedded, live_shifted)
        r_wrong = verify_lyrics_match(embedded, wrong_song)

        assert r_good.is_match
        assert r_good.is_verbatim
        assert not r_live.is_match
        assert not r_wrong.is_match

    def test_chinese_fuzzy_pinyin_and_loudness_alignment(self) -> None:
        sr = 16000
        # 构造 5 秒 PCM：0.5~1.8s 与 2.2~4.2s 为有声段，其余为静音
        pcm = np.zeros(sr * 5, dtype=np.float32)
        t1 = np.linspace(0, 1.3, int(sr * 1.3), endpoint=False)
        pcm[int(sr * 0.5) : int(sr * 1.8)] = 0.3 * np.sin(2 * np.pi * 300 * t1)
        t2 = np.linspace(0, 2.0, int(sr * 2.0), endpoint=False)
        pcm[int(sr * 2.2) : int(sr * 4.2)] = 0.35 * np.sin(2 * np.pi * 360 * t2)

        analysis = analyze_pcm_loudness(pcm, sample_rate=sr)
        assert len(analysis.speech_segments) >= 2

        embedded = parse_embedded_lyrics(
            "[00:00.50]过了花期\n[00:02.20]才算果满枝低",
            SongInfo(Source.Local, title="demo", duration=5000),
        )
        # 故意构造错别字/谐音/漏字的 ASR（"锅"+"失配"+"滑"+"七" -> 对应 "过了花期"，第二句完全失配以触发响度辅助）
        asr_words = [
            ASRWord("锅", 520, 780),
            ASRWord("嗯", 820, 1020),  # 失配字，但被前后锚点夹逼
            ASRWord("滑", 1060, 1380),
            ASRWord("七", 1400, 1740),
        ]
        aligned, stats = align_lyrics_to_audio(embedded, analysis, asr_words=asr_words, asr_engine_name="mock")
        assert aligned.types["orig"] == LyricsType.VERBATIM
        assert stats.asr_matched >= 3
        assert stats.anchor_inferred >= 1
        assert stats.loudness_assisted >= 6

        lrc_out, _, _ = process_and_format_lyrics(aligned, ProcessOptions(credit_clean_mode=CreditCleanMode.LYRICS_ONLY))
        assert "<00:00.52>过" in lrc_out
        assert "<00:01.06>花" in lrc_out
        assert "<00:01.40>期" in lrc_out

    def test_english_phonetic_alignment(self) -> None:
        sr = 16000
        pcm = np.full(sr * 4, 0.0, dtype=np.float32)
        t = np.linspace(0, 2.5, int(sr * 2.5), endpoint=False)
        pcm[int(sr * 0.5) : int(sr * 3.0)] = 0.25 * np.sin(2 * np.pi * 260 * t)
        analysis = analyze_pcm_loudness(pcm, sample_rate=sr)

        embedded = parse_embedded_lyrics("[00:00.50]Love you tonight!", SongInfo(Source.Local, title="en", duration=4000))
        asr_words = [
            ASRWord("laff", 550, 950),
            ASRWord("ya", 1000, 1300),
            ASRWord("tonite", 1400, 2200),
        ]
        aligned, stats = align_lyrics_to_audio(embedded, analysis, asr_words=asr_words, asr_engine_name="mock")
        assert aligned.types["orig"] == LyricsType.VERBATIM
        assert stats.asr_matched >= 2
        words = aligned["orig"][0].words
        assert words[0].text == "Love "
        assert words[-1].text == "tonight!"
        assert words[0].start <= words[1].start <= words[2].start


def test_fluent_gui_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """在离屏模式下验证完整 FluentWindow 三页初始化、交互与渲染."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from LDDC.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.show()
    app.processEvents()

    # 测试离线 LRC 整理器交互
    win.searchToolsPage.rawLrcEdit.setPlainText("[00:00.00]词：赖婷\n[00:01.00]监制：孙浩\n[00:02.00]过了花期")
    app.processEvents()
    cleaned = win.searchToolsPage.cleanedLrcEdit.toPlainText()
    assert "词：赖婷" in cleaned
    assert "监制：孙浩" not in cleaned
    assert "过了花期" in cleaned

    # 切换各页面确保无异常
    win.switchTo(win.searchToolsPage)
    app.processEvents()
    win.switchTo(win.settingsPage)
    app.processEvents()
    for card, value in (
        (win.settingsPage.whisperMirrorCard, "https://mirror.example"),
        (win.settingsPage.whisperModelDirCard, str(tmp_path)),
    ):
        card.lineEdit.setText(f" {value} ")
        card.lineEdit.editingFinished.emit()
    win.switchTo(win.workspacePage)
    app.processEvents()
    pipeline_config = win.workspacePage._build_pipeline_config()
    assert pipeline_config.whisper_hf_mirror == "https://mirror.example"
    assert pipeline_config.whisper_model_dir == str(tmp_path)

    win.close()
