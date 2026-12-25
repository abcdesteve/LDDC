"""离线回归测试：同步逐字变色预览播放器 + 智能匹配 7 步开发调试引擎与界面."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

import pytest

from LDDC.common.models import (
    APIResultList,
    Artist,
    Lyrics,
    LyricsData,
    LyricsLine,
    LyricsType,
    LyricsWord,
    SearchInfo,
    SearchType,
    SongInfo,
    Source,
)
from LDDC.core.smart import (
    STEP_ORDER,
    ASREngineType,
    ASRResult,
    ASRWord,
    DebugStepId,
    PipelineConfig,
    SmartDebugSession,
    debug_steps,
    run_debug_step,
)
from LDDC.core.song_info import write_lyrics
from LDDC.gui.components.karaoke_preview import compute_group_playback, parse_lrc_for_preview


def _make_voiced_wav(path: Path, duration_sec: float = 3.0, sr: int = 16000) -> None:
    total = int(duration_sec * sr)
    frames = bytearray()
    for i in range(total):
        t = i / sr
        # 在 [0.4, 1.3] 与 [1.6, 2.6] 两段加入 440Hz 有声信号，中间留静音间隙
        amp = 12000.0 if (0.4 <= t <= 1.3 or 1.6 <= t <= 2.6) else 0.0
        val = int(amp * math.sin(2.0 * math.pi * 440.0 * t))
        frames.extend(struct.pack("<h", val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))


class TestKaraokePreviewParserAndSync:
    def test_single_timestamp_multitrack_parse_and_sweep_progress(self) -> None:
        lrc = (
            "[ti:测试曲]\n"
            "[ar:测试歌手]\n"
            "[00:01.00]<00:01.00>风<00:01.50>吹<00:02.00>过<00:02.50>\n"
            "[00:01.00]The wind blows by\n"
            "[00:01.00]<00:01.00>feng <00:01.50>chui <00:02.00>guo<00:02.50>\n"
            "[00:03.00]第二句普通歌词\n"
        )
        groups = parse_lrc_for_preview(lrc)
        assert len(groups) == 2

        g0 = groups[0]
        assert g0.start_ms == 1000
        assert g0.end_ms == 2500
        assert len(g0.lines) == 3
        assert g0.lines[0].is_verbatim is True
        assert [w.text for w in g0.lines[0].words] == ["风", "吹", "过"]
        assert [(w.start_ms, w.end_ms) for w in g0.lines[0].words] == [(1000, 1500), (1500, 2000), (2000, 2500)]
        assert g0.lines[1].is_verbatim is False
        assert g0.lines[1].text == "The wind blows by"
        assert g0.lines[2].is_verbatim is True

        # 播放前（< 1000ms）不激活任何行
        idx_pre, prog_pre = compute_group_playback(groups, 500)
        assert idx_pre == -1
        assert prog_pre == []

        # 1750ms：第 1 个字已唱完(1.0)，第 2 个字唱到一半(0.5)，第 3 个字未开始(0.0)；普通翻译整行高亮(1.0)
        idx_mid, prog_mid = compute_group_playback(groups, 1750)
        assert idx_mid == 0
        assert prog_mid[0] == pytest.approx([1.0, 0.5, 0.0], abs=1e-4)
        assert prog_mid[1] == [1.0]
        assert prog_mid[2] == pytest.approx([1.0, 0.5, 0.0], abs=1e-4)

        # 3100ms：切到第 2 组普通歌词
        idx_next, prog_next = compute_group_playback(groups, 3100)
        assert idx_next == 1
        assert prog_next == [[1.0]]

    def test_double_timestamp_enhanced_lrc_supported(self) -> None:
        lrc = "[00:02.00]<00:02.00>我<00:02.20><00:02.40>是<00:02.60>"
        groups = parse_lrc_for_preview(lrc)
        assert len(groups) == 1
        words = groups[0].lines[0].words
        assert [(w.text, w.start_ms, w.end_ms) for w in words] == [("我", 2000, 2200), ("是", 2400, 2600)]
        # 在空隙 2300ms 处，“我”已完成，“是”尚未开始
        _, prog = compute_group_playback(groups, 2300)
        assert prog[0] == [1.0, 0.0]


class TestSmartDebugStepsPipeline:
    def test_all_seven_steps_individually_and_prereq_guards(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        wav_path = tmp_path / "风吹过.wav"
        _make_voiced_wav(wav_path, duration_sec=3.0)
        embedded_lrc = "[00:00.40]风吹过草原\n[00:01.60]留下传说"
        write_lyrics(wav_path, embedded_lrc, preserve_mtime=True)

        session = SmartDebugSession()
        cfg = PipelineConfig(sources=(Source.QM,), asr_engine=ASREngineType.BCUT, asr_fallback_enabled=False)

        # 未执行步骤 1 时直接执行步骤 2 应干净失败不抛异常
        r_guard = run_debug_step(session, DebugStepId.CLOUD_SEARCH, cfg)
        assert not r_guard.success
        assert "步骤 1" in r_guard.summary

        # 步骤 1：读取音频与内嵌歌词
        r1 = run_debug_step(session, DebugStepId.LOAD_EMBEDDED, cfg, audio_path=wav_path)
        assert r1.success
        assert session.song_info is not None
        assert session.embedded_lyrics is not None
        assert len(session.embedded_lyrics["orig"]) == 2

        # Mock 步骤 2 的云端搜索与歌词抓取
        mock_song = SongInfo(
            source=Source.QM,
            id="999",
            mid="mid999",
            title="风吹过",
            artist=Artist("测试歌手"),
            album="测试专辑",
            duration=3000,
        )
        mock_lyr = Lyrics(mock_song)
        mock_lyr["orig"] = LyricsData([
            LyricsLine(400, 1300, [LyricsWord(400, 700, "风"), LyricsWord(700, 900, "吹"), LyricsWord(900, 1100, "过"), LyricsWord(1100, 1200, "草"), LyricsWord(1200, 1300, "原")]),
            LyricsLine(1600, 2600, [LyricsWord(1600, 1850, "留"), LyricsWord(1850, 2100, "下"), LyricsWord(2100, 2350, "传"), LyricsWord(2350, 2600, "说")]),
        ])
        mock_lyr.types["orig"] = LyricsType.VERBATIM
        mock_lyr["ts"] = LyricsData([
            LyricsLine(400, 1300, [LyricsWord(400, 1300, "Wind blows over the steppe")]),
            LyricsLine(1600, 2600, [LyricsWord(1600, 2600, "Leaving legends behind")]),
        ])
        mock_lyr.types["ts"] = LyricsType.LINEBYLINE

        def fake_search(src: Source, keyword: str, search_type: SearchType):
            return APIResultList([mock_song], SearchInfo(src, keyword, search_type, 1), (0, 0, 1))

        monkeypatch.setattr(debug_steps, "search", fake_search)
        monkeypatch.setattr(debug_steps, "get_lyrics", lambda _info: mock_lyr)

        # 步骤 2：云端搜索与候选抓取
        r2 = run_debug_step(session, DebugStepId.CLOUD_SEARCH, cfg)
        assert r2.success
        assert len(session.candidates) == 1

        # 步骤 3：严格版本校验
        r3 = run_debug_step(session, DebugStepId.VERIFY_MATCH, cfg)
        assert r3.success
        assert session.selected_candidate_index == 0
        assert session.candidates[0].verification is not None
        assert session.candidates[0].verification.is_match is True
        assert "PASS" in r3.detail_text

        # 步骤 4：音频响度分析（真实运行）
        r4 = run_debug_step(session, DebugStepId.AUDIO_LOUDNESS, cfg)
        assert r4.success
        assert session.audio_analysis is not None
        assert session.audio_analysis.duration_ms >= 2500

        # 步骤 5：ASR（Mock 单引擎）
        class _DummyASR:
            name = "bcut"

            def transcribe(self, _path: Path, language_hint: str | None = None) -> ASRResult:
                _ = language_hint
                return ASRResult(
                    words=[
                        ASRWord("风", 420, 650),
                        ASRWord("吹", 680, 880),
                        ASRWord("过", 900, 1080),
                        ASRWord("草", 1100, 1200),
                        ASRWord("原", 1210, 1300),
                        ASRWord("留", 1620, 1850),
                        ASRWord("下", 1860, 2100),
                        ASRWord("传", 2120, 2340),
                        ASRWord("说", 2360, 2580),
                    ],
                    engine="bcut",
                )

        monkeypatch.setattr(debug_steps, "create_asr_engine", lambda *_a, **_kw: _DummyASR())
        r5 = run_debug_step(session, DebugStepId.RUN_ASR, cfg, engine_override=ASREngineType.BCUT, fallback_enabled=False)
        assert r5.success
        assert session.asr_result is not None
        assert len(session.asr_result.words) == 9

        # 步骤 6a：纯内嵌 + 音频响度 + ASR 逐字对齐（不使用云端候选）
        r6_local = run_debug_step(session, DebugStepId.MERGE_ALIGN, cfg, use_crawled_candidate=False)
        assert r6_local.success
        assert session.merge_report is not None
        assert session.merge_report.used_smart_align is True
        assert session.merge_report.orig_verbatim is True
        assert "AlignmentStats" in r6_local.detail_text

        # 步骤 6b：使用选定云端候选并集合并
        r6_cloud = run_debug_step(session, DebugStepId.MERGE_ALIGN, cfg, use_crawled_candidate=True)
        assert r6_cloud.success
        assert session.merge_report is not None
        assert "orig" in session.merge_report.tracks_present
        assert "ts" in session.merge_report.tracks_present

        # 步骤 7：后处理与增强 LRC 输出
        r7 = run_debug_step(session, DebugStepId.POST_PROCESS, cfg)
        assert r7.success
        assert "<" in session.final_lrc_text
        assert "><" not in session.final_lrc_text
        preview_lrc, source_label = session.get_best_preview_lrc()
        assert preview_lrc == session.final_lrc_text
        assert "步骤 7" in source_label
        assert set(session.step_results.keys()) == set(STEP_ORDER)


def test_workspace_preview_and_dev_page_gui_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """离屏验证工作台同步播放预览与开发调试页分步交互."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from LDDC.gui.main_window import MainWindow
    from LDDC.gui.workers import TrackEntry

    wav_path = tmp_path / "preview_demo.wav"
    _make_voiced_wav(wav_path, duration_sec=2.5)
    sample_lrc = "[00:00.40]<00:00.40>测<00:00.80>试<00:01.20>歌<00:01.60>词<00:02.00>"
    write_lyrics(wav_path, sample_lrc, preserve_mtime=True)

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.show()
    app.processEvents()

    # 1. 工作台载入曲目并验证播放预览与编辑器双向联动
    song = SongInfo(Source.Local, title="preview_demo", path=wav_path, duration=2500)
    entry = TrackEntry(song_info=song, embedded_type=LyricsType.VERBATIM, embedded_text=sample_lrc)
    win.workspacePage._on_scan_finished([entry], [])
    app.processEvents()

    assert win.workspacePage.lyricsEditor.toPlainText() == sample_lrc
    assert len(win.workspacePage.previewPlayer.lyricsView.canvas._groups) == 1
    win.workspacePage.previewPlayer.seek_to(1000)
    app.processEvents()
    assert win.workspacePage.previewPlayer.lyricsView.canvas._active_index == 0

    # 编辑歌词文本后，同步预览应即时更新
    edited_lrc = "[00:00.50]<00:00.50>新<00:01.00>词<00:01.50>"
    win.workspacePage.lyricsEditor.setPlainText(edited_lrc)
    app.processEvents()
    assert win.workspacePage.previewPlayer.lyricsView.canvas._groups[0].lines[0].text == "新词"

    # 2. 跳转到开发调试页并验证 7 个步骤卡片就绪
    win.switchTo(win.devToolsPage)
    win.devToolsPage.load_audio_file(wav_path, auto_load_step1=False)
    app.processEvents()
    assert len(win.devToolsPage._step_cards) == 7

    # 同步执行步骤 1 并回填检查器
    r1 = run_debug_step(win.devToolsPage.session, DebugStepId.LOAD_EMBEDDED, win.devToolsPage._build_pipeline_config(), audio_path=wav_path)
    win.devToolsPage._on_step_finished(r1)
    app.processEvents()
    assert "preview_demo" in win.devToolsPage.detailEdit.toPlainText()
    assert len(win.devToolsPage.previewPlayer.lyricsView.canvas._groups) == 1

    # 3. 验证拖入事件（dragEnter + dragMove）在工作台卡片、整页工作台和开发调试页均被接受
    from PySide6.QtCore import QMimeData, QPoint, Qt, QUrl
    from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(wav_path))])
    for widget in (win.workspacePage.dropCard, win.workspacePage, win.devToolsPage.fileDropCard, win.devToolsPage):
        ev_enter = QDragEnterEvent(QPoint(20, 20), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        ev_move = QDragMoveEvent(QPoint(25, 25), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(widget, ev_enter)
        QApplication.sendEvent(widget, ev_move)
        assert ev_enter.isAccepted(), f"{widget} 应接受 dragEnterEvent"
        assert ev_move.isAccepted(), f"{widget} 应接受 dragMoveEvent"

    win.close()
