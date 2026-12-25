"""后台线程任务：文件扫描、foobar2000 拖拽解析、批量/单曲歌词处理、在线搜索."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QMimeData, QThread, Signal

from LDDC.common.logger import logger
from LDDC.common.models import Lyrics, LyricsType, SearchType, SongInfo, Source
from LDDC.core.api.lyrics import get_lyrics, search
from LDDC.core.parser.cue import parse_cue
from LDDC.core.smart import (
    ASREngineType,
    DebugStepId,
    PipelineConfig,
    SmartDebugSession,
    SongProcessResult,
    StepExecutionResult,
    process_audio_song,
    run_debug_step,
)
from LDDC.core.song_info import AUDIO_FORMATS, get_audio_file_infos, inspect_embedded_lyrics, parse_drop_infos

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(slots=True)
class TrackEntry:
    """工作台队列中的单条音频任务项."""

    song_info: SongInfo
    embedded_type: LyricsType | None = None
    embedded_text: str | None = None
    status_text: str = "待处理"
    origin_text: str = "-"
    result: SongProcessResult | None = None


class ScanFilesWorker(QThread):
    """在后台解析拖入的文件/文件夹/foobar2000 曲目，读取元数据与内嵌歌词状态."""

    progress = Signal(str)
    finished_scan = Signal(list, list)  # list[TrackEntry], list[str] errors

    def __init__(
        self,
        *,
        paths: Sequence[Path] | None = None,
        mime: QMimeData | None = None,
        recursive: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._paths = list(paths) if paths else []
        self._mime = mime
        self._recursive = recursive
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        entries: list[TrackEntry] = []
        errors: list[str] = []

        try:
            # 1. 处理 foobar2000 / AIMP 专有 MIME 拖拽格式
            if self._mime is not None:
                formats = self._mime.formats()
                if (
                    'application/x-qt-windows-mime;value="foobar2000_playable_location_format"' in formats
                    or 'application/x-qt-windows-mime;value="ACL.FileURIs"' in formats
                ):
                    self.progress.emit("正在解析播放器拖入曲目")
                    songs = parse_drop_infos(self._mime, first=False, running=lambda: not self._cancelled)
                    for song in songs:
                        if self._cancelled:
                            break
                        entries.append(self._make_entry(song))
                    self.finished_scan.emit(entries, errors)
                    return

                # 普通文件/文件夹 URL 拖拽
                for url in self._mime.urls():
                    local = url.toLocalFile()
                    if local:
                        self._paths.append(Path(local))

            # 2. 收集音频与 CUE 路径
            audio_paths: list[Path] = []
            cue_paths: list[Path] = []

            for p in self._paths:
                if self._cancelled:
                    break
                if p.is_dir():
                    if self._recursive:
                        for root, _, files in os.walk(p):
                            if self._cancelled:
                                break
                            root_path = Path(root)
                            for fname in files:
                                ext = Path(fname).suffix.lower().lstrip(".")
                                if ext == "cue":
                                    cue_paths.append(root_path / fname)
                                elif ext in AUDIO_FORMATS:
                                    audio_paths.append(root_path / fname)
                    else:
                        for child in p.iterdir():
                            if child.is_file():
                                ext = child.suffix.lower().lstrip(".")
                                if ext == "cue":
                                    cue_paths.append(child)
                                elif ext in AUDIO_FORMATS:
                                    audio_paths.append(child)
                elif p.is_file():
                    ext = p.suffix.lower().lstrip(".")
                    if ext == "cue":
                        cue_paths.append(p)
                    elif ext in AUDIO_FORMATS:
                        audio_paths.append(p)

            # 3. 解析 CUE
            exclude_audio: set[Path] = set()
            for cue_path in cue_paths:
                if self._cancelled:
                    break
                self.progress.emit(f"正在解析 {cue_path.name}")
                try:
                    cue_data = parse_cue(cue_path)
                    exclude_audio.update(cue_data.get_audio_paths())
                    for song in cue_data.to_songinfos():
                        entries.append(self._make_entry(song))
                except Exception as e:
                    logger.warning("解析 CUE 失败 %s: %s", cue_path, e)
                    errors.append(f"{cue_path.name}: {e}")

            # 4. 解析音频文件元数据及内嵌歌词状态
            filtered_audio = [p for p in audio_paths if p not in exclude_audio]
            total = len(filtered_audio)
            for idx, audio_path in enumerate(filtered_audio, start=1):
                if self._cancelled:
                    break
                self.progress.emit(f"正在扫描 {idx} / {total}")
                try:
                    songs = get_audio_file_infos(audio_path)
                    for song in songs:
                        entries.append(self._make_entry(song))
                except Exception as e:
                    logger.warning("解析音频失败 %s: %s", audio_path, e)
                    errors.append(f"{audio_path.name}: {e}")

        except Exception as e:
            logger.exception("扫描文件时出现异常")
            errors.append(str(e))

        self.finished_scan.emit(entries, errors)

    @staticmethod
    def _make_entry(song: SongInfo) -> TrackEntry:
        emb_text: str | None = None
        emb_type: LyricsType | None = None
        if song.path and song.path.is_file() and not song.from_cue:
            emb_text, emb_type = inspect_embedded_lyrics(song.path)
        return TrackEntry(song_info=song, embedded_type=emb_type, embedded_text=emb_text)


class ProcessSongsWorker(QThread):
    """后台顺序处理选定或全部音频任务的线程."""

    row_status = Signal(int, str)  # row_index, short status text
    row_done = Signal(int, object)  # row_index, SongProcessResult
    progress_changed = Signal(int, int)  # done_count, total_count
    batch_finished = Signal(int, int)  # success_count, fail_count

    def __init__(
        self,
        tasks: Sequence[tuple[int, SongInfo]],
        config: PipelineConfig,
        *,
        auto_save: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._tasks = list(tasks)
        self._config = config
        self._auto_save = auto_save
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        total = len(self._tasks)
        success_count = 0
        fail_count = 0

        for idx, (row_index, song_info) in enumerate(self._tasks, start=1):
            if self._cancelled:
                break

            self.row_status.emit(row_index, "处理中")
            try:
                res = process_audio_song(
                    song_info,
                    self._config,
                    auto_save=self._auto_save,
                    status_cb=lambda st, r=row_index: self.row_status.emit(r, st),
                )
            except Exception as e:
                logger.exception("处理歌曲异常: %s", song_info.path or song_info.title)
                from LDDC.core.smart import MatchOrigin

                res = SongProcessResult(
                    song_info=song_info,
                    success=False,
                    origin=MatchOrigin.FAILED,
                    message=str(e),
                )

            if res.success:
                success_count += 1
            else:
                fail_count += 1

            self.row_done.emit(row_index, res)
            self.progress_changed.emit(idx, total)

        self.batch_finished.emit(success_count, fail_count)


class OnlineSearchWorker(QThread):
    """搜索页的后台多源搜歌线程."""

    finished_search = Signal(list, str)  # list[SongInfo], error_msg

    def __init__(self, keyword: str, sources: Sequence[Source], parent=None) -> None:
        super().__init__(parent)
        self._keyword = keyword
        self._sources = list(sources)

    def run(self) -> None:
        results: list[SongInfo] = []
        errors: list[str] = []
        for src in self._sources:
            try:
                res = search(src, self._keyword, SearchType.SONG)
                results.extend(res)
            except Exception as e:
                logger.debug("搜索 %s 失败: %s", src.name, e)
                errors.append(f"{src.name}: {e}")

        err_msg = "" if results else ("; ".join(errors) if errors else "未找到相关歌曲")
        self.finished_search.emit(results, err_msg)


class FetchLyricsWorker(QThread):
    """单曲在线歌词拉取线程."""

    finished_fetch = Signal(object, str)  # Lyrics | None, error_msg

    def __init__(self, song_info: SongInfo, parent=None) -> None:
        super().__init__(parent)
        self._song_info = song_info

    def run(self) -> None:
        try:
            lyr: Lyrics = get_lyrics(self._song_info)
            self.finished_fetch.emit(lyr, "")
        except Exception as e:
            self.finished_fetch.emit(None, str(e))


class DebugStepWorker(QThread):
    """后台依次执行一个或多个智能匹配调试步骤，实时回传每步结果."""

    step_started = Signal(object)  # DebugStepId
    step_finished = Signal(object)  # StepExecutionResult
    all_finished = Signal()

    def __init__(
        self,
        session: SmartDebugSession,
        steps: Sequence[DebugStepId],
        config: PipelineConfig,
        *,
        audio_path: Path | None = None,
        use_crawled_candidate: bool = True,
        engine_override: ASREngineType | None = None,
        fallback_enabled: bool | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._session = session
        self._steps = list(steps)
        self._config = config
        self._audio_path = audio_path
        self._use_crawled_candidate = use_crawled_candidate
        self._engine_override = engine_override
        self._fallback_enabled = fallback_enabled
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        for step in self._steps:
            if self._cancelled:
                break
            self.step_started.emit(step)
            res: StepExecutionResult = run_debug_step(
                self._session,
                step,
                self._config,
                audio_path=self._audio_path if step == DebugStepId.LOAD_EMBEDDED else None,
                use_crawled_candidate=self._use_crawled_candidate,
                engine_override=self._engine_override,
                fallback_enabled=self._fallback_enabled,
            )
            self.step_finished.emit(res)
            # 批量连跑时若步骤 1 失败则中止；ASR 失败仍允许步骤 6 降级到纯响度继续执行
            if not res.success and step == DebugStepId.LOAD_EMBEDDED:
                break
        self.all_finished.emit()
