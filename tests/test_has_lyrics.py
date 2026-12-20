# SPDX-FileCopyrightText: Copyright (C) 2024-2025 沉默の金 <cmzj@cmzj.org>
# SPDX-License-Identifier: GPL-3.0-only
"""测试 mp3 / flac / m4a / wav 四种主流音频格式的歌词读写与修改日期保留."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from LDDC.core.song_info import has_lyrics, read_lyrics, write_lyrics


def _generate_audio_via_ffmpeg(path: Path, ext: str) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("系统未安装 ffmpeg")

    codec_args = {
        "mp3": ["-c:a", "libmp3lame"],
        "flac": ["-c:a", "flac"],
        "m4a": ["-c:a", "aac"],
        "wav": ["-c:a", "pcm_s16le"],
    }[ext]

    cmd = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2",
        "-metadata",
        "title=Test Title",
        "-metadata",
        "artist=Test Artist",
        *codec_args,
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0:
        pytest.fail(f"ffmpeg 生成 {ext} 失败: {res.stderr.decode(errors='replace')}")


@pytest.mark.parametrize("extension", ["mp3", "flac", "m4a", "wav"])
def test_has_lyrics_and_preserve_mtime(tmp_path: Path, extension: str) -> None:
    audio_path = tmp_path / f"test_audio.{extension}"
    _generate_audio_via_ffmpeg(audio_path, extension)

    assert not has_lyrics(audio_path), f"新创建的 {extension} 文件不应含歌词"

    # 设置固定历史修改时间，验证写入后是否精确保留
    old_ns = 1_700_000_000_000_000_000
    os.utime(audio_path, ns=(old_ns, old_ns))
    before_mtime = os.stat(audio_path).st_mtime_ns

    test_lyrics = "[00:00.00]<00:00.00>This <00:00.40>is <00:00.70>a <00:00.90>test<00:01.30>\n[00:00.00]这是一次测试"
    write_lyrics(audio_path, test_lyrics, preserve_mtime=True)

    assert has_lyrics(audio_path), f"{extension} 写入歌词后应检测到歌词"
    assert read_lyrics(audio_path) == test_lyrics
    assert os.stat(audio_path).st_mtime_ns == before_mtime, f"{extension} 写入后原修改时间未被保留"
