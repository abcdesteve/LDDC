# SPDX-FileCopyrightText: Copyright (C) 2024-2025 沉默の金 <cmzj@cmzj.org>
# SPDX-License-Identifier: GPL-3.0-only
import os
import re
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Literal, overload
from urllib.parse import unquote

from mutagen import File, FileType, MutagenError  # type: ignore[reportPrivateImportUsage] mutagen中的File被误定义为私有 quodlibet/mutagen#647
from mutagen.apev2 import APEv2
from mutagen.asf import ASFTags
from mutagen.flac import VCommentDict  # type: ignore[reportPrivateImportUsage]
from mutagen.id3 import ID3, SYLT, USLT  # type: ignore[reportPrivateImportUsage]
from mutagen.mp4 import MP4Tags
from PySide6.QtCore import QMimeData

from LDDC.common.data.config import cfg
from LDDC.common.exceptions import DropError, FileTypeError, GetSongInfoError
from LDDC.common.logger import logger
from LDDC.common.models import Artist, Lyrics, LyricsType, SongInfo, Source
from LDDC.core.parser.cue import parse_cue

AUDIO_FORMATS = [
    "3g2",
    "aac",
    "aif",
    "ape",
    "apev2",
    "dff",
    "dsf",
    "flac",
    "m4a",
    "m4b",
    "mid",
    "mp3",
    "mp4",
    "mpc",
    "ofr",
    "ofs",
    "ogg",
    "oggflac",
    "oggtheora",
    "opus",
    "spx",
    "tak",
    "tta",
    "wav",
    "wma",
    "wv",
]


def get_audio_file_infos(file_path: Path) -> list[SongInfo]:
    if not file_path.is_file():
        logger.error("未找到文件: %s", file_path)
        msg = f"未找到文件: {file_path}"
        raise GetSongInfoError(msg)
    try:
        if file_path.suffix.lower().removeprefix(".") in AUDIO_FORMATS:
            audio = File(file_path, easy=True)  # type: ignore[reportPrivateImportUsage] mutagen中的File被误定义为私有 quodlibet/mutagen#647
            if isinstance(audio, FileType) and audio.info:
                if "cuesheet" in audio:
                    return parse_cue(file_path.parent, audio["cuesheet"][0]).to_songinfos()

                if "title" in audio and "�" not in str(audio["title"][0]):
                    title = str(audio["title"][0])
                elif "TIT2" in audio and "�" not in str(audio["TIT2"][0]):
                    title = str(audio["TIT2"][0])
                else:
                    title = None

                if "artist" in audio and "�" not in str(audio["artist"][0]):
                    artist = str(audio["artist"][0])
                elif "TPE1" in audio and "�" not in str(audio["TPE1"][0]):
                    artist = str(audio["TPE1"][0])
                else:
                    artist = []

                if "album" in audio and "�" not in str(audio["album"][0]):
                    album = str(audio["album"][0])
                elif "TALB" in audio and "�" not in str(audio["TALB"][0]):
                    album = str(audio["TALB"][0])
                else:
                    album = None

                metadata = SongInfo(
                    source=Source.Local,
                    title=title,
                    artist=Artist(artist),
                    album=album,
                    duration=int(audio.info.length) * 1000 if audio.info.length * 1000 else None,
                    path=file_path,
                )
            else:
                msg = f"{file_path} 无法获取歌曲信息"
                raise GetSongInfoError(msg)
        else:
            msg = f"{file_path} 文件格式不支持"
            raise GetSongInfoError(msg)

    except MutagenError as e:  # type: ignore[reportPrivateImportUsage] mutagen中的MutagenError被误定义为私有 quodlibet/mutagen#647
        logger.exception("%s获取文件信息失败", file_path)
        msg = f"获取文件信息失败:{e.__class__.__name__}: {e!s}"
        raise GetSongInfoError(msg) from e
    else:
        return [metadata]


def has_lyrics(file_path: Path | str) -> bool:
    """检查音频文件是否包含歌词标签。

    Args:
        file_path: 音频文件的路径 (字符串或 Path 对象)。

    Returns:
        如果找到任何形式的歌词标签 (USLT, SYLT, 'LYRICS', '©lyr', 'WM/Lyrics', 'Lyrics')
        且内容不为空，则返回 True，否则返回 False。
        如果文件无法加载、不支持或发生错误，也返回 False。

    """
    try:
        audio = File(file_path, easy=False)

        if audio is None:
            logger.warning("无法加载文件或文件格式无法识别: %s", file_path)
            return False

        if audio.tags is None:
            logger.debug("文件 %s 没有找到标签", file_path)
            return False

        # 1. ID3 标签 (MP3)
        if isinstance(audio.tags, ID3):
            # 检查 USLT (非同步歌词) 或 SYLT (同步歌词) 标签是否存在
            # getall 返回一个列表，如果列表非空，则表示标签存在
            has_uslt = any(uslt.text for uslt in audio.tags.getall("USLT"))
            has_sylt = any(sylt.text for sylt in audio.tags.getall("SYLT"))  # SYLT 的 text 是元组列表，非空即视为有内容
            if has_uslt or has_sylt:
                logger.debug("在 %s 中找到 ID3 歌词 (USLT/SYLT)", file_path)
                return True

        # 2. Vorbis Comment (FLAC, OGG, Opus) 或 APEv2 (APE)
        elif isinstance(audio.tags, (VCommentDict, APEv2)):
            # 检查 'LYRICS' 键是否存在且其值（通常是列表）非空且第一个元素非空字符串
            lyrics_val = audio.tags.get("LYRICS")
            # Vorbis/APE 标签值通常是列表，检查列表是否存在且包含非空字符串
            if lyrics_val and isinstance(lyrics_val, list) and any(s and s.strip() for s in lyrics_val):
                logger.debug("在 %s 中找到 Vorbis/APE 歌词 ('LYRICS')", file_path)
                return True
            # 处理 VCommentDict 可能返回单个字符串的情况 (虽然通常是列表)
            if lyrics_val and isinstance(lyrics_val, str) and lyrics_val.strip():
                logger.debug("在 %s 中找到 Vorbis/APE 歌词 ('LYRICS')", file_path)
                return True

        # 3. MP4 标签 (MP4, M4A)
        elif isinstance(audio.tags, MP4Tags):
            # 检查 '©lyr' 键是否存在，其值通常是包含一个字符串的列表
            lyrics_list = audio.tags.get("©lyr")
            if lyrics_list and isinstance(lyrics_list, list) and len(lyrics_list) > 0 and lyrics_list[0] and lyrics_list[0].strip():
                logger.debug("在 %s 中找到 MP4 歌词 ('©lyr')", file_path)
                return True

        # 4. ASF 标签 (WMA)
        elif isinstance(audio.tags, ASFTags):
            # 检查 'WM/LYRICS' 或其别名 'Lyrics' 是否存在且包含非空内容
            lyrics_present = False
            wm_lyrics = audio.tags.get("WM/LYRICS")
            if wm_lyrics and any(str(val.value).strip() for val in wm_lyrics if hasattr(val, "value")):
                lyrics_present = True

            if not lyrics_present:
                alias_lyrics = audio.tags.get("Lyrics")
                if alias_lyrics and any(str(val.value).strip() for val in alias_lyrics if hasattr(val, "value")):
                    lyrics_present = True

            if lyrics_present:
                logger.debug("在 %s 中找到 ASF 歌词 ('WM/LYRICS' 或 'Lyrics')", file_path)
                return True
        else:
            # 如果检查了所有类型但没有找到歌词
            logger.debug("在 %s 中未找到已知格式的歌词标签", file_path)
            return False

    except FileNotFoundError:
        logger.error("文件未找到: %s", file_path)
        return False
    except MutagenError as e:
        logger.error("处理 %s 时发生 Mutagen 错误: %s", file_path, e)
        return False
    except Exception as e:
        logger.error("处理 %s 时发生意外错误: %s", file_path, e)
        return False
    return False

def read_lyrics(file_path: Path | str) -> str:
    """从音频文件中读取歌词。

    Args:
        file_path: 音频文件的路径 (字符串或 Path 对象)。

    Returns:
        返回找到的歌词文本。
        优先顺序:
        - ID3: USLT > SYLT
        - Vorbis/APE: 'LYRICS'
        - MP4: '©lyr'
        - ASF: 'WM/LYRICS' or 'Lyrics'

    Raises:
        GetSongInfoError: 如果文件无法加载、格式不受支持、未找到歌词或在处理过程中发生错误。

    """
    try:
        audio = File(file_path, easy=False)

        if audio is None:
            msg = f"无法加载文件或文件格式无法识别: {file_path}"
            raise GetSongInfoError(msg)

        if audio.tags is None:
            msg = f"在 {file_path} 中未找到歌词"
            raise GetSongInfoError(msg)

        # 1. ID3 标签 (MP3)
        if isinstance(audio.tags, ID3):
            # 优先使用 USLT (非同步歌词)
            uslt_frames = audio.tags.getall("USLT")
            for frame in uslt_frames:
                if frame.text:
                    logger.debug("在 %s 中找到 ID3 USLT 歌词", file_path)
                    return frame.text

            # 其次使用 SYLT (同步歌词)
            sylt_frames = audio.tags.getall("SYLT")
            for frame in sylt_frames:
                if frame.text:
                    # SYLT 的 text 是 (text, timestamp) 的元组列表
                    # 我们将它们连接成一个字符串
                    full_lyrics = "".join(lyric_part for lyric_part, _timestamp in frame.text)
                    if full_lyrics:
                        logger.debug("在 %s 中找到 ID3 SYLT 歌词", file_path)
                        return full_lyrics

        # 2. Vorbis Comment (FLAC, OGG, Opus) 或 APEv2 (APE)
        elif isinstance(audio.tags, (VCommentDict, APEv2)):
            lyrics_val = audio.tags.get("LYRICS")
            if lyrics_val:
                logger.debug("在 %s 中找到 Vorbis/APE 歌词 ('LYRICS')", file_path)
                if isinstance(lyrics_val, list):
                    return "\n".join(lyrics_val)
                if isinstance(lyrics_val, str):
                    return lyrics_val

        # 3. MP4 标签 (MP4, M4A)
        elif isinstance(audio.tags, MP4Tags):
            lyrics_list = audio.tags.get("©lyr")
            if lyrics_list and isinstance(lyrics_list, list) and len(lyrics_list) > 0 and lyrics_list[0]:
                logger.debug("在 %s 中找到 MP4 歌词 ('©lyr')", file_path)
                return lyrics_list[0]

        # 4. ASF 标签 (WMA)
        elif isinstance(audio.tags, ASFTags):
            lyrics_val = audio.tags.get("WM/LYRICS") or audio.tags.get("Lyrics")
            if lyrics_val:
                lyrics_text = "\n".join(str(val.value) for val in lyrics_val if hasattr(val, "value") and str(val.value).strip())
                if lyrics_text:
                    logger.debug("在 %s 中找到 ASF 歌词 ('WM/LYRICS' 或 'Lyrics')", file_path)
                    return lyrics_text
        else:
            msg = f"文件 {file_path} 的标签格式不受支持: {type(audio.tags)}"
            raise GetSongInfoError(msg)

        msg = f"在 {file_path} 中未找到歌词"
        raise GetSongInfoError(msg)

    except (MutagenError, FileNotFoundError) as e:
        logger.error("读取 %s 的歌词时出错: %s", file_path, e)
        msg = f"读取歌词失败: {e.__class__.__name__}: {e!s}"
        raise GetSongInfoError(msg) from e

def inspect_embedded_lyrics(file_path: Path | str) -> tuple[str | None, LyricsType | None]:
    """读取音频文件内嵌歌词并判断其类型（纯文本 / 逐行 / 逐字增强）."""
    if not has_lyrics(file_path):
        return None, None
    try:
        text = read_lyrics(file_path)
    except GetSongInfoError:
        return None, None

    if not text or not text.strip():
        return None, None

    # 判断是否为增强型/逐字 LRC
    if re.search(r"<\d{1,3}:\d{2}\.\d{2,3}>", text) or re.search(r"\[\d{1,3}:\d{2}\.\d{2,3}\][^\r\n\[\]]+\[\d{1,3}:\d{2}\.\d{2,3}\]", text):
        return text, LyricsType.VERBATIM
    if re.search(r"^\s*\[\d{1,3}:\d{2}\.\d{2,3}\]", text, flags=re.MULTILINE):
        return text, LyricsType.LINEBYLINE
    return text, LyricsType.PlainText


def write_lyrics(
    file_path: Path | str,
    lyrics_text: str,
    lyrics: Lyrics | None = None,
    preserve_mtime: bool = True,
) -> None:
    target_path = Path(file_path)
    orig_stat = os.stat(target_path) if preserve_mtime and target_path.exists() else None

    audio = File(target_path)

    if isinstance(audio, FileType):
        if audio.tags is None:
            audio.add_tags()

        # 判断标签类型并写入歌词
        if isinstance(audio.tags, ID3):
            # MP3 / WAV 文件使用 ID3 标签，先清理旧歌词帧避免重复堆积
            audio.tags.delall("USLT")
            audio.tags.delall("SYLT")

            # https://id3.org/id3v2.3.0#Unsychronised_lyrics.2Ftext_transcription
            audio.tags.add(USLT(encoding=3, lang="und", desc="", text=lyrics_text))
            if lyrics and (orig := lyrics.get_fslyrics().get("orig")):
                # https://id3.org/id3v2.3.0#Synchronised_lyrics.2Ftext
                sylt: list[tuple[str, int]] = []
                for i, line in enumerate(orig):
                    for j, (start, _end, word) in enumerate(line[2]):
                        if i != 0 and j == 0:
                            word = f"\n{word}"  # noqa: PLW2901
                        sylt.append((word, start))

                audio.tags.add(SYLT(encoding=3, lang="und", format=2, type=1, desc="", text=sylt))
        elif isinstance(audio.tags, VCommentDict | APEv2):
            # FLAC, OGG, Opus 等使用 VorbisComment, APE 文件使用 APEv2 标签
            audio["LYRICS"] = lyrics_text
        elif isinstance(audio.tags, MP4Tags):
            # MP4, M4A, M4B 文件使用 MP4 标签
            audio["©lyr"] = lyrics_text
        elif isinstance(audio.tags, ASFTags):
            # WMA 文件使用 ASF 标签
            # https://learn.microsoft.com/en-us/previous-versions/windows/desktop/wmp/wm-lyrics-attribute
            audio["WM/LYRICS"] = lyrics_text
            audio["Lyrics"] = lyrics_text  # Lyrics is an alias for WM/Lyrics attribute.
        else:
            msg = f"{file_path} 不支持的文件格式"
            raise FileTypeError(msg)

        # 保存修改
        if isinstance(audio.tags, ID3):
            audio.save(v2_version=3 if cfg["ID3_version"] == "v2.3" else 4)
        else:
            audio.save()

        if orig_stat is not None:
            os.utime(target_path, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))

        logger.info("写入歌词到%s成功", file_path)
    else:
        msg = f"{file_path} 不支持的文件格式 {type(audio)}"
        raise FileTypeError(msg)


def get_audio_duration(file_path: str) -> int | None:
    """获取音频文件时长(毫秒)"""
    try:
        if duration := File(file_path).info.length:  # type: ignore[]
            return int(duration * 1000)  # 转换为毫秒
    except Exception as e:
        logger.error(f"获取音频时长失败: {file_path} - {e!s}")
        return None


def cue_time_to_ms(time_str: str) -> int:
    """将CUE时间格式转换为毫秒"""
    parts = list(map(int, time_str.split(":")))
    while len(parts) < 3:
        parts.append(0)
    minutes, seconds, frames = parts
    return (minutes * 60 + seconds) * 1000 + int(frames * (1000 / 75))


@overload
def parse_drop_infos(
    mime: QMimeData,
    first: Literal[True] = True,
    progress: Callable[[str, int, int], None] | None = None,
    running: Callable[[], bool] | None = None,
) -> SongInfo: ...


@overload
def parse_drop_infos(
    mime: QMimeData,
    first: Literal[False] = False,
    progress: Callable[[str, int, int], None] | None = None,
    running: Callable[[], bool] | None = None,
) -> list[SongInfo]: ...


def parse_drop_infos(
    mime: QMimeData,
    first: bool = True,
    progress: Callable[[str, int, int], None] | None = None,
    running: Callable[[], bool] | None = None,
) -> list[SongInfo] | SongInfo:
    """解析拖拽的文件

    :param mime: 拖拽的文件信息
    :param first: 是否只获取第一个文件
    :param progress: 进度回调函数
    :param running: 是否正在运行
    :return: 解析后的文件信息
    """
    paths: list[Path] = []
    tracks = []
    indexs = []
    # 特殊适配
    if 'application/x-qt-windows-mime;value="ACL.FileURIs"' in mime.formats():
        # AIMP
        data = mime.data('application/x-qt-windows-mime;value="ACL.FileURIs"')
        urls = bytearray(data.data()[20:-4]).decode("UTF-16").split("\x00")
        for path in urls:
            if path.split(":")[-1].isdigit():
                indexs.append(path.split(":")[-1])
                paths.append(Path(":".join(path.split(":")[:-1])))
    elif 'application/x-qt-windows-mime;value="foobar2000_playable_location_format"' in mime.formats():
        # foobar2000 专有二进制拖拽格式: [uint32 subsong_index][uint32 utf8_path_len][utf8_path]...
        i = 0
        paths_data = bytes(mime.data('application/x-qt-windows-mime;value="foobar2000_playable_location_format"').data())
        paths = []
        subsongs: list[int] = []
        while i + 8 <= len(paths_data):
            subsong_index = struct.unpack_from("<I", paths_data, i)[0]
            i += 4
            length = struct.unpack_from("<I", paths_data, i)[0]
            i += 4
            if i + length > len(paths_data):
                break
            raw_path = paths_data[i : i + length].decode("UTF-8", errors="replace")
            i += length
            clean_path = unquote(raw_path)
            if clean_path.startswith("file:///") and len(clean_path) > 9 and clean_path[9] == ":":
                clean_path = clean_path[8:]
            elif clean_path.startswith("file://"):
                clean_path = clean_path.removeprefix("file://")
            paths.append(Path(clean_path))
            subsongs.append(subsong_index)

        for idx, song in enumerate(mime.text().splitlines()):
            if (matched := re.fullmatch(r"(?:(?P<artist>.*?) - )?\[(?P<album>.*?) (?:CD\d+/\d+ )?#(?P<track>\d+)\] (?P<title>.*)", song)) is not None:
                tracks.append(matched.group("track"))
            elif idx < len(subsongs) and subsongs[idx] > 0:
                tracks.append(str(subsongs[idx]))
            else:
                tracks.append(None)

    if not paths:
        try:
            paths = [Path(url.toLocalFile()) for url in mime.urls()]
        except Exception as e:
            logger.exception(e)
            msg = "无法获取文件路径"
            logger.error(msg)
            raise DropError(msg) from e

    songs: list[SongInfo] = []
    if first:
        if len(paths) >= 1:
            paths = paths[:1]
        else:
            msg = "没有获取到任何文件信息"
            raise DropError(msg)
    paths_count = len(paths)
    for i, path in enumerate(paths):
        if running is not None and running() is False:
            break
        track, index = None, None
        if tracks and len(tracks) > i:
            track = tracks[i]
        elif indexs and len(indexs) > i:
            index = indexs[i]
        logger.info(f"解析文件 {path}, track={track}, index={index}")
        if progress is not None:
            msg = f"正在解析文件 {path}"
            progress(msg, i + 1, paths_count)

        if path.suffix == ".cue" and (isinstance(track, str | int) or index is not None):
            try:
                infos = parse_cue(path).to_songinfos()
            except Exception as e:
                msg = f"解析文件 {path} 失败: {e}"
                logger.exception(e)
                raise DropError(msg) from e
            if index is not None:
                if int(index) + 1 >= len(infos):
                    msg = f"文件 {path} 中没有找到第 {index} 轨歌曲"
                    logger.error(msg)
                    raise DropError(msg)
                song = infos[int(index)]
            elif isinstance(track, str | int):
                for song in infos:
                    if song.id is not None and int(song.id) == int(track):
                        break
                else:
                    msg = f"文件 {path} 中没有找到第 {track} 轨歌曲"
                    logger.error(msg)
                    raise DropError(msg)
        else:
            try:
                infos = get_audio_file_infos(path)
            except Exception as e:
                logger.exception(e)
                msg = f"解析文件 {path} 失败: {e}"
                logger.error(msg)
                raise DropError(msg) from e
            if len(infos) == 1:
                song = infos[0]
            elif isinstance(track, str | int):
                for song in infos:
                    if song.id is not None and int(song.id) == int(track):
                        break
                else:
                    msg = f"文件 {path} 中没有找到第 {track} 轨歌曲"
                    logger.error(msg)
                    raise DropError(msg)
            else:
                msg = f"文件 {path} 中包含多个歌曲"
                logger.error(msg)
                raise DropError(msg)

        if not isinstance(song, SongInfo):
            msg = "获取歌词信息时出现未知错误"
            logger.error(msg)
            raise DropError(msg)
        songs.append(song)

    if first:
        return songs[0]
    return songs
