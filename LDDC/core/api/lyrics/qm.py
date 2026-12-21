# SPDX-FileCopyrightText: Copyright (C) 2024-2025 沉默の金 <cmzj@cmzj.org>
# SPDX-License-Identifier: GPL-3.0-only

# ruff: noqa: S311
import json
import random
from base64 import b64decode, b64encode
from datetime import datetime, timedelta, timezone
from typing import Literal, overload

import httpx

from LDDC.common.exceptions import APIParamsError, APIRequestError, LyricsProcessingError
from LDDC.common.logger import logger
from LDDC.common.models import (
    APIResultList,
    Artist,
    Language,
    LyricInfo,
    Lyrics,
    QrcType,
    SearchInfo,
    SearchType,
    SongInfo,
    SongListInfo,
    SongListType,
    Source,
)
from LDDC.core.decryptor import qrc_decrypt
from LDDC.core.parser.qrc import qrc_str_parse
from LDDC.core.parser.utils import judge_lyrics_type

from .models import CloudAPI

SEARCH_TYPE_MAPPING = {SearchType.SONG: 0, SearchType.ALBUM: 8}
LEGACY_BASE_URL = "https://shc.y.qq.com"
LEGACY_HEADERS = {"Referer": "https://y.qq.com/", "user-agent": "okhttp/3.14.9"}
LYRIC_TRACKS = {"orig": "lyric", "ts": "trans", "roma": "roma"}

LANGUAGE_MAPPING = {
    9: Language.INSTRUMENTAL,
    5: Language.ENGLISH,
    4: Language.KOREAN,
    3: Language.JAPANESE,
    1: Language.CHINESE,  # 粤语
    0: Language.CHINESE,  # 汉语
}


class QMAPI(CloudAPI):
    source = Source.QM
    supported_search_types = (SearchType.SONG, SearchType.ALBUM)

    def __init__(self) -> None:
        self.client = httpx.Client(http2=True)
        self.comm = {
            "ct": 11,
            "cv": "1003006",
            "v": "1003006",
            # "QIMEI36": ""
            # "QIMEI": "",
            "os_ver": "15",
            "phonetype": "24122RKC7C",  # REDMI K80 Pro https://mifirm.net/model/miro.ttt
            "rom": f"Redmi/miro/miro:15/AE3A.240806.005/OS2.0.10{random.choice(['5', '4', '2'])}.0.VOMCNXM:user/release-keys",
            # "aid"
            "tmeAppID": "qqmusiclight",
            "nettype": "NETWORK_WIFI",
            "udid": "0",
        }

    def request(self, method: str, module: str, param: dict) -> dict:
        data = json.dumps(
            {"comm": self.comm, "request": {"method": method, "module": module, "param": param}},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        response = self.client.post(
            "https://u.y.qq.com/cgi-bin/musicu.fcg",
            headers={
                "cookie": "tmeLoginType=-1;",
                "content-type": "application/json",
                "accept-encoding": "gzip",
                "user-agent": "okhttp/3.14.9",
            },
            content=data,
        )
        response.raise_for_status()
        response_data = response.json()
        self._check_response_code(response_data)
        result = response_data["request"]
        self._check_response_code(result)
        result_data = result.get("data")
        if not isinstance(result_data, dict):
            msg = f"qm API响应数据格式错误: {method}"
            raise APIRequestError(msg)
        return result_data

    @staticmethod
    def _check_response_code(response: object) -> None:
        if not isinstance(response, dict):
            msg = "qm API响应格式错误"
            raise APIRequestError(msg)
        if (code := response.get("code")) not in (0, "0"):
            msg = f"qm API请求错误,错误码:{code}"
            raise APIRequestError(msg)

    def _request_legacy(self, path: str, params: dict) -> dict:
        response = self.client.get(f"{LEGACY_BASE_URL}{path}", headers=LEGACY_HEADERS, params=params)
        response.raise_for_status()
        data = response.json()
        self._check_response_code(data)
        return data

    def format_songinfos(self, songinfos: list[dict]) -> list[SongInfo]:
        return [
            SongInfo(
                source=self.source,
                id=str(info.get("id") or info["songid"]),
                mid=info.get("mid") or info.get("songmid"),
                title=info.get("title") or info.get("name") or info.get("songname"),
                subtitle=info.get("subtitle") or "",
                artist=Artist(singer["name"] for singer in (info.get("singer") or []) if singer.get("name")),
                album=(info.get("album") or {}).get("name") or info.get("albumname") or "",
                duration=int(info["interval"]) * 1000 if info.get("interval") is not None else None,
                language=LANGUAGE_MAPPING.get(info.get("language"), Language.OTHER),
            )
            for info in songinfos
        ]

    @staticmethod
    def _parse_publish_time(value: str | int | None) -> int | None:
        if isinstance(value, int) or (isinstance(value, str) and value.isdecimal()):
            return int(value) or None
        if not value:
            return None
        try:
            date = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
        except ValueError:
            return None
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone(timedelta(hours=8)))
        return int(date.timestamp())

    @overload
    def search(self, keyword: str, search_type: Literal[SearchType.SONG], page: int = 1) -> APIResultList[SongInfo]: ...

    @overload
    def search(
        self,
        keyword: str,
        search_type: Literal[SearchType.ALBUM],
        page: int = 1,
    ) -> APIResultList[SongListInfo]: ...

    def search(self, keyword: str, search_type: SearchType, page: int = 1) -> APIResultList[SongInfo] | APIResultList[SongListInfo]:
        if search_type not in self.supported_search_types:
            msg = f"QQ 音乐不支持此搜索类型: {search_type.name}"
            raise NotImplementedError(msg)

        pagesize = 20
        params = {
            "format": "json",
            "w": keyword,
            "n": pagesize,
            "p": page,
            "cr": 1,
            "new_json": 1,
            "t": SEARCH_TYPE_MAPPING[search_type],
        }
        try:
            data = self._request_legacy("/soso/fcgi-bin/client_search_cp", params)
        except (httpx.HTTPError, APIRequestError, ValueError):
            if search_type != SearchType.SONG:
                raise
            data = self._request_legacy("/soso/fcgi-bin/search_for_qq_cp", params)

        section = (data.get("data") or {}).get(search_type.name.lower()) or {}
        entries = section.get("list") or []

        start_index = (page - 1) * pagesize
        end_index = start_index + len(entries)
        total = max(end_index, int(section.get("totalnum") or 0)) if len(entries) == pagesize else end_index
        info = SearchInfo(source=self.source, keyword=keyword, search_type=search_type, page=page)
        ranges = (start_index, end_index - 1, total)
        if search_type == SearchType.SONG:
            return APIResultList(self.format_songinfos(entries), info, ranges)
        albums = [
            SongListInfo(
                source=self.source,
                type=SongListType.ALBUM,
                id=str(album.get("albumID") or album["id"]),
                mid=album.get("albumMID") or album.get("albummid"),
                title=album.get("albumName") or album.get("name") or "",
                imgurl=album.get("albumPic") or album.get("pic") or "",
                songcount=album.get("song_count", album.get("song_num")),
                publishtime=self._parse_publish_time(album.get("publicTime") or album.get("publish_date")),
                author=album.get("singerName") or album.get("singer") or "",
            )
            for album in entries
        ]
        return APIResultList(albums, info, ranges)

    def get_songlist(self, songlist_info: SongListInfo) -> APIResultList[SongInfo]:
        match songlist_info.type:
            case SongListType.ALBUM:
                param = {"albumID": int(songlist_info.id), "order": 2, "begin": 0, "num": -1}
                songs = [song["songInfo"] for song in self.request("GetAlbumSongList", "music.musichallAlbum.AlbumSongList", param)["songList"]]
            case SongListType.SONGLIST:
                param = {
                    "disstid": int(songlist_info.id),
                    "dirid": 0,
                    "onlysonglist": 0,
                    "song_begin": 0,
                    "song_num": -1,
                    "userinfo": 1,
                    "pic_dpi": 800,
                    "orderlist": 1,
                }
                songs = self.request("CgiGetDiss", "srf_diss_info.DissInfoServer", param)["songlist"]
            case _:
                raise NotImplementedError
        return APIResultList(self.format_songinfos(songs), songlist_info, (0, len(songs) - 1, len(songs)))

    def get_lyrics(self, info: SongInfo) -> Lyrics:
        try:
            lyrics = self._get_musicu_lyrics(info)
        except (APIParamsError, APIRequestError, httpx.HTTPError, KeyError, ValueError, LyricsProcessingError) as exc:
            if not info.mid:
                raise
            logger.debug("QQ 音乐逐字歌词获取失败，尝试逐行歌词: %s", exc)
        else:
            if lyrics.get("orig") or not info.mid:
                return lyrics

        params: dict[str, str | int | None] = {"songmid": info.mid, "g_tc": 1, "format": "json", "nobase64": 0}
        if info.id:
            params["songid"] = info.id
        response = self._request_legacy("/lyric/fcgi-bin/fcg_query_lyric_new.fcg", params)
        tracks = {key: b64decode(response[value]).decode("utf-8") for key, value in LYRIC_TRACKS.items() if response.get(value)}
        return self._parse_lyric_tracks(info, tracks)

    def _get_musicu_lyrics(self, info: SongInfo) -> Lyrics:
        if info.title is None or info.album is None or not info.id or info.duration is None:
            msg = "缺少必要参数"
            raise APIParamsError(msg)

        param = {
            "albumName": b64encode(info.album.encode()).decode(),
            "crypt": 1,
            "ct": 19,
            "cv": 2111,
            "interval": info.duration // 1000,  # 单位为秒
            "lrc_t": 0,
            "qrc": 1,
            "qrc_t": 0,
            "roma": 1,
            "roma_t": 0,
            "singerName": b64encode(str(info.artist).encode()).decode() if info.artist else b64encode(b"").decode(),
            "songID": int(info.id),
            "songName": b64encode(info.title.encode()).decode(),
            "trans": 1,
            "trans_t": 0,
            "type": 0,
        }
        if info.mid:
            param["songMID"] = info.mid

        response = self.request("GetPlayLyricInfo", "music.musichallSong.PlayLyricInfo", param)
        tracks = {}
        for key, value in LYRIC_TRACKS.items():
            encrypted_lyric = response.get(value)
            if not encrypted_lyric:
                continue
            lyric_type = response.get("qrc_t" if value == "lyric" else f"{value}_t")
            if value == "lyric" and lyric_type in (None, "", 0, "0"):
                lyric_type = response.get("lrc_t")
            if lyric_type in (None, "", 0, "0"):
                continue

            lyric = qrc_decrypt(encrypted_lyric, QrcType.CLOUD)
            if lyric:
                tracks[key] = lyric
        return self._parse_lyric_tracks(info, tracks)

    @staticmethod
    def _parse_lyric_tracks(info: SongInfo, tracks: dict[str, str]) -> Lyrics:
        lyrics = Lyrics(info)
        for key, lyric in tracks.items():
            tags, lyric_data = qrc_str_parse(lyric)
            if key == "orig":
                lyrics.tags = tags
            lyrics[key] = lyric_data
            lyrics.types[key] = judge_lyrics_type(lyric_data)
        return lyrics

    def get_lyricslist(self, song_info: SongInfo) -> list[LyricInfo]:
        raise NotImplementedError
