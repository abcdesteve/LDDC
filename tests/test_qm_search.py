"""QQ Music search, list lookup, and lyric request tests with mock HTTP responses."""

import json
from base64 import b64decode, b64encode
from contextlib import ExitStack
from datetime import datetime, timezone

import httpx
import pytest

from LDDC.common.exceptions import APIRequestError
from LDDC.common.models import Artist, Language, LyricsType, QrcType, SearchInfo, SearchType, SongInfo, SongListInfo, SongListType, Source
from LDDC.core.api.lyrics import qm
from LDDC.core.api.lyrics.qm import QMAPI

SONG = SongInfo(Source.QM, id="101", mid="testmid", title="晚风", artist=Artist("歌手"), album="专辑", duration=268000)


@pytest.fixture
def qm_client(monkeypatch: pytest.MonkeyPatch):
    client_type = httpx.Client
    with ExitStack() as clients:
        def make(respond):
            client = clients.enter_context(client_type(transport=httpx.MockTransport(respond)))
            monkeypatch.setattr(httpx, "Client", lambda **_: client)
            return QMAPI()

        yield make


def _assert_legacy_request(request: httpx.Request, path: str, params: dict[str, str]) -> None:
    assert request.method == "GET"
    assert request.url.scheme == "https"
    assert request.url.host == "shc.y.qq.com"
    assert request.url.path == path
    assert request.headers["Referer"] == "https://y.qq.com/"
    assert request.headers["User-Agent"] == "okhttp/3.14.9"
    assert "Cookie" not in request.headers
    assert dict(request.url.params) == params


def _musicu_payload(request: httpx.Request, method: str, module: str) -> dict:
    assert request.method == "POST"
    assert str(request.url) == "https://u.y.qq.com/cgi-bin/musicu.fcg"
    assert request.headers["Cookie"] == "tmeLoginType=-1;"
    assert request.headers["Content-Type"] == "application/json"
    envelope = json.loads(request.content)
    assert envelope["comm"]["ct"] == 11
    assert envelope["comm"]["tmeAppID"] == "qqmusiclight"
    assert not {"uid", "sid", "userip"}.intersection(envelope["comm"])
    assert envelope["request"]["method"] == method
    assert envelope["request"]["module"] == module
    return envelope["request"]["param"]


def _musicu_response(data: dict | None, *, code: int = 0) -> httpx.Response:
    return httpx.Response(200, json={"code": 0, "request": {"code": code, "data": data}})


def test_client_search_song_metadata_and_pagination(qm_client) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        _assert_legacy_request(request, "/soso/fcgi-bin/client_search_cp", {
            "format": "json", "w": "传说 腾格尔", "n": "20", "p": "2", "cr": "1", "new_json": "1", "t": "0",
        })
        song = {
            "id": 538020224, "mid": "004BTYK83i3ooh", "name": "传说", "title": "传说", "subtitle": "",
            "singer": [{"name": "腾格尔"}, {"name": ""}], "album": {"name": "梦在草原之夜"}, "interval": 294, "language": 7,
        }
        return httpx.Response(200, json={"code": 0, "data": {"song": {"list": [song] * 20, "totalnum": 1242}}})

    result = qm_client(respond).search("传说 腾格尔", SearchType.SONG, page=2)
    assert result.info == SearchInfo(Source.QM, "传说 腾格尔", SearchType.SONG, 2)
    assert len(result) == 20
    assert result[0] == SongInfo(
        Source.QM, id="538020224", mid="004BTYK83i3ooh", title="传说", subtitle="", artist=Artist("腾格尔"),
        album="梦在草原之夜", duration=294000, language=Language.OTHER,
    )
    assert result.source_ranges[Source.QM] == (20, 39, 1242)


def test_client_search_album(qm_client) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        _assert_legacy_request(request, "/soso/fcgi-bin/client_search_cp", {
            "format": "json", "w": "叶惠美", "n": "20", "p": "1", "cr": "1", "new_json": "1", "t": "8",
        })
        album = {
            "albumID": 8220, "albumMID": "000MkMni19ClKG", "albumName": "叶惠美", "albumPic": "cover.jpg",
            "song_count": 11, "publicTime": "2003-07-31", "singerName": "周杰伦",
        }
        return httpx.Response(200, json={"code": 0, "data": {"album": {"list": [album]}}})

    result = qm_client(respond).search("叶惠美", SearchType.ALBUM)
    published = int(datetime(2003, 7, 30, 16, tzinfo=timezone.utc).timestamp())
    assert list(result) == [SongListInfo(Source.QM, SongListType.ALBUM, "8220", "叶惠美", "cover.jpg", 11, published, "周杰伦", "000MkMni19ClKG")]


@pytest.mark.parametrize("failure", ["http", "api"])
def test_song_search_fallback_accepts_legacy_fields(qm_client, failure: str) -> None:
    paths = iter(("/soso/fcgi-bin/client_search_cp", "/soso/fcgi-bin/search_for_qq_cp"))

    def respond(request: httpx.Request) -> httpx.Response:
        path = next(paths)
        _assert_legacy_request(request, path, {"format": "json", "w": "旧格式", "n": "20", "p": "1", "cr": "1", "new_json": "1", "t": "0"})
        if path.endswith("/client_search_cp"):
            return httpx.Response(500) if failure == "http" else httpx.Response(200, json={"code": 2001})
        song = {
            "songid": 404, "songmid": "legacy", "songname": "旧格式", "albumname": "旧专辑",
            "singer": [{"name": "歌手"}], "interval": "25", "language": 0,
        }
        return httpx.Response(200, json={"code": 0, "data": {"song": {"list": [song]}}})

    result = qm_client(respond).search("旧格式", SearchType.SONG)
    assert list(result) == [SongInfo(
        Source.QM, id="404", mid="legacy", title="旧格式", subtitle="", artist=Artist("歌手"),
        album="旧专辑", duration=25000, language=Language.CHINESE,
    )]


def test_successful_empty_search_skips_fallback(qm_client) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/client_search_cp")
        return httpx.Response(200, json={"code": 0, "data": {"song": {"totalnum": 0, "list": []}}})

    assert not qm_client(respond).search("空结果", SearchType.SONG)


@pytest.mark.parametrize("list_type", [SongListType.ALBUM, SongListType.SONGLIST])
def test_songlist_search_is_unsupported_but_known_lists_can_be_opened(qm_client, list_type: SongListType) -> None:
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        song = {"id": 1, "mid": "trackmid", "title": "晚风", "interval": 40}
        if list_type == SongListType.ALBUM:
            params = _musicu_payload(request, "GetAlbumSongList", "music.musichallAlbum.AlbumSongList")
            assert params["albumID"] == 303
            return _musicu_response({"songList": [{"songInfo": song}]})
        params = _musicu_payload(request, "CgiGetDiss", "srf_diss_info.DissInfoServer")
        assert params["disstid"] == 303
        return _musicu_response({"songlist": [song]})

    api = qm_client(respond)
    assert api.supported_search_types == Source.QM.supported_search_types == (SearchType.SONG, SearchType.ALBUM)
    with pytest.raises(NotImplementedError, match="SONGLIST"):
        api.search("歌单", SearchType.SONGLIST)
    assert not requests
    songlist = SongListInfo(Source.QM, list_type, "303", "选集", "", 1, None, "")
    assert api.get_songlist(songlist)[0].title == "晚风"
    assert len(requests) == 1


def test_get_lyrics_prefers_verbatim_qrc_and_needs_no_session(qm_client, monkeypatch: pytest.MonkeyPatch) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        param = _musicu_payload(request, "GetPlayLyricInfo", "music.musichallSong.PlayLyricInfo")
        assert (param["songID"], param["songMID"], param["interval"], param["ct"], param["crypt"], param["qrc"]) == (101, "testmid", 268, 19, 1, 1)
        assert b64decode(param["songName"]).decode() == "晚风"
        assert b64decode(param["albumName"]).decode() == "专辑"
        assert b64decode(param["singerName"]).decode() == "歌手"
        return _musicu_response({"lyric": "test-qrc", "qrc_t": 1738828607, "lrc_t": 0, "roma": "unused", "roma_t": 0})

    def decrypt_fixture(payload: str, qrc_type: QrcType) -> str:
        assert payload == "test-qrc"
        assert qrc_type == QrcType.CLOUD
        return '<Lyric_1 LyricType="1" LyricContent="[1000,600]晚(1000,300)风(1300,300)"/>'

    monkeypatch.setattr(qm, "qrc_decrypt", decrypt_fixture)
    lyrics = qm_client(respond).get_lyrics(SONG)
    assert set(lyrics) == {"orig"}
    assert lyrics.types["orig"] == LyricsType.VERBATIM
    assert [(word.start, word.end, word.text) for word in lyrics["orig"][0].words] == [(1000, 1300, "晚"), (1300, 1600, "风")]


@pytest.mark.parametrize("failure", ["http", "api", "invalid_data", "empty_orig", "empty_parsed_orig", "missing_metadata"])
def test_get_lyrics_falls_back_to_base64_tracks(qm_client, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request.method)
        if request.method == "POST":
            _musicu_payload(request, "GetPlayLyricInfo", "music.musichallSong.PlayLyricInfo")
            if failure == "http":
                return httpx.Response(503)
            if failure == "api":
                return _musicu_response({}, code=2001)
            if failure == "invalid_data":
                return _musicu_response(None)
            if failure == "empty_parsed_orig":
                return _musicu_response({"lyric": "test-qrc", "qrc_t": 1})
            return _musicu_response({"lyric": "", "qrc_t": 0})
        params = {"songmid": "testmid", "g_tc": "1", "format": "json", "nobase64": "0"}
        if failure != "missing_metadata":
            params["songid"] = "101"
        _assert_legacy_request(request, "/lyric/fcgi-bin/fcg_query_lyric_new.fcg", params)
        tracks = {"lyric": "[ti:晚风]\n[00:01.00]晚风", "trans": "[00:01.00]Night breeze", "roma": "[00:01.00]wan feng"}
        return httpx.Response(200, json={"code": 0, **{key: b64encode(value.encode()).decode() for key, value in tracks.items()}})

    monkeypatch.setattr(qm, "qrc_decrypt", lambda *_: '<Lyric_1 LyricType="1" LyricContent="[ti:晚风]"/>')
    song = SongInfo(Source.QM, mid="testmid") if failure == "missing_metadata" else SONG
    lyrics = qm_client(respond).get_lyrics(song)
    assert calls == (["GET"] if failure == "missing_metadata" else ["POST", "GET"])
    assert lyrics.tags["ti"] == "晚风"
    assert lyrics.types["orig"] == LyricsType.LINEBYLINE
    assert {key: lyrics[key][0].words[0].text for key in lyrics} == {"orig": "晚风", "ts": "Night breeze", "roma": "wan feng"}


def test_get_lyrics_preserves_primary_error_without_mid(qm_client) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        _musicu_payload(request, "GetPlayLyricInfo", "music.musichallSong.PlayLyricInfo")
        return _musicu_response({}, code=2001)

    song = SongInfo(Source.QM, id="101", title="晚风", album="专辑", duration=268000)
    with pytest.raises(APIRequestError, match="2001"):
        qm_client(respond).get_lyrics(song)
