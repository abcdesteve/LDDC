"""Regression tests for ASR requests and Whisper model selection without network access."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from LDDC.common.models import SongInfo, Source
from LDDC.core.smart import asr_engines, pipeline
from LDDC.core.smart.asr_engines import ASREngineError, ASRWord, BcutASREngine, JianyingASREngine, LocalWhisperASREngine
from LDDC.core.smart.lyrics_verifier import parse_embedded_lyrics


@pytest.fixture
def mock_asr_http(monkeypatch: pytest.MonkeyPatch):
    client_type = httpx.Client
    monkeypatch.setattr(asr_engines, "prepare_compressed_audio", lambda *_: (b"1234", "mp3"))
    sleep = Mock()
    monkeypatch.setattr(asr_engines.time, "sleep", sleep)

    def install(respond):
        transport = httpx.MockTransport(respond)
        monkeypatch.setattr(httpx, "Client", lambda **kwargs: client_type(transport=transport, **kwargs))
        return sleep

    return install


@pytest.mark.parametrize("outcome", ["success", "exhausted", "http_error", "task_error"])
def test_bcut_uses_model_8_and_bounds_412_backoff(mock_asr_http, outcome: str) -> None:
    poll_statuses = iter({
        "success": [412, 412, 200, 200],
        "exhausted": [412, 412, 412, 412],
        "http_error": [500],
        "task_error": [200],
    }[outcome])
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        calls.append(path)
        if request.method == "PUT":
            assert request.content == b"1234"
            return httpx.Response(200, headers={"ETag": '"abc"'})

        assert request.headers["User-Agent"].startswith("Mozilla/5.0")
        assert request.headers["Referer"] == "https://member.bilibili.com/"
        assert request.headers["Origin"] == "https://member.bilibili.com"
        assert request.headers["Accept"] == "application/json, text/plain, */*"
        assert request.headers["Content-Type"] == "application/json"
        if request.method == "POST":
            payload = json.loads(request.content)
            assert payload["model_id"] == "8"
            if path.endswith("/resource/create"):
                assert payload["size"] == 4 and payload["ResourceFileType"] == "mp3"
                data = {"in_boss_key": "key", "resource_id": "resource", "upload_id": "upload",
                        "upload_urls": ["https://storage.example/upload"], "per_size": 4}
            elif path.endswith("/resource/create/complete"):
                assert payload["Etags"] == "abc"
                data = {"download_url": "https://storage.example/resource"}
            else:
                assert path.endswith("/task")
                assert payload["resource"] == "https://storage.example/resource"
                data = {"task_id": "task"}
        else:
            assert path.endswith("/task/result")
            assert dict(request.url.params) == {"model_id": "8", "task_id": "task"}
            status = next(poll_statuses)
            if status != 200:
                return httpx.Response(status)
            if outcome == "task_error":
                return httpx.Response(200, json={"code": 0, "data": {"state": 3, "remark": "识别失败"}})
            if calls.count(path) == 3:
                data = {"state": 2}
            else:
                data = {"state": 4, "result": json.dumps({"utterances": [
                    {"words": [{"label": "hello", "start_time": 100, "end_time": 300}]},
                ]})}
        return httpx.Response(200, json={"code": 0, "data": data})

    sleep = mock_asr_http(respond)
    engine = BcutASREngine(poll_interval=0.1, max_polls=120 if outcome == "exhausted" else 4)
    if outcome == "success":
        result = engine.transcribe(Path("test.mp3"))
        assert result.engine == "bcut"
        assert result.words == [ASRWord("hello", 100, 300)]
    else:
        error = {"exhausted": "HTTP 412", "http_error": "HTTP 500", "task_error": "识别失败"}[outcome]
        with pytest.raises(ASREngineError, match=error):
            engine.transcribe(Path("test.mp3"))

    expected_delays = {"success": [2, 4, 8, 2], "exhausted": [2, 4, 8, 16], "http_error": [2], "task_error": [2]}
    assert [call.args[0] for call in sleep.call_args_list] == expected_delays[outcome]
    assert len(calls) == 4 + len(expected_delays[outcome])


@pytest.mark.parametrize("failure", [None, "commit", "submit", "missing_id", "query"])
def test_jianying_uses_current_version_and_reports_business_errors(mock_asr_http, failure: str | None) -> None:
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content) if request.headers.get("content-type") == "application/json" else None
        calls.append(path)
        if request.url.host == "vod.bytedanceapi.com":
            if request.method == "GET":
                assert request.headers["x-amz-content-sha256"] == hashlib.sha256(b"").hexdigest()
                return httpx.Response(200, json={"Result": {"InnerUploadAddress": {"UploadNodes": [{
                    "StoreInfos": [{"StoreUri": "test-object", "Auth": "test-auth"}],
                    "UploadHost": "storage.example",
                    "SessionKey": "session-key",
                }]}}})
            assert body == {"SessionKey": "session-key"}
            assert request.content == b'{"SessionKey":"session-key"}'
            _assert_vod_commit_signature(request)
            metadata = {"Error": {"Code": "CommitError"}} if failure == "commit" else {}
            return httpx.Response(200, json={"ResponseMetadata": metadata})
        if request.url.host == "storage.example":
            assert request.url.path == "/upload/v1/test-object"
            assert request.content == b"1234"
            return httpx.Response(200)

        assert request.headers["appvr"] == "8.4.0"
        assert request.headers["sign"] and request.headers["tdid"]
        if path.endswith("/upload_sign"):
            assert body == {"biz": "pc-recognition"}
            response = {"ret": "0", "data": {"access_key_id": "id", "secret_access_key": "test-key", "session_token": "session"}}
        elif path.endswith("/submit"):
            assert body["audio"] == "test-object"
            assert body["songs_info"] == [{"end_time": 6000, "id": "", "start_time": 0}]
            assert body["client_request_id"]
            response = {"ret": "0", "data": {"id": "task"}}
            if failure == "submit":
                response = {"ret": "3510", "errmsg": "block low version err", "data": None}
            if failure == "missing_id":
                response = {"ret": 0, "data": None}
        else:
            assert path.endswith("/query")
            assert body == {"id": "task", "pack_options": {"need_attribute": True}}
            if failure == "query":
                response = {"ret": 1000, "errmsg": "param invalid", "data": None}
            elif calls.count(path) == 1:
                response = {"ret": 0, "data": None}
            else:
                response = {"ret": "0", "data": {"utterances": [{"text": "hello", "start_time": 100, "end_time": 300}]}}
        return httpx.Response(200, json=response)

    sleep = mock_asr_http(respond)
    engine = JianyingASREngine(max_polls=2)
    if failure is None:
        result = engine.transcribe(Path("test.mp3"))
        assert result.engine == "jianying"
        assert result.words == [ASRWord("hello", 100, 300)]
        sleep.assert_called_once_with(1.5)
    else:
        message = {"commit": "CommitError", "submit": "ret=3510.*block low version err", "missing_id": "未返回任务 ID",
                   "query": "ret=1000.*param invalid"}[failure]
        with pytest.raises(ASREngineError, match=message):
            engine.transcribe(Path("test.mp3"))
        sleep.assert_not_called()
        assert len(calls) == {"commit": 4, "submit": 5, "missing_id": 5, "query": 6}[failure]


def _assert_vod_commit_signature(request: httpx.Request) -> None:
    payload_hash = hashlib.sha256(request.content).hexdigest()
    assert request.headers["X-Amz-Content-Sha256"] == payload_hash
    assert payload_hash != hashlib.sha256(b"").hexdigest()
    signed_names = ["host", "x-amz-content-sha256", "x-amz-date", "x-amz-security-token"]
    signed_headers = ";".join(signed_names)
    canonical = "\n".join((
        request.method, request.url.path, request.url.query.decode("ascii"),
        "".join(f"{name}:{request.headers[name]}\n" for name in signed_names),
        signed_headers, payload_hash,
    ))
    timestamp = request.headers["X-Amz-Date"]
    scope = (timestamp[:8], "cn-north-1", "vod", "aws4_request")
    scope_text = "/".join(scope)
    to_sign = "\n".join(("AWS4-HMAC-SHA256", timestamp, scope_text, hashlib.sha256(canonical.encode()).hexdigest()))
    signing_key = b"AWS4test-key"
    for component in scope:
        signing_key = hmac.digest(signing_key, component.encode(), "sha256")
    signature = hmac.digest(signing_key, to_sign.encode(), "sha256").hex()
    assert request.headers["Authorization"] == f"AWS4-HMAC-SHA256 Credential=id/{scope_text}, SignedHeaders={signed_headers}, Signature={signature}"


@pytest.fixture
def whisper_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import faster_whisper
    import huggingface_hub

    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.setattr(LocalWhisperASREngine, "_cached_model", None)
    monkeypatch.setattr(LocalWhisperASREngine, "_cached_key", None)
    downloaded = tmp_path / "downloaded"
    downloaded.mkdir()
    model = Mock()
    download = Mock(return_value=str(downloaded))
    monkeypatch.setattr(faster_whisper, "WhisperModel", model)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    return model, download


def test_whisper_loads_local_model_without_downloading(whisper_model, tmp_path: Path) -> None:
    model, download = whisper_model
    (tmp_path / "model.bin").touch()
    engine = LocalWhisperASREngine(device="cpu", compute_type="float16", model_dir=str(tmp_path))
    assert engine._get_model() is model.return_value
    model.assert_called_once_with(str(tmp_path.resolve()), device="cpu", compute_type="int8")
    download.assert_not_called()


def test_whisper_applies_mirror_to_already_imported_hub_and_reloads_when_changed(whisper_model) -> None:
    from huggingface_hub import constants

    model, download = whisper_model
    original_endpoint = constants.ENDPOINT
    engine = LocalWhisperASREngine(device="cpu")
    engine._get_model()
    engine._get_model()
    assert download.call_count == model.call_count == 1
    assert download.call_args.args == ("Systran/faster-whisper-small",)
    assert download.call_args.kwargs["endpoint"] == "https://hf-mirror.com"
    assert download.call_args.kwargs["token"] is False

    engine.hf_mirror = "https://second-mirror.example/"
    engine._get_model()
    assert download.call_count == model.call_count == 2
    assert download.call_args.kwargs["endpoint"] == "https://second-mirror.example"
    assert constants.ENDPOINT == original_endpoint
    assert "HF_ENDPOINT" not in os.environ


def test_whisper_respects_env_endpoint_and_uses_configured_cache(whisper_model, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model, download = whisper_model
    monkeypatch.setenv("HF_ENDPOINT", "https://custom.example/")
    cache = tmp_path / "models"
    cache.mkdir()
    engine = asr_engines.create_asr_engine("whisper", whisper_device="cpu", whisper_model_dir=str(cache))
    engine._get_model()
    assert download.call_args.kwargs["endpoint"] == "https://custom.example"
    assert download.call_args.kwargs["cache_dir"] == str(cache.resolve())
    assert model.call_args.args == (download.return_value,)
    assert os.environ["HF_ENDPOINT"] == "https://custom.example/"


def test_whisper_timeout_suggests_both_settings(whisper_model, tmp_path: Path) -> None:
    model, download = whisper_model
    timeout = httpx.ConnectTimeout("test connection timeout")
    download.side_effect = timeout
    engine = LocalWhisperASREngine(device="cpu", model_dir=str(tmp_path / "missing"), hf_mirror="")
    with pytest.raises(ASREngineError, match="HuggingFace 镜像地址.*本地模型目录") as error:
        engine._get_model()
    assert error.value.__cause__ is timeout
    assert download.call_args.kwargs["endpoint"] is None
    assert download.call_args.kwargs["cache_dir"] is None
    model.assert_not_called()


def test_pipeline_passes_whisper_settings_to_model_loader(whisper_model, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model, download = whisper_model
    model.return_value.transcribe.return_value = (
        [SimpleNamespace(words=[SimpleNamespace(word="hello", start=0.1, end=0.3)])],
        SimpleNamespace(language="en"),
    )
    audio = tmp_path / "test.mp3"
    audio.touch()
    monkeypatch.setattr(pipeline, "analyze_audio_loudness", Mock())
    info = SongInfo(Source.Local, path=audio)
    reference = parse_embedded_lyrics("[00:00.00]Hello from the other side", info)
    config = pipeline.PipelineConfig(
        asr_engine=asr_engines.ASREngineType.WHISPER,
        asr_fallback_enabled=False,
        whisper_device="cpu",
        whisper_hf_mirror="https://from-settings.example",
        whisper_model_dir=str(tmp_path),
    )

    _, words, engine, origin = pipeline._run_audio_asr_analysis(info, reference, config)
    assert (words, engine, origin) == ([ASRWord("hello", 100, 300)], "whisper", pipeline.MatchOrigin.SMART_ASR_ALIGN)
    assert download.call_args.kwargs["endpoint"] == config.whisper_hf_mirror
    assert download.call_args.kwargs["cache_dir"] == str(tmp_path.resolve())
