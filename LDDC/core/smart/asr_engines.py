"""多引擎语音转文本（ASR）抽象层.

支持在设置中自由切换：
1. 云端免费引擎：必剪（Bcut / Bilibili）
2. 云端免费引擎：剪映（Jianying / CapCut）
3. 本地模型引擎：Faster-Whisper（离线运行，支持 word_timestamps）
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import httpx

from LDDC.common.logger import logger


class ASREngineType(Enum):
    BCUT = "bcut"  # 必剪云端免费接口
    JIANYING = "jianying"  # 剪映云端免费接口
    WHISPER = "whisper"  # 本地 Faster-Whisper

    @classmethod
    def from_str(cls, value: str | ASREngineType) -> ASREngineType:
        if isinstance(value, cls):
            return value
        for item in cls:
            if item.value == value:
                return item
        return cls.BCUT


class ASREngineError(RuntimeError):
    """语音识别引擎执行错误."""


@dataclass(slots=True)
class ASRWord:
    """带精确起止时间戳的单个识别字或英文词."""

    text: str
    start_ms: int
    end_ms: int
    confidence: float = 1.0


@dataclass(slots=True)
class ASRResult:
    """语音识别统一输出结果."""

    words: list[ASRWord]
    engine: str
    language: str | None = None


_TOKEN_SPLIT_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]|[A-Za-z0-9']+|\S")


def split_segment_to_words(text: str, start_ms: int, end_ms: int, confidence: float = 1.0) -> list[ASRWord]:
    """将一句无逐字细分的 ASR 片段拆分为按比例分配时间的字/词列表."""
    tokens = _TOKEN_SPLIT_RE.findall(text.strip())
    tokens = [t for t in tokens if re.search(r"[\w\u4e00-\u9fff]", t)]
    if not tokens:
        return []
    span = max(end_ms - start_ms, len(tokens) * 30)
    weights = [max(len(t), 1) if t.isascii() else 1.5 for t in tokens]
    total_w = sum(weights)
    out: list[ASRWord] = []
    acc = 0.0
    for tok, w in zip(tokens, weights, strict=True):
        s = start_ms + int(round(span * acc / total_w))
        acc += w
        e = start_ms + int(round(span * acc / total_w))
        out.append(ASRWord(text=tok, start_ms=s, end_ms=max(s + 20, e), confidence=confidence))
    return out


def prepare_compressed_audio(audio_path: Path, target_ext: str = "mp3") -> tuple[bytes, str]:
    """使用 FFmpeg 将音频转为轻量 16kHz 单声道音频字节流，加快云端上传."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        with tempfile.TemporaryDirectory(prefix="lddc_asr_") as tmp_dir:
            out_path = Path(tmp_dir) / f"audio.{target_ext}"
            cmd = [
                ffmpeg_bin,
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-i",
                str(audio_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "64k",
                str(out_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, check=False)
            if proc.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
                return out_path.read_bytes(), target_ext

    # 无 ffmpeg 时直接读取原音频字节
    return audio_path.read_bytes(), audio_path.suffix.lower().lstrip(".") or "mp3"


class BaseASREngine(ABC):
    name: str = "base"

    @abstractmethod
    def transcribe(self, audio_path: Path, language_hint: str | None = None) -> ASRResult:
        """执行音频语音识别，返回带字/词时间戳的结果."""


class BcutASREngine(BaseASREngine):
    """必剪（Bilibili Bcut）云端免费 ASR 接口."""

    name = "bcut"
    API_BASE = "https://member.bilibili.com/x/bcut/rubick-interface"
    HEADERS = {
        "User-Agent": "Bilibili/1.0.0 (https://www.bilibili.com)",
        "Content-Type": "application/json",
    }

    def __init__(self, timeout: float = 30.0, poll_interval: float = 1.5, max_polls: int = 120) -> None:
        self.timeout = timeout
        self.poll_interval = poll_interval
        self.max_polls = max_polls

    def transcribe(self, audio_path: Path, language_hint: str | None = None) -> ASRResult:
        _ = language_hint
        audio_bytes, fmt = prepare_compressed_audio(audio_path, "mp3")
        if fmt not in ("mp3", "wav", "m4a", "aac", "flac"):
            fmt = "mp3"

        with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
            # 1. 申请上传资源
            req_resp = client.post(
                f"{self.API_BASE}/resource/create",
                headers=self.HEADERS,
                json={
                    "type": 2,
                    "name": f"audio.{fmt}",
                    "size": len(audio_bytes),
                    "ResourceFileType": fmt,
                    "model_id": "7",
                },
            )
            if req_resp.status_code != 200:
                msg = f"必剪申请上传失败 (HTTP {req_resp.status_code})"
                raise ASREngineError(msg)
            req_json = req_resp.json()
            if req_json.get("code") != 0:
                msg = f"必剪申请上传被拒绝: {req_json.get('message', req_json)}"
                raise ASREngineError(msg)

            data = req_json["data"]
            in_boss_key: str = data["in_boss_key"]
            resource_id: str = data["resource_id"]
            upload_id: str = data["upload_id"]
            upload_urls: list[str] = data["upload_urls"]
            per_size: int = int(data["per_size"])

            # 2. 分片上传
            etags: list[str] = []
            for idx, url in enumerate(upload_urls):
                chunk = audio_bytes[idx * per_size : (idx + 1) * per_size]
                put_resp = client.put(url, content=chunk)
                if put_resp.status_code not in (200, 201, 204):
                    msg = f"必剪分片上传失败 (HTTP {put_resp.status_code})"
                    raise ASREngineError(msg)
                etag = put_resp.headers.get("ETag", "").strip('"')
                etags.append(etag)

            # 3. 提交上传完成
            comp_resp = client.post(
                f"{self.API_BASE}/resource/create/complete",
                headers=self.HEADERS,
                json={
                    "InBossKey": in_boss_key,
                    "ResourceId": resource_id,
                    "Etags": ",".join(etags),
                    "UploadId": upload_id,
                    "model_id": "7",
                },
            )
            if comp_resp.status_code != 200 or comp_resp.json().get("code") != 0:
                msg = f"必剪确认上传失败: {comp_resp.text[:200]}"
                raise ASREngineError(msg)
            download_url: str = comp_resp.json()["data"]["download_url"]

            # 4. 创建语音识别任务
            task_resp = client.post(
                f"{self.API_BASE}/task",
                headers=self.HEADERS,
                json={"resource": download_url, "model_id": "7"},
            )
            if task_resp.status_code != 200 or task_resp.json().get("code") != 0:
                msg = f"必剪创建识别任务失败: {task_resp.text[:200]}"
                raise ASREngineError(msg)
            task_id: str = task_resp.json()["data"]["task_id"]

            # 5. 轮询识别结果
            result_data: dict[str, Any] | None = None
            for _ in range(self.max_polls):
                poll_resp = client.get(
                    f"{self.API_BASE}/task/result",
                    headers=self.HEADERS,
                    params={"model_id": "7", "task_id": task_id},
                )
                if poll_resp.status_code != 200:
                    msg = f"必剪查询任务失败 (HTTP {poll_resp.status_code})"
                    raise ASREngineError(msg)
                poll_json = poll_resp.json()
                if poll_json.get("code") != 0:
                    msg = f"必剪查询任务错误: {poll_json.get('message', poll_json)}"
                    raise ASREngineError(msg)

                state = poll_json["data"].get("state")
                if state == 4:
                    raw_res = poll_json["data"].get("result")
                    result_data = json.loads(raw_res) if isinstance(raw_res, str) else raw_res
                    break
                if state == 3:
                    msg = f"必剪云端识别失败: {poll_json['data'].get('remark', '未知原因')}"
                    raise ASREngineError(msg)
                time.sleep(self.poll_interval)

            if not result_data:
                msg = "必剪云端识别超时"
                raise ASREngineError(msg)

        words = self._parse_utterances(result_data)
        return ASRResult(words=words, engine=self.name)

    @staticmethod
    def _parse_utterances(result_data: dict[str, Any]) -> list[ASRWord]:
        words: list[ASRWord] = []
        for utt in result_data.get("utterances", []):
            utt_words = utt.get("words") or []
            if utt_words:
                for w in utt_words:
                    label = str(w.get("label") or w.get("text") or "").strip()
                    if not label:
                        continue
                    s_ms = int(w.get("start_time", utt.get("start_time", 0)))
                    e_ms = int(w.get("end_time", s_ms + 50))
                    # 若单个 label 含多个汉字，拆分为单字
                    if len(label) > 1 and not label.isascii():
                        words.extend(split_segment_to_words(label, s_ms, e_ms))
                    else:
                        words.append(ASRWord(text=label, start_ms=s_ms, end_ms=max(s_ms + 20, e_ms)))
            else:
                text = str(utt.get("transcript") or utt.get("text") or "").strip()
                s_ms = int(utt.get("start_time", 0))
                e_ms = int(utt.get("end_time", s_ms + 100))
                words.extend(split_segment_to_words(text, s_ms, e_ms))
        return words


class JianyingASREngine(BaseASREngine):
    """剪映（Jianying / Ulikecam）云端免费 ASR 接口."""

    name = "jianying"
    API_HOST = "https://lv-pc-api-sinfonlinec.ulikecam.com"
    APP_VR = "5.8.0"
    SIGN_VER = "1"
    PF = "4"

    def __init__(self, timeout: float = 30.0, poll_interval: float = 1.5, max_polls: int = 120) -> None:
        self.timeout = timeout
        self.poll_interval = poll_interval
        self.max_polls = max_polls
        self.tdid = uuid.uuid4().hex

    def _build_headers(self, url_path: str) -> dict[str, str]:
        device_time = str(int(time.time()))
        raw = f"9e2c|{url_path[-7:]}|{self.PF}|{self.APP_VR}|{device_time}|{self.tdid}|11ac"
        sign = hashlib.md5(raw.encode("utf-8")).hexdigest().lower()  # noqa: S324
        return {
            "User-Agent": "Cronet/TTNetVersion:d4572e53 2024-06-12 QuicVersion:4bf243e0 2023-04-17",
            "appvr": self.APP_VR,
            "device-time": device_time,
            "pf": self.PF,
            "sign": sign,
            "sign-ver": self.SIGN_VER,
            "tdid": self.tdid,
            "Content-Type": "application/json",
        }

    @staticmethod
    def _aws_v4_headers(
        method: str,
        host: str,
        path: str,
        query: str,
        access_key: str,
        secret_key: str,
        session_token: str,
        region: str = "cn-north-1",
        service: str = "vod",
    ) -> dict[str, str]:
        now = time.gmtime()
        amz_date = time.strftime("%Y%m%dT%H%M%SZ", now)
        date_stamp = time.strftime("%Y%m%d", now)
        canonical_headers = f"host:{host}\nx-amz-date:{amz_date}\nx-amz-security-token:{session_token}\n"
        signed_headers = "host;x-amz-date;x-amz-security-token"
        payload_hash = hashlib.sha256(b"").hexdigest()
        canonical_req = f"{method}\n{path}\n{query}\n{canonical_headers}\n{signed_headers}\n{payload_hash}"
        credential_scope = f"{date_stamp}/{region}/{service}/aws4_request"
        string_to_sign = (
            f"AWS4-HMAC-SHA256\n{amz_date}\n{credential_scope}\n"
            f"{hashlib.sha256(canonical_req.encode('utf-8')).hexdigest()}"
        )

        def _sign(key: bytes, msg: str) -> bytes:
            return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()

        k_date = _sign(f"AWS4{secret_key}".encode("utf-8"), date_stamp)
        k_region = _sign(k_date, region)
        k_service = _sign(k_region, service)
        k_signing = _sign(k_service, "aws4_request")
        signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

        return {
            "x-amz-date": amz_date,
            "x-amz-security-token": session_token,
            "Authorization": (
                f"AWS4-HMAC-SHA256 Credential={access_key}/{credential_scope}, "
                f"SignedHeaders={signed_headers}, Signature={signature}"
            ),
        }

    def transcribe(self, audio_path: Path, language_hint: str | None = None) -> ASRResult:
        _ = language_hint
        audio_bytes, _ = prepare_compressed_audio(audio_path, "mp3")
        crc32_val = f"{self._crc32(audio_bytes):08x}"

        with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
            # 1. 获取上传凭证
            sign_path = "/lv/v1/upload_sign"
            sign_resp = client.post(
                f"{self.API_HOST}{sign_path}",
                headers=self._build_headers(sign_path),
                json={"biz": "pc-recognition"},
            )
            if sign_resp.status_code != 200:
                msg = f"剪映获取上传凭证失败 (HTTP {sign_resp.status_code})"
                raise ASREngineError(msg)
            sign_data = sign_resp.json().get("data")
            if not sign_data:
                msg = f"剪映上传凭证返回异常: {sign_resp.text[:200]}"
                raise ASREngineError(msg)

            access_key = sign_data["access_key_id"]
            secret_key = sign_data["secret_access_key"]
            session_token = sign_data["session_token"]

            # 2. 向 Volcengine VOD 申请上传地址
            vod_host = "vod.bytedanceapi.com"
            apply_query = f"Action=ApplyUploadInner&FileSize={len(audio_bytes)}&FileType=object&IsInner=1&SpaceName=lv-mac-recognition&Version=2020-11-19&s={uuid.uuid4().hex[:11]}"
            vod_headers = self._aws_v4_headers("GET", vod_host, "/", apply_query, access_key, secret_key, session_token)
            apply_resp = client.get(f"https://{vod_host}/?{apply_query}", headers=vod_headers)
            if apply_resp.status_code != 200:
                msg = f"剪映申请 VOD 上传失败 (HTTP {apply_resp.status_code})"
                raise ASREngineError(msg)
            apply_json = apply_resp.json()
            upload_addr = apply_json.get("Result", {}).get("InnerUploadAddress", {})
            upload_nodes = upload_addr.get("UploadNodes") or []
            if not upload_nodes:
                msg = f"剪映 VOD 上传节点为空: {apply_resp.text[:200]}"
                raise ASREngineError(msg)

            node = upload_nodes[0]
            store_info = node["StoreInfos"][0]
            store_uri = store_info["StoreUri"]
            auth = store_info["Auth"]
            upload_host = node["UploadHost"]
            session_key = node["SessionKey"]

            # 3. 上传音频内容
            put_resp = client.post(
                f"https://{upload_host}/upload/v1/{store_uri}",
                headers={
                    "Authorization": auth,
                    "Content-CRC32": crc32_val,
                    "Content-Type": "application/octet-stream",
                },
                content=audio_bytes,
            )
            if put_resp.status_code != 200:
                msg = f"剪映音频上传失败 (HTTP {put_resp.status_code})"
                raise ASREngineError(msg)

            # 4. 确认上传
            commit_query = "Action=CommitUploadInner&SpaceName=lv-mac-recognition&Version=2020-11-19"
            commit_headers = self._aws_v4_headers("POST", vod_host, "/", commit_query, access_key, secret_key, session_token)
            client.post(
                f"https://{vod_host}/?{commit_query}",
                headers={**commit_headers, "Content-Type": "application/json"},
                json={"SessionKey": session_key},
            )

            # 5. 提交音频转字幕任务
            submit_path = "/lv/v1/audio_subtitle/submit"
            submit_resp = client.post(
                f"{self.API_HOST}{submit_path}",
                headers=self._build_headers(submit_path),
                json={
                    "adjust_endtime": 200,
                    "audio": store_uri,
                    "caption_type": 2,
                    "client_request_id": str(uuid.uuid4()),
                    "max_lines": 1,
                    "songs_info": [{"end_time": 6000, "id": "", "start_time": 0}],
                    "words_per_line": 16,
                },
            )
            if submit_resp.status_code != 200:
                msg = f"剪映提交识别任务失败 (HTTP {submit_resp.status_code})"
                raise ASREngineError(msg)
            submit_json = submit_resp.json()
            query_id = submit_json.get("data", {}).get("id")
            if not query_id:
                msg = f"剪映未返回任务 ID: {submit_resp.text[:200]}"
                raise ASREngineError(msg)

            # 6. 轮询结果
            query_path = "/lv/v1/audio_subtitle/query"
            utterances: list[dict[str, Any]] | None = None
            for _ in range(self.max_polls):
                q_resp = client.post(
                    f"{self.API_HOST}{query_path}",
                    headers=self._build_headers(query_path),
                    json={"id": query_id, "pack_options": {"need_attribute": True}},
                )
                if q_resp.status_code != 200:
                    msg = f"剪映查询任务失败 (HTTP {q_resp.status_code})"
                    raise ASREngineError(msg)
                q_json = q_resp.json()
                data = q_json.get("data") or {}
                if data.get("utterances"):
                    utterances = data["utterances"]
                    break
                if q_json.get("ret") not in (None, "0", 0):
                    msg = f"剪映云端识别失败: {q_json.get('errmsg', q_json)}"
                    raise ASREngineError(msg)
                time.sleep(self.poll_interval)

            if not utterances:
                msg = "剪映云端识别超时或无结果"
                raise ASREngineError(msg)

        words: list[ASRWord] = []
        for utt in utterances:
            utt_words = utt.get("words") or []
            if utt_words:
                for w in utt_words:
                    text = str(w.get("text") or "").strip()
                    if not text:
                        continue
                    s_ms = int(w.get("start_time", utt.get("start_time", 0)))
                    e_ms = int(w.get("end_time", s_ms + 50))
                    if len(text) > 1 and not text.isascii():
                        words.extend(split_segment_to_words(text, s_ms, e_ms))
                    else:
                        words.append(ASRWord(text=text, start_ms=s_ms, end_ms=max(s_ms + 20, e_ms)))
            else:
                text = str(utt.get("text") or "").strip()
                s_ms = int(utt.get("start_time", 0))
                e_ms = int(utt.get("end_time", s_ms + 100))
                words.extend(split_segment_to_words(text, s_ms, e_ms))

        return ASRResult(words=words, engine=self.name)

    @staticmethod
    def _crc32(data: bytes) -> int:
        import zlib

        return zlib.crc32(data) & 0xFFFFFFFF


class LocalWhisperASREngine(BaseASREngine):
    """本地 Faster-Whisper 模型引擎（离线逐词时间戳）."""

    name = "whisper"
    _cached_model: Any = None
    _cached_key: tuple[str, str, str] | None = None

    def __init__(
        self,
        model_size: str = "small",
        device: str = "auto",
        compute_type: str = "int8",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type

    def _get_model(self):
        key = (self.model_size, self.device, self.compute_type)
        if LocalWhisperASREngine._cached_model is not None and LocalWhisperASREngine._cached_key == key:
            return LocalWhisperASREngine._cached_model

        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            msg = "未安装 faster-whisper，请先安装后再使用本地模型"
            raise ASREngineError(msg) from e

        device = self.device
        compute_type = self.compute_type
        if device == "auto":
            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        if device == "cpu" and compute_type == "float16":
            compute_type = "int8"

        logger.info("加载本地 Faster-Whisper 模型: %s (%s / %s)", self.model_size, device, compute_type)
        model = WhisperModel(self.model_size, device=device, compute_type=compute_type)
        LocalWhisperASREngine._cached_model = model
        LocalWhisperASREngine._cached_key = key
        return model

    def transcribe(self, audio_path: Path, language_hint: str | None = None) -> ASRResult:
        model = self._get_model()
        lang_code = None
        if language_hint == "chinese":
            lang_code = "zh"
        elif language_hint == "english":
            lang_code = "en"

        segments, info = model.transcribe(
            str(audio_path),
            language=lang_code,
            word_timestamps=True,
            vad_filter=True,
        )

        words: list[ASRWord] = []
        for seg in segments:
            seg_words = getattr(seg, "words", None) or []
            if seg_words:
                for w in seg_words:
                    text = str(w.word).strip()
                    if not text:
                        continue
                    s_ms = int(round(w.start * 1000))
                    e_ms = int(round(w.end * 1000))
                    conf = float(getattr(w, "probability", 1.0))
                    if len(text) > 1 and not text.isascii():
                        words.extend(split_segment_to_words(text, s_ms, e_ms, confidence=conf))
                    else:
                        words.append(ASRWord(text=text, start_ms=s_ms, end_ms=max(s_ms + 20, e_ms), confidence=conf))
            else:
                words.extend(
                    split_segment_to_words(
                        str(seg.text),
                        int(round(seg.start * 1000)),
                        int(round(seg.end * 1000)),
                    ),
                )

        return ASRResult(words=words, engine=self.name, language=getattr(info, "language", lang_code))


def create_asr_engine(
    engine_type: ASREngineType | str,
    *,
    whisper_model_size: str = "small",
    whisper_device: str = "auto",
    whisper_compute_type: str = "int8",
) -> BaseASREngine:
    kind = ASREngineType.from_str(engine_type)
    if kind == ASREngineType.BCUT:
        return BcutASREngine()
    if kind == ASREngineType.JIANYING:
        return JianyingASREngine()
    return LocalWhisperASREngine(
        model_size=whisper_model_size,
        device=whisper_device,
        compute_type=whisper_compute_type,
    )


def transcribe_audio_with_fallback(
    audio_path: Path,
    *,
    primary_engine: ASREngineType | str = ASREngineType.BCUT,
    fallback_enabled: bool = True,
    language_hint: str | None = None,
    whisper_model_size: str = "small",
    whisper_device: str = "auto",
    whisper_compute_type: str = "int8",
) -> ASRResult:
    """按用户设置调用首选 ASR 引擎，失败且开启回退时依次尝试备选引擎."""
    primary = ASREngineType.from_str(primary_engine)
    order: list[ASREngineType] = [primary]
    if fallback_enabled:
        for alt in (ASREngineType.BCUT, ASREngineType.JIANYING, ASREngineType.WHISPER):
            if alt not in order:
                order.append(alt)

    errors: list[str] = []
    for engine_type in order:
        engine = create_asr_engine(
            engine_type,
            whisper_model_size=whisper_model_size,
            whisper_device=whisper_device,
            whisper_compute_type=whisper_compute_type,
        )
        try:
            res = engine.transcribe(audio_path, language_hint=language_hint)
            if res.words:
                return res
            errors.append(f"{engine.name}: 未识别到语音文本")
        except Exception as e:
            logger.warning("ASR 引擎 %s 失败: %s", engine.name, e)
            errors.append(f"{engine.name}: {e}")

    msg = "所有语音识别引擎均失败: " + "; ".join(errors)
    raise ASREngineError(msg)
