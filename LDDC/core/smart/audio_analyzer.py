"""轻量级音频响度与静音间隔分析器（基于 FFmpeg / NumPy，无冷启动开销）."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(slots=True)
class AudioAnalysis:
    """音频响度包络、静音间隔与音节起音特征."""

    sample_rate: int
    duration_ms: int
    hop_ms: float
    rms_db: np.ndarray
    onset_strength: np.ndarray
    active_mask: np.ndarray
    speech_segments: list[tuple[int, int]]
    silence_gaps: list[tuple[int, int]]

    def _ms_to_frame(self, ms: int) -> int:
        if len(self.rms_db) == 0:
            return 0
        idx = int(round(ms / self.hop_ms))
        return max(0, min(idx, len(self.rms_db) - 1))

    def _frame_to_ms(self, frame_idx: int) -> int:
        return int(round(frame_idx * self.hop_ms))

    def get_active_intervals(self, start_ms: int, end_ms: int) -> list[tuple[int, int]]:
        """获取指定时间范围内的非静音活跃片段列表."""
        if end_ms <= start_ms or len(self.active_mask) == 0:
            return [(start_ms, max(start_ms, end_ms))]

        f_start = self._ms_to_frame(start_ms)
        f_end = max(f_start + 1, self._ms_to_frame(end_ms) + 1)
        sub_mask = self.active_mask[f_start:f_end]
        if not np.any(sub_mask):
            return [(start_ms, end_ms)]

        intervals: list[tuple[int, int]] = []
        in_seg = False
        seg_start = f_start
        for offset, active in enumerate(sub_mask):
            idx = f_start + offset
            if active and not in_seg:
                seg_start = idx
                in_seg = True
            elif not active and in_seg:
                s = max(start_ms, self._frame_to_ms(seg_start))
                e = min(end_ms, self._frame_to_ms(idx))
                if e > s:
                    intervals.append((s, e))
                in_seg = False
        if in_seg:
            s = max(start_ms, self._frame_to_ms(seg_start))
            e = min(end_ms, end_ms)
            if e > s:
                intervals.append((s, e))
        return intervals or [(start_ms, end_ms)]

    def allocate_syllable_timestamps(
        self,
        start_ms: int,
        end_ms: int,
        count: int,
        weights: Sequence[float] | None = None,
    ) -> list[tuple[int, int]]:
        """结合响度包络、静音跳过与音节起音峰值，将 count 个字/词分配到 [start_ms, end_ms]."""
        if count <= 0:
            return []
        end_ms = max(end_ms, start_ms + count * 30)
        if count == 1:
            active = self.get_active_intervals(start_ms, end_ms)
            return [(active[0][0], active[-1][1])]

        token_weights = np.array(weights if weights and len(weights) == count else [1.0] * count, dtype=np.float64)
        token_weights = np.maximum(token_weights, 0.1)
        cum_targets = np.cumsum(token_weights) / np.sum(token_weights)

        f_start = self._ms_to_frame(start_ms)
        f_end = self._ms_to_frame(end_ms)
        if f_end <= f_start + 2 or len(self.rms_db) == 0:
            return self._uniform_split(start_ms, end_ms, cum_targets)

        sub_db = self.rms_db[f_start : f_end + 1]
        sub_mask = self.active_mask[f_start : f_end + 1]
        sub_onset = self.onset_strength[f_start : f_end + 1]

        # 构建仅在有声区域累积的响度权重曲线（静音帧权重极低，自然跳过停顿间隙）
        db_floor = float(np.percentile(sub_db, 15))
        energy = np.clip(sub_db - db_floor, 0.0, 45.0)
        voiced_weight = np.where(sub_mask, energy + 2.0, 0.05)

        total_w = float(np.sum(voiced_weight))
        if total_w <= 1e-6:
            return self._uniform_split(start_ms, end_ms, cum_targets)

        cum_energy = np.cumsum(voiced_weight) / total_w

        # 查找局部音节起音峰值用于边界微调（snap）
        onset_thresh = float(np.percentile(sub_onset, 70)) if len(sub_onset) > 4 else 0.0
        onset_peaks = [
            i
            for i in range(1, len(sub_onset) - 1)
            if sub_onset[i] >= onset_thresh
            and sub_onset[i] >= sub_onset[i - 1]
            and sub_onset[i] >= sub_onset[i + 1]
            and sub_mask[i]
        ]

        # 确定整体有声起点与终点
        active_indices = np.flatnonzero(sub_mask)
        if len(active_indices) > 0:
            first_active_ms = max(start_ms, self._frame_to_ms(f_start + int(active_indices[0])))
            last_active_ms = min(end_ms, self._frame_to_ms(f_start + int(active_indices[-1]) + 1))
            if last_active_ms <= first_active_ms + count * 20:
                first_active_ms, last_active_ms = start_ms, end_ms
        else:
            first_active_ms, last_active_ms = start_ms, end_ms

        boundaries: list[int] = [first_active_ms]
        snap_radius_frames = max(2, int(round(80.0 / self.hop_ms)))  # ±80ms 起音吸附窗

        for k in range(count - 1):
            target = float(cum_targets[k])
            raw_idx = int(np.searchsorted(cum_energy, target))
            raw_idx = max(1, min(raw_idx, len(sub_db) - 1))

            # 在邻域内吸附到最强的音节起音峰
            best_idx = raw_idx
            best_score = -1.0
            for peak in onset_peaks:
                dist = abs(peak - raw_idx)
                if dist <= snap_radius_frames:
                    score = float(sub_onset[peak]) / (1.0 + dist * 0.25)
                    if score > best_score:
                        best_score = score
                        best_idx = peak

            t_ms = self._frame_to_ms(f_start + best_idx)
            min_allowed = boundaries[-1] + 25
            max_allowed = last_active_ms - (count - 1 - k) * 25
            t_ms = max(min_allowed, min(t_ms, max(min_allowed, max_allowed)))
            boundaries.append(t_ms)

        boundaries.append(max(last_active_ms, boundaries[-1] + 25))

        results: list[tuple[int, int]] = []
        for idx in range(count):
            s = boundaries[idx]
            e = boundaries[idx + 1]
            # 若相邻两字之间跨越明显静音段，收紧前字的结束时间到静音起点，同时把后字起始时间推到静音终点
            seg_intervals = self.get_active_intervals(s, e)
            if seg_intervals:
                s_adj = seg_intervals[0][0]
                e_adj = seg_intervals[-1][1]
                if e_adj > s_adj + 20:
                    s, e = s_adj, e_adj
            if results and s < results[-1][1]:
                s = results[-1][1]
            if e <= s:
                e = s + 25
            results.append((s, e))

        return results

    @staticmethod
    def _uniform_split(start_ms: int, end_ms: int, cum_targets: np.ndarray) -> list[tuple[int, int]]:
        span = max(end_ms - start_ms, len(cum_targets) * 25)
        bounds = [start_ms] + [start_ms + int(round(span * float(t))) for t in cum_targets]
        bounds[-1] = max(bounds[-1], end_ms)
        return [(bounds[i], max(bounds[i] + 20, bounds[i + 1])) for i in range(len(cum_targets))]

    def segment_lines_by_silence(self, line_weights: Sequence[float]) -> list[tuple[int, int]]:
        """当原歌词完全无时间戳且无 ASR 锚点时，依据静音分句将多行歌词分配到有声段落."""
        n = len(line_weights)
        if n == 0:
            return []
        if not self.speech_segments:
            total = max(self.duration_ms, n * 2000)
            w = np.maximum(np.array(line_weights, dtype=np.float64), 1.0)
            cum = np.cumsum(w) / np.sum(w)
            return self._uniform_split(0, total, cum)

        # 将连续有声段按总时长映射分配各行
        seg_durations = [max(e - s, 1) for s, e in self.speech_segments]
        total_active = sum(seg_durations)
        w = np.maximum(np.array(line_weights, dtype=np.float64), 1.0)
        cum_w = np.cumsum(w) / np.sum(w)

        def active_pos_to_ms(pos: float) -> int:
            acc = 0.0
            for (s, e), dur in zip(self.speech_segments, seg_durations, strict=True):
                if acc + dur >= pos:
                    return int(round(s + (pos - acc)))
                acc += dur
            return self.speech_segments[-1][1]

        bounds = [self.speech_segments[0][0]]
        for ratio in cum_w:
            bounds.append(active_pos_to_ms(float(ratio) * total_active))

        results: list[tuple[int, int]] = []
        for i in range(n):
            s = bounds[i]
            e = max(s + 200, bounds[i + 1])
            results.append((s, e))
        return results


def load_audio_mono_pcm(audio_path: Path | str, sample_rate: int = 16000) -> tuple[np.ndarray, int]:
    """将任意格式音频解码为 16kHz 单声道 float32 PCM（优先 FFmpeg，备选 soundfile）."""
    path = Path(audio_path)
    if not path.is_file():
        msg = f"音频文件不存在: {path}"
        raise FileNotFoundError(msg)

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode == 0 and proc.stdout:
            samples = np.frombuffer(proc.stdout, dtype=np.float32)
            return samples, sample_rate

    # 备选：soundfile 直接读取 wav/flac/ogg
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim == 2:
        data = np.mean(data, axis=1)
    if sr != sample_rate and len(data) > 0:
        # 轻量级线性重采样（仅用于能量包络分析）
        new_len = max(1, int(round(len(data) * sample_rate / sr)))
        old_idx = np.linspace(0, len(data) - 1, num=len(data))
        new_idx = np.linspace(0, len(data) - 1, num=new_len)
        data = np.interp(new_idx, old_idx, data).astype(np.float32)
    return data, sample_rate


def analyze_audio_loudness(
    audio_path: Path | str,
    *,
    sample_rate: int = 16000,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    min_silence_ms: int = 260,
    min_speech_ms: int = 120,
) -> AudioAnalysis:
    """计算音频响度包络（RMS dBFS）、音节起音强度、语音段与静音间隔."""
    samples, sr = load_audio_mono_pcm(audio_path, sample_rate=sample_rate)
    return analyze_pcm_loudness(
        samples,
        sample_rate=sr,
        frame_ms=frame_ms,
        hop_ms=hop_ms,
        min_silence_ms=min_silence_ms,
        min_speech_ms=min_speech_ms,
    )


def analyze_pcm_loudness(
    samples: np.ndarray,
    *,
    sample_rate: int = 16000,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    min_silence_ms: int = 260,
    min_speech_ms: int = 120,
) -> AudioAnalysis:
    """对内存中的单声道 PCM 波形计算响度与静音分割（便于单元测试）."""
    duration_ms = int(round(len(samples) / sample_rate * 1000)) if sample_rate > 0 else 0
    frame_len = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    hop_len = max(1, int(round(sample_rate * hop_ms / 1000.0)))

    if len(samples) < frame_len:
        empty = np.zeros(1, dtype=np.float32)
        return AudioAnalysis(
            sample_rate=sample_rate,
            duration_ms=duration_ms,
            hop_ms=hop_ms,
            rms_db=np.array([-80.0], dtype=np.float32),
            onset_strength=empty,
            active_mask=np.array([False]),
            speech_segments=[],
            silence_gaps=[(0, duration_ms)] if duration_ms > 0 else [],
        )

    num_frames = 1 + (len(samples) - frame_len) // hop_len
    strides = (samples.strides[0] * hop_len, samples.strides[0])
    frames = np.lib.stride_tricks.as_strided(samples, shape=(num_frames, frame_len), strides=strides)

    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    rms_db = (20.0 * np.log10(rms)).astype(np.float32)

    # 3 帧平滑降低瞬态毛刺
    if len(rms_db) >= 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        smooth_db = np.convolve(rms_db, kernel, mode="same")
    else:
        smooth_db = rms_db

    # 自适应门限：结合高百分位（人声/音乐主体响度）与噪声基底
    p90 = float(np.percentile(smooth_db, 90))
    p15 = float(np.percentile(smooth_db, 15))
    if p90 - p15 < 8.0:
        threshold_db = p90 - 12.0
    else:
        threshold_db = max(p15 + 6.0, p90 - 22.0)

    raw_active = smooth_db >= threshold_db

    # 形态学平滑：填平短于 min_silence_ms 的短暂间隙，滤除短于 min_speech_ms 的孤立毛刺
    min_sil_frames = max(1, int(round(min_silence_ms / hop_ms)))
    min_sp_frames = max(1, int(round(min_speech_ms / hop_ms)))
    active_mask = raw_active.copy()

    # 1. 填充过短静音
    i = 0
    while i < len(active_mask):
        if not active_mask[i]:
            j = i
            while j < len(active_mask) and not active_mask[j]:
                j += 1
            if i > 0 and j < len(active_mask) and (j - i) < min_sil_frames:
                active_mask[i:j] = True
            i = j
        else:
            i += 1

    # 2. 滤除过短噪声脉冲
    i = 0
    while i < len(active_mask):
        if active_mask[i]:
            j = i
            while j < len(active_mask) and active_mask[j]:
                j += 1
            if (j - i) < min_sp_frames:
                active_mask[i:j] = False
            i = j
        else:
            i += 1

    # 提取语音段与静音段
    speech_segments: list[tuple[int, int]] = []
    silence_gaps: list[tuple[int, int]] = []
    i = 0
    while i < len(active_mask):
        state = bool(active_mask[i])
        j = i
        while j < len(active_mask) and bool(active_mask[j]) == state:
            j += 1
        s_ms = int(round(i * hop_ms))
        e_ms = min(duration_ms, int(round(j * hop_ms)))
        if e_ms > s_ms:
            if state:
                speech_segments.append((s_ms, e_ms))
            else:
                silence_gaps.append((s_ms, e_ms))
        i = j

    # 正向能量变化作为音节起音强度
    diff_db = np.diff(smooth_db, prepend=smooth_db[0])
    onset_strength = np.maximum(diff_db, 0.0).astype(np.float32)

    return AudioAnalysis(
        sample_rate=sample_rate,
        duration_ms=duration_ms,
        hop_ms=hop_ms,
        rms_db=smooth_db,
        onset_strength=onset_strength,
        active_mask=active_mask,
        speech_segments=speech_segments,
        silence_gaps=silence_gaps,
    )
