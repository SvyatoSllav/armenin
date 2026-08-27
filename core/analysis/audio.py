"""AudioIntake: приём записи и контроль качества (F3.1).

Негодная запись отклоняется с причиной ДО разбора — оценка плохого сигнала
даёт ложные вердикты, а ложное замечание дороже пропущенного (D-13).
"""

from __future__ import annotations

import logging
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from core.types import Quality

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
FRAME_MS = 20


@dataclass(slots=True)
class IntakeSettings:
    """Пороги контроля качества. Акустические, не языковые — живут в конфиге."""

    target_peak_dbfs: float = -3.0
    clip_level: float = 0.99
    clip_share: float = 0.001
    margin_ms: int = 150
    min_snr_db: float = 10.0
    min_duration_ratio: float = 0.4
    max_duration_ratio: float = 1.8
    min_speech_ms: int = 120


@dataclass(slots=True)
class IntakeReport:
    wav_path: Path
    quality: Quality
    reason: str | None
    duration_ms: int
    speech_ms: int
    snr_db: float | None


class AudioIntakeError(RuntimeError):
    """Запись не удалось даже прочитать (битый контейнер, нет ffmpeg)."""


def convert_to_wav(src: Path, dst: Path) -> Path:
    """WebM/Opus/что угодно -> WAV 16 кГц mono 16 бит через ffmpeg."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-sample_fmt", "s16", str(dst)],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0 or not dst.exists():
        raise AudioIntakeError(f"ffmpeg не смог прочитать запись: {result.stderr.strip()[:200]}")
    return dst


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    samples, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    return samples, rate


def peak_dbfs(samples: np.ndarray) -> float:
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    return -math.inf if peak <= 0 else 20 * math.log10(peak)


def normalize_peak(samples: np.ndarray, target_dbfs: float) -> np.ndarray:
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak <= 0:
        return samples
    return samples * (10 ** (target_dbfs / 20) / peak)


def clipping_share(samples: np.ndarray, level: float) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.mean(np.abs(samples) >= level))


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0


def _db(value: float) -> float:
    return -math.inf if value <= 0 else 20 * math.log10(value)


class SpeechDetector:
    """Silero VAD, если установлен; иначе энергетический детектор по кадрам."""

    def __init__(self) -> None:
        self._model = self._load_silero()

    def _load_silero(self):
        try:
            from silero_vad import load_silero_vad

            return load_silero_vad()
        except Exception as exc:  # noqa: BLE001 — VAD опционален
            log.info("silero-vad недоступен (%s): используется энергетический VAD", exc)
            return None

    def segments(self, samples: np.ndarray, rate: int) -> list[tuple[int, int]]:
        """Отрезки речи в сэмплах."""
        if self._model is not None:
            found = self._silero_segments(samples, rate)
            if found is not None:
                return found
        return self._energy_segments(samples, rate)

    def _silero_segments(self, samples: np.ndarray, rate: int) -> list[tuple[int, int]] | None:
        try:
            import torch
            from silero_vad import get_speech_timestamps

            stamps = get_speech_timestamps(
                torch.from_numpy(samples.copy()), self._model, sampling_rate=rate
            )
            return [(int(s["start"]), int(s["end"])) for s in stamps]
        except Exception as exc:  # noqa: BLE001 — падение VAD не должно ронять разбор
            log.warning("silero-vad не отработал (%s): энергетический запасной путь", exc)
            return None

    def _energy_segments(self, samples: np.ndarray, rate: int) -> list[tuple[int, int]]:
        frame = int(rate * FRAME_MS / 1000)
        if frame == 0 or samples.size < frame:
            return []
        frames = samples[: samples.size // frame * frame].reshape(-1, frame)
        energies = np.sqrt(np.mean(np.square(frames), axis=1))
        if not np.any(energies > 0):
            return []
        threshold = max(float(np.percentile(energies, 20)) * 3, float(np.max(energies)) * 0.08)
        voiced = energies >= threshold
        return _merge_frames(voiced, frame)


def _merge_frames(voiced: np.ndarray, frame: int) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    start: int | None = None
    for index, is_voiced in enumerate(voiced):
        if is_voiced and start is None:
            start = index
        elif not is_voiced and start is not None:
            segments.append((start * frame, index * frame))
            start = None
    if start is not None:
        segments.append((start * frame, len(voiced) * frame))
    return segments


class FfmpegAudioIntake:
    """Реализация протокола AudioIntake."""

    def __init__(self, work_dir: Path, settings: IntakeSettings | None = None) -> None:
        self.work_dir = work_dir
        self.settings = settings or IntakeSettings()
        self._detector = SpeechDetector()

    def prepare(self, src: Path, ref_ms: int | None) -> tuple[Path, Quality]:
        report = self.prepare_report(src, ref_ms)
        return report.wav_path, report.quality

    def prepare_report(self, src: Path, ref_ms: int | None) -> IntakeReport:
        wav_path = self._converted_path(src)
        convert_to_wav(src, wav_path)
        samples, rate = read_wav(wav_path)
        duration_ms = int(samples.size / rate * 1000)

        clipped = clipping_share(samples, self.settings.clip_level)
        if clipped > self.settings.clip_share:
            return self._reject(
                wav_path, Quality.CLIPPED, duration_ms, 0, None,
                f"запись перегружена: {clipped * 100:.1f}% отсчётов на пределе — говорите тише "
                "или отодвиньте микрофон",
            )

        segments = self._detector.segments(samples, rate)
        if not segments:
            return self._reject(
                wav_path, Quality.NO_SPEECH, duration_ms, 0, None, "речь не обнаружена"
            )

        speech_ms = int(sum(end - start for start, end in segments) / rate * 1000)
        snr = self._snr_db(samples, segments)
        quality, reason = self._judge(speech_ms, snr, ref_ms)
        if quality is not Quality.OK:
            return self._reject(wav_path, quality, duration_ms, speech_ms, snr, reason)

        trimmed = self._trim(samples, rate, segments)
        sf.write(str(wav_path), normalize_peak(trimmed, self.settings.target_peak_dbfs), rate)
        return IntakeReport(
            wav_path, Quality.OK, None, int(trimmed.size / rate * 1000), speech_ms, snr
        )

    def _converted_path(self, src: Path) -> Path:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        return self.work_dir / f"{src.stem}.wav"

    def _reject(
        self, wav_path: Path, quality: Quality, duration_ms: int,
        speech_ms: int, snr: float | None, reason: str,
    ) -> IntakeReport:
        return IntakeReport(wav_path, quality, reason, duration_ms, speech_ms, snr)

    def _judge(
        self, speech_ms: int, snr: float | None, ref_ms: int | None
    ) -> tuple[Quality, str | None]:
        if speech_ms < self.settings.min_speech_ms:
            return Quality.TOO_SHORT, "речь короче четверти секунды"
        if snr is not None and snr < self.settings.min_snr_db:
            return Quality.NOISY, (
                f"фон слишком громкий (разница речи и тишины {snr:.0f} дБ при норме "
                f"{self.settings.min_snr_db:.0f} дБ)"
            )
        if ref_ms:
            ratio = speech_ms / ref_ms
            if ratio < self.settings.min_duration_ratio:
                return Quality.TOO_SHORT, "сказано заметно быстрее эталона — фраза произнесена не целиком"
            if ratio > self.settings.max_duration_ratio:
                return Quality.TOO_LONG, "сказано заметно длиннее эталона — лишние паузы или слова"
        return Quality.OK, None

    def _snr_db(self, samples: np.ndarray, segments: list[tuple[int, int]]) -> float | None:
        mask = np.zeros(samples.size, dtype=bool)
        for start, end in segments:
            mask[start:end] = True
        silence = samples[~mask]
        if silence.size < samples.size * 0.02:
            return None
        return _db(_rms(samples[mask])) - _db(_rms(silence))

    def _trim(
        self, samples: np.ndarray, rate: int, segments: list[tuple[int, int]]
    ) -> np.ndarray:
        margin = int(rate * self.settings.margin_ms / 1000)
        start = max(0, segments[0][0] - margin)
        end = min(samples.size, segments[-1][1] + margin)
        return samples[start:end]
