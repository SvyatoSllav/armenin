"""VotMeter: замер voice onset time (F3.3).

Придыхание — единственная ошибка акцента с прямым физическим признаком,
поэтому оно измеряется, а не оценивается вероятностью (D-11). Взрыв не найден —
значение не выдумывается, возвращается None (F3.3-С2).

Детектор работает по сигналу напрямую с шагом 1 мс: огибающая интенсивности
Praat сглажена окном ~60 мс, а критерий приёмки требует точности ±10 мс.
Гармоничность считается как нормированная автокорреляция (та же величина,
из которой Praat получает HNR), порог задан в долях: 0.45.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.analysis.audio import read_wav
from core.types import PhoneInterval

log = logging.getLogger(__name__)

MIN_F0_HZ = 60
MAX_F0_HZ = 400


@dataclass(slots=True)
class VotSettings:
    """Параметры детектора. Акустика, не язык: зоны приходят из калибровки."""

    lead_ms: int = 30            # окно влево от смычного — там ищется предголос
    tail_ms: int = 120           # окно вправо — там ищется начало голоса
    step_ms: int = 1
    energy_window_ms: int = 4
    voicing_window_ms: int = 25
    min_burst_db: float = -25.0  # взрыв тише этого уровня от пика окна не считается
    voicing_strength: float = 0.45
    voicing_hold_ms: int = 15
    max_vot_ms: float = 200.0


def _frame_signal(samples: np.ndarray, window: int, hop: int) -> np.ndarray:
    """Матрица перекрывающихся окон (по строке на шаг)."""
    if samples.size < window:
        return np.empty((0, window), dtype=samples.dtype)
    count = 1 + (samples.size - window) // hop
    strides = (samples.strides[0] * hop, samples.strides[0])
    return np.lib.stride_tricks.as_strided(samples, (count, window), strides)


def energy_envelope_db(samples: np.ndarray, rate: int, settings: VotSettings) -> np.ndarray:
    """Огибающая интенсивности в дБ с шагом step_ms."""
    window = max(2, int(rate * settings.energy_window_ms / 1000))
    hop = max(1, int(rate * settings.step_ms / 1000))
    frames = _frame_signal(samples, window, hop)
    if frames.size == 0:
        return np.empty(0)
    rms = np.sqrt(np.mean(np.square(frames.astype(np.float64)), axis=1))
    floor = max(float(rms.max()) * 1e-6, 1e-12)
    return 20 * np.log10(np.maximum(rms, floor))


def voicing_strength(
    samples: np.ndarray, rate: int, settings: VotSettings, window_ms: int | None = None
) -> np.ndarray:
    """Нормированная автокорреляция в полосе голоса, шаг step_ms, значения 0..1."""
    window = max(8, int(rate * (window_ms or settings.voicing_window_ms) / 1000))
    hop = max(1, int(rate * settings.step_ms / 1000))
    frames = _frame_signal(samples, window, hop).astype(np.float64)
    if frames.size == 0:
        return np.empty(0)
    centred = frames - frames.mean(axis=1, keepdims=True)
    taper = np.hanning(window)
    correlation = _autocorrelation(centred * taper, window)
    # Метод Бурсмы: автокорреляция сигнала делится на автокорреляцию окна,
    # иначе короткое окно недооценивает длинные лаги, а шум переоценивает их.
    window_correlation = _autocorrelation(taper[None, :], window)[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized = correlation / np.maximum(window_correlation, 1e-12)
    lag_min = max(1, rate // MAX_F0_HZ)
    lag_max = min(window - 1, rate // MIN_F0_HZ)
    if lag_max <= lag_min:
        return np.zeros(frames.shape[0])
    peaks = normalized[:, lag_min:lag_max].max(axis=1)
    zero_lag = normalized[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        strength = np.where(zero_lag > 0, peaks / zero_lag, 0.0)
    return np.clip(np.nan_to_num(strength), 0.0, 1.0)


def _autocorrelation(frames: np.ndarray, window: int) -> np.ndarray:
    spectrum = np.fft.rfft(frames, n=2 * window, axis=1)
    return np.fft.irfft(spectrum * np.conjugate(spectrum), axis=1)[:, :window]


def _first_sustained_run(flags: np.ndarray, length: int) -> int | None:
    """Индекс начала первого участка, где условие держится `length` шагов."""
    if flags.size < length:
        return None
    sustained = np.convolve(flags.astype(int), np.ones(length, dtype=int), mode="valid")
    hits = np.flatnonzero(sustained == length)
    return int(hits[0]) if hits.size else None


class VotMeterImpl:
    """Реализация протокола VotMeter."""

    def __init__(self, settings: VotSettings | None = None) -> None:
        self.settings = settings or VotSettings()

    def measure(self, wav: Path, interval: PhoneInterval) -> float | None:
        window = self._window(wav, interval)
        if window is None:
            return None
        samples, rate, window_start_ms = window
        burst_ms = self._burst_ms(samples, rate)
        if burst_ms is None:
            return None
        voice_ms = self._voice_onset_ms(samples, rate)
        if voice_ms is None:
            return None
        vot_ms = voice_ms - burst_ms
        if abs(vot_ms) > self.settings.max_vot_ms:
            log.debug("VOT %0.1f мс вне допустимого диапазона — не публикуется", vot_ms)
            return None
        return round(vot_ms, 1)

    def _window(self, wav: Path, interval: PhoneInterval):
        try:
            samples, rate = read_wav(wav)
        except Exception as exc:  # noqa: BLE001 — битый файл не роняет разбор
            log.warning("не удалось открыть запись для VOT: %s", exc)
            return None
        start_ms = max(0, interval.t_start_ms - self.settings.lead_ms)
        end_ms = interval.t_end_ms + self.settings.tail_ms
        start = int(start_ms * rate / 1000)
        end = min(samples.size, int(end_ms * rate / 1000))
        if end - start < rate * 0.03:
            return None
        return samples[start:end], rate, start_ms

    def _burst_ms(self, samples: np.ndarray, rate: int) -> float | None:
        envelope = energy_envelope_db(samples, rate, self.settings)
        if envelope.size < 3:
            return None
        rise = np.diff(envelope)
        # Кандидаты — только достаточно громкие кадры: подъём из тишины
        # в слабый предголос не является взрывом (F3.3-С2).
        loud_enough = envelope[1:] >= envelope.max() + self.settings.min_burst_db
        if not loud_enough.any():
            return None
        candidates = np.where(loud_enough, rise, -np.inf)
        index = int(np.argmax(candidates)) + 1
        if not math.isfinite(envelope[index]):
            return None
        # Значение кадра относится к его середине, а не к началу.
        return index * self.settings.step_ms + self.settings.energy_window_ms / 2

    def _voice_onset_ms(self, samples: np.ndarray, rate: int) -> float | None:
        """Первый момент, где гармоничность держится выше порога заданное время.

        Окно 25 мс — компромисс: короче окно надёжно не отличает шум придыхания
        от голоса (нормированная автокорреляция шума на 15-мс окне доходит до 1),
        длиннее — размазывает границу за пределы допуска ±10 мс.
        """
        strength = voicing_strength(samples, rate, self.settings)
        hold = max(1, int(self.settings.voicing_hold_ms / self.settings.step_ms))
        index = _first_sustained_run(strength >= self.settings.voicing_strength, hold)
        if index is None:
            return None
        # Значение кадра относится к его середине.
        return index * self.settings.step_ms + self.settings.voicing_window_ms / 2
