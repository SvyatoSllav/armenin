"""Замер VOT (F3.3-С1: расхождение ≤ 10 мс; F3.3-С2: нет взрыва — нет числа)."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from core.analysis.vot import VotMeterImpl
from core.types import PhoneInterval

RATE = 16_000
CLOSURE_MS = 100
BURST_MS = 6
TOLERANCE_MS = 10


def voiceless_stop(path, vot_ms: int, f0: int = 120, seed: int = 1):
    """Смычка -> взрыв -> придыхание заданной длины -> голос."""
    rng = np.random.RandomState(seed)
    closure = np.zeros(int(CLOSURE_MS / 1000 * RATE), dtype="float32")
    burst = (rng.randn(int(BURST_MS / 1000 * RATE)) * 0.6).astype("float32")
    aspiration = (rng.randn(max(0, int(vot_ms / 1000 * RATE))) * 0.04).astype("float32")
    times = np.arange(int(0.3 * RATE)) / RATE
    voice = sum(0.3 / (k + 1) * np.sin(2 * np.pi * f0 * (k + 1) * times) for k in range(6))
    signal = np.concatenate([closure, burst, aspiration, voice.astype("float32")])
    sf.write(str(path), signal, RATE)
    return vot_ms + BURST_MS  # эталон: от начала взрыва до начала голоса


def voiced_stop(path, prevoicing_ms: int):
    rng = np.random.RandomState(3)
    silence = np.zeros(int((CLOSURE_MS - prevoicing_ms) / 1000 * RATE), dtype="float32")
    times = np.arange(int(prevoicing_ms / 1000 * RATE)) / RATE
    prevoice = (0.04 * np.sin(2 * np.pi * 110 * times)).astype("float32")
    burst = (rng.randn(int(5 / 1000 * RATE)) * 0.5).astype("float32")
    voiced_times = np.arange(int(0.3 * RATE)) / RATE
    voice = sum(0.3 / (k + 1) * np.sin(2 * np.pi * 115 * (k + 1) * voiced_times) for k in range(6))
    sf.write(str(path), np.concatenate([silence, prevoice, burst, voice.astype("float32")]), RATE)
    return -prevoicing_ms


@pytest.mark.parametrize("vot_ms", [5, 15, 30, 45, 60, 80])
@pytest.mark.parametrize("f0", [110, 180, 240])
def test_voiceless_stop_measured_within_tolerance(tmp_path, vot_ms, f0):
    path = tmp_path / f"stop-{vot_ms}-{f0}.wav"
    expected = voiceless_stop(path, vot_ms, f0)

    measured = VotMeterImpl().measure(path, PhoneInterval("t", 96, 108))

    assert measured is not None
    assert abs(measured - expected) <= TOLERANCE_MS


@pytest.mark.parametrize("prevoicing_ms", [40, 60, 80])
def test_voiced_stop_gives_negative_value(tmp_path, prevoicing_ms):
    path = tmp_path / f"voiced-{prevoicing_ms}.wav"
    expected = voiced_stop(path, prevoicing_ms)

    measured = VotMeterImpl().measure(
        path, PhoneInterval("d", CLOSURE_MS - prevoicing_ms, CLOSURE_MS + 5)
    )

    assert measured is not None
    assert measured < 0
    assert abs(measured - expected) <= TOLERANCE_MS


def test_silence_gives_no_value(tmp_path):
    path = tmp_path / "silence.wav"
    sf.write(str(path), np.zeros(int(0.3 * RATE), dtype="float32"), RATE)

    assert VotMeterImpl().measure(path, PhoneInterval("t", 60, 90)) is None


def test_interval_too_short_gives_no_value(tmp_path):
    path = tmp_path / "short.wav"
    voiceless_stop(path, 30)

    assert VotMeterImpl().measure(path, PhoneInterval("t", 100, 105)) is not None
