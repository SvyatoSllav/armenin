"""Свойства оптимизаций ОПТ-2…ОПТ-12, которые проверяются без корпусов."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from core.analysis.phones import EnsemblePhoneRecognizer, RecognizerAlphabet, apply_quantization
from core.calibration import PersonalSettings, personal_thresholds
from core.types import Thresholds
from server.dialogue import CrossCheckAsr, _relative_distance


# --- ОПТ-3: ансамбль -------------------------------------------------------


class FakeRecognizer:
    def __init__(self, phones: list[str]) -> None:
        self._phones = phones

    def transcribe(self, wav):  # noqa: ARG002
        from core.types import PhoneObservation

        return [
            PhoneObservation(phone, 0.9, None, index, index + 1, {phone: 0.9})
            for index, phone in enumerate(self._phones)
        ]


def test_ensemble_marks_agreement(tmp_path):
    ensemble = EnsemblePhoneRecognizer(FakeRecognizer(["t", "a"]), FakeRecognizer(["t", "a"]))

    observations = ensemble.transcribe(tmp_path / "x.wav")

    assert all(observation.agreed for observation in observations)


def test_ensemble_marks_disagreement(tmp_path):
    ensemble = EnsemblePhoneRecognizer(FakeRecognizer(["tʰ", "a"]), FakeRecognizer(["t", "a"]))

    observations = ensemble.transcribe(tmp_path / "x.wav")

    assert [observation.agreed for observation in observations] == [False, True]


def test_ensemble_survives_missing_second_model(tmp_path):
    from core.analysis.phones import ModelUnavailable

    class Broken:
        def transcribe(self, wav):  # noqa: ARG002
            raise ModelUnavailable("нет модели")

    ensemble = EnsemblePhoneRecognizer(FakeRecognizer(["t"]), Broken())

    assert len(ensemble.transcribe(tmp_path / "x.wav")) == 1


# --- ОПТ-2: квантизация ----------------------------------------------------


def test_unknown_quantization_mode_keeps_model_intact():
    sentinel = object()

    assert apply_quantization(sentinel, "нечто") is sentinel


def test_fp32_is_a_no_op():
    sentinel = object()

    assert apply_quantization(sentinel, "fp32") is sentinel


# --- ОПТ-4: кросс-проверка расшифровок -------------------------------------


def test_identical_transcripts_have_zero_distance():
    assert _relative_distance("ես թեյ եմ", "ես թեյ եմ") == 0.0


def test_distance_grows_with_difference():
    close = _relative_distance("ես թեյ եմ", "ես թեյ էմ")
    far = _relative_distance("ես թեյ եմ", "բարև Ձեզ")

    assert 0 < close < far


def test_cross_check_is_transparent_when_not_configured(tmp_path):
    checker = CrossCheckAsr("", "", "", 5, 0.0)

    assert checker.verify(tmp_path / "x.wav", "текст") == (True, None)


# --- ОПТ-8: личные пороги --------------------------------------------------


def base_thresholds() -> Thresholds:
    return Thresholds(per_phone={"t": 0.4}, default=0.45, delta_substitution=0.2, source="base")


def add_verdicts(store, phoneme: str, confidences: list[float]) -> None:
    store.execute(
        "INSERT INTO attempts (id, user_id, ts, mode, audio_path, duration_ms, quality,"
        " target_text, alignment) VALUES (1, 1, ?, 'phrase', '', 100, 'ok', 'x', 'ok')",
        (datetime.now(timezone.utc).isoformat(),),
    )
    store.executemany(
        "INSERT INTO verdicts (attempt_id, idx, target, heard, status, confidence,"
        " char_start, char_end, word_idx) VALUES (1, ?, ?, ?, 'correct', ?, 0, 1, 0)",
        [(index, phoneme, phoneme, value) for index, value in enumerate(confidences)],
    )


def test_personal_thresholds_need_enough_evidence(store):
    add_verdicts(store, "t", [0.9] * 10)

    result = personal_thresholds(store, base_thresholds(), PersonalSettings(min_verdicts=150))

    assert result.for_phone("t") == 0.4


def test_personal_threshold_raises_but_never_lowers(store):
    add_verdicts(store, "t", [0.95] * 200)

    result = personal_thresholds(store, base_thresholds(), PersonalSettings(min_verdicts=150))

    assert result.for_phone("t") >= 0.4
    assert "personal" in result.source


def test_weak_personal_distribution_does_not_relax_the_bar(store):
    add_verdicts(store, "t", [0.1] * 200)

    result = personal_thresholds(store, base_thresholds(), PersonalSettings(min_verdicts=150))

    assert result.for_phone("t") == 0.4


def test_personal_calibration_can_be_switched_off(store):
    add_verdicts(store, "t", [0.95] * 200)

    result = personal_thresholds(
        store, base_thresholds(), PersonalSettings(enabled=False, min_verdicts=150)
    )

    assert result.source == "base"


# --- ОПТ-9: кэш G2P --------------------------------------------------------


def test_g2p_cache_returns_identical_result(store, pack):
    pack.attach_g2p_cache(store.g2p_cache())
    engine = pack.g2p()

    first = engine.to_phones("Ես թեյ եմ")
    second = engine.to_phones("Ես թեյ եմ")

    assert [(p.ipa, p.char_start, p.char_end, p.word_idx) for p in first] == [
        (p.ipa, p.char_start, p.char_end, p.word_idx) for p in second
    ]


def test_g2p_cache_actually_stores_rows(store, pack):
    pack.attach_g2p_cache(store.g2p_cache())
    pack.g2p().to_phones("բարև")

    assert store.one("SELECT COUNT(*) AS n FROM g2p_cache")["n"] >= 1


# --- ОПТ-6/7: приоритет источников аудио -----------------------------------


def test_native_clip_wins_over_synthesis(tmp_path):
    from core.tts import ContentVoice, LocalTts, PremiumTts

    native = tmp_path / "native.wav"
    native.write_bytes(b"RIFF")
    voice = ContentVoice(lambda text: native, PremiumTts("", "", "", "", ""),
                         LocalTts("none", "", tmp_path, ""), tmp_path)

    result = voice.voice_for("слово")

    assert result.source == "native"


def test_pairs_are_never_synthesized(tmp_path):
    from core.tts import ContentVoice, LocalTts, PremiumTts

    voice = ContentVoice(lambda text: None, PremiumTts("", "", "", "", ""),
                         LocalTts("none", "", tmp_path, ""), tmp_path)

    assert voice.voice_for("слово", natives_only=True) is None
