"""Конвейер разбора целиком: качество, вердикты, тайминги, бюджет (F3.1, F3.2)."""

from __future__ import annotations

import subprocess
import time

import numpy as np
import pytest
import soundfile as sf

from core.analysis.analyzer import AnalyzerSettings, SpeechAnalyzerImpl, aggregate_reports
from core.analysis.audio import FfmpegAudioIntake, IntakeSettings
from core.types import AnalysisRequest, Mode, Quality, VerdictStatus

PHRASE = "Ես թեյ եմ ուզում"
RATE = 16_000


@pytest.fixture
def speech(tmp_path, pack):
    """Синтез эталонной фразы: единственный доступный «носитель» в тестах."""
    path = tmp_path / "speech.wav"
    voice = pack.manifest["g2p"]["voice"]
    result = subprocess.run(
        ["espeak-ng", "-v", voice, "-s", "130", "-w", str(path), PHRASE],
        capture_output=True, check=False,
    )
    if result.returncode != 0 or not path.exists():
        pytest.skip("espeak-ng недоступен")
    return path


class NoTimeAligner:
    def align(self, wav, text):  # noqa: ARG002
        return None


def analyzer_for(pack, tmp_path, recognizer, time_aligner=None, **settings):
    return SpeechAnalyzerImpl(
        pack,
        FfmpegAudioIntake(tmp_path / "work", IntakeSettings()),
        recognizer,
        time_aligner or NoTimeAligner(),
        AnalyzerSettings(**settings),
    )


def phones_of(pack, text: str) -> list[str]:
    return pack.g2p().phones_only(text)


# --- контроль качества -----------------------------------------------------


def test_clipped_recording_is_rejected_before_analysis(tmp_path, pack, scripted_recognizer):
    path = tmp_path / "clipped.wav"
    sf.write(str(path), np.ones(RATE, dtype="float32"), RATE)

    report = analyzer_for(pack, tmp_path, scripted_recognizer([])).analyze(
        AnalysisRequest(path, PHRASE, Mode.PHRASE)
    )

    assert report.quality is Quality.CLIPPED
    assert report.quality_reason
    assert report.verdicts == []


def test_silence_is_rejected_with_reason(tmp_path, pack, scripted_recognizer):
    path = tmp_path / "silence.wav"
    sf.write(str(path), np.zeros(RATE, dtype="float32"), RATE)

    report = analyzer_for(pack, tmp_path, scripted_recognizer([])).analyze(
        AnalysisRequest(path, PHRASE, Mode.PHRASE)
    )

    assert report.quality is Quality.NO_SPEECH


def test_clean_recording_passes_intake(tmp_path, pack, speech, scripted_recognizer):
    heard = [(phone, 0.95) for phone in phones_of(pack, PHRASE)]

    report = analyzer_for(pack, tmp_path, scripted_recognizer(heard)).analyze(
        AnalysisRequest(speech, PHRASE, Mode.PHRASE)
    )

    assert report.quality is Quality.OK


# --- вердикты --------------------------------------------------------------


def test_native_like_chain_has_no_errors(tmp_path, pack, speech, scripted_recognizer):
    heard = [(phone, 0.95) for phone in phones_of(pack, PHRASE)]

    report = analyzer_for(pack, tmp_path, scripted_recognizer(heard)).analyze(
        AnalysisRequest(speech, PHRASE, Mode.PHRASE)
    )

    assert report.wrong == 0
    assert report.ok_share == 1.0


def test_substituted_aspirate_is_reported_with_contrast(tmp_path, pack, speech, scripted_recognizer):
    phones = phones_of(pack, PHRASE)
    heard = [(("t" if phone == "tʰ" else phone), 0.95) for phone in phones]
    alternatives = {index: {"t": 0.95, "tʰ": 0.01} for index, p in enumerate(phones) if p == "tʰ"}

    report = analyzer_for(pack, tmp_path, scripted_recognizer(heard, alternatives)).analyze(
        AnalysisRequest(speech, PHRASE, Mode.PHRASE)
    )

    problem = next(v for v in report.verdicts if v.target == "tʰ")
    assert problem.status is VerdictStatus.SUBSTITUTED
    assert problem.contrast_id == "aspirated-t"


def test_word_with_error_is_marked(tmp_path, pack, speech, scripted_recognizer):
    phones = phones_of(pack, PHRASE)
    heard = [(("t" if phone == "tʰ" else phone), 0.95) for phone in phones]
    alternatives = {index: {"t": 0.95, "tʰ": 0.01} for index, p in enumerate(phones) if p == "tʰ"}

    report = analyzer_for(pack, tmp_path, scripted_recognizer(heard, alternatives)).analyze(
        AnalysisRequest(speech, PHRASE, Mode.PHRASE)
    )

    assert [word.has_error for word in report.words] == [False, True, False, False]


def test_failed_alignment_keeps_verdicts_without_timings(tmp_path, pack, speech, scripted_recognizer):
    heard = [(phone, 0.95) for phone in phones_of(pack, PHRASE)]

    report = analyzer_for(pack, tmp_path, scripted_recognizer(heard)).analyze(
        AnalysisRequest(speech, PHRASE, Mode.PHRASE)
    )

    assert report.alignment == "failed"
    assert report.verdicts
    assert all(verdict.t_start_ms is None for verdict in report.verdicts)


def test_analysis_fits_the_time_budget(tmp_path, pack, speech, scripted_recognizer):
    heard = [(phone, 0.95) for phone in phones_of(pack, PHRASE)]
    analyzer = analyzer_for(pack, tmp_path, scripted_recognizer(heard))

    started = time.perf_counter()
    analyzer.analyze(AnalysisRequest(speech, PHRASE, Mode.PHRASE))

    assert time.perf_counter() - started <= 10


# --- усреднение попыток (ОПТ-12) -------------------------------------------


def build_report(statuses: list[str], pack):
    from core.types import AnalysisReport, Verdict

    report = AnalysisReport(quality=Quality.OK, alignment="ok", target_text="x")
    report.verdicts = [
        Verdict(index, "tʰ", "t", VerdictStatus(status), 0.9, None, None, 0, 1, 0, "aspirated-t")
        for index, status in enumerate(statuses)
    ]
    return report


def test_error_repeated_in_both_attempts_survives(pack):
    merged = aggregate_reports([
        build_report(["substituted"], pack), build_report(["substituted"], pack)
    ])

    assert merged.verdicts[0].status is VerdictStatus.SUBSTITUTED


def test_error_seen_once_becomes_unsure(pack):
    merged = aggregate_reports([
        build_report(["substituted"], pack), build_report(["correct"], pack)
    ])

    assert merged.verdicts[0].status is VerdictStatus.UNSURE


def test_two_confident_correct_attempts_clear_doubt(pack):
    merged = aggregate_reports([
        build_report(["unsure"], pack), build_report(["correct"], pack)
    ])

    assert merged.verdicts[0].status is VerdictStatus.CORRECT
