"""SpeechAnalyzer — фасад конвейера разбора (F3.2).

Один и тот же контракт обслуживает оба пути вызова: синхронный из Gateway
(экран «Фраза», упражнения, повторения) и асинхронный из очереди диалога.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

from core.analysis.align_seq import NeedlemanWunschAligner
from core.analysis.align_time import CtcForcedAligner, MfaTimeAligner, MmsFaTimeAligner
from core.analysis.audio import FfmpegAudioIntake, IntakeSettings
from core.analysis.g2p import split_words
from core.analysis.phones import build_recognizer
from core.analysis.verdict import VerdictEngineImpl
from core.analysis.vot import VotMeterImpl
from core.types import (
    AnalysisReport,
    AnalysisRequest,
    PhoneInterval,
    Quality,
    TargetPhone,
    Verdict,
    VerdictStatus,
    WordSpan,
)

log = logging.getLogger(__name__)

FRAME_MS = 20


@dataclass(slots=True)
class AnalyzerSettings:
    budget_s: float = 10.0
    measure_vot: bool = True
    frame_timings_fallback: bool = False
    repeats: int = 1          # ОПТ-12: сколько попыток усредняется в карточках
    profile: str = "interactive"


class ChainTimeAligner:
    """Цепочка выравнивателей: первый, который справился, тот и отвечает."""

    def __init__(self, aligners: list) -> None:
        self._aligners = aligners

    def align(self, wav, text):
        for aligner in self._aligners:
            intervals = aligner.align(wav, text)
            if intervals:
                return intervals
        return None


class SpeechAnalyzerImpl:
    """Реализация протокола SpeechAnalyzer."""

    def __init__(
        self,
        pack,
        intake,
        recognizer,
        time_aligner,
        settings: AnalyzerSettings | None = None,
        thresholds_provider=None,
    ) -> None:
        self._pack = pack
        self._intake = intake
        self._recognizer = recognizer
        self._time_aligner = time_aligner
        self._thresholds_provider = thresholds_provider or pack.thresholds
        self._seq_aligner = NeedlemanWunschAligner()
        self._verdicts = VerdictEngineImpl()
        self._vot = VotMeterImpl()
        self.settings = settings or AnalyzerSettings()

    def analyze(self, req: AnalysisRequest) -> AnalysisReport:
        started = time.perf_counter()
        report = self._analyze(req)
        elapsed = time.perf_counter() - started
        if elapsed > self.settings.budget_s:
            log.warning(
                "разбор занял %.1f с при бюджете %.1f с (F3.2-С4)", elapsed, self.settings.budget_s
            )
        return report

    def _analyze(self, req: AnalysisRequest) -> AnalysisReport:
        intake = self._intake.prepare_report(req.wav_path, req.reference_duration_ms)
        if intake.quality is not Quality.OK:
            return AnalysisReport(
                quality=intake.quality,
                alignment="failed",
                target_text=req.target_text,
                quality_reason=intake.reason,
                wav_path=intake.wav_path,
                duration_ms=intake.duration_ms,
            )

        target_phones = self._pack.g2p().to_phones(req.target_text)
        heard = self._recognizer.transcribe(intake.wav_path)
        ops = self._seq_aligner.align(
            [phone.ipa for phone in target_phones], [obs.ipa for obs in heard]
        )
        verdicts = self._verdicts.decide(
            ops, target_phones, heard, self._pack.contrasts(), self._thresholds_provider()
        )

        intervals = self._time_aligner.align(intake.wav_path, req.target_text)
        alignment = "ok" if intervals else "failed"
        if intervals:
            self._attach_timings(verdicts, target_phones, intervals)
        elif self.settings.frame_timings_fallback:
            self._attach_frame_timings(verdicts, ops, heard)
            alignment = "ok"

        if self.settings.measure_vot:
            self._attach_vot(verdicts, intake.wav_path)

        return AnalysisReport(
            quality=Quality.OK,
            alignment=alignment,
            target_phones=target_phones,
            heard=heard,
            verdicts=verdicts,
            words=self._words(req.target_text, verdicts),
            target_text=req.target_text,
            wav_path=intake.wav_path,
            duration_ms=intake.duration_ms,
        )

    # --- тайминги ----------------------------------------------------------

    def _attach_timings(
        self,
        verdicts: list[Verdict],
        target_phones: list[TargetPhone],
        intervals: list[PhoneInterval],
    ) -> None:
        """Фонсет выравнивателя может отличаться — цепочки сшиваются выравниванием."""
        ops = self._seq_aligner.align(
            [phone.ipa for phone in target_phones], [interval.phone for interval in intervals]
        )
        by_target = {
            op.target_idx: intervals[op.heard_idx]
            for op in ops
            if op.target_idx is not None and op.heard_idx is not None
        }
        for verdict in verdicts:
            interval = by_target.get(verdict.idx)
            if interval is not None:
                verdict.t_start_ms = interval.t_start_ms
                verdict.t_end_ms = interval.t_end_ms

    def _attach_frame_timings(self, verdicts: list[Verdict], ops, heard) -> None:
        """Резервные тайминги по кадрам CTC (включаются конфигом, см. I-05)."""
        by_target = {
            op.target_idx: heard[op.heard_idx]
            for op in ops
            if op.target_idx is not None and op.heard_idx is not None
        }
        for verdict in verdicts:
            observation = by_target.get(verdict.idx)
            if observation is not None:
                verdict.t_start_ms = observation.frame_start * FRAME_MS
                verdict.t_end_ms = observation.frame_end * FRAME_MS

    # --- VOT ---------------------------------------------------------------

    def _attach_vot(self, verdicts: list[Verdict], wav: Path) -> None:
        contrasts = self._pack.contrasts()
        for verdict in verdicts:
            if verdict.t_start_ms is None or verdict.t_end_ms is None:
                continue
            contrast = contrasts.for_phone(verdict.target)
            if contrast is None or contrast.acoustic_cue != "vot":
                continue
            verdict.vot_ms = self._vot.measure(
                wav, PhoneInterval(verdict.target, verdict.t_start_ms, verdict.t_end_ms)
            )

    # --- слова -------------------------------------------------------------

    def _words(self, text: str, verdicts: list[Verdict]) -> list[WordSpan]:
        failed = {
            verdict.word_idx
            for verdict in verdicts
            if verdict.status in (VerdictStatus.SUBSTITUTED, VerdictStatus.MISSING)
        }
        return [
            WordSpan(word.text, word.char_start, word.char_end, word.index in failed)
            for word in split_words(text, self._pack.rules.ignore)
        ]


def aggregate_reports(reports: list[AnalysisReport]) -> AnalysisReport:
    """ОПТ-12: усреднение попыток — ошибка засчитывается только при совпадении.

    Одна попытка может не удаться по случайной причине (микрофон, оговорка);
    замечание, повторившееся дважды, почти наверняка настоящее.
    """
    if len(reports) == 1:
        return reports[0]
    base, *rest = reports
    for verdict in base.verdicts:
        others = [_verdict_at(report, verdict.idx) for report in rest]
        if any(other is None for other in others):
            continue
        if verdict.status in (VerdictStatus.SUBSTITUTED, VerdictStatus.MISSING):
            confirmed = all(other.status == verdict.status for other in others)
            if not confirmed:
                verdict.status = VerdictStatus.UNSURE
        elif verdict.status is VerdictStatus.UNSURE:
            if all(other.status is VerdictStatus.CORRECT for other in others):
                verdict.status = VerdictStatus.CORRECT
    failed = {v.word_idx for v in base.verdicts
              if v.status in (VerdictStatus.SUBSTITUTED, VerdictStatus.MISSING)}
    for word in base.words:
        word.has_error = base.words.index(word) in failed
    return base


def _verdict_at(report: AnalysisReport, idx: int) -> Verdict | None:
    return next((v for v in report.verdicts if v.idx == idx), None)


def _build_time_aligner(config, pack, recognizer):
    """Цепочка выравнивателей из конфига (ОПТ-10)."""
    names = config("analysis.time_aligner", ["ctc_fa"]) or []
    builders = {
        "ctc_fa": lambda: CtcForcedAligner(recognizer, pack.g2p()),
        "mms_fa": MmsFaTimeAligner,
        "mfa": lambda: MfaTimeAligner(
            command=config("analysis.mfa_command", []),
            acoustic=pack.model("mfa_acoustic") or config("analysis.mfa_acoustic", ""),
            dictionary=pack.model("mfa_dictionary") or config("analysis.mfa_dictionary", ""),
            phone_map=pack.xpf_map,
            timeout_s=int(config("analysis.mfa_timeout_s", 120)),
        ),
    }
    aligners = [builders[name]() for name in names if name in builders]
    return ChainTimeAligner(aligners)


def build_analyzer(
    config, pack, profile: str = "interactive", thresholds_provider=None
) -> SpeechAnalyzerImpl:
    """Собрать конвейер по конфигу профиля (ОПТ-5) и данным пакета."""
    work_dir = config.data_dir / "work" / profile
    intake = FfmpegAudioIntake(work_dir, IntakeSettings())
    recognizer = build_recognizer(config, pack, profile)
    chain = config("analysis.time_aligner", ["ctc_fa"])
    settings = AnalyzerSettings(
        budget_s=float(config("analysis.budget_s", 10)),
        measure_vot=bool(config("analysis.vot", True)),
        frame_timings_fallback="ctc" in chain,
        repeats=int(config(f"analysis.profiles.{profile}.repeats", 1)),
        profile=profile,
    )
    return SpeechAnalyzerImpl(
        pack, intake, recognizer, _build_time_aligner(config, pack, recognizer),
        settings, thresholds_provider,
    )
