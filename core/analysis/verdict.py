"""VerdictEngine: операции выравнивания -> вердикты по фонемам (F3.2).

Главное правило проекта: ложное замечание дороже пропущенного (D-13).
Любая неуверенность выражается статусом `unsure`, который не показывается
учащемуся как ошибка и не участвует ни в одной доле.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.types import (
    AlignOp,
    Contrast,
    PhoneObservation,
    TargetPhone,
    Thresholds,
    Verdict,
    VerdictStatus,
)


@dataclass(slots=True)
class _Decision:
    status: VerdictStatus
    heard: str | None
    confidence: float | None
    contrast_id: str | None = None


class VerdictEngineImpl:
    """Реализация протокола VerdictEngine."""

    def decide(
        self,
        ops: list[AlignOp],
        target: list[TargetPhone],
        heard: list[PhoneObservation],
        contrasts,
        thr: Thresholds,
    ) -> list[Verdict]:
        verdicts: list[Verdict] = []
        for op in ops:
            if op.target_idx is None:
                continue  # вставка: у неё нет целевой фонемы, вердикт не выносится
            phone = target[op.target_idx]
            decision = self._decide_one(op, phone, heard, contrasts, thr)
            verdicts.append(self._verdict(op.target_idx, phone, decision))
        return verdicts

    def _decide_one(
        self,
        op: AlignOp,
        phone: TargetPhone,
        heard: list[PhoneObservation],
        contrasts,
        thr: Thresholds,
    ) -> _Decision:
        if op.kind == "DEL":
            return self._decide_missing(op, phone, heard, thr)
        observation = heard[op.heard_idx]
        if op.kind == "MATCH":
            return self._decide_match(phone, observation, thr)
        return self._decide_substitution(phone, observation, contrasts, thr)

    def _decide_match(
        self, phone: TargetPhone, observation: PhoneObservation, thr: Thresholds
    ) -> _Decision:
        if not observation.agreed:
            return _Decision(VerdictStatus.UNSURE, observation.ipa, observation.confidence)
        if observation.confidence < thr.for_phone(phone.ipa):
            return _Decision(VerdictStatus.UNSURE, observation.ipa, observation.confidence)
        return _Decision(VerdictStatus.CORRECT, observation.ipa, observation.confidence)

    def _decide_substitution(
        self,
        phone: TargetPhone,
        observation: PhoneObservation,
        contrasts,
        thr: Thresholds,
    ) -> _Decision:
        if not observation.agreed:
            # ОПТ-3: модели ансамбля разошлись — замечание не выносится.
            return _Decision(VerdictStatus.UNSURE, observation.ipa, observation.confidence)
        delta = observation.confidence - self._target_posterior(observation, phone.ipa)
        if delta < thr.delta_substitution:
            return _Decision(VerdictStatus.UNSURE, observation.ipa, observation.confidence)
        if observation.confidence < thr.for_phone(observation.ipa):
            return _Decision(VerdictStatus.UNSURE, observation.ipa, observation.confidence)
        contrast: Contrast | None = contrasts.for_pair(phone.ipa, observation.ipa)
        return _Decision(
            VerdictStatus.SUBSTITUTED,
            observation.ipa,
            observation.confidence,
            contrast.id if contrast else None,
        )

    def _decide_missing(
        self,
        op: AlignOp,
        phone: TargetPhone,
        heard: list[PhoneObservation],
        thr: Thresholds,
    ) -> _Decision:
        """Пропуск объявляется, только если соседи распознаны уверенно."""
        confidence = self._neighbour_confidence(op, heard)
        if confidence is None or confidence < thr.for_phone(phone.ipa):
            return _Decision(VerdictStatus.UNSURE, None, confidence)
        return _Decision(VerdictStatus.MISSING, None, confidence)

    def _neighbour_confidence(
        self, op: AlignOp, heard: list[PhoneObservation]
    ) -> float | None:
        if not heard:
            return None
        position = min(len(heard) - 1, max(0, (op.heard_idx or 0)))
        window = heard[max(0, position - 1) : position + 2]
        return sum(o.confidence for o in window) / len(window) if window else None

    def _target_posterior(self, observation: PhoneObservation, target: str) -> float:
        """Постериор целевой фонемы на этом отрезке.

        Если она не попала в число лучших кандидатов, её вероятность не выше
        самого слабого из них — берём его как верхнюю оценку.
        """
        if target in observation.alternatives:
            return observation.alternatives[target]
        if observation.alternatives:
            return min(observation.alternatives.values())
        return 0.0

    def _verdict(self, idx: int, phone: TargetPhone, decision: _Decision) -> Verdict:
        return Verdict(
            idx=idx,
            target=phone.ipa,
            heard=decision.heard,
            status=decision.status,
            confidence=decision.confidence,
            t_start_ms=None,
            t_end_ms=None,
            char_start=phone.char_start,
            char_end=phone.char_end,
            word_idx=phone.word_idx,
            contrast_id=decision.contrast_id,
            vot_ms=None,
        )
