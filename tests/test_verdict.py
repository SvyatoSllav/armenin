"""Таблица решений правил вердиктов (F3.2, I4).

Главное свойство: при любом сомнении статус `unsure`, а не ошибка (D-13).
"""

from __future__ import annotations

import pytest

from core.analysis.align_seq import NeedlemanWunschAligner
from core.analysis.verdict import VerdictEngineImpl
from core.types import PhoneObservation, TargetPhone, Thresholds, VerdictStatus

ENGINE = VerdictEngineImpl()
ALIGNER = NeedlemanWunschAligner()
THRESHOLDS = Thresholds(per_phone={}, default=0.5, delta_substitution=0.2, source="test")


def target(phones: list[str]) -> list[TargetPhone]:
    return [TargetPhone(phone, 0, index, index + 1) for index, phone in enumerate(phones)]


def heard(items: list[tuple[str, float, dict]]) -> list[PhoneObservation]:
    return [
        PhoneObservation(phone, confidence, None, index, index + 1, alternatives)
        for index, (phone, confidence, alternatives) in enumerate(items)
    ]


def decide(target_phones, heard_phones, contrasts):
    ops = ALIGNER.align([p.ipa for p in target_phones], [o.ipa for o in heard_phones])
    return ENGINE.decide(ops, target_phones, heard_phones, contrasts, THRESHOLDS)


def test_confident_match_is_correct(pack):
    verdicts = decide(target(["t"]), heard([("t", 0.9, {"t": 0.9})]), pack.contrasts())

    assert verdicts[0].status is VerdictStatus.CORRECT


def test_match_below_threshold_is_unsure(pack):
    verdicts = decide(target(["t"]), heard([("t", 0.3, {"t": 0.3})]), pack.contrasts())

    assert verdicts[0].status is VerdictStatus.UNSURE


def test_substitution_inside_contrast_names_the_contrast(pack):
    verdicts = decide(
        target(["tʰ"]), heard([("t", 0.9, {"t": 0.9, "tʰ": 0.02})]), pack.contrasts()
    )

    assert verdicts[0].status is VerdictStatus.SUBSTITUTED
    assert verdicts[0].contrast_id == "aspirated-t"
    assert verdicts[0].heard == "t"


def test_substitution_with_small_posterior_gap_is_unsure(pack):
    """Разность постериоров ниже 0.2 — повод молчать, а не поправлять."""
    verdicts = decide(
        target(["tʰ"]), heard([("t", 0.55, {"t": 0.55, "tʰ": 0.45})]), pack.contrasts()
    )

    assert verdicts[0].status is VerdictStatus.UNSURE


def test_substitution_outside_map_has_no_contrast(pack):
    verdicts = decide(
        target(["m"]), heard([("n", 0.95, {"n": 0.95, "m": 0.01})]), pack.contrasts()
    )

    assert verdicts[0].status is VerdictStatus.SUBSTITUTED
    assert verdicts[0].contrast_id is None


def test_deletion_with_confident_neighbours_is_missing(pack):
    verdicts = decide(
        target(["h", "a"]), heard([("a", 0.95, {"a": 0.95})]), pack.contrasts()
    )

    assert verdicts[0].status is VerdictStatus.MISSING
    assert verdicts[0].heard is None


def test_deletion_with_weak_neighbours_is_unsure(pack):
    verdicts = decide(target(["h", "a"]), heard([("a", 0.2, {"a": 0.2})]), pack.contrasts())

    assert verdicts[0].status is VerdictStatus.UNSURE


def test_disagreement_of_ensemble_forces_unsure(pack):
    """ОПТ-3: если модели ансамбля разошлись, замечание не выносится."""
    observations = heard([("t", 0.95, {"t": 0.95, "tʰ": 0.01})])
    observations[0].agreed = False

    verdicts = decide(target(["tʰ"]), observations, pack.contrasts())

    assert verdicts[0].status is VerdictStatus.UNSURE


def test_verdict_keeps_letter_span_and_word(pack):
    phones = [TargetPhone("tʰ", 1, 3, 4)]
    verdicts = decide(phones, heard([("t", 0.9, {"t": 0.9})]), pack.contrasts())

    assert (verdicts[0].char_start, verdicts[0].char_end) == (3, 4)
    assert verdicts[0].word_idx == 1


def test_insertion_produces_no_verdict(pack):
    verdicts = decide(
        target(["a"]), heard([("a", 0.9, {"a": 0.9}), ("ə", 0.9, {"ə": 0.9})]), pack.contrasts()
    )

    assert len(verdicts) == 1
