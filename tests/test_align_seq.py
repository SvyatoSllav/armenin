"""Выравнивание цепочек фонем (I4)."""

from __future__ import annotations

from core.analysis.align_seq import NeedlemanWunschAligner, substitution_cost

ALIGNER = NeedlemanWunschAligner()


def kinds(target: list[str], heard: list[str]) -> list[str]:
    return [op.kind for op in ALIGNER.align(target, heard)]


def test_identical_chains_are_all_matches():
    assert kinds(["t", "a", "k"], ["t", "a", "k"]) == ["MATCH", "MATCH", "MATCH"]


def test_substitution_inside_stop_row_stays_one_operation():
    """Подмена придыхательного на непридыхательный не распадается в del+ins."""
    operations = ALIGNER.align(["tʰ", "e", "j"], ["t", "e", "j"])

    assert [op.kind for op in operations] == ["SUB", "MATCH", "MATCH"]


def test_missing_phone_becomes_deletion():
    assert kinds(["h", "a", "ts"], ["a", "ts"]) == ["DEL", "MATCH", "MATCH"]


def test_extra_phone_becomes_insertion():
    assert kinds(["a", "ts"], ["a", "ə", "ts"]) == ["MATCH", "INS", "MATCH"]


def test_similar_phones_cost_less_than_distant_ones():
    assert substitution_cost("tʰ", "t") < substitution_cost("tʰ", "m")


def test_identical_phones_cost_nothing():
    assert substitution_cost("a", "a") == 0.0


def test_empty_target_yields_only_insertions():
    assert kinds([], ["a", "b"]) == ["INS", "INS"]


def test_operations_cover_every_target_phone():
    target = ["j", "e", "s", "tʰ", "e", "j"]
    operations = ALIGNER.align(target, ["j", "e", "s", "t", "j"])

    covered = [op.target_idx for op in operations if op.target_idx is not None]
    assert covered == list(range(len(target)))
