"""Тренажёр слуха: точность окна, статус «открыт», выбор контраста (F3.4)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from core.abx import MIN_TRIALS, UNLOCK_ACCURACY, WINDOW


def add_trials(store, contrast_id: str, results: list[int]) -> None:
    for correct in results:
        store.execute(
            "INSERT INTO abx_trials (user_id, ts, contrast_id, clip_a, clip_b, correct)"
            " VALUES (1, ?, ?, 'a.wav', 'b.wav', ?)",
            (datetime.now(timezone.utc).isoformat(), contrast_id, correct),
        )


def add_clips(store, pairs: list[tuple[str, str, str]]) -> None:
    for file, word, contrast_id in pairs:
        store.execute(
            "INSERT OR REPLACE INTO abx_clips (file, word, contrast_id, speaker, duration_ms)"
            " VALUES (?,?,?,?,?)",
            (file, word, contrast_id, "sp1", 600),
        )


def test_accuracy_counts_only_the_last_window(abx, store):
    add_trials(store, "aspirated-p", [0] * 30 + [1] * WINDOW)

    accuracy = abx.accuracy("aspirated-p")

    assert accuracy.trials == WINDOW
    assert accuracy.accuracy == 1.0


def test_contrast_unlocks_at_target_accuracy(abx, store):
    add_trials(store, "aspirated-p", [1] * MIN_TRIALS)

    assert abx.accuracy("aspirated-p").unlocked


def test_contrast_stays_locked_below_target(abx, store):
    add_trials(store, "aspirated-p", [1] * 17 + [0] * 3)

    accuracy = abx.accuracy("aspirated-p")

    assert accuracy.accuracy < UNLOCK_ACCURACY
    assert not accuracy.unlocked


def test_contrast_stays_locked_without_enough_trials(abx, store):
    add_trials(store, "aspirated-p", [1] * 5)

    assert not abx.accuracy("aspirated-p").unlocked


def test_blocked_contrasts_include_untrained_ones(abx, pack):
    blocked = abx.blocked_contrasts()

    assert blocked == {contrast.id for contrast in pack.contrasts().all()}


def test_weakest_contrast_is_the_least_accurate(abx, store, pack):
    for contrast in pack.contrasts().all():
        add_trials(store, contrast.id, [1] * MIN_TRIALS)
    add_trials(store, "trill-r", [0] * MIN_TRIALS)

    assert abx.weakest().contrast_id == "trill-r"


def test_task_needs_clips(abx):
    assert abx.next_task(1, "aspirated-p") is None


def test_task_uses_clips_of_the_pair(abx, store, pack):
    pair = pack.minimal_pairs("aspirated-p")[0]
    add_clips(store, [("a.wav", pair.a, "aspirated-p"), ("b.wav", pair.b, "aspirated-p")])

    task = abx.next_task(1, "aspirated-p")

    assert task is not None
    assert set(task.options) == {pair.a, pair.b}


def test_answer_records_the_result(abx, store, pack):
    pair = pack.minimal_pairs("aspirated-p")[0]
    add_clips(store, [("a.wav", pair.a, "aspirated-p"), ("b.wav", pair.b, "aspirated-p")])
    task = abx.next_task(1, "aspirated-p")

    outcome = abx.answer(task.trial_id, task.word_a)

    assert outcome["correct"] is True
    assert store.one("SELECT correct FROM abx_trials WHERE id = ?", (task.trial_id,))["correct"] == 1


def test_wrong_answer_is_recorded_and_explained(abx, store, pack):
    pair = pack.minimal_pairs("aspirated-p")[0]
    add_clips(store, [("a.wav", pair.a, "aspirated-p"), ("b.wav", pair.b, "aspirated-p")])
    task = abx.next_task(1, "aspirated-p")

    outcome = abx.answer(task.trial_id, task.word_b)

    assert outcome["correct"] is False
    assert outcome["expected"] == task.word_a


def test_unknown_trial_is_rejected(abx):
    with pytest.raises(KeyError):
        abx.answer(999, "что-нибудь")
