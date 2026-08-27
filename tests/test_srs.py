"""Планировщик повторений (F2.2, F2.3)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from core.types import ReviewKind, SpeakOutcome, WordCard

NOW = datetime(2026, 8, 27, 9, 0, tzinfo=timezone.utc)


def words(count: int = 4) -> list[WordCard]:
    return [
        WordCard(word=f"w{index}", translation=f"перевод{index}", freq_rank=index)
        for index in range(1, count + 1)
    ]


def test_cards_are_created_once_per_word(srs):
    assert srs.create_cards(1, words()) == 4
    assert srs.create_cards(1, words()) == 0


def test_new_card_starts_due_today_with_zero_reps(srs, store):
    srs.create_cards(1, words(1))

    row = store.one("SELECT reps, due FROM reviews WHERE card_id = 1")
    assert row["reps"] == 0
    assert row["due"] is not None


def test_new_cards_come_in_frequency_order(srs):
    srs.create_cards(1, [
        WordCard(word="редкое", translation="—", freq_rank=900),
        WordCard(word="частое", translation="—", freq_rank=3),
    ])

    queue = srs.queue(1, NOW)
    assert [task.word for task in queue] == ["частое", "редкое"]


def test_daily_limit_of_new_cards_is_respected(srs):
    srs.create_cards(1, words(30))

    assert len(srs.queue(1, NOW)) == 15


def test_good_answers_grow_the_interval(srs):
    srs.create_cards(1, words(1))
    card_id = srs.queue(1, NOW)[0].card_id

    first = srs.answer(1, card_id, "good", kind=ReviewKind.RECOGNIZE, now=NOW)
    second = srs.answer(1, card_id, "good", kind=ReviewKind.PRODUCE, now=first.due)

    assert second.due > first.due
    assert second.interval_days > first.interval_days


def test_again_resets_interval_and_counts_lapse(srs, store):
    srs.create_cards(1, words(1))
    card_id = srs.queue(1, NOW)[0].card_id
    srs.answer(1, card_id, "good", kind=ReviewKind.RECOGNIZE, now=NOW)
    srs.answer(1, card_id, "good", kind=ReviewKind.PRODUCE, now=NOW + timedelta(days=1))

    after_lapse = srs.answer(1, card_id, "again", kind=ReviewKind.LISTEN, now=NOW + timedelta(days=9))

    assert after_lapse.interval_days < 1
    assert store.one("SELECT lapses FROM reviews WHERE card_id = ?", (card_id,))["lapses"] == 1


def test_first_review_is_recognition(srs):
    srs.create_cards(1, words(1))

    assert srs.queue(1, NOW)[0].kind is ReviewKind.RECOGNIZE


def test_kind_rotates_after_each_answer(srs):
    srs.create_cards(1, words(1))
    card_id = srs.queue(1, NOW)[0].card_id
    srs.answer(1, card_id, "good", kind=ReviewKind.RECOGNIZE, now=NOW)

    assert srs.queue(1, NOW + timedelta(days=30))[0].kind is ReviewKind.PRODUCE


def test_speak_is_replaced_by_listening_until_ear_is_ready(srs, pack):
    """Гейт F2.3-С1: пока контраст не открыт слухом, рот его не тренирует."""
    srs.create_cards(1, [WordCard(word="թեյ", translation="чай", freq_rank=1)])
    card_id = srs.queue(1, NOW)[0].card_id
    for kind in (ReviewKind.RECOGNIZE, ReviewKind.PRODUCE, ReviewKind.LISTEN):
        srs.answer(1, card_id, "good", kind=kind, now=NOW)

    task = srs.queue(1, NOW + timedelta(days=365))[0]

    assert task.kind is ReviewKind.LISTEN
    assert "произнесение" in (task.reason or "")


def test_failed_speak_outcome_is_rated_again(srs):
    srs.create_cards(1, words(1))
    card_id = srs.queue(1, NOW)[0].card_id

    result = srs.answer(
        1, card_id, SpeakOutcome(False, 0.4, ["aspirated-t"], False),
        kind=ReviewKind.SPEAK, now=NOW,
    )

    assert result.rating == "again"


def test_unsure_speak_outcome_does_not_punish(srs):
    srs.create_cards(1, words(1))
    card_id = srs.queue(1, NOW)[0].card_id

    result = srs.answer(
        1, card_id, SpeakOutcome(False, 0.0, [], True), kind=ReviewKind.SPEAK, now=NOW
    )

    assert result.rating == "hard"


def test_empty_queue_reports_next_due(srs):
    srs.create_cards(1, words(1))
    card_id = srs.queue(1, NOW)[0].card_id
    srs.answer(1, card_id, "good", kind=ReviewKind.RECOGNIZE, now=NOW)

    assert srs.queue(1, NOW) == []
    assert srs.next_due(1) is not None


def test_unknown_rating_is_rejected(srs):
    srs.create_cards(1, words(1))
    card_id = srs.queue(1, NOW)[0].card_id

    with pytest.raises(ValueError):
        srs.answer(1, card_id, "easy", now=NOW)
