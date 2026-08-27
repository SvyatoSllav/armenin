"""Курс: проверка упражнений, нормализация, линейное открытие (F1.1–F1.4)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from core.course import LessonOutcome, speak_outcome
from core.types import AnalysisReport, Exercise, Quality, Verdict, VerdictStatus

NOW = datetime(2026, 8, 27, 9, 0, tzinfo=timezone.utc)


def exercise(kind: str, **payload) -> Exercise:
    return Exercise("ex", kind, payload, "lesson")


# --- проверка ответов ------------------------------------------------------


def test_type_answer_ignores_case_punctuation_and_spacing(course):
    task = exercise("type_answer", accepted=["ես գնում եմ"], keyboard="target")

    assert course.check(task, "Ես գնում եմ։").passed
    assert course.check(task, "ես  գնում  եմ").passed


def test_type_answer_rejects_different_word(course):
    task = exercise("type_answer", accepted=["ես գնում եմ"], keyboard="target")

    assert not course.check(task, "ես գնում է").passed


def test_russian_answer_folds_yo(course):
    """Правило «ё→е» живёт в пакете, а не в коде ядра (I-02)."""
    task = exercise("type_answer", accepted=["ещё раз"], keyboard="l1")

    assert course.check(task, "еще раз").passed


def test_choice_compares_index(course):
    task = exercise("choice", options=["да", "нет"], correct_idx=0)

    assert course.check(task, 0).passed
    assert not course.check(task, 1).passed


def test_word_bank_requires_exact_order(course):
    task = exercise("word_bank", prompt_l1="я иду", tokens=["ես", "գնում", "եմ"],
                    answer=["ես", "գնում", "եմ"])

    assert course.check(task, ["ես", "գնում", "եմ"]).passed
    assert not course.check(task, ["գնում", "ես", "եմ"]).passed


def test_match_pairs_requires_every_pair(course):
    pairs = [{"a": "տուն", "b": "дом"}, {"a": "թեյ", "b": "чай"}]
    task = exercise("match_pairs", pairs=pairs)

    assert course.check(task, pairs).passed
    assert not course.check(task, pairs[:1]).passed


def test_cloze_uses_same_normalization_as_text(course):
    task = exercise("cloze", sentence="Ես {gap} եմ", accepted=["գնում"])

    assert course.check(task, "ԳՆՈՒՄ").passed


def test_wrong_answer_returns_correct_display_and_explanation(course):
    task = exercise("choice", options=["да", "нет"], correct_idx=1, explain="потому что")

    result = course.check(task, 0)

    assert result.correct_display == "нет"
    assert result.explain == "потому что"


def test_speak_requires_pipeline_result(course):
    task = exercise("speak", text="Ես թեյ եմ ուզում")

    with pytest.raises(ValueError):
        course.check(task, None)


def test_unknown_exercise_type_is_rejected(course):
    with pytest.raises(ValueError):
        course.check(exercise("telepathy"), "ответ")


# --- зачёт произнесения ----------------------------------------------------


def report_with(statuses: list[tuple[str, str, str | None]]) -> AnalysisReport:
    report = AnalysisReport(quality=Quality.OK, alignment="ok")
    report.verdicts = [
        Verdict(index, target, None, VerdictStatus(status), 0.9, None, None, 0, 1, 0, contrast)
        for index, (target, status, contrast) in enumerate(statuses)
    ]
    return report


def test_speak_passes_when_share_is_high_enough(course, pack):
    report = report_with([("t", "correct", None), ("a", "correct", None), ("k", "substituted", None)])

    outcome = speak_outcome(report, pack.contrasts(), 0.6)

    assert outcome.passed


def test_speak_fails_on_heaviest_contrast_even_with_high_share(course, pack):
    statuses = [("a", "correct", None)] * 9 + [("tʰ", "substituted", "aspirated-t")]

    outcome = speak_outcome(report_with(statuses), pack.contrasts(), 0.7)

    assert not outcome.passed
    assert outcome.failed_contrasts == ["aspirated-t"]


def test_unsure_verdicts_leave_share_untouched(course, pack):
    report = report_with([("t", "correct", None), ("a", "unsure", None)])

    outcome = speak_outcome(report, pack.contrasts(), 0.9)

    assert outcome.ok_share == 1.0
    assert outcome.passed


def test_only_unsure_verdicts_mean_no_judgement(course, pack):
    outcome = speak_outcome(report_with([("t", "unsure", None)]), pack.contrasts(), 0.7)

    assert outcome.unsure_only
    assert not outcome.passed


# --- карта курса -----------------------------------------------------------


def test_first_lesson_is_open_and_the_rest_are_locked(course):
    units = course.course_map(1).units

    assert [lesson.status for lesson in units[0].lessons][:2] == ["open", "locked"]


def test_locked_lesson_cannot_be_opened(course, content):
    spec, _ = content
    locked = spec.lesson_order()[2]

    with pytest.raises(PermissionError):
        course.lesson(locked.id)


def test_completing_a_lesson_opens_the_next(course, content):
    spec, _ = content
    first, second = spec.lesson_order()[:2]

    result = course.complete(1, first.id, LessonOutcome(mistakes=2))

    assert result.lesson_id == second.id
    assert course.course_map(1).units[0].lessons[0].status == "done"


def test_repeating_a_lesson_does_not_worsen_progress(course, content, store):
    spec, _ = content
    lesson_id = spec.lesson_order()[0].id
    course.complete(1, lesson_id, LessonOutcome(mistakes=1))

    course.complete(1, lesson_id, LessonOutcome(mistakes=9))

    row = store.one("SELECT mistakes FROM lesson_progress WHERE lesson_id = ?", (lesson_id,))
    assert row["mistakes"] == 1


# --- экран «Сегодня» -------------------------------------------------------


def test_today_plan_contains_all_four_steps(course):
    plan = course.today(1, due_count=4, new_count=15, weakest_contrast="aspirated-t",
                        last_dialogue_at=None, now=NOW)

    assert [step.kind for step in plan.steps] == ["vocab", "lesson", "abx", "dialogue"]


def test_recent_dialogue_removes_the_conversation_step(course):
    plan = course.today(1, 0, 0, None, last_dialogue_at=NOW - timedelta(hours=5), now=NOW)

    assert all(step.kind != "dialogue" for step in plan.steps)


def test_plan_without_due_cards_skips_vocabulary(course):
    plan = course.today(1, 0, 0, None, last_dialogue_at=NOW, now=NOW)

    assert all(step.kind != "vocab" for step in plan.steps)
