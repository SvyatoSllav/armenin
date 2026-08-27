"""Course Engine: дерево курса, плеер урока, проверка упражнений (E1).

Движок не знает ни SRS, ни Speech Analyzer: слова урока и результат
произнесения приходят снаружи, побочные эффекты выполняет Gateway (I-10).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from core.content import CourseSpec, LessonSpec
from core.render import render_note
from core.types import (
    CheckResult,
    CourseMap,
    Exercise,
    LessonRef,
    LessonView,
    NextLesson,
    SpeakOutcome,
    TodayPlan,
    TodayStep,
    UnitView,
    WordCard,
)

DIALOGUE_GAP_DAYS = 2
ABX_MINUTES = 5
KEYBOARD_ALIASES = {"hy": "target", "ru": "l1"}


@dataclass(slots=True)
class LessonOutcome:
    mistakes: int = 0


class TextNormalizer:
    """Нормализация свободного ввода. Правила приходят из пакета, не из кода (I-02)."""

    def __init__(self, rules: dict) -> None:
        self._fold = dict(rules.get("fold", {}))
        self._edge = rules.get("strip_edge_punct", "")

    def __call__(self, text: str) -> str:
        normalized = unicodedata.normalize("NFC", text).strip().lower()
        for source, target in self._fold.items():
            normalized = normalized.replace(source, target)
        normalized = re.sub(r"\s+", " ", normalized)
        return normalized.strip(self._edge + " ") if self._edge else normalized


class CourseEngine:
    """Реализация протокола CourseEngine."""

    def __init__(self, content: CourseSpec, store, pack, l1: str) -> None:
        self._content = content
        self._store = store
        self._pack = pack
        self._l1 = l1
        self._normalizers = {
            "l1": TextNormalizer(pack.normalization(l1)),
            "target": TextNormalizer(pack.normalization(pack.code.split("-")[0])),
        }

    # --- карта курса -------------------------------------------------------

    def course_map(self, user: int) -> CourseMap:
        done = self._completed(user)
        units: list[UnitView] = []
        opened = True
        for unit in self._content.units:
            lessons: list[LessonRef] = []
            for lesson in unit.lessons:
                status = "done" if lesson.id in done else ("open" if opened else "locked")
                if status == "open":
                    opened = False
                lessons.append(
                    LessonRef(lesson.id, lesson.title, status,
                              done.get(lesson.id, 0), lesson.grammar_goal)
                )
            units.append(
                UnitView(
                    id=unit.id, title=unit.title,
                    cefr=self._unit_cefr(unit),
                    can_do=[
                        self._content.functions[ref].can_do
                        for ref in unit.function_refs
                        if ref in self._content.functions
                    ],
                    target_contrasts=list(unit.target_contrasts),
                    lessons=lessons,
                    done=sum(1 for l in lessons if l.status == "done"),
                    total=len(lessons),
                )
            )
        return CourseMap(self._content.course, self._content.pack, units)

    def _unit_cefr(self, unit) -> str:
        levels = [
            self._content.functions[ref].cefr
            for ref in unit.function_refs
            if ref in self._content.functions
        ]
        return min(levels) if levels else ""

    def _completed(self, user: int) -> dict[str, int]:
        rows = self._store.query(
            "SELECT lesson_id, mistakes FROM lesson_progress"
            " WHERE user_id = ? AND completed_at IS NOT NULL",
            (user,),
        )
        return {row["lesson_id"]: row["mistakes"] for row in rows}

    def next_lesson_id(self, user: int) -> str | None:
        done = self._completed(user)
        return next(
            (lesson.id for lesson in self._content.lesson_order() if lesson.id not in done), None
        )

    # --- урок --------------------------------------------------------------

    def lesson(self, lesson_id: str, user: int = 1) -> LessonView:
        spec = self._require(lesson_id)
        if not self._is_open(spec, user):
            raise PermissionError(f"урок {lesson_id} ещё закрыт")
        unit = self._content.unit_of(lesson_id)
        return LessonView(
            id=spec.id,
            title=spec.title,
            unit_id=unit.id if unit else "",
            grammar_goal=spec.grammar_goal,
            note_html=render_note(spec.note_md, self._pack.example_marker()),
            exercises=spec.exercises,
            vocab=spec.vocab,
            unverified=spec.unverified,
        )

    def lesson_words(self, lesson_id: str) -> list[WordCard]:
        return list(self._require(lesson_id).vocab)

    def _is_open(self, spec: LessonSpec, user: int) -> bool:
        done = self._completed(user)
        for lesson in self._content.lesson_order():
            if lesson.id == spec.id:
                return True
            if lesson.id not in done:
                return False
        return False

    def _require(self, lesson_id: str) -> LessonSpec:
        spec = self._content.lesson(lesson_id)
        if spec is None:
            raise KeyError(f"нет урока {lesson_id}")
        return spec

    def complete(self, user: int, lesson_id: str, outcome: LessonOutcome) -> NextLesson:
        """Прогресс не регрессирует: повторное прохождение не портит запись."""
        spec = self._require(lesson_id)
        existing = self._store.one(
            "SELECT completed_at, mistakes FROM lesson_progress WHERE user_id = ? AND lesson_id = ?",
            (user, lesson_id),
        )
        mistakes = min(outcome.mistakes, existing["mistakes"]) if existing else outcome.mistakes
        completed_at = (existing and existing["completed_at"]) or datetime.now(
            timezone.utc
        ).isoformat()
        self._store.execute(
            "INSERT INTO lesson_progress (user_id, lesson_id, completed_at, mistakes)"
            " VALUES (?,?,?,?) ON CONFLICT(user_id, lesson_id)"
            " DO UPDATE SET completed_at = excluded.completed_at, mistakes = excluded.mistakes",
            (user, lesson_id, completed_at, mistakes),
        )
        unit = self._content.unit_of(spec.id)
        return NextLesson(self.next_lesson_id(user), unit.id if unit else None)

    # --- проверка упражнений ----------------------------------------------

    def check(
        self, exercise: Exercise, answer, speak: SpeakOutcome | None = None
    ) -> CheckResult:
        checkers = {
            "choice": self._check_choice,
            "word_bank": self._check_word_bank,
            "type_answer": self._check_text,
            "cloze": self._check_text,
            "listen_type": self._check_text,
            "match_pairs": self._check_pairs,
        }
        if exercise.type == "speak":
            return self._check_speak(exercise, speak)
        checker = checkers.get(exercise.type)
        if checker is None:
            raise ValueError(f"неизвестный тип упражнения {exercise.type!r}")
        return checker(exercise, answer)

    def _explain(self, exercise: Exercise) -> str | None:
        return exercise.payload.get("explain")

    def _check_choice(self, exercise: Exercise, answer) -> CheckResult:
        correct_idx = int(exercise.payload["correct_idx"])
        options = exercise.payload["options"]
        passed = str(answer) == str(correct_idx)
        return CheckResult(passed, options[correct_idx], self._explain(exercise))

    def _check_word_bank(self, exercise: Exercise, answer) -> CheckResult:
        expected = list(exercise.payload["answer"])
        given = list(answer or [])
        return CheckResult(given == expected, " ".join(expected), self._explain(exercise))

    def _check_text(self, exercise: Exercise, answer) -> CheckResult:
        normalize = self._normalizer_for(exercise)
        accepted = {normalize(str(item)) for item in exercise.payload["accepted"]}
        passed = normalize(str(answer or "")) in accepted
        return CheckResult(passed, exercise.payload["accepted"][0], self._explain(exercise))

    def _normalizer_for(self, exercise: Exercise) -> TextNormalizer:
        keyboard = exercise.payload.get("keyboard", "target")
        resolved = KEYBOARD_ALIASES.get(keyboard, keyboard)
        return self._normalizers.get(resolved, self._normalizers["target"])

    def _check_pairs(self, exercise: Exercise, answer) -> CheckResult:
        expected = {(pair["a"], pair["b"]) for pair in exercise.payload["pairs"]}
        given = {(item.get("a"), item.get("b")) for item in (answer or [])}
        display = ", ".join(f"{a} — {b}" for a, b in sorted(expected))
        return CheckResult(given == expected, display, self._explain(exercise))

    def _check_speak(self, exercise: Exercise, speak: SpeakOutcome | None) -> CheckResult:
        """Речевую часть оценивает конвейер звучания, а не этот движок (F1.3-С2)."""
        if speak is None:
            raise ValueError("для speak-упражнения нужен разбор записи")
        return CheckResult(speak.passed, exercise.payload["text"], self._explain(exercise), speak)

    def speak_outcome(self, exercise: Exercise, report) -> SpeakOutcome:
        """Отчёт конвейера -> зачёт упражнения (F1.3-С2)."""
        min_share = float(exercise.payload.get("min_ok_share", 0.7))
        return speak_outcome(report, self._pack.contrasts(), min_share)

    # --- экран «Сегодня» ---------------------------------------------------

    def today(
        self,
        user: int,
        due_count: int,
        new_count: int,
        weakest_contrast: str | None,
        last_dialogue_at: datetime | None,
        now: datetime | None = None,
    ) -> TodayPlan:
        """Правило сборки дня (F1.4-С1). Данные приносит Gateway, правило — здесь."""
        moment = now or datetime.now(timezone.utc)
        steps: list[TodayStep] = []
        if due_count or new_count:
            steps.append(
                TodayStep(
                    kind="vocab",
                    title="Повторение слов",
                    detail=f"{due_count} к повторению, {new_count} новых",
                    count=due_count + new_count,
                )
            )
        lesson_id = self.next_lesson_id(user)
        if lesson_id:
            spec = self._content.lesson(lesson_id)
            steps.append(
                TodayStep(kind="lesson", title="Урок", detail=spec.title if spec else lesson_id,
                          ref=lesson_id)
            )
        if weakest_contrast:
            steps.append(
                TodayStep(kind="abx", title="Слух",
                          detail=f"{ABX_MINUTES} минут на контраст {weakest_contrast}",
                          ref=weakest_contrast, count=ABX_MINUTES)
            )
        if self._needs_dialogue(last_dialogue_at, moment):
            steps.append(
                TodayStep(kind="dialogue", title="Разговор",
                          detail="давно не было живой практики")
            )
        return TodayPlan(steps, due_count, new_count)

    def _needs_dialogue(self, last: datetime | None, moment: datetime) -> bool:
        return last is None or (moment - last) >= timedelta(days=DIALOGUE_GAP_DAYS)


def speak_outcome(report, contrasts, min_ok_share: float) -> SpeakOutcome:
    """Правило зачёта произнесения — общее для упражнений и повторений.

    unsure исключены и из числителя, и из знаменателя (F1.3-С2); подмена
    по контрасту максимального веса не прощается даже при высокой доле.
    """
    failed = []
    for verdict in report.verdicts:
        if verdict.status != "substituted" or verdict.contrast_id is None:
            continue
        contrast = contrasts.by_id(verdict.contrast_id)
        if contrast is not None and contrast.weight >= 5:
            failed.append(contrast.id)
    unsure_only = report.seen == 0 and report.unsure > 0
    passed = (not unsure_only) and report.ok_share >= min_ok_share and not failed
    return SpeakOutcome(passed, report.ok_share, sorted(set(failed)), unsure_only)
