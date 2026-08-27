"""Загрузчик учебного контента: три слоя (F1.1, F5.2-С4).

Слой 1 — универсальные функции CEFR, общие для всех курсов.
Слой 2 — курс конкретного языка: юниты, уроки, упражнения, словарь.
Слой 3 — пара языков, живёт в языковом пакете (core/pack.py).

Битый урок отвергается поимённо, остальные импортируются (F5.2-С4).
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from core.types import Exercise, WordCard

log = logging.getLogger(__name__)

LEXICON_TOP = 5000

# Обязательные поля по типам упражнений (L4d).
# Ключ "text" — фраза на изучаемом языке; исторические имена полей из ТЗ
# (`text_hy`, `prompt_ru`) принимаются как псевдонимы, см. решение I-09.
REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "choice": ("prompt", "options", "correct_idx"),
    "word_bank": ("prompt_l1", "tokens", "answer"),
    "type_answer": ("prompt", "accepted"),
    "cloze": ("sentence", "accepted"),
    "listen_type": ("audio_ref", "accepted"),
    "match_pairs": ("pairs",),
    "speak": ("text",),
}
FIELD_ALIASES = {"text_hy": "text", "prompt_ru": "prompt_l1", "prompt_l1_ru": "prompt_l1"}
DEFAULT_MIN_OK_SHARE = 0.7


@dataclass(slots=True)
class FunctionDef:
    id: str
    cefr: str
    can_do: str


@dataclass(slots=True)
class LessonSpec:
    id: str
    unit_id: str
    title: str
    grammar_goal: str
    note_md: str
    exercises: list[Exercise]
    vocab: list[WordCard]
    unverified: bool = False


@dataclass(slots=True)
class UnitSpec:
    id: str
    title: str
    function_refs: list[str]
    target_contrasts: list[str]
    lessons: list[LessonSpec] = field(default_factory=list)


@dataclass(slots=True)
class CourseSpec:
    course: str
    pack: str
    units: list[UnitSpec]
    functions: dict[str, FunctionDef]

    def lesson_order(self) -> list[LessonSpec]:
        return [lesson for unit in self.units for lesson in unit.lessons]

    def lesson(self, lesson_id: str) -> LessonSpec | None:
        return next(
            (lesson for lesson in self.lesson_order() if lesson.id == lesson_id), None
        )

    def unit_of(self, lesson_id: str) -> UnitSpec | None:
        return next(
            (unit for unit in self.units
             if any(lesson.id == lesson_id for lesson in unit.lessons)),
            None,
        )


@dataclass(slots=True)
class ImportIssue:
    path: str
    field: str
    message: str
    level: str = "error"

    def __str__(self) -> str:
        return f"[{self.level}] {self.path} :: {self.field} — {self.message}"


@dataclass(slots=True)
class ImportReport:
    issues: list[ImportIssue] = field(default_factory=list)
    lessons_imported: int = 0
    lessons_rejected: list[str] = field(default_factory=list)

    @property
    def errors(self) -> list[ImportIssue]:
        return [issue for issue in self.issues if issue.level == "error"]

    @property
    def warnings(self) -> list[ImportIssue]:
        return [issue for issue in self.issues if issue.level == "warning"]

    def error(self, path: Path | str, field_name: str, message: str) -> None:
        self.issues.append(ImportIssue(str(path), field_name, message, "error"))

    def warn(self, path: Path | str, field_name: str, message: str) -> None:
        self.issues.append(ImportIssue(str(path), field_name, message, "warning"))


def _normalize_fields(payload: dict[str, Any]) -> dict[str, Any]:
    return {FIELD_ALIASES.get(key, key): value for key, value in payload.items()}


def _read_yaml(path: Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_functions(path: Path, report: ImportReport | None = None) -> dict[str, FunctionDef]:
    """Слой 1: универсальные функции CEFR, общие для всех языков (F1.1-С1)."""
    report = report or ImportReport()
    if not path.exists():
        report.error(path, "functions.yaml", "слой 1 не найден")
        return {}
    functions: dict[str, FunctionDef] = {}
    for item in _read_yaml(path) or []:
        if "id" not in item or "can_do" not in item:
            report.error(path, "-", "функция без id или can_do")
            continue
        functions[item["id"]] = FunctionDef(item["id"], item.get("cefr", ""), item["can_do"])
    return functions


class ContentLoader:
    """Читает три слоя контента и проверяет их против пакета и лексикона."""

    def __init__(self, pack) -> None:
        self._pack = pack

    def load(self, functions_path: Path, course_dir: Path) -> tuple[CourseSpec, ImportReport]:
        report = ImportReport()
        functions = load_functions(functions_path, report)
        course_path = course_dir / "course.yaml"
        if not course_path.exists():
            report.error(course_path, "course.yaml", "файл курса не найден")
            return CourseSpec("", "", [], functions), report
        raw = _read_yaml(course_path) or {}
        units = [
            self._load_unit(unit, course_dir, functions, report)
            for unit in raw.get("units", [])
        ]
        return CourseSpec(raw.get("course", ""), raw.get("pack", ""), units, functions), report

    # --- слой 2 ------------------------------------------------------------

    def _load_unit(
        self, raw: dict, course_dir: Path, functions: dict[str, FunctionDef], report: ImportReport
    ) -> UnitSpec:
        unit = UnitSpec(
            id=raw["id"],
            title=raw.get("title", raw["id"]),
            function_refs=list(raw.get("function_refs", [])),
            target_contrasts=list(raw.get("target_contrasts", [])),
        )
        self._check_unit_refs(unit, functions, course_dir, report)
        for lesson_raw in raw.get("lessons", []):
            lesson = self._load_lesson(lesson_raw, unit, course_dir, report)
            if lesson is None:
                report.lessons_rejected.append(lesson_raw.get("id", "?"))
                continue
            unit.lessons.append(lesson)
            report.lessons_imported += 1
        return unit

    def _check_unit_refs(
        self, unit: UnitSpec, functions: dict[str, FunctionDef], course_dir: Path,
        report: ImportReport,
    ) -> None:
        for ref in unit.function_refs:
            if ref not in functions:
                report.error(course_dir / "course.yaml", f"{unit.id}.function_refs",
                             f"нет функции {ref!r} в слое 1")
        contrasts = self._pack.contrasts()
        for contrast_id in unit.target_contrasts:
            if contrasts.by_id(contrast_id) is None:
                report.error(course_dir / "course.yaml", f"{unit.id}.target_contrasts",
                             f"нет контраста {contrast_id!r} в пакете")

    def _load_lesson(
        self, raw: dict, unit: UnitSpec, course_dir: Path, report: ImportReport
    ) -> LessonSpec | None:
        lesson_id = raw["id"]
        lesson_dir = course_dir / "units" / unit.id / lesson_id
        if not lesson_dir.exists():
            report.error(lesson_dir, lesson_id, "каталог урока не найден")
            return None
        before = len(report.errors)
        note = self._read_note(lesson_dir, report)
        exercises = self._load_exercises(lesson_dir, lesson_id, report)
        vocab = self._load_vocab(lesson_dir, lesson_id, report)
        if len(report.errors) > before:
            return None
        return LessonSpec(
            id=lesson_id,
            unit_id=unit.id,
            title=raw.get("title", lesson_id),
            grammar_goal=raw.get("grammar_goal", ""),
            note_md=note,
            exercises=exercises,
            vocab=vocab,
            unverified=bool(raw.get("unverified", False)),
        )

    def _read_note(self, lesson_dir: Path, report: ImportReport) -> str:
        note_path = lesson_dir / "grammar.md"
        if not note_path.exists():
            report.error(note_path, "grammar.md", "заметка урока не найдена")
            return ""
        return note_path.read_text(encoding="utf-8")

    def _load_exercises(
        self, lesson_dir: Path, lesson_id: str, report: ImportReport
    ) -> list[Exercise]:
        path = lesson_dir / "lesson.yaml"
        if not path.exists():
            report.error(path, "lesson.yaml", "файл упражнений не найден")
            return []
        raw = _read_yaml(path) or {}
        exercises: list[Exercise] = []
        for index, item in enumerate(raw.get("exercises", [])):
            payload = _normalize_fields(item)
            exercise_type = payload.get("type", "")
            exercise_id = payload.get("id", f"{lesson_id}-ex{index + 1:02d}")
            if not self._check_exercise(path, exercise_id, exercise_type, payload, lesson_dir, report):
                continue
            exercises.append(Exercise(exercise_id, exercise_type, payload, lesson_id))
        if not exercises:
            report.error(path, "exercises", "в уроке нет ни одного валидного упражнения")
        return exercises

    def _check_exercise(
        self, path: Path, exercise_id: str, exercise_type: str, payload: dict,
        lesson_dir: Path, report: ImportReport,
    ) -> bool:
        required = REQUIRED_FIELDS.get(exercise_type)
        if required is None:
            report.error(path, exercise_id, f"неизвестный тип упражнения {exercise_type!r}")
            return False
        # Ноль — валидное значение (correct_idx: 0), поэтому проверяется
        # именно отсутствие или пустота, а не ложность.
        missing = [name for name in required if payload.get(name) in (None, "", [], {})]
        if missing:
            report.error(path, exercise_id, f"нет обязательных полей: {', '.join(missing)}")
            return False
        if exercise_type == "speak" and not self._speaks_cleanly(payload["text"], path, exercise_id, report):
            return False
        if "audio_ref" in payload and not self._audio_exists(payload["audio_ref"], lesson_dir):
            report.error(path, f"{exercise_id}.audio_ref", f"нет файла {payload['audio_ref']!r}")
            return False
        payload.setdefault("min_ok_share", DEFAULT_MIN_OK_SHARE)
        return True

    def _speaks_cleanly(self, text: str, path: Path, exercise_id: str, report: ImportReport) -> bool:
        """Speak-фраза обязана проходить G2P фонемами инвентаря (F5.2-С4)."""
        try:
            phones = self._pack.g2p().to_phones(text)
        except Exception as exc:
            report.error(path, f"{exercise_id}.text", f"G2P не отработал: {exc}")
            return False
        unknown = [p.ipa for p in phones if not self._pack.inventory.has(p.ipa)]
        if unknown:
            report.error(path, f"{exercise_id}.text", f"вне инвентаря: {', '.join(sorted(set(unknown)))}")
            return False
        return True

    def _audio_exists(self, audio_ref: str, lesson_dir: Path) -> bool:
        return (lesson_dir / audio_ref).exists() or (
            lesson_dir.parent.parent.parent / "audio" / audio_ref
        ).exists()

    # --- словарь урока -----------------------------------------------------

    def _load_vocab(
        self, lesson_dir: Path, lesson_id: str, report: ImportReport
    ) -> list[WordCard]:
        path = lesson_dir / "vocab.csv"
        if not path.exists():
            report.warn(path, "vocab.csv", "у урока нет словаря — карточки не создадутся")
            return []
        cards: list[WordCard] = []
        with open(path, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                card = self._word_card(row, lesson_id)
                if not card.word or not card.translation:
                    report.error(path, "word/translation", "пустое слово или перевод")
                    continue
                self._enrich(card, path, report)
                cards.append(card)
        return cards

    def _word_card(self, row: dict[str, str], lesson_id: str) -> WordCard:
        return WordCard(
            word=(row.get("word") or "").strip(),
            translation=(row.get("translation") or "").strip(),
            ipa=(row.get("ipa") or "").strip() or None,
            example=(row.get("example") or "").strip() or None,
            audio_ref=(row.get("audio_ref") or "").strip() or None,
            lesson_id=lesson_id,
        )

    def _enrich(self, card: WordCard, path: Path, report: ImportReport) -> None:
        """Дозаполнение из лексикона EANC: ранг частотности и IPA (F5.2-С1)."""
        entry = self._pack.lexicon.entry(card.word) if self._pack.lexicon.available else None
        if entry is None:
            if self._pack.lexicon.available:
                report.warn(path, card.word, f"слова нет в топ-{LEXICON_TOP} лексикона")
            return
        card.freq_rank = entry.rank
        if card.ipa is None and entry.ipa:
            card.ipa = entry.ipa
