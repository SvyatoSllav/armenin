"""Общие типы конвейера и учебных движков (контракты L4a).

Модуль не содержит языковых констант (F5.1-С2): всё языковое приходит
из языкового пакета (core/pack.py) и слоёв контента.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal, Protocol

# --------------------------------------------------------------------------
# перечисления
# --------------------------------------------------------------------------


class Quality(StrEnum):
    OK = "ok"
    CLIPPED = "clipped"
    NOISY = "noisy"
    TOO_SHORT = "too_short"
    TOO_LONG = "too_long"
    NO_SPEECH = "no_speech"


class VerdictStatus(StrEnum):
    CORRECT = "correct"
    SUBSTITUTED = "substituted"
    MISSING = "missing"
    UNSURE = "unsure"


class Mode(StrEnum):
    PHRASE = "phrase"
    DIALOGUE = "dialogue"
    EXERCISE = "exercise"
    VOCAB = "vocab"


class ReviewKind(StrEnum):
    RECOGNIZE = "recognize"
    PRODUCE = "produce"
    LISTEN = "listen"
    SPEAK = "speak"


AcousticCue = Literal["vot", "trill", "none"]
Alignment = Literal["ok", "failed"]

# --------------------------------------------------------------------------
# конвейер звучания
# --------------------------------------------------------------------------


@dataclass(slots=True)
class TargetPhone:
    """Фонема эталонной цепочки с привязкой к буквам исходного текста."""

    ipa: str
    word_idx: int
    char_start: int
    char_end: int


@dataclass(slots=True)
class PhoneObservation:
    """Услышанная фонема трека 2 с постериором и кадрами CTC (20 мс).

    `alternatives` — усреднённые по отрезку постериоры лучших кандидатов.
    Без них правило «разность постериоров ≥ 0.2» (F3.2-С2) посчитать нечем.
    """

    ipa: str
    confidence: float
    second_best: str | None
    frame_start: int
    frame_end: int
    alternatives: dict[str, float] = field(default_factory=dict)
    # ОПТ-3: в ансамбле расхождение моделей само по себе означает сомнение.
    agreed: bool = True


@dataclass(slots=True)
class AlignOp:
    kind: Literal["MATCH", "SUB", "DEL", "INS"]
    target_idx: int | None
    heard_idx: int | None


@dataclass(slots=True)
class PhoneInterval:
    """Интервал фонемы во времени (из выравнивателя времени)."""

    phone: str
    t_start_ms: int
    t_end_ms: int
    word_idx: int | None = None


@dataclass(slots=True)
class VotZones:
    voiced_max: float
    plain_max: float
    aspirated_min: float

    def zone_of(self, vot_ms: float) -> Literal["voiced", "plain", "aspirated"]:
        if vot_ms <= self.voiced_max:
            return "voiced"
        if vot_ms <= self.plain_max:
            return "plain"
        return "aspirated"


@dataclass(slots=True)
class Verdict:
    idx: int
    target: str
    heard: str | None
    status: VerdictStatus
    confidence: float | None
    t_start_ms: int | None
    t_end_ms: int | None
    char_start: int
    char_end: int
    word_idx: int
    contrast_id: str | None = None
    vot_ms: float | None = None


@dataclass(slots=True)
class WordSpan:
    text: str
    char_start: int
    char_end: int
    has_error: bool = False


@dataclass(slots=True)
class AnalysisRequest:
    wav_path: Path
    target_text: str
    mode: Mode
    reference_duration_ms: int | None = None


@dataclass(slots=True)
class AnalysisReport:
    quality: Quality
    alignment: Alignment
    target_phones: list[TargetPhone] = field(default_factory=list)
    heard: list[PhoneObservation] = field(default_factory=list)
    verdicts: list[Verdict] = field(default_factory=list)
    words: list[WordSpan] = field(default_factory=list)
    target_text: str = ""
    quality_reason: str | None = None
    wav_path: Path | None = None
    duration_ms: int = 0

    @property
    def seen(self) -> int:
        return sum(1 for v in self.verdicts if v.status is not VerdictStatus.UNSURE)

    @property
    def wrong(self) -> int:
        return sum(
            1
            for v in self.verdicts
            if v.status in (VerdictStatus.SUBSTITUTED, VerdictStatus.MISSING)
        )

    @property
    def unsure(self) -> int:
        return sum(1 for v in self.verdicts if v.status is VerdictStatus.UNSURE)

    @property
    def ok_share(self) -> float:
        """Доля correct среди небезразличных вердиктов (unsure исключены, F1.3-С2)."""
        if self.seen == 0:
            return 0.0
        return sum(1 for v in self.verdicts if v.status is VerdictStatus.CORRECT) / self.seen


# --------------------------------------------------------------------------
# языковой пакет
# --------------------------------------------------------------------------


@dataclass(slots=True)
class Contrast:
    id: str
    target: str
    confused_with: list[str]
    weight: int
    graphemes: list[str]
    instruction: str
    acoustic_cue: AcousticCue = "none"
    min_observations: int = 8


@dataclass(slots=True)
class Pair:
    a: str
    b: str
    gloss_a: str = ""
    gloss_b: str = ""


@dataclass(slots=True)
class Thresholds:
    """Пороги уверенности по фонемам (F3.6-С1). В коде констант нет."""

    per_phone: dict[str, float] = field(default_factory=dict)
    default: float = 0.5
    delta_substitution: float = 0.2
    source: str = "default"

    def for_phone(self, phone: str) -> float:
        return self.per_phone.get(phone, self.default)


@dataclass(slots=True)
class LexEntry:
    lemma: str
    rank: int
    ipa: str | None = None
    translation: str | None = None


# --------------------------------------------------------------------------
# курс и повторения
# --------------------------------------------------------------------------


@dataclass(slots=True)
class Exercise:
    id: str
    type: str
    payload: dict
    lesson_id: str = ""


@dataclass(slots=True)
class CheckResult:
    passed: bool
    correct_display: str = ""
    explain: str | None = None
    speak: "SpeakOutcome | None" = None


@dataclass(slots=True)
class SpeakOutcome:
    passed: bool
    ok_share: float
    failed_contrasts: list[str]
    unsure_only: bool


@dataclass(slots=True)
class WordCard:
    word: str
    translation: str
    ipa: str | None = None
    example: str | None = None
    audio_ref: str | None = None
    freq_rank: int | None = None
    lesson_id: str | None = None


@dataclass(slots=True)
class LessonRef:
    id: str
    title: str
    status: Literal["locked", "open", "done"]
    mistakes: int = 0
    grammar_goal: str = ""


@dataclass(slots=True)
class UnitView:
    id: str
    title: str
    cefr: str
    can_do: list[str]
    target_contrasts: list[str]
    lessons: list[LessonRef]
    done: int = 0
    total: int = 0


@dataclass(slots=True)
class CourseMap:
    course: str
    pack: str
    units: list[UnitView]


@dataclass(slots=True)
class LessonView:
    id: str
    title: str
    unit_id: str
    grammar_goal: str
    note_html: str
    exercises: list[Exercise]
    vocab: list[WordCard]
    unverified: bool = False


@dataclass(slots=True)
class LessonOutcome:
    mistakes: int = 0


@dataclass(slots=True)
class NextLesson:
    lesson_id: str | None
    unit_id: str | None = None
    cards_created: int = 0


@dataclass(slots=True)
class TodayStep:
    kind: Literal["vocab", "lesson", "abx", "dialogue"]
    title: str
    detail: str
    ref: str | None = None
    count: int | None = None


@dataclass(slots=True)
class TodayPlan:
    steps: list[TodayStep]
    due_count: int = 0
    new_count: int = 0


@dataclass(slots=True)
class ReviewTask:
    card_id: int
    word: str
    translation: str
    ipa: str | None
    example: str | None
    audio_ref: str | None
    kind: ReviewKind
    reason: str | None = None
    options: list[str] = field(default_factory=list)


@dataclass(slots=True)
class NextDue:
    card_id: int
    due: datetime
    interval_days: float
    rating: str


# --------------------------------------------------------------------------
# диалог
# --------------------------------------------------------------------------


@dataclass(slots=True)
class TurnResult:
    user_text: str
    reply_text: str
    reply_audio_path: str | None
    turn_idx: int
    attempt_id: int | None = None
    analysis: Literal["queued", "running", "done", "skipped"] = "queued"


@dataclass(slots=True)
class SoundNote:
    phoneme: str
    contrast_id: str | None
    seen: int
    wrong: int
    weight: int
    instruction: str


@dataclass(slots=True)
class SessionSummary:
    session_id: int
    turns: int
    sounds: list[SoundNote]
    sounds_message: str | None
    llm_notes: list[dict]
    words: list[dict]


# --------------------------------------------------------------------------
# протоколы (контракты компонентов)
# --------------------------------------------------------------------------


class AudioIntake(Protocol):
    def prepare(self, src: Path, ref_ms: int | None) -> tuple[Path, Quality]: ...


class G2P(Protocol):
    def to_phones(self, text: str) -> list[TargetPhone]: ...


class PhoneRecognizer(Protocol):
    def transcribe(self, wav: Path) -> list[PhoneObservation]: ...


class SeqAligner(Protocol):
    def align(self, target: list[str], heard: list[str]) -> list[AlignOp]: ...


class TimeAligner(Protocol):
    def align(self, wav: Path, text: str) -> list[PhoneInterval] | None: ...


class VotMeter(Protocol):
    def measure(self, wav: Path, interval: PhoneInterval) -> float | None: ...


class VerdictEngine(Protocol):
    def decide(
        self,
        ops: list[AlignOp],
        target: list[TargetPhone],
        heard: list[PhoneObservation],
        contrasts: "ContrastMap",
        thr: Thresholds,
    ) -> list[Verdict]: ...


class SpeechAnalyzer(Protocol):
    def analyze(self, req: AnalysisRequest) -> AnalysisReport: ...


class ContrastMap(Protocol):
    def by_id(self, contrast_id: str) -> Contrast | None: ...
    def for_pair(self, target: str, heard: str) -> Contrast | None: ...
    def all(self) -> list[Contrast]: ...
