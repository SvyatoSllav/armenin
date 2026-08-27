"""SRS Engine: очередь дня, состояние карточек и виды повторения (E2).

Интервалы считает py-fsrs (D-05) — собственной математики расписаний здесь нет.
Движок не знает ни Course Engine, ни Speech Analyzer: он получает готовые слова
и готовый результат произнесения.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import UTC, datetime

from fsrs import Card, Rating, Scheduler, State

from core.types import NextDue, ReviewKind, ReviewTask, SpeakOutcome, WordCard

RATINGS = {"again": Rating.Again, "hard": Rating.Hard, "good": Rating.Good}
KIND_CYCLE = (ReviewKind.RECOGNIZE, ReviewKind.PRODUCE, ReviewKind.LISTEN, ReviewKind.SPEAK)
OPTION_COUNT = 4

# Запросы вариантов заданы заранее: подстановки имени колонки в SQL нет.
OPTION_QUERIES = {
    ReviewKind.RECOGNIZE: (
        "SELECT translation FROM vocab_cards WHERE id != ? ORDER BY RANDOM() LIMIT ?"
    ),
    ReviewKind.LISTEN: "SELECT word FROM vocab_cards WHERE id != ? ORDER BY RANDOM() LIMIT ?",
}


@dataclass(slots=True)
class SrsSettings:
    new_per_day: int = 15


def _now() -> datetime:
    return datetime.now(UTC)


def _parse(value: str | None) -> datetime | None:
    if not value:
        return None
    moment = datetime.fromisoformat(value)
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


class SrsEngine:
    """Реализация протокола SrsEngine."""

    def __init__(self, store, pack, abx, settings: SrsSettings | None = None,
                 rng: random.Random | None = None) -> None:
        self._store = store
        self._pack = pack
        self._abx = abx
        self.settings = settings or SrsSettings()
        self._scheduler = Scheduler()
        self._rng = rng or random.Random()

    # --- создание карточек -------------------------------------------------

    def create_cards(self, user: int, words: list[WordCard], source: str = "lesson") -> int:
        """Дубли по слову пропускаются (F1.2-С2); состояние FSRS — due сегодня."""
        created = 0
        for word in words:
            if self._store.one("SELECT id FROM vocab_cards WHERE word = ?", (word.word,)):
                continue
            cursor = self._store.execute(
                "INSERT INTO vocab_cards (word, translation, ipa, example, audio_ref,"
                " lesson_id, freq_rank, source) VALUES (?,?,?,?,?,?,?,?)",
                (word.word, word.translation, word.ipa, word.example, word.audio_ref,
                 word.lesson_id, word.freq_rank, source),
            )
            self._store.execute(
                "INSERT INTO reviews (user_id, card_id, due, reps, lapses, state)"
                " VALUES (?,?,?,0,0,?)",
                (user, int(cursor.lastrowid), _now().isoformat(), int(State.Learning)),
            )
            created += 1
        return created

    # --- очередь дня -------------------------------------------------------

    def queue(self, user: int, now: datetime | None = None) -> list[ReviewTask]:
        moment = now or _now()
        due_rows = self._store.query(
            "SELECT c.*, r.due, r.reps, r.last_kind FROM reviews r"
            " JOIN vocab_cards c ON c.id = r.card_id"
            " WHERE r.user_id = ? AND r.reps > 0 AND r.due <= ? ORDER BY r.due",
            (user, moment.isoformat()),
        )
        new_rows = self._store.query(
            "SELECT c.*, r.due, r.reps, r.last_kind FROM reviews r"
            " JOIN vocab_cards c ON c.id = r.card_id"
            " WHERE r.user_id = ? AND r.reps = 0"
            " ORDER BY COALESCE(c.freq_rank, 999999), c.id LIMIT ?",
            (user, max(0, self.settings.new_per_day - self._introduced_today(user, moment))),
        )
        return [self._task(row, user) for row in list(due_rows) + list(new_rows)]

    def _introduced_today(self, user: int, moment: datetime) -> int:
        row = self._store.one(
            "SELECT COUNT(*) AS n FROM reviews WHERE user_id = ? AND reps > 0"
            " AND date(last_review) = date(?)",
            (user, moment.isoformat()),
        )
        return int(row["n"]) if row else 0

    def next_due(self, user: int) -> datetime | None:
        row = self._store.one(
            "SELECT MIN(due) AS due FROM reviews WHERE user_id = ? AND reps > 0", (user,)
        )
        return _parse(row["due"]) if row and row["due"] else None

    # --- виды повторения ---------------------------------------------------

    def _task(self, row, user: int) -> ReviewTask:
        kind, reason = self._choose_kind(row, user)
        return ReviewTask(
            card_id=row["id"],
            word=row["word"],
            translation=row["translation"],
            ipa=row["ipa"],
            example=row["example"],
            audio_ref=row["audio_ref"],
            kind=kind,
            reason=reason,
            options=self._options(row, kind),
        )

    def _choose_kind(self, row, user: int) -> tuple[ReviewKind, str | None]:
        if row["reps"] == 0:
            return ReviewKind.RECOGNIZE, None
        planned = self._rotate(row["last_kind"])
        if planned is not ReviewKind.SPEAK:
            return planned, None
        blocked = self._blocking_contrast(row["word"], user)
        if blocked is None:
            return planned, None
        return ReviewKind.LISTEN, (
            f"произнесение откроется, когда слух различит контраст {blocked}"
        )

    def _rotate(self, last_kind: str | None) -> ReviewKind:
        if last_kind is None:
            return ReviewKind.RECOGNIZE
        try:
            position = KIND_CYCLE.index(ReviewKind(last_kind))
        except ValueError:
            return ReviewKind.RECOGNIZE
        return KIND_CYCLE[(position + 1) % len(KIND_CYCLE)]

    def _blocking_contrast(self, word: str, user: int) -> str | None:
        """Слово содержит контраст, который ухо ещё не различает (F2.3-С1)."""
        blocked = self._abx.blocked_contrasts(user)
        if not blocked:
            return None
        contrasts = self._pack.contrasts()
        for phone in self._pack.g2p().phones_only(word):
            contrast = contrasts.for_phone(phone)
            if contrast is not None and contrast.id in blocked:
                return contrast.id
        return None

    def _options(self, row, kind: ReviewKind) -> list[str]:
        """Варианты нужны только видам с выбором."""
        if kind not in (ReviewKind.RECOGNIZE, ReviewKind.LISTEN):
            return []
        # Колонка выбирается из фиксированного набора запросов, а не из ввода.
        query = OPTION_QUERIES[kind]
        column = "translation" if kind is ReviewKind.RECOGNIZE else "word"
        correct = row[column]
        others = [
            item[column]
            for item in self._store.query(query, (row["id"], OPTION_COUNT - 1))
        ]
        options = [correct, *others]
        self._rng.shuffle(options)
        return options

    # --- ответ -------------------------------------------------------------

    def answer(
        self,
        user: int,
        card_id: int,
        rating: str | SpeakOutcome,
        kind: ReviewKind | str | None = None,
        now: datetime | None = None,
    ) -> NextDue:
        row = self._store.one(
            "SELECT * FROM reviews WHERE user_id = ? AND card_id = ?", (user, card_id)
        )
        if row is None:
            raise KeyError(f"нет карточки {card_id}")
        resolved = self._resolve_rating(rating)
        moment = now or _now()
        card = self._load_card(row, card_id, moment)
        updated, _ = self._scheduler.review_card(card, resolved, moment)
        self._save_card(user, card_id, updated, row, resolved, kind, moment)
        return NextDue(
            card_id=card_id,
            due=updated.due,
            interval_days=round((updated.due - moment).total_seconds() / 86400, 3),
            rating=resolved.name.lower(),
        )

    def _resolve_rating(self, rating: str | SpeakOutcome) -> Rating:
        """Произнесение оценивает конвейер, а не ученик (F2.3-С2)."""
        if isinstance(rating, SpeakOutcome):
            if rating.unsure_only:
                return Rating.Hard
            return Rating.Good if rating.passed else Rating.Again
        try:
            return RATINGS[str(rating).lower()]
        except KeyError as exc:
            raise ValueError(f"неизвестная оценка {rating!r}") from exc

    def _load_card(self, row, card_id: int, moment: datetime) -> Card:
        if row["reps"] == 0:
            return Card(card_id=card_id, due=moment)
        return Card(
            card_id=card_id,
            state=State(row["state"]),
            step=row["step"],
            stability=row["stability"],
            difficulty=row["difficulty"],
            due=_parse(row["due"]) or moment,
            last_review=_parse(row["last_review"]),
        )

    def _save_card(self, user, card_id, card: Card, row, rating: Rating,
                   kind: ReviewKind | str | None, moment: datetime) -> None:
        lapses = row["lapses"] + (1 if rating is Rating.Again else 0)
        self._store.execute(
            "UPDATE reviews SET due = ?, stability = ?, difficulty = ?, reps = ?,"
            " lapses = ?, last_review = ?, last_kind = ?, state = ?, step = ?"
            " WHERE user_id = ? AND card_id = ?",
            (
                card.due.isoformat(), card.stability, card.difficulty, row["reps"] + 1,
                lapses, moment.isoformat(), str(kind) if kind else row["last_kind"],
                int(card.state), card.step, user, card_id,
            ),
        )

    # --- сводка ------------------------------------------------------------

    def counts(self, user: int, now: datetime | None = None) -> tuple[int, int]:
        """(просрочено, доступно новых) — для экрана «Сегодня»."""
        moment = now or _now()
        due = self._store.one(
            "SELECT COUNT(*) AS n FROM reviews WHERE user_id = ? AND reps > 0 AND due <= ?",
            (user, moment.isoformat()),
        )["n"]
        new_total = self._store.one(
            "SELECT COUNT(*) AS n FROM reviews WHERE user_id = ? AND reps = 0", (user,)
        )["n"]
        allowance = max(0, self.settings.new_per_day - self._introduced_today(user, moment))
        return int(due), min(int(new_total), allowance)
