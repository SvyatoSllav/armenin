"""ABX-тренажёр слуха: выбор задания, скользящая точность, статус контраста (F3.4).

Модуль читает только Store и языковой пакет — это статистика над данными,
а не отдельный движок: точность нужна и экрану «Слух», и гейту произнесения
в SRS Engine (F2.3-С1), и правилу сборки дня (F1.4).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timezone

WINDOW = 20
UNLOCK_ACCURACY = 0.9
MIN_TRIALS = 20


@dataclass(slots=True)
class ContrastAccuracy:
    contrast_id: str
    trials: int
    correct: int
    weight: int

    @property
    def accuracy(self) -> float:
        return self.correct / self.trials if self.trials else 0.0

    @property
    def unlocked(self) -> bool:
        return self.trials >= MIN_TRIALS and self.accuracy >= UNLOCK_ACCURACY


@dataclass(slots=True)
class AbxTask:
    trial_id: int
    contrast_id: str
    clip_a: str
    clip_b: str
    word_a: str
    word_b: str
    options: list[str]


class AbxTrainer:
    def __init__(self, store, pack, rng: random.Random | None = None) -> None:
        self._store = store
        self._pack = pack
        self._rng = rng or random.Random()

    # --- точность ----------------------------------------------------------

    def accuracy(self, contrast_id: str, user: int = 1) -> ContrastAccuracy:
        rows = self._store.query(
            "SELECT correct FROM abx_trials WHERE user_id = ? AND contrast_id = ?"
            " ORDER BY id DESC LIMIT ?",
            (user, contrast_id, WINDOW),
        )
        contrast = self._pack.contrasts().by_id(contrast_id)
        return ContrastAccuracy(
            contrast_id=contrast_id,
            trials=len(rows),
            correct=sum(row["correct"] for row in rows),
            weight=contrast.weight if contrast else 1,
        )

    def all_accuracies(self, user: int = 1) -> list[ContrastAccuracy]:
        return [self.accuracy(c.id, user) for c in self._pack.contrasts().all()]

    def weakest(self, user: int = 1) -> ContrastAccuracy | None:
        accuracies = self.all_accuracies(user)
        return min(accuracies, key=lambda a: (a.accuracy, -a.weight), default=None)

    def blocked_contrasts(self, user: int = 1) -> set[str]:
        """Контрасты, по которым произнесение ещё не открыто (F2.3-С1)."""
        return {a.contrast_id for a in self.all_accuracies(user) if not a.unlocked}

    # --- выбор задания -----------------------------------------------------

    def next_task(self, user: int = 1, contrast_id: str | None = None) -> AbxTask | None:
        target = contrast_id or self._choose_contrast(user)
        if target is None:
            return None
        pairs = list(self._pack.minimal_pairs(target))
        if not pairs:
            return None
        self._rng.shuffle(pairs)
        clips = next(
            (found for found in (self._clips(target, pair) for pair in pairs) if found), None
        )
        if clips is None:
            return None  # у контраста нет пар с записями носителей (ОПТ-7)
        clip_a, clip_b, word_a, word_b = clips
        options = [word_a, word_b]
        self._rng.shuffle(options)
        trial_id = self._reserve_trial(user, target, clip_a, clip_b)
        return AbxTask(trial_id, target, clip_a, clip_b, word_a, word_b, options)

    def _choose_contrast(self, user: int) -> str | None:
        """Вероятность контраста пропорциональна (1 − точность) × вес (F3.4-С2)."""
        accuracies = self.all_accuracies(user)
        weights = [max(0.05, (1 - a.accuracy) * a.weight) for a in accuracies]
        if not accuracies:
            return None
        return self._rng.choices([a.contrast_id for a in accuracies], weights=weights)[0]

    def _clips(self, contrast_id: str, pair) -> tuple[str, str, str, str] | None:
        """Клипы носителей из датасета build_abx.py; порядок пары случайный."""
        clip_a = self._clip_for(pair.a)
        clip_b = self._clip_for(pair.b)
        if clip_a is None or clip_b is None:
            return None
        return clip_a, clip_b, pair.a, pair.b

    def _clip_for(self, word: str) -> str | None:
        row = self._store.one(
            "SELECT file FROM abx_clips WHERE word = ? ORDER BY RANDOM() LIMIT 1", (word,)
        )
        return row["file"] if row else None

    def _reserve_trial(self, user: int, contrast_id: str, clip_a: str, clip_b: str) -> int:
        cursor = self._store.execute(
            "INSERT INTO abx_trials (user_id, ts, contrast_id, clip_a, clip_b, correct)"
            " VALUES (?, ?, ?, ?, ?, -1)",
            (user, datetime.now(timezone.utc).isoformat(), contrast_id, clip_a, clip_b),
        )
        return int(cursor.lastrowid)

    # --- ответ -------------------------------------------------------------

    def answer(self, trial_id: int, choice: str, user: int = 1) -> dict:
        row = self._store.one(
            "SELECT contrast_id, clip_a FROM abx_trials WHERE id = ? AND user_id = ?",
            (trial_id, user),
        )
        if row is None:
            raise KeyError(f"нет задания {trial_id}")
        expected = self._store.one(
            "SELECT word FROM abx_clips WHERE file = ?", (row["clip_a"],)
        )
        correct = int(bool(expected) and choice == expected["word"])
        self._store.execute(
            "UPDATE abx_trials SET correct = ? WHERE id = ?", (correct, trial_id)
        )
        accuracy = self.accuracy(row["contrast_id"], user)
        return {
            "correct": bool(correct),
            "expected": expected["word"] if expected else None,
            "contrast_id": row["contrast_id"],
            "trials": accuracy.trials,
            "accuracy_correct": accuracy.correct,
            "unlocked": accuracy.unlocked,
        }
