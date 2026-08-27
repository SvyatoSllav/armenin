"""Сводки и прогресс: чтение представления phoneme_progress и таблиц (E3, E4).

Числа берутся только из вердиктов конвейера (D-16) и показываются долями,
без дробных процентов (D-11).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

DEFAULT_WINDOW_DAYS = 30


@dataclass(slots=True)
class PhonemeStat:
    phoneme: str
    contrast_id: str | None
    seen: int
    wrong: int
    mean_vot: float | None
    weight: int = 1

    @property
    def error_rate(self) -> float:
        return self.wrong / self.seen if self.seen else 0.0

    @property
    def severity(self) -> float:
        """Ранжирование проблем: доля ошибок, взвешенная важностью контраста."""
        return self.error_rate * self.weight


class Stats:
    def __init__(self, store, pack) -> None:
        self._store = store
        self._pack = pack

    def phonemes(
        self, user: int = 1, window_days: int = DEFAULT_WINDOW_DAYS
    ) -> list[PhonemeStat]:
        since = (datetime.now(timezone.utc) - timedelta(days=window_days)).isoformat()
        rows = self._store.query(
            "SELECT v.target AS phoneme, v.contrast_id,"
            " COUNT(*) AS seen,"
            " SUM(v.status IN ('substituted','missing')) AS wrong,"
            " AVG(v.vot_ms) AS mean_vot"
            " FROM verdicts v JOIN attempts a ON a.id = v.attempt_id"
            " WHERE v.status != 'unsure' AND a.user_id = ? AND a.ts >= ?"
            " GROUP BY v.target, v.contrast_id ORDER BY 4 DESC",
            (user, since),
        )
        return [self._stat(row) for row in rows]

    def _stat(self, row) -> PhonemeStat:
        contrast = (
            self._pack.contrasts().by_id(row["contrast_id"]) if row["contrast_id"] else None
        )
        return PhonemeStat(
            phoneme=row["phoneme"],
            contrast_id=row["contrast_id"],
            seen=int(row["seen"]),
            wrong=int(row["wrong"] or 0),
            mean_vot=row["mean_vot"],
            weight=contrast.weight if contrast else 1,
        )

    def session_phonemes(self, session_id: int, user: int = 1) -> list[PhonemeStat]:
        """Статистика по одной диалоговой сессии (F4.2-С2)."""
        rows = self._store.query(
            "SELECT v.target AS phoneme, v.contrast_id, COUNT(*) AS seen,"
            " SUM(v.status IN ('substituted','missing')) AS wrong, AVG(v.vot_ms) AS mean_vot"
            " FROM verdicts v JOIN attempts a ON a.id = v.attempt_id"
            " WHERE v.status != 'unsure' AND a.session_id = ? AND a.user_id = ?"
            " GROUP BY v.target, v.contrast_id",
            (session_id, user),
        )
        return [self._stat(row) for row in rows]

    def stable_problems(self, stats: list[PhonemeStat]) -> list[PhonemeStat]:
        """Только устойчивое: фонема публикуется от min_observations раз (D-10)."""
        contrasts = self._pack.contrasts()
        published = []
        for stat in stats:
            contrast = contrasts.by_id(stat.contrast_id) if stat.contrast_id else None
            minimum = contrast.min_observations if contrast else 8
            if stat.seen >= minimum:
                published.append(stat)
        return sorted(published, key=lambda s: s.severity, reverse=True)

    def vocabulary(self, user: int = 1) -> dict:
        row = self._store.one(
            "SELECT COUNT(*) AS total,"
            " SUM(r.reps > 0) AS started,"
            " SUM(COALESCE(r.stability, 0) >= 21) AS learned"
            " FROM reviews r WHERE r.user_id = ?",
            (user,),
        )
        return {
            "total": int(row["total"] or 0),
            "started": int(row["started"] or 0),
            "learned": int(row["learned"] or 0),
        }

    def lessons(self, user: int = 1) -> dict:
        row = self._store.one(
            "SELECT COUNT(*) AS done, SUM(mistakes) AS mistakes FROM lesson_progress"
            " WHERE user_id = ? AND completed_at IS NOT NULL",
            (user,),
        )
        return {"done": int(row["done"] or 0), "mistakes": int(row["mistakes"] or 0)}

    def last_dialogue_at(self, user: int = 1) -> datetime | None:
        row = self._store.one(
            "SELECT MAX(started_at) AS ts FROM dialogue_sessions WHERE user_id = ?", (user,)
        )
        if not row or not row["ts"]:
            return None
        moment = datetime.fromisoformat(row["ts"])
        return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)
