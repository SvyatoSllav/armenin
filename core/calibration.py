"""Персональная калибровка порогов (ОПТ-8).

Популяционный порог получен на речи носителей (F3.6). Личный порог строится
на собственных вердиктах пользователя и применяется только вверх:
итоговый = max(популяционный, личный p5). Ослабить требования личная
статистика не может — иначе система начнёт хвалить за собственный акцент.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from core.types import Thresholds

log = logging.getLogger(__name__)


@dataclass(slots=True)
class PersonalSettings:
    enabled: bool = True
    min_verdicts: int = 150
    percentile: int = 5


def personal_thresholds(
    store, base: Thresholds, settings: PersonalSettings, user: int = 1
) -> Thresholds:
    """Слить популяционные пороги с личными; вернуть новый объект."""
    if not settings.enabled:
        return base
    rows = store.query(
        "SELECT v.target AS phoneme,"
        " COUNT(*) AS n,"
        " AVG(v.confidence) AS mean_confidence,"
        " MIN(v.confidence) AS min_confidence"
        " FROM verdicts v JOIN attempts a ON a.id = v.attempt_id"
        " WHERE a.user_id = ? AND v.status = 'correct' AND v.confidence IS NOT NULL"
        " GROUP BY v.target HAVING n >= ?",
        (user, settings.min_verdicts),
    )
    if not rows:
        return base
    merged = dict(base.per_phone)
    for row in rows:
        personal = _percentile(store, row["phoneme"], settings, user)
        if personal is None:
            continue
        merged[row["phoneme"]] = max(base.for_phone(row["phoneme"]), personal)
    log.info("личные пороги применены к %d фонемам", len(rows))
    return Thresholds(
        per_phone=merged,
        default=base.default,
        delta_substitution=base.delta_substitution,
        source=f"{base.source}+personal",
    )


def _percentile(store, phoneme: str, settings: PersonalSettings, user: int) -> float | None:
    """p5 личного распределения confidence по фонеме."""
    rows = store.query(
        "SELECT v.confidence FROM verdicts v JOIN attempts a ON a.id = v.attempt_id"
        " WHERE a.user_id = ? AND v.target = ? AND v.status = 'correct'"
        " AND v.confidence IS NOT NULL ORDER BY v.confidence",
        (user, phoneme),
    )
    values = [row["confidence"] for row in rows]
    if len(values) < settings.min_verdicts:
        return None
    index = max(0, int(len(values) * settings.percentile / 100) - 1)
    return float(values[index])
