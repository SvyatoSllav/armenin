"""SeqAligner: выравнивание целевой и услышанной цепочек фонем (F3.2).

Нидлман-Вунш; стоимость подмены — расстояние по признакам panphon, чтобы
подмена внутри одного ряда (например, придыхательный ↔ непридыхательный)
не распадалась на удаление + вставку.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from core.types import AlignOp

log = logging.getLogger(__name__)

MATCH_COST = 0.0
GAP_COST = 0.7
MAX_SUB_COST = 1.0


@lru_cache(maxsize=1)
def _distance_backend():
    try:
        from panphon.distance import Distance

        return Distance()
    except Exception as exc:  # noqa: BLE001 — panphon необязателен, есть запасная метрика
        log.warning("panphon недоступен (%s): стоимость подмены — бинарная", exc)
        return None


@lru_cache(maxsize=4096)
def substitution_cost(target: str, heard: str) -> float:
    """Стоимость подмены target -> heard в диапазоне [0, MAX_SUB_COST]."""
    if target == heard:
        return MATCH_COST
    backend = _distance_backend()
    if backend is None:
        return MAX_SUB_COST
    try:
        distance = backend.feature_edit_distance(target, heard)
    except Exception:  # noqa: BLE001 — неизвестный символ вне таблицы признаков
        return MAX_SUB_COST
    return min(MAX_SUB_COST, max(0.05, float(distance)))


class NeedlemanWunschAligner:
    """Реализация протокола SeqAligner."""

    def __init__(self, gap_cost: float = GAP_COST) -> None:
        self.gap_cost = gap_cost

    def align(self, target: list[str], heard: list[str]) -> list[AlignOp]:
        matrix = self._cost_matrix(target, heard)
        return self._traceback(matrix, target, heard)

    def _cost_matrix(self, target: list[str], heard: list[str]) -> list[list[float]]:
        rows, cols = len(target) + 1, len(heard) + 1
        matrix = [[0.0] * cols for _ in range(rows)]
        for i in range(1, rows):
            matrix[i][0] = i * self.gap_cost
        for j in range(1, cols):
            matrix[0][j] = j * self.gap_cost
        for i in range(1, rows):
            for j in range(1, cols):
                matrix[i][j] = min(
                    matrix[i - 1][j - 1] + substitution_cost(target[i - 1], heard[j - 1]),
                    matrix[i - 1][j] + self.gap_cost,
                    matrix[i][j - 1] + self.gap_cost,
                )
        return matrix

    def _traceback(
        self, matrix: list[list[float]], target: list[str], heard: list[str]
    ) -> list[AlignOp]:
        ops: list[AlignOp] = []
        i, j = len(target), len(heard)
        while i > 0 or j > 0:
            if i > 0 and j > 0 and self._came_diagonally(matrix, target, heard, i, j):
                kind = "MATCH" if target[i - 1] == heard[j - 1] else "SUB"
                ops.append(AlignOp(kind, i - 1, j - 1))
                i, j = i - 1, j - 1
            elif i > 0 and abs(matrix[i][j] - (matrix[i - 1][j] + self.gap_cost)) < 1e-9:
                ops.append(AlignOp("DEL", i - 1, None))
                i -= 1
            else:
                ops.append(AlignOp("INS", None, j - 1))
                j -= 1
        ops.reverse()
        return ops

    def _came_diagonally(
        self, matrix: list[list[float]], target: list[str], heard: list[str], i: int, j: int
    ) -> bool:
        expected = matrix[i - 1][j - 1] + substitution_cost(target[i - 1], heard[j - 1])
        return abs(matrix[i][j] - expected) < 1e-9
