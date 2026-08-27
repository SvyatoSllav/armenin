"""Сохранение результатов разбора в Store (общее для синхронного и фонового пути)."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from core.types import AnalysisReport, Mode


def save_attempt(
    store,
    report: AnalysisReport,
    user: int = 1,
    mode: Mode = Mode.PHRASE,
    session_id: int | None = None,
    phrase_id: str | None = None,
    card_id: int | None = None,
    asr_text: str | None = None,
) -> int:
    """Записать попытку и её вердикты; вернуть attempt_id."""
    cursor = store.execute(
        "INSERT INTO attempts (user_id, ts, mode, session_id, phrase_id, card_id,"
        " audio_path, duration_ms, quality, target_text, asr_text, target_ipa, heard_ipa,"
        " alignment) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            user,
            datetime.now(timezone.utc).isoformat(),
            str(mode),
            session_id,
            phrase_id,
            card_id,
            str(report.wav_path or ""),
            report.duration_ms,
            str(report.quality),
            report.target_text,
            asr_text,
            json.dumps([phone.ipa for phone in report.target_phones], ensure_ascii=False),
            json.dumps([obs.ipa for obs in report.heard], ensure_ascii=False),
            report.alignment,
        ),
    )
    attempt_id = int(cursor.lastrowid)
    store.executemany(
        "INSERT INTO verdicts (attempt_id, idx, target, heard, status, confidence,"
        " t_start_ms, t_end_ms, char_start, char_end, word_idx, contrast_id, vot_ms)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (attempt_id, v.idx, v.target, v.heard, str(v.status), v.confidence,
             v.t_start_ms, v.t_end_ms, v.char_start, v.char_end, v.word_idx,
             v.contrast_id, v.vot_ms)
            for v in report.verdicts
        ],
    )
    return attempt_id
