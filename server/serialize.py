"""Преобразование доменных объектов в JSON контракта L4b."""

from __future__ import annotations

from typing import Any

from core.types import AnalysisReport, CourseMap, LessonView, SessionSummary, TodayPlan


def course_map(course: CourseMap) -> dict:
    return {
        "course": course.course,
        "pack": course.pack,
        "units": [
            {
                "id": unit.id, "title": unit.title, "cefr": unit.cefr,
                "can_do": unit.can_do, "target_contrasts": unit.target_contrasts,
                "done": unit.done, "total": unit.total,
                "lessons": [
                    {"id": lesson.id, "title": lesson.title, "status": lesson.status,
                     "mistakes": lesson.mistakes, "grammar_goal": lesson.grammar_goal}
                    for lesson in unit.lessons
                ],
            }
            for unit in course.units
        ],
    }


def lesson_view(lesson: LessonView) -> dict:
    return {
        "id": lesson.id, "title": lesson.title, "unit_id": lesson.unit_id,
        "grammar_goal": lesson.grammar_goal, "note_html": lesson.note_html,
        "unverified": lesson.unverified,
        "exercises": [
            {"id": ex.id, "type": ex.type, **_public_payload(ex.type, ex.payload)}
            for ex in lesson.exercises
        ],
        "vocab": [word_card(word) for word in lesson.vocab],
    }


_HIDDEN_FIELDS = {"accepted", "correct_idx", "answer"}


def _public_payload(exercise_type: str, payload: dict) -> dict:
    """Ответы не уезжают в браузер: проверку выполняет сервер (L2, Web SPA)."""
    public = {k: v for k, v in payload.items() if k not in _HIDDEN_FIELDS and k != "id"}
    if exercise_type == "match_pairs":
        public["pairs"] = [{"a": p["a"]} for p in payload["pairs"]]
        public["options"] = sorted(p["b"] for p in payload["pairs"])
    return public


def word_card(word) -> dict:
    return {
        "word": word.word, "translation": word.translation, "ipa": word.ipa,
        "example": word.example, "audio_ref": word.audio_ref, "freq_rank": word.freq_rank,
    }


def today_plan(plan: TodayPlan) -> dict:
    return {
        "due_count": plan.due_count,
        "new_count": plan.new_count,
        "steps": [
            {"kind": s.kind, "title": s.title, "detail": s.detail, "ref": s.ref, "count": s.count}
            for s in plan.steps
        ],
    }


def review_task(task) -> dict:
    return {
        "card_id": task.card_id, "word": task.word, "translation": task.translation,
        "ipa": task.ipa, "example": task.example, "audio_ref": task.audio_ref,
        "kind": str(task.kind), "reason": task.reason, "options": task.options,
    }


def analysis_report(
    report: AnalysisReport, pack, attempt_id: int | None = None, extra: dict | None = None
) -> dict:
    """Один ответ на весь экран разбора (поток 1 из L3)."""
    payload: dict[str, Any] = {
        "attempt_id": attempt_id,
        "quality": str(report.quality),
        "quality_reason": report.quality_reason,
        "alignment": report.alignment,
        "target_text": report.target_text,
        "duration_ms": report.duration_ms,
        "words": [
            {"text": w.text, "char_start": w.char_start, "char_end": w.char_end,
             "has_error": w.has_error}
            for w in report.words
        ],
        "verdicts": [_verdict(v, pack) for v in report.verdicts],
        "summary": {
            "seen": report.seen, "wrong": report.wrong, "unsure": report.unsure,
            "ok_share": round(report.ok_share, 3),
        },
    }
    if extra:
        payload.update(extra)
    return payload


def _verdict(verdict, pack) -> dict:
    contrasts = pack.contrasts()
    contrast = contrasts.by_id(verdict.contrast_id) if verdict.contrast_id else None
    payload = {
        "idx": verdict.idx,
        "target": pack.inventory.display(verdict.target),
        "heard": pack.inventory.display(verdict.heard) if verdict.heard else None,
        "status": str(verdict.status),
        "confidence": round(verdict.confidence, 3) if verdict.confidence is not None else None,
        "t_start_ms": verdict.t_start_ms,
        "t_end_ms": verdict.t_end_ms,
        "char_start": verdict.char_start,
        "char_end": verdict.char_end,
        "word_idx": verdict.word_idx,
        "contrast_id": verdict.contrast_id,
    }
    if verdict.vot_ms is not None:
        payload["vot"] = _vot(verdict, pack)
    if contrast is not None:
        payload["card"] = {
            "instruction": contrast.instruction,
            "weight": contrast.weight,
            "cue": contrast.acoustic_cue,
            "pairs": [
                {"a": pair.a, "b": pair.b, "gloss_a": pair.gloss_a, "gloss_b": pair.gloss_b}
                for pair in contrasts.pairs(contrast.id)[:3]
            ],
        }
    return payload


def _vot(verdict, pack) -> dict:
    zones = pack.vot_zones(verdict.target)
    payload = {"value_ms": verdict.vot_ms, "zones": None}
    if zones is not None:
        payload["zones"] = {
            "voiced_max": zones.voiced_max,
            "plain_max": zones.plain_max,
            "aspirated_min": zones.aspirated_min,
        }
        payload["zone"] = zones.zone_of(verdict.vot_ms)
    return payload


def session_summary(summary: SessionSummary) -> dict:
    return {
        "session_id": summary.session_id,
        "turns": summary.turns,
        "sounds": [
            {"phoneme": s.phoneme, "contrast_id": s.contrast_id, "seen": s.seen,
             "wrong": s.wrong, "weight": s.weight, "instruction": s.instruction}
            for s in summary.sounds
        ],
        "sounds_message": summary.sounds_message,
        "llm_notes": summary.llm_notes,
        "words": summary.words,
    }
