"""API Gateway: маршруты, сериализация, статика SPA, фоновая очередь (L4b).

Gateway — единственное место, где компоненты соединяются в сценарий:
движки друг друга не вызывают (правило зависимостей, L2).
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from core.analysis.audio import AudioIntakeError
from core.analysis.phones import ModelUnavailable
from core.course import LessonOutcome
from core.pack import PackError
from core.tts import cache_name
from core.types import AnalysisRequest, Mode, ReviewKind, WordCard
from server import serialize
from server.dialogue import AsrUnavailable, LlmUnavailable
from server.persistence import save_attempt
from server.services import Services, build_services

log = logging.getLogger(__name__)

RECORDINGS_KEPT = 5

ERROR_CODES: list[tuple[type[Exception], int, str]] = [
    (KeyError, 404, "not_found"),
    (FileNotFoundError, 404, "not_found"),
    (PermissionError, 403, "locked"),
    (ModelUnavailable, 503, "model_unavailable"),
    (AsrUnavailable, 503, "asr_unavailable"),
    (LlmUnavailable, 503, "llm_unavailable"),
    (AudioIntakeError, 400, "audio_error"),
    (PackError, 500, "pack_invalid"),
    (ValueError, 400, "bad_request"),
]


@dataclass(slots=True)
class TargetRef:
    """Что именно произносил учащийся — одна из четырёх адресаций (L4b)."""

    text: str
    mode: Mode
    phrase_id: str | None = None
    card_id: int | None = None
    exercise_ref: str | None = None
    reference_ms: int | None = None


def error_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


def create_app(services: Services | None = None) -> FastAPI:
    app = FastAPI(title="Հayeren Engine", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.services = services or build_services()
    _install_error_handlers(app)
    _install_routes(app)
    _mount_static(app)
    return app


def _services(request: Request) -> Services:
    return request.app.state.services


def _install_error_handlers(app: FastAPI) -> None:
    """Единый конверт ошибок {"error": {"code", "message"}} (L4b).

    Обработчики регистрируются по типам: обобщённый обработчик Exception
    в Starlette работает только как «последний рубеж» и повторно возбуждает
    исключение, из-за чего доменные ошибки не превращались бы в 4xx.
    """

    def make_handler(status: int, code: str):
        async def handle(request: Request, exc: Exception) -> JSONResponse:
            return error_response(status, code, str(exc).strip("'") or code)
        return handle

    for kind, status, code in ERROR_CODES:
        app.add_exception_handler(kind, make_handler(status, code))

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.exception("необработанная ошибка")
        return error_response(500, "internal", "внутренняя ошибка, подробности в журнале сервера")


# --------------------------------------------------------------------------
# маршруты
# --------------------------------------------------------------------------


def _install_routes(app: FastAPI) -> None:
    @app.get("/api/health")
    def health(request: Request) -> dict:
        services = _services(request)
        return {
            "pack": services.pack.code,
            "course": services.content.course,
            "lessons": len(services.content.lesson_order()),
            "thresholds": services.pack.thresholds().source,
            "content_warnings": len(services.import_report.warnings),
        }
    _course_routes(app)
    _vocab_routes(app)
    _sound_routes(app)
    _playback_routes(app)
    _abx_routes(app)
    _dialogue_routes(app)
    _progress_routes(app)


def _course_routes(app: FastAPI) -> None:
    """Курс, уроки, упражнения, экран «Сегодня»."""


    @app.get("/api/course")
    def course_map(request: Request) -> dict:
        return serialize.course_map(_services(request).course.course_map(1))

    @app.get("/api/lessons/{lesson_id}")
    def lesson(request: Request, lesson_id: str) -> dict:
        return serialize.lesson_view(_services(request).course.lesson(lesson_id, 1))

    @app.post("/api/lessons/{lesson_id}/complete")
    def complete_lesson(request: Request, lesson_id: str, payload: dict = Body(default={})) -> dict:
        services = _services(request)
        outcome = LessonOutcome(mistakes=int(payload.get("mistakes", 0)))
        result = services.course.complete(1, lesson_id, outcome)
        words = services.course.lesson_words(lesson_id)
        result.cards_created = services.srs.create_cards(1, words, source="lesson")
        return {
            "next_lesson": result.lesson_id,
            "unit_id": result.unit_id,
            "cards_created": result.cards_created,
        }

    @app.post("/api/exercises/check")
    def check_exercise(request: Request, payload: dict = Body(...)) -> dict:
        services = _services(request)
        exercise = _find_exercise(services, payload["exercise_ref"])
        if exercise.type == "speak":
            raise ValueError("речевое упражнение проверяется через POST /api/attempts")
        result = services.course.check(exercise, payload.get("answer"))
        return {
            "passed": result.passed,
            "correct_display": result.correct_display,
            "explain": result.explain,
        }

    @app.get("/api/today")
    def today(request: Request) -> dict:
        services = _services(request)
        due, new = services.srs.counts(1)
        weakest = services.abx.weakest(1)
        plan = services.course.today(
            user=1, due_count=due, new_count=new,
            weakest_contrast=weakest.contrast_id if weakest else None,
            last_dialogue_at=services.stats.last_dialogue_at(1),
        )
        return serialize.today_plan(plan)


def _vocab_routes(app: FastAPI) -> None:
    """Очередь повторений и карточки."""


    @app.get("/api/vocab/queue")
    def vocab_queue(request: Request) -> dict:
        services = _services(request)
        tasks = services.srs.queue(1)
        next_due = services.srs.next_due(1)
        return {
            "tasks": [serialize.review_task(task) for task in tasks],
            "next_due": next_due.isoformat() if next_due else None,
            "message": None if tasks else "на сегодня всё",
        }

    @app.post("/api/vocab/review")
    def vocab_review(request: Request, payload: dict = Body(...)) -> dict:
        services = _services(request)
        card_id = int(payload["card_id"])
        kind = payload.get("kind")
        if "attempt_id" in payload:
            rating = _speak_outcome_for_card(services, int(payload["attempt_id"]))
            kind = kind or str(ReviewKind.SPEAK)
        else:
            rating = payload["rating"]
        result = services.srs.answer(1, card_id, rating, kind=kind)
        return {
            "card_id": result.card_id, "due": result.due.isoformat(),
            "interval_days": result.interval_days, "rating": result.rating,
        }

    @app.post("/api/vocab/from-dialogue")
    def vocab_from_dialogue(request: Request, payload: dict = Body(...)) -> dict:
        services = _services(request)
        words = []
        for item in payload.get("words", []):
            word = item if isinstance(item, str) else item.get("word", "")
            translation = "" if isinstance(item, str) else item.get("translation", "")
            entry = services.pack.lexicon.entry(word) if services.pack.lexicon.available else None
            words.append(
                WordCard(
                    word=word,
                    translation=translation or (entry.translation if entry else ""),
                    ipa=entry.ipa if entry else None,
                    freq_rank=entry.rank if entry else None,
                )
            )
        known = [w for w in words if w.translation]
        created = services.srs.create_cards(1, known, source="dialogue")
        return {
            "created": created,
            "need_translation": [w.word for w in words if not w.translation],
        }


def _sound_routes(app: FastAPI) -> None:
    """Фразы тренировки и приём записи на разбор."""


    @app.get("/api/phrases")
    def phrases(request: Request, contrast_id: str | None = Query(default=None)) -> dict:
        services = _services(request)
        return {
            "phrases": [
                {"id": p.id, "contrast_id": p.contrast_id, "text": p.text,
                 "translation": p.translation, "unverified": p.unverified}
                for p in services.pack.phrases(contrast_id)
            ]
        }

    @app.post("/api/attempts")
    async def create_attempt(
        request: Request,
        audio: UploadFile = File(...),
        phrase_id: str | None = Form(default=None),
        target_text: str | None = Form(default=None),
        card_id: int | None = Form(default=None),
        exercise_ref: str | None = Form(default=None),
        previous_attempt_id: int | None = Form(default=None),
    ) -> dict:
        services = _services(request)
        reference = _resolve_target(services, phrase_id, target_text, card_id, exercise_ref)
        source = await _save_upload(audio, services.store.data_dir / "uploads")
        report = services.analyzer.analyze(
            AnalysisRequest(source, reference.text, reference.mode, reference.reference_ms)
        )
        attempt_id = save_attempt(
            services.store, report, user=1, mode=reference.mode,
            phrase_id=reference.phrase_id, card_id=reference.card_id,
        )
        _store_recording(services, attempt_id, report)
        report = _aggregate_with_previous(services, report, previous_attempt_id)
        extra = _speak_extra(services, reference, report)
        extra["repeat_needed"] = _repeat_needed(services, reference, previous_attempt_id)
        return serialize.analysis_report(report, services.pack, attempt_id, extra)

def _playback_routes(app: FastAPI) -> None:
    """Прослушивание: фрагмент записи, эталон, обратная связь на вердикт."""

    @app.get("/api/attempts/{attempt_id}/audio")
    def attempt_audio(
        request: Request, attempt_id: int,
        from_ms: int = Query(default=0), to_ms: int | None = Query(default=None),
    ) -> Response:
        """Фрагмент режется на лету, отдельных файлов не хранится (D-15)."""
        services = _services(request)
        path = services.store.attempt_audio_path(attempt_id)
        if not path.exists():
            raise FileNotFoundError(f"запись попытки {attempt_id} не сохранена")
        if to_ms is None:
            return FileResponse(path, media_type="audio/wav")
        return Response(_slice_audio(path, from_ms, to_ms), media_type="audio/wav")

    @app.get("/api/reference/{ref}")
    def reference_audio(request: Request, ref: str) -> Response:
        services = _services(request)
        path = _content_audio(services, ref)
        if path is not None:
            return FileResponse(path, media_type="audio/wav")
        synthesized = services.dialogue.synthesize(
            ref, services.config.data_dir / "tts_cache" / cache_name(ref, "ref")
        )
        if synthesized is None:
            raise FileNotFoundError(f"нет эталона для {ref!r}")
        return FileResponse(synthesized, media_type="audio/wav")

    @app.post("/api/verdicts/{attempt_id}/{idx}/feedback")
    def verdict_feedback(
        request: Request, attempt_id: int, idx: int, payload: dict = Body(...)
    ) -> dict:
        services = _services(request)
        feedback = payload.get("feedback")
        if feedback not in ("agree", "disagree"):
            raise ValueError("feedback может быть только 'agree' или 'disagree'")
        services.store.execute(
            "UPDATE verdicts SET feedback = ? WHERE attempt_id = ? AND idx = ?",
            (feedback, attempt_id, idx),
        )
        return {"saved": True}

def _abx_routes(app: FastAPI) -> None:
    """Тренажёр слуха: задания, ответы, клипы."""

    @app.post("/api/abx/next")
    def abx_next(request: Request, payload: dict = Body(default={})) -> dict:
        services = _services(request)
        task = services.abx.next_task(1, payload.get("contrast_id"))
        if task is None:
            return {
                "task": None,
                "message": "датасет ABX не построен — запустите scripts/build_abx.py",
            }
        contrast = services.pack.contrasts().by_id(task.contrast_id)
        return {
            "task": {
                "trial_id": task.trial_id, "contrast_id": task.contrast_id,
                "clip_a": task.clip_a, "clip_b": task.clip_b, "options": task.options,
                "instruction": contrast.instruction if contrast else "",
            }
        }

    @app.post("/api/abx/answer")
    def abx_answer(request: Request, payload: dict = Body(...)) -> dict:
        services = _services(request)
        return services.abx.answer(int(payload["trial_id"]), payload["choice"], 1)

    @app.get("/api/abx/clip/{name}")
    def abx_clip(request: Request, name: str) -> Response:
        services = _services(request)
        return _serve_audio(services.config.data_dir / "abx", name)


def _dialogue_routes(app: FastAPI) -> None:
    """Темы, сессии, реплики, сводка."""


    @app.get("/api/dialogue/topics")
    def dialogue_topics(request: Request) -> dict:
        services = _services(request)
        return {
            "topics": [
                {"id": t.id, "title": t.title, "cefr": t.cefr, "opening": t.opening}
                for t in services.pack.topics()
            ]
        }

    @app.post("/api/dialogue/start")
    def dialogue_start(request: Request, payload: dict = Body(...)) -> dict:
        services = _services(request)
        session_id = services.dialogue.start(1, payload["topic_id"])
        return {"session_id": session_id, "opening": services.dialogue.opening(payload["topic_id"])}

    @app.post("/api/dialogue/{session_id}/turn")
    async def dialogue_turn(request: Request, session_id: int, audio: UploadFile = File(...)) -> dict:
        services = _services(request)
        source = await _save_upload(audio, services.store.data_dir / "uploads")
        result = services.dialogue.turn(session_id, source, 1)
        return {
            "turn_idx": result.turn_idx, "user_text": result.user_text,
            "reply_text": result.reply_text, "reply_audio": result.reply_audio_path,
            "analysis": result.analysis,
        }

    @app.post("/api/dialogue/{session_id}/finish")
    def dialogue_finish(request: Request, session_id: int) -> dict:
        services = _services(request)
        return serialize.session_summary(services.dialogue.finish(session_id, 1))

    @app.get("/api/dialogue/audio/{name}")
    def dialogue_audio(request: Request, name: str) -> Response:
        services = _services(request)
        return _serve_audio(services.store.audio_dir, name)


def _progress_routes(app: FastAPI) -> None:
    """Прогресс и раздача аудио контента."""


    @app.get("/api/progress")
    def progress(request: Request, window: str = Query(default="30d")) -> dict:
        services = _services(request)
        days = int(window.rstrip("d") or 30)
        stats = services.stats.phonemes(1, days)
        return {
            "window_days": days,
            "phonemes": [
                {"phoneme": services.pack.inventory.display(s.phoneme),
                 "contrast_id": s.contrast_id, "seen": s.seen, "wrong": s.wrong,
                 "mean_vot": round(s.mean_vot, 1) if s.mean_vot is not None else None}
                for s in stats
            ],
            "abx": [
                {"contrast_id": a.contrast_id, "trials": a.trials, "correct": a.correct,
                 "unlocked": a.unlocked}
                for a in services.abx.all_accuracies(1)
            ],
            "vocabulary": services.stats.vocabulary(1),
            "lessons": services.stats.lessons(1),
        }

    @app.get("/api/audio/{name}")
    def content_audio(request: Request, name: str) -> Response:
        services = _services(request)
        path = _content_audio(services, name)
        if path is None:
            raise FileNotFoundError(f"нет аудио {name!r}")
        return FileResponse(path, media_type="audio/wav")


# --------------------------------------------------------------------------
# вспомогательное
# --------------------------------------------------------------------------


def _find_exercise(services: Services, exercise_ref: str):
    lesson_id, _, exercise_id = exercise_ref.partition(":")
    lesson = services.content.lesson(lesson_id)
    if lesson is None:
        raise KeyError(f"нет урока {lesson_id}")
    exercise = next((e for e in lesson.exercises if e.id == exercise_id), None)
    if exercise is None:
        raise KeyError(f"нет упражнения {exercise_ref}")
    return exercise


def _resolve_target(
    services: Services, phrase_id: str | None, target_text: str | None,
    card_id: int | None, exercise_ref: str | None,
) -> TargetRef:
    if phrase_id:
        phrase = services.pack.phrase(phrase_id)
        if phrase is None:
            raise KeyError(f"нет фразы {phrase_id}")
        return TargetRef(phrase.text, Mode.PHRASE, phrase_id=phrase_id)
    if card_id:
        row = services.store.one("SELECT word FROM vocab_cards WHERE id = ?", (card_id,))
        if row is None:
            raise KeyError(f"нет карточки {card_id}")
        return TargetRef(row["word"], Mode.VOCAB, card_id=card_id)
    if exercise_ref:
        exercise = _find_exercise(services, exercise_ref)
        if exercise.type != "speak":
            raise ValueError("упражнение не речевое")
        return TargetRef(exercise.payload["text"], Mode.EXERCISE, exercise_ref=exercise_ref)
    if target_text:
        return TargetRef(target_text, Mode.PHRASE)
    raise ValueError("нужно указать phrase_id, target_text, card_id или exercise_ref")


async def _save_upload(upload: UploadFile, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    suffix = Path(upload.filename or "record.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(dir=directory, suffix=suffix, delete=False) as handle:
        handle.write(await upload.read())
        return Path(handle.name)


def _store_recording(services: Services, attempt_id: int, report) -> None:
    """Запись нужна для прослушивания фрагментов; хранится ограниченно (I-11)."""
    if report.wav_path is None or not Path(report.wav_path).exists():
        return
    target = services.store.attempt_audio_path(attempt_id)
    target.write_bytes(Path(report.wav_path).read_bytes())
    services.store.execute(
        "UPDATE attempts SET audio_path = ? WHERE id = ?", (str(target), attempt_id)
    )
    if services.config("app.keep_recordings", False):
        return
    stale = services.store.query(
        "SELECT id FROM attempts ORDER BY id DESC LIMIT -1 OFFSET ?", (RECORDINGS_KEPT,)
    )
    for row in stale:
        services.store.drop_attempt_audio(row["id"])


def _speak_extra(services: Services, reference: TargetRef, report) -> dict:
    """Для речевых упражнений и повторений ответ несёт ещё и зачёт."""
    if reference.exercise_ref is None and reference.card_id is None:
        return {}
    min_share = 0.7
    if reference.exercise_ref:
        exercise = _find_exercise(services, reference.exercise_ref)
        min_share = float(exercise.payload.get("min_ok_share", 0.7))
    from core.course import speak_outcome

    outcome = speak_outcome(report, services.pack.contrasts(), min_share)
    return {
        "speak": {
            "passed": outcome.passed,
            "ok_share": round(outcome.ok_share, 3),
            "failed_contrasts": outcome.failed_contrasts,
            "unsure_only": outcome.unsure_only,
            "min_ok_share": min_share,
        }
    }


def _repeat_needed(services: Services, reference: TargetRef, previous: int | None) -> bool:
    """ОПТ-12: в карточках слово произносится дважды, если включено конфигом."""
    if previous is not None or reference.mode is not Mode.VOCAB:
        return False
    return int(getattr(services.analyzer.settings, "repeats", 1)) > 1


def _aggregate_with_previous(services: Services, report, previous: int | None):
    """Ошибка засчитывается, только если повторилась в обеих попытках (ОПТ-12)."""
    if previous is None:
        return report
    from core.analysis.analyzer import aggregate_reports

    earlier = _report_from_db(services, previous)
    return aggregate_reports([report, earlier])


def _report_from_db(services: Services, attempt_id: int):
    """Восстановить отчёт по сохранённым вердиктам (без аудио и фонем)."""
    from core.types import AnalysisReport, Quality, Verdict, VerdictStatus

    row = services.store.one(
        "SELECT target_text, alignment FROM attempts WHERE id = ?", (attempt_id,)
    )
    if row is None:
        raise KeyError(f"нет попытки {attempt_id}")
    rows = services.store.query(
        "SELECT idx, target, heard, status, confidence, t_start_ms, t_end_ms, char_start,"
        " char_end, word_idx, contrast_id, vot_ms FROM verdicts WHERE attempt_id = ? ORDER BY idx",
        (attempt_id,),
    )
    report = AnalysisReport(
        quality=Quality.OK, alignment=row["alignment"], target_text=row["target_text"] or ""
    )
    report.verdicts = [
        Verdict(
            idx=item["idx"], target=item["target"], heard=item["heard"],
            status=VerdictStatus(item["status"]), confidence=item["confidence"],
            t_start_ms=item["t_start_ms"], t_end_ms=item["t_end_ms"],
            char_start=item["char_start"], char_end=item["char_end"],
            word_idx=item["word_idx"], contrast_id=item["contrast_id"], vot_ms=item["vot_ms"],
        )
        for item in rows
    ]
    return report


def _speak_outcome_for_card(services: Services, attempt_id: int):
    """Оценка FSRS по сохранённой попытке произнесения (F2.3-С2)."""
    from core.course import speak_outcome
    from core.types import AnalysisReport, Quality, Verdict, VerdictStatus

    rows = services.store.query(
        "SELECT idx, target, heard, status, confidence, char_start, char_end, word_idx,"
        " contrast_id, vot_ms FROM verdicts WHERE attempt_id = ? ORDER BY idx", (attempt_id,)
    )
    if not rows:
        raise KeyError(f"нет разбора попытки {attempt_id}")
    report = AnalysisReport(quality=Quality.OK, alignment="ok")
    report.verdicts = [
        Verdict(
            idx=row["idx"], target=row["target"], heard=row["heard"],
            status=VerdictStatus(row["status"]), confidence=row["confidence"],
            t_start_ms=None, t_end_ms=None, char_start=row["char_start"],
            char_end=row["char_end"], word_idx=row["word_idx"],
            contrast_id=row["contrast_id"], vot_ms=row["vot_ms"],
        )
        for row in rows
    ]
    return speak_outcome(report, services.pack.contrasts(), 0.7)


def _slice_audio(path: Path, from_ms: int, to_ms: int) -> bytes:
    start = max(0, from_ms) / 1000
    duration = max(0.05, (to_ms - from_ms) / 1000)
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}",
         "-t", f"{duration:.3f}", "-i", str(path), "-f", "wav", "pipe:1"],
        capture_output=True, check=False,
    )
    if result.returncode != 0:
        raise AudioIntakeError("не удалось вырезать фрагмент записи")
    return result.stdout


def _serve_audio(directory: Path, name: str) -> Response:
    """Отдать файл из каталога. Имя берётся без пути: клиент не должен
    иметь возможности выйти за пределы каталога через «..»."""
    path = _safe_child(directory, name)
    if path is None or not path.exists():
        raise FileNotFoundError(f"нет файла {name!r}")
    return FileResponse(path, media_type="audio/wav")


def _safe_child(directory: Path, name: str) -> Path | None:
    candidate = (directory / Path(name).name).resolve()
    root = directory.resolve()
    return candidate if root == candidate.parent else None


def _content_audio(services: Services, name: str) -> Path | None:
    for directory in (
        services.config.course_dir / "audio",
        services.config.data_dir / "audio",
        services.config.data_dir / "tts_cache",
    ):
        candidate = _safe_child(directory, name)
        if candidate is not None and candidate.exists():
            return candidate
    return None


def _mount_static(app: FastAPI) -> None:
    dist = Path(__file__).resolve().parent.parent / "web" / "dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="spa")
    else:
        @app.get("/")
        def placeholder() -> dict:
            return {
                "message": "SPA не собрана: выполните `npm --prefix web install && npm --prefix web run build`"
            }


@lru_cache(maxsize=1)
def get_app() -> FastAPI:
    """Фабрика для uvicorn: `uvicorn server.app:get_app --factory`."""
    return create_app()
