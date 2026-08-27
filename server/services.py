"""Сборка компонентов приложения (композиционный корень).

Здесь и только здесь компоненты соединяются друг с другом; сами они
о существовании соседей не знают (правило зависимостей, L2).
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

from core.abx import AbxTrainer
from core.analysis.analyzer import build_analyzer
from core.config import Config, load_config
from core.content import ContentLoader, CourseSpec, ImportReport
from core.course import CourseEngine
from core.pack import LanguagePack, load_pack
from core.srs import SrsEngine, SrsSettings
from core.stats import Stats
from server.db import Store
from server.dialogue import DialogueEngine, LlmClient, Tts, WhisperAsr
from server.queue import AnalysisQueue

log = logging.getLogger(__name__)


@dataclass
class Services:
    config: Config
    pack: LanguagePack
    content: CourseSpec
    import_report: ImportReport
    store: Store
    course: CourseEngine
    srs: SrsEngine
    abx: AbxTrainer
    stats: Stats
    analyzer: object
    queue: AnalysisQueue
    dialogue: DialogueEngine

    def shutdown(self) -> None:
        self.queue.shutdown()
        self.store.close()


def build_services(config: Config | None = None, strict: bool = True) -> Services:
    """Загрузить пакет и контент, собрать движки.

    strict=True — старт прерывается на первой ошибке валидации пакета
    или контента (F5.1-С1, F5.2-С4).
    """
    config = config or load_config()
    pack = load_pack(config.pack_dir, config("course.l1"), config.data_dir)
    _check_pack(pack, strict)

    content, report = ContentLoader(pack).load(
        config.content_dir / "functions.yaml", config.course_dir
    )
    _report_content(report, strict)

    store = Store(config.data_dir)
    store.conn  # создать схему до первого запроса
    abx = AbxTrainer(store, pack)
    stats = Stats(store, pack)
    srs = SrsEngine(store, pack, abx, SrsSettings(int(config("course.new_cards_per_day", 15))))
    course = CourseEngine(content, store, pack, config("course.l1"))
    analyzer = build_analyzer(config, pack)
    queue = AnalysisQueue()
    dialogue = DialogueEngine(
        store=store,
        pack=pack,
        stats=stats,
        asr=WhisperAsr(
            pack.model("asr") or config("asr.model"),
            config("asr.compute_type", "int8"),
            config("asr.language", ""),
        ),
        tts=Tts(
            config("tts.backend", "mms"),
            pack.model("tts") or config("tts.model"),
            config.path("tts.cache_dir", "data/tts_cache"),
            pack.manifest.get("g2p", {}).get("voice", ""),
        ),
        llm=LlmClient(
            config("llm.base_url", ""), config.llm_api_key, config("llm.model", ""),
            float(config("llm.timeout_s", 10)), int(config("llm.max_tokens", 300)),
        ),
        queue=queue,
        analyzer=analyzer,
        config=config,
    )
    return Services(config, pack, content, report, store, course, srs, abx, stats,
                    analyzer, queue, dialogue)


def _check_pack(pack: LanguagePack, strict: bool) -> None:
    issues = pack.validate()
    for issue in issues:
        log.error("пакет: %s", issue)
    if issues and strict:
        raise SystemExit(
            f"старт прерван: языковой пакет не прошёл валидацию ({len(issues)} нарушений). "
            f"Первое: {issues[0]}"
        )


def _report_content(report: ImportReport, strict: bool) -> None:
    for issue in report.issues:
        log.log(logging.ERROR if issue.level == "error" else logging.WARNING, "контент: %s", issue)
    log.info(
        "контент: импортировано уроков %d, отвергнуто %d",
        report.lessons_imported, len(report.lessons_rejected),
    )
    if report.errors and strict:
        raise SystemExit(
            f"старт прерван: контент не прошёл валидацию ({len(report.errors)} ошибок). "
            f"Первая: {report.errors[0]}"
        )
