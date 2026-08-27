"""Общие фикстуры. Тесты не трогают рабочую БД и не грузят ML-модели."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from core.abx import AbxTrainer
from core.config import load_config
from core.content import ContentLoader
from core.course import CourseEngine
from core.pack import load_pack
from core.srs import SrsEngine, SrsSettings
from core.stats import Stats
from core.types import PhoneObservation
from server.db import Store

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def config():
    return load_config(root=ROOT)


@pytest.fixture(scope="session")
def pack(config):
    return load_pack(config.pack_dir, config("course.l1"), config.data_dir)


@pytest.fixture(scope="session")
def content(pack, config):
    course, report = ContentLoader(pack).load(
        config.content_dir / "functions.yaml", config.course_dir
    )
    return course, report


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "data")
    store.conn
    yield store
    store.close()


@pytest.fixture
def abx(store, pack):
    return AbxTrainer(store, pack, random.Random(20260827))


@pytest.fixture
def srs(store, pack, abx):
    return SrsEngine(store, pack, abx, SrsSettings(new_per_day=15), random.Random(1))


@pytest.fixture
def course(content, store, pack, config):
    spec, _ = content
    return CourseEngine(spec, store, pack, config("course.l1"))


@pytest.fixture
def stats(store, pack):
    return Stats(store, pack)


class ScriptedRecognizer:
    """Заглушка трека 2: возвращает заранее заданную цепочку.

    Мок стоит на архитектурной границе (внешняя модель), а не между
    внутренними компонентами.
    """

    def __init__(self, phones: list[tuple[str, float]], alternatives=None) -> None:
        self._phones = phones
        self._alternatives = alternatives or {}

    def transcribe(self, wav):  # noqa: ARG002 — запись заглушке не нужна
        observations = []
        for index, (phone, confidence) in enumerate(self._phones):
            observations.append(
                PhoneObservation(
                    ipa=phone, confidence=confidence, second_best=None,
                    frame_start=index * 5, frame_end=index * 5 + 5,
                    alternatives=self._alternatives.get(index, {phone: confidence}),
                )
            )
        return observations


@pytest.fixture
def scripted_recognizer():
    return ScriptedRecognizer
