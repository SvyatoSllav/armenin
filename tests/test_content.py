"""Импорт контента: битый урок отвергается поимённо (F5.2-С4)."""

from __future__ import annotations

import shutil

import pytest
import yaml

from core.content import ContentLoader


@pytest.fixture
def course_copy(tmp_path, config):
    target = tmp_path / "content" / "hy-east.ru"
    shutil.copytree(config.course_dir, target)
    shutil.copy(config.content_dir / "functions.yaml", tmp_path / "content" / "functions.yaml")
    return tmp_path / "content" / "functions.yaml", target


def load(pack, course_copy):
    functions, course_dir = course_copy
    return ContentLoader(pack).load(functions, course_dir)


def lesson_yaml(course_dir, lesson_id="l01-vowels", unit="u01-alphabet"):
    return course_dir / "units" / unit / lesson_id / "lesson.yaml"


def test_reference_content_imports_without_errors(content):
    _, report = content

    assert report.errors == []
    assert report.lessons_imported >= 8


def test_every_lesson_has_all_required_exercise_types(content):
    spec, _ = content
    required = {"choice", "type_answer", "cloze", "match_pairs", "word_bank", "speak", "listen_type"}

    for lesson in spec.lesson_order():
        assert required <= {exercise.type for exercise in lesson.exercises}, lesson.id


def test_lesson_with_unknown_exercise_type_is_rejected(pack, course_copy):
    _, course_dir = course_copy
    path = lesson_yaml(course_dir)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["exercises"][0]["type"] = "telepathy"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")

    spec, report = load(pack, course_copy)

    assert "l01-vowels" in report.lessons_rejected
    assert any("telepathy" in issue.message for issue in report.errors)


def test_error_message_names_the_file(pack, course_copy):
    _, course_dir = course_copy
    path = lesson_yaml(course_dir)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["exercises"][0].pop("correct_idx")
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")

    _, report = load(pack, course_copy)

    assert any(str(path) == issue.path for issue in report.errors)


def test_other_lessons_survive_a_broken_one(pack, course_copy):
    _, course_dir = course_copy
    lesson_yaml(course_dir).write_text("exercises: []\n", encoding="utf-8")

    _, report = load(pack, course_copy)

    assert report.lessons_rejected == ["l01-vowels"]
    assert report.lessons_imported >= 7


def test_missing_audio_reference_rejects_the_lesson(pack, course_copy):
    _, course_dir = course_copy
    path = lesson_yaml(course_dir)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    listen = next(item for item in data["exercises"] if item["type"] == "listen_type")
    listen["audio_ref"] = "нет-такого-файла.wav"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")

    _, report = load(pack, course_copy)

    assert any("audio_ref" in issue.field for issue in report.errors)


def test_speak_phrase_outside_inventory_rejects_the_lesson(pack, course_copy):
    _, course_dir = course_copy
    path = lesson_yaml(course_dir)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    speak = next(item for item in data["exercises"] if item["type"] == "speak")
    speak["text"] = "Hello world"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")

    _, report = load(pack, course_copy)

    assert any("инвентар" in issue.message for issue in report.errors)


def test_unit_referring_to_missing_function_is_an_error(pack, course_copy):
    _, course_dir = course_copy
    path = course_dir / "course.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["units"][0]["function_refs"] = ["f-does-not-exist"]
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")

    _, report = load(pack, course_copy)

    assert any("f-does-not-exist" in issue.message for issue in report.errors)


def test_unit_referring_to_missing_contrast_is_an_error(pack, course_copy):
    _, course_dir = course_copy
    path = course_dir / "course.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["units"][0]["target_contrasts"] = ["not-a-contrast"]
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")

    _, report = load(pack, course_copy)

    assert any("not-a-contrast" in issue.message for issue in report.errors)


def test_functions_layer_is_shared_and_language_free(config):
    text = (config.content_dir / "functions.yaml").read_text(encoding="utf-8")

    assert "hy" not in text.replace("hyphen", "")
    assert "can_do" in text
