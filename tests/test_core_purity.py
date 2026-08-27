"""Ядро свободно от языковых констант (F5.1-С2). Тест входит в CI.

Если этот тест падает, значит язык протёк в ядро — и добавление второго
языка потребует правок кода, а не данных.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

CORE = Path(__file__).resolve().parent.parent / "core"

# Диапазон армянского письма — как объявлено в манифесте пакета.
TARGET_SCRIPT = re.compile(r"[԰-֏ﬓ-ﬗ]")

# Названия языка и локали не должны встречаться в ядре ни в каком виде.
FORBIDDEN_TOKENS = (
    "armenian", "армянск", "hy-east", "hy_east", "hy-am",
    "eastern armenian", "hayeren",
)

# Идентификаторы контрастов пакета — тоже данные, а не код.
FORBIDDEN_CONTRASTS = ("aspirated-", "uvular-", "trill-r", "tap-r", "glottal-h", "clear-l")


def core_files() -> list[Path]:
    return sorted(CORE.rglob("*.py"))


def test_core_directory_is_not_empty():
    assert core_files()


@pytest.mark.parametrize("path", core_files(), ids=lambda p: p.name)
def test_file_has_no_target_script(path):
    text = path.read_text(encoding="utf-8")

    found = TARGET_SCRIPT.findall(text)

    assert not found, f"{path}: символы изучаемого письма {set(found)}"


@pytest.mark.parametrize("path", core_files(), ids=lambda p: p.name)
def test_file_has_no_language_names(path):
    text = path.read_text(encoding="utf-8").lower()

    hits = [token for token in FORBIDDEN_TOKENS if token in text]

    assert not hits, f"{path}: название языка в коде — {hits}"


@pytest.mark.parametrize("path", core_files(), ids=lambda p: p.name)
def test_file_has_no_hardcoded_contrast_ids(path):
    text = path.read_text(encoding="utf-8").lower()

    hits = [token for token in FORBIDDEN_CONTRASTS if token in text]

    assert not hits, f"{path}: идентификатор контраста в коде — {hits}"
