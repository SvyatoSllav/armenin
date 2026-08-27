"""Общее для офлайн-скриптов: загрузка окружения и работа с корпусами."""

from __future__ import annotations

import csv
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

from core.config import Config, load_config
from core.pack import LanguagePack, load_pack


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


def environment(config_path: Path | None = None) -> tuple[Config, LanguagePack]:
    config = load_config(config_path)
    pack = load_pack(config.pack_dir, config("course.l1"), config.data_dir)
    return config, pack


def die(message: str) -> None:
    """Скрипт не притворяется, что отработал: недостающие данные — это отказ."""
    print(f"ОТКАЗ: {message}", file=sys.stderr)
    raise SystemExit(2)


@dataclass(slots=True)
class Clip:
    path: Path
    text: str
    speaker: str = ""


def read_common_voice(root: Path, split: str = "validated", limit: int | None = None) -> list[Clip]:
    """Клипы Common Voice: <root>/<split>.tsv + <root>/clips/<file>."""
    table = root / f"{split}.tsv"
    if not table.exists():
        die(
            f"нет файла {table}. Скачайте Common Voice hy-AM и распакуйте в {root} "
            "(нужны <split>.tsv и каталог clips/)"
        )
    clips: list[Clip] = []
    with open(table, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            audio = root / "clips" / row["path"]
            if not audio.exists():
                continue
            clips.append(Clip(audio, row.get("sentence", "").strip(), row.get("client_id", "")))
            if limit and len(clips) >= limit:
                break
    if not clips:
        die(f"в {root} не нашлось ни одного клипа")
    return clips


def percentile(values: list[float], point: int) -> float:
    """Перцентиль без numpy — скрипты должны работать и в тонком окружении."""
    if not values:
        raise ValueError("пустая выборка")
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(len(ordered) * point / 100)))
    return float(ordered[index])
