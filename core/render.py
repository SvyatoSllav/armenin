"""Отрисовка учебных заметок: markdown + тройки примеров целевого языка.

Маркер примера задаётся пакетом (`content.example_marker`), а не кодом:
ядро не знает кода языка (F5.1-С2).
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass

import markdown as md

_EXAMPLE_PARTS = 3


@dataclass(slots=True)
class Example:
    """Тройка «написание · транслитерация · перевод» из заметки."""

    text: str
    translit: str
    gloss: str
    unverified: bool = False


def _example_pattern(marker: str) -> re.Pattern[str]:
    return re.compile(rf"\{{{re.escape(marker)}\}}(.+?)\{{/{re.escape(marker)}\}}", re.DOTALL)


def _parse_example(raw: str) -> Example:
    parts = [part.strip() for part in raw.split("|")]
    unverified = parts[-1] == "unverified"
    if unverified:
        parts = parts[:-1]
    parts += [""] * (_EXAMPLE_PARTS - len(parts))
    return Example(parts[0], parts[1], parts[2], unverified)


def extract_examples(note_md: str, marker: str) -> list[Example]:
    """Все примеры заметки в порядке появления — их озвучивает плеер урока."""
    return [_parse_example(m.group(1)) for m in _example_pattern(marker).finditer(note_md)]


def _example_html(example: Example, index: int) -> str:
    flag = ' data-unverified="1"' if example.unverified else ""
    return (
        f'<span class="ex" data-example="{index}"{flag}>'
        f'<b class="ex-text">{html.escape(example.text)}</b>'
        f'<span class="ex-translit">{html.escape(example.translit)}</span>'
        f'<span class="ex-gloss">{html.escape(example.gloss)}</span>'
        "</span>"
    )


def render_note(note_md: str, marker: str) -> str:
    """Markdown заметки -> HTML; примеры превращаются в размеченные тройки."""
    counter = {"n": -1}

    def replace(match: re.Match[str]) -> str:
        counter["n"] += 1
        return _example_html(_parse_example(match.group(1)), counter["n"])

    with_examples = _example_pattern(marker).sub(replace, note_md)
    return md.markdown(with_examples, extensions=["tables", "sane_lists"])
