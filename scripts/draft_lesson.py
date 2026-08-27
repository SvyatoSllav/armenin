"""Черновик урока от LLM с петлёй по схеме (F5.2-С2).

Главный труд проекта — уроки и словарь. Черновик должен быть дешёвым,
качество обеспечивает вычитка, а не написание с нуля. Русские объяснения
пишет LLM, армянские примеры до вычитки носителем несут флаг unverified
(риск: LLM ошибается в языке).

Схема проверяется тем же валидатором, что и импорт: не прошло — запрос
повторяется с текстом ошибок, до трёх раз, потом честный отказ.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import yaml

from core.content import REQUIRED_FIELDS, ContentLoader
from scripts.common import die, environment, setup_logging

MAX_ATTEMPTS = 3
EXERCISE_TYPES = ("choice", "type_answer", "cloze", "match_pairs", "word_bank", "speak")

PROMPT = """Ты — методист, составляющий урок восточноармянского языка для
русскоязычного взрослого ученика уровня {cefr}.

Тема грамматики: {goal}
Функция курса (что ученик сможет делать): {can_do}
Целевые слова (используй именно их): {words}

Верни СТРОГО один JSON-объект без пояснений:
{{
  "grammar_md": "объяснение по-русски в markdown, 300-600 слов; каждый армянский
                 пример оформлен как {{hy}}написание|транслитерация кириллицей|перевод{{/hy}}",
  "vocab": [{{"word": "армянское слово", "translation": "перевод", "example": "фраза"}}],
  "exercises": [
     {{"type": "choice", "prompt": "...", "options": ["...", "..."], "correct_idx": 0, "explain": "..."}},
     {{"type": "type_answer", "prompt": "...", "accepted": ["..."], "keyboard": "target"}},
     {{"type": "cloze", "sentence": "фраза с {{gap}}", "accepted": ["..."], "hint": "..."}},
     {{"type": "match_pairs", "prompt": "...", "pairs": [{{"a": "слово", "b": "перевод"}}]}},
     {{"type": "word_bank", "prompt_l1": "перевод фразы", "tokens": ["..."], "answer": ["..."]}},
     {{"type": "speak", "text": "фраза на армянском", "prompt": "перевод", "min_ok_share": 0.7}}
  ]
}}

Требования: 8-14 упражнений, каждый обязательный тип хотя бы один раз,
все армянские слова — из списка целевых или уже пройденных.
"""


def ask(llm, prompt: str, errors: list[str]) -> dict:
    message = prompt if not errors else (
        prompt + "\n\nПрошлый ответ не прошёл проверку:\n- " + "\n- ".join(errors)
    )
    raw = llm.chat([{"role": "user", "content": message}], max_tokens=4000)
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("ответ не содержит JSON-объекта")
    return json.loads(raw[start : end + 1])


def validate(draft: dict, pack) -> list[str]:
    """Те же требования, что у импорта: схема упражнений и алфавит speak-фраз."""
    errors: list[str] = []
    if not draft.get("grammar_md"):
        errors.append("нет поля grammar_md")
    exercises = draft.get("exercises") or []
    if not 8 <= len(exercises) <= 14:
        errors.append(f"упражнений должно быть 8-14, а не {len(exercises)}")
    present = {item.get("type") for item in exercises}
    missing = [kind for kind in EXERCISE_TYPES if kind not in present]
    if missing:
        errors.append(f"нет обязательных типов: {', '.join(missing)}")
    for index, item in enumerate(exercises, 1):
        required = REQUIRED_FIELDS.get(item.get("type"), None)
        if required is None:
            errors.append(f"упражнение {index}: неизвестный тип {item.get('type')!r}")
            continue
        for field_name in required:
            if item.get(field_name) in (None, "", [], {}):
                errors.append(f"упражнение {index}: нет поля {field_name}")
        if item.get("type") == "speak" and item.get("text"):
            unknown = [
                phone.ipa for phone in pack.g2p().to_phones(item["text"])
                if not pack.inventory.has(phone.ipa)
            ]
            if unknown:
                errors.append(f"упражнение {index}: вне инвентаря {sorted(set(unknown))}")
    if not draft.get("vocab"):
        errors.append("нет словаря урока")
    return errors


def write_lesson(draft: dict, target: Path, lesson_id: str) -> None:
    target.mkdir(parents=True, exist_ok=True)
    (target / "grammar.md").write_text(draft["grammar_md"].strip() + "\n", encoding="utf-8")
    exercises = draft["exercises"]
    for index, exercise in enumerate(exercises, 1):
        exercise.setdefault("id", f"{lesson_id}-ex{index:02d}")
    with open(target / "lesson.yaml", "w", encoding="utf-8") as fh:
        fh.write("# Черновик LLM. Армянские примеры не вычитаны носителем.\n")
        yaml.safe_dump({"lesson": lesson_id, "unverified": True, "exercises": exercises},
                       fh, allow_unicode=True, sort_keys=False, width=100)
    with open(target / "vocab.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["word", "translation", "ipa", "example", "audio_ref"])
        for item in draft["vocab"]:
            writer.writerow([item.get("word", ""), item.get("translation", ""), "",
                             item.get("example", ""), ""])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Черновик урока от LLM")
    parser.add_argument("unit_id")
    parser.add_argument("lesson_id")
    parser.add_argument("--words", default="", help="целевые слова через запятую")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)
    setup_logging()

    config, pack = environment(args.config)
    from server.dialogue import LlmClient, LlmUnavailable

    llm = LlmClient(
        config("llm.base_url", ""), config.llm_api_key, config("llm.model", ""),
        float(config("llm.timeout_s", 60)), int(config("llm.max_tokens", 4000)),
    )
    if not llm.configured:
        die("LLM не настроен: заполните llm.base_url и llm.model в config.yaml")

    course_raw = yaml.safe_load((config.course_dir / "course.yaml").read_text(encoding="utf-8"))
    unit = next((u for u in course_raw["units"] if u["id"] == args.unit_id), None)
    if unit is None:
        die(f"нет юнита {args.unit_id} в course.yaml")
    lesson = next((l for l in unit.get("lessons", []) if l["id"] == args.lesson_id), None)
    if lesson is None:
        die(f"нет урока {args.lesson_id} в юните {args.unit_id}")

    functions = ContentLoader(pack)._load_functions(  # noqa: SLF001 — переиспользуем валидатор
        config.content_dir / "functions.yaml", type("R", (), {"error": lambda *a: None})()
    )
    can_do = "; ".join(
        functions[ref].can_do for ref in unit.get("function_refs", []) if ref in functions
    )
    words = args.words or ", ".join(
        entry.lemma for entry in pack.lexicon.top(lesson.get("target_words", 15))
    )
    prompt = PROMPT.format(
        cefr=unit.get("cefr", "A1"), goal=lesson.get("grammar_goal", ""),
        can_do=can_do, words=words,
    )

    errors: list[str] = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            draft = ask(llm, prompt, errors)
        except (LlmUnavailable, ValueError, json.JSONDecodeError) as exc:
            errors = [str(exc)]
            print(f"попытка {attempt}: {exc}")
            continue
        errors = validate(draft, pack)
        if not errors:
            target = config.course_dir / "units" / args.unit_id / args.lesson_id
            write_lesson(draft, target, args.lesson_id)
            print(f"черновик записан: {target} (флаг unverified не снят)")
            return 0
        print(f"попытка {attempt}: схема не пройдена — {len(errors)} замечаний")

    die("черновик не прошёл схему за три попытки:\n  - " + "\n  - ".join(errors))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
