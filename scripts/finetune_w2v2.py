"""Рецепт дообучения трека 2 (ОПТ-1). По умолчанию НЕ ЗАПУСКАЕТСЯ.

Дообучение — основной путь к точности на армянском: ожидаемый порядок
качества «дообученный large > дообученный base > large zero-shot».
Решение принимает замер PER, а не мнение (D-09), а приёмку — гейт ОПТ-0.

Рецепт: HF Trainer, CTC поверх wav2vec2-lv-60-espeak-cv-ft, замороженный
feature extractor, lr 3e-5, 8-10 эпох, аугментация темпом ±10%.
Данные: validated-часть Common Voice hy-AM (~34 ч), транскрипты переводятся
в фонемы через eSpeak. Отложенные 2 часа — на замер PER (цель ≤ 15%).
Оборудование: аренда GPU 24 ГБ на 1-2 суток, ~$30 разово.

Выход: packs/<code>/models/, подключение через manifest.models.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.common import environment, setup_logging

RECIPE = """
1. Подготовка данных
   python -m scripts.finetune_w2v2 --prepare --out data/finetune
   -> манифест train/dev/test, транскрипты в фонемах eSpeak, отложенные 2 часа

2. Обучение (машина с GPU 24 ГБ; в рабочем окружении проекта не выполняется)
   accelerate launch scripts/finetune_w2v2.py --run \\
       --data data/finetune --epochs 10 --lr 3e-5 --batch 8 --freeze-feature-extractor

3. Приёмка
   python -m scripts.f0_probe --clips 200          # PER на отложенных данных
   python -m scripts.opt_gate --limit 500          # четыре метрики ОПТ-0
   Гейт: PER <= 15% И все условия ОПТ-0 выполнены. Иначе — откат к базовой модели.

4. Подключение
   packs/<code>/manifest.yaml -> models.phone_recognizer_finetuned: <путь>
"""


def prepare(config, pack, out: Path, split: str) -> int:
    """Собрать манифест обучения: аудио + фонемная транскрипция."""
    import csv

    from scripts.common import read_common_voice

    corpus = config.root / pack.manifest["corpora"]["common_voice"]
    clips = read_common_voice(corpus, split)
    g2p = pack.g2p()
    out.mkdir(parents=True, exist_ok=True)
    holdout = max(1, len(clips) // 17)  # ~2 часа из ~34
    rows = []
    for index, clip in enumerate(clips):
        phones = g2p.phones_only(clip.text)
        if not phones or any(not pack.inventory.has(phone) for phone in phones):
            continue
        rows.append(
            {
                "path": str(clip.path), "text": clip.text, "phones": " ".join(phones),
                "speaker": clip.speaker,
                "split": "test" if index < holdout else "train",
            }
        )
    manifest = out / "manifest.csv"
    with open(manifest, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "text", "phones", "speaker", "split"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"манифест обучения готов: {len(rows)} записей -> {manifest}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Рецепт и подготовка дообучения (ОПТ-1)")
    parser.add_argument("--prepare", action="store_true", help="собрать манифест данных")
    parser.add_argument("--run", action="store_true", help="запустить обучение (нужен GPU)")
    parser.add_argument("--data", type=Path, default=Path("data/finetune"))
    parser.add_argument("--out", type=Path, default=Path("data/finetune"))
    parser.add_argument("--split", default="validated")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--freeze-feature-extractor", action="store_true", default=True)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)
    setup_logging()

    config, pack = environment(args.config)
    if args.prepare:
        return prepare(config, pack, args.out, args.split)
    if not args.run:
        print(RECIPE.strip())
        return 0

    print(
        "Обучение запускается только на машине с GPU и только осознанно.\n"
        "В окружении разработки шаг не выполняется: модель, полученная на CPU,\n"
        "не пройдёт ни гейт PER, ни гейт ОПТ-0, а время и деньги потратит.\n\n"
        "Команда для GPU-машины:\n"
        f"  accelerate launch scripts/finetune_w2v2.py --run --data {args.data} "
        f"--epochs {args.epochs} --lr {args.lr} --batch {args.batch}\n"
    )
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
