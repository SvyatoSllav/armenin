"""Генератор синтетических подмен для проверки чувствительности (F3.6-С2).

Для каждой записи карты контрастов eSpeak синтезирует пару фраз: с правильной
фонемой и с подменённой (ввод [[...]] заставляет eSpeak читать фонемы
буквально). Конвейер обязан поймать не менее 80% подмен и не выдать ни одного
substituted на правильной синтетике.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path

from scripts.common import environment, setup_logging


def synth_phonemes(voice: str, phonemes: str, out_path: Path) -> bool:
    """Синтез по фонемной записи: espeak-ng читает [[...]] буквально."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["espeak-ng", "-v", voice, "-s", "130", "-w", str(out_path), f"[[{phonemes}]]"],
        capture_output=True, check=False,
    )
    return result.returncode == 0 and out_path.exists()


def substitute(phones: list[str], target: str, replacement: str) -> tuple[list[str], bool]:
    """Заменить первое вхождение целевой фонемы."""
    for index, phone in enumerate(phones):
        if phone == target:
            return [*phones[:index], replacement, *phones[index + 1 :]], True
    return phones, False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Синтетические пары «правильно/подменено»")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)
    setup_logging()

    config, pack = environment(args.config)
    out_dir = args.out or (config.data_dir / "synthetic")
    voice = pack.manifest["g2p"]["voice"]
    g2p = pack.g2p()
    contrasts = pack.contrasts()

    rows = []
    for contrast in contrasts.all():
        for pair in contrasts.pairs(contrast.id):
            word = pair.a
            phones = g2p.phones_only(word)
            wrong, replaced = substitute(phones, contrast.target, contrast.confused_with[0])
            if not replaced:
                continue
            correct_path = out_dir / f"{contrast.id}-{word}-correct.wav"
            wrong_path = out_dir / f"{contrast.id}-{word}-{contrast.confused_with[0]}.wav"
            if not synth_phonemes(voice, "".join(phones), correct_path):
                continue
            if not synth_phonemes(voice, "".join(wrong), wrong_path):
                continue
            rows.append(
                {
                    "contrast_id": contrast.id, "word": word, "target": contrast.target,
                    "substituted": contrast.confused_with[0],
                    "correct_wav": str(correct_path), "wrong_wav": str(wrong_path),
                }
            )
    manifest = out_dir / "manifest.csv"
    with open(manifest, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["contrast_id", "word", "target", "substituted", "correct_wav", "wrong_wav"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"синтетика готова: {len(rows)} пар -> {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
