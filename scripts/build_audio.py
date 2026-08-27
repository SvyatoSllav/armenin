"""Сборка аудио для контента (F5.2-С3 + ОПТ-6, ОПТ-7).

Приоритет источников: клип носителя из корпуса -> премиальный облачный TTS
(разовые деньги, вечный кэш) -> локальный TTS. Источник каждого файла
записывается в манифест, чтобы было видно, что чем озвучено.

Минимальные пары и эталоны контрастов синтезом не озвучиваются вообще.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from core.tts import ContentVoice, LocalTts, PremiumTts
from scripts.common import environment, setup_logging


def native_lookup(store, abx_dir: Path):
    def lookup(text: str) -> Path | None:
        row = store.one("SELECT file FROM abx_clips WHERE word = ? LIMIT 1", (text,))
        if row is None:
            return None
        candidate = abx_dir / row["file"]
        return candidate if candidate.exists() else None

    return lookup


def collect_texts(config) -> list[tuple[str, bool]]:
    """(текст, только_носители) — слова словаря, фразы уроков и пакета."""
    texts: list[tuple[str, bool]] = []
    for vocab in sorted(config.course_dir.glob("units/*/*/vocab.csv")):
        with open(vocab, encoding="utf-8", newline="") as fh:
            texts.extend((row["word"], False) for row in csv.DictReader(fh) if row.get("word"))
    return texts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Озвучка контента по приоритету источников")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--pairs", action="store_true", help="озвучить и минимальные пары (только носители)")
    args = parser.parse_args(argv)
    setup_logging()

    config, pack = environment(args.config)
    from server.db import Store

    store = Store(config.data_dir)
    store.conn

    premium = PremiumTts(
        provider=config("tts.premium.provider", ""),
        base_url=config("tts.premium.base_url", ""),
        api_key=os.environ.get(config("tts.premium.api_key_env", ""), ""),
        voice=config("tts.premium.voice", ""),
        model=config("tts.premium.model", ""),
    )
    if config("tts.premium.enabled", False) and not premium.configured:
        print("премиальный TTS включён, но не настроен — будет локальный синтез")
    local = LocalTts(
        config("tts.backend", "mms"),
        pack.model("tts") or config("tts.model"),
        config.path("tts.cache_dir", "data/tts_cache"),
        pack.manifest.get("g2p", {}).get("voice", ""),
    )
    voice = ContentVoice(
        native_lookup(store, config.data_dir / "abx"), premium, local,
        config.course_dir / "audio",
    )

    texts = collect_texts(config)
    if args.pairs:
        contrasts = pack.contrasts()
        for contrast in contrasts.all():
            for pair in contrasts.pairs(contrast.id):
                texts.extend([(pair.a, True), (pair.b, True)])

    manifest_path = config.course_dir / "audio" / "manifest.csv"
    manifest: dict[str, dict] = {}
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8", newline="") as fh:
            manifest = {row["file"]: row for row in csv.DictReader(fh)}

    counts = {"native": 0, "premium_tts": 0, "tts": 0, "skipped": 0}
    for text, natives_only in texts:
        result = voice.voice_for(text, natives_only)
        if result is None:
            counts["skipped"] += 1
            continue
        counts[result.source] = counts.get(result.source, 0) + 1
        manifest[result.path.name] = {
            "file": result.path.name, "text": text, "source": result.source,
            "engine": result.source,
        }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file", "text", "source", "engine"])
        writer.writeheader()
        writer.writerows(sorted(manifest.values(), key=lambda row: row["file"]))

    print("озвучено:", ", ".join(f"{key}: {value}" for key, value in counts.items()))
    print(f"манифест: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
