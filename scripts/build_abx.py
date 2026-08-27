"""Датасет ABX: нарезка слов из записей носителей (F3.4).

Тренажёр слуха работает только на живой речи: синтез, который сам не
воспроизводит контраст надёжно, обучает неверному (ОПТ-7). Слова режутся
по границам выравнивания — офлайн допускается MFA, онлайн-путь его не
использует (ОПТ-10).
"""

from __future__ import annotations

import argparse
import subprocess
from collections import defaultdict
from pathlib import Path

from core.analysis.align_time import CtcForcedAligner, MfaTimeAligner
from core.analysis.phones import build_recognizer
from scripts.common import die, environment, read_common_voice, setup_logging

MIN_MS, MAX_MS = 250, 1500
MAX_PER_SPEAKER = 5
TARGET_PER_CONTRAST = 200
STRIP = ".,։?!՞՜"


def cut(source: Path, start_ms: int, end_ms: int, target: Path) -> bool:
    target.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-ss", f"{start_ms / 1000:.3f}", "-to", f"{end_ms / 1000:.3f}",
         "-i", str(source), "-ac", "1", "-ar", "16000", str(target)],
        capture_output=True, check=False,
    )
    return result.returncode == 0 and target.exists()


def words_of_interest(pack) -> dict[str, str]:
    """Слово -> contrast_id по минимальным парам пакета."""
    contrasts = pack.contrasts()
    wanted: dict[str, str] = {}
    for contrast in contrasts.all():
        for pair in contrasts.pairs(contrast.id):
            wanted.setdefault(pair.a, contrast.id)
            wanted.setdefault(pair.b, contrast.id)
    return wanted


def word_bounds(intervals, phones, word_idx: int) -> tuple[int, int] | None:
    spans = [
        interval for interval, phone in zip(intervals, phones, strict=False)
        if phone.word_idx == word_idx
    ]
    if not spans:
        return None
    return spans[0].t_start_ms, spans[-1].t_end_ms


def _wanted_now(contrast_id, word: str, record, per_contrast, per_speaker) -> bool:
    """Нужен ли ещё один клип этого слова: квоты по контрасту и по диктору."""
    if contrast_id is None:
        return False
    if per_contrast[contrast_id] >= TARGET_PER_CONTRAST:
        return False
    return per_speaker[(record.speaker, word)] < MAX_PER_SPEAKER


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Нарезка ABX-клипов из корпуса носителей")
    parser.add_argument("--clips", type=int, default=4000, help="сколько записей просмотреть")
    parser.add_argument("--aligner", choices=["ctc", "mfa"], default="ctc")
    parser.add_argument("--split", default="validated")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)
    setup_logging()

    config, pack = environment(args.config)
    from server.db import Store

    store = Store(config.data_dir).open()
    corpus = config.root / pack.manifest["corpora"]["common_voice"]
    records = read_common_voice(corpus, args.split, args.clips)
    wanted = words_of_interest(pack)
    if not wanted:
        die("в пакете нет минимальных пар — нарезать нечего")

    g2p = pack.g2p()
    recognizer = build_recognizer(config, pack, "interactive")
    aligner = (
        CtcForcedAligner(recognizer, g2p)
        if args.aligner == "ctc"
        else MfaTimeAligner(
            config("analysis.mfa_command", []),
            pack.model("mfa_acoustic"), pack.model("mfa_dictionary"),
            pack.xpf_map, int(config("analysis.mfa_timeout_s", 120)),
        )
    )

    out_dir = config.data_dir / "abx"
    per_speaker: dict[tuple[str, str], int] = defaultdict(int)
    per_contrast: dict[str, int] = defaultdict(int)
    saved = 0

    for record in records:
        if not any(word.strip(STRIP) in wanted for word in record.text.split()):
            continue
        intervals = aligner.align(record.path, record.text)
        if not intervals:
            continue
        phones = g2p.to_phones(record.text)
        for word_idx, token in enumerate(record.text.split()):
            word = token.strip(STRIP)
            contrast_id = wanted.get(word)
            if not _wanted_now(contrast_id, word, record, per_contrast, per_speaker):
                continue
            bounds = word_bounds(intervals, phones, word_idx)
            if bounds is None or not MIN_MS <= bounds[1] - bounds[0] <= MAX_MS:
                continue
            name = f"{contrast_id}-{word}-{saved:05d}.wav"
            if not cut(record.path, bounds[0], bounds[1], out_dir / name):
                continue
            store.execute(
                "INSERT OR REPLACE INTO abx_clips (file, word, contrast_id, speaker,"
                " duration_ms, source) VALUES (?,?,?,?,?,?)",
                (name, word, contrast_id, record.speaker, bounds[1] - bounds[0], "cv"),
            )
            per_speaker[(record.speaker, word)] += 1
            per_contrast[contrast_id] += 1
            saved += 1

    print(f"нарезано клипов: {saved} -> {out_dir}")
    for contrast_id, count in sorted(per_contrast.items(), key=lambda item: -item[1]):
        mark = "ok" if count >= TARGET_PER_CONTRAST else "мало"
        print(f"  {contrast_id}: {count} ({mark})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
