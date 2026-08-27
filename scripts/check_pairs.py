"""Тест различимости минимальных пар (ОПТ-7).

Аудио каждой пары прогоняется через собственный конвейер: вердикт должен
соответствовать целевым фонемам обоих слов. Пара, которую не различает
собственная система, тренирует ученика неверно и выводится из набора.

Синтез для пар запрещён: проверяются только записи носителей.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from core.analysis.analyzer import build_analyzer
from core.types import AnalysisRequest, Mode, VerdictStatus
from scripts.common import environment, setup_logging


def clip_for(store, word: str) -> str | None:
    row = store.one("SELECT file FROM abx_clips WHERE word = ? LIMIT 1", (word,))
    return row["file"] if row else None


def check_word(analyzer, wav: Path, word: str) -> bool:
    """Слово считается различимым, если в нём нет подмен по целевым фонемам."""
    report = analyzer.analyze(AnalysisRequest(wav, word, Mode.PHRASE))
    if str(report.quality) != "ok":
        return False
    return not any(v.status is VerdictStatus.SUBSTITUTED for v in report.verdicts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Проверка минимальных пар на различимость")
    parser.add_argument("--prune", action="store_true", help="переписать CSV без провалившихся пар")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)
    setup_logging()

    config, pack = environment(args.config)
    from server.db import Store

    store = Store(config.data_dir)
    store.conn
    analyzer = build_analyzer(config, pack, "interactive")

    path = pack.root / pack.manifest["files"]["minimal_pairs"].format(l1=pack.l1)
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
        fields = list(rows[0].keys()) if rows else []

    kept, dropped, skipped = [], [], []
    for row in rows:
        clips = [clip_for(store, row["a"]), clip_for(store, row["b"])]
        if any(clip is None for clip in clips):
            skipped.append(row)
            kept.append(row)
            continue
        ok = all(
            check_word(analyzer, config.data_dir / "abx" / clip, word)
            for clip, word in zip(clips, (row["a"], row["b"]), strict=True)
        )
        (kept if ok else dropped).append(row)

    print(f"пар всего: {len(rows)} | прошли: {len(kept) - len(skipped)} | "
          f"выведены: {len(dropped)} | без записей носителей: {len(skipped)}")
    for row in dropped:
        print(f"  выведена: {row['contrast_id']} {row['a']} / {row['b']}")
    if skipped:
        print("Пары без клипов носителей не проверены и в тренажёр не попадут (ОПТ-7):")
        for row in skipped[:10]:
            print(f"  {row['contrast_id']} {row['a']} / {row['b']}")

    if args.prune and dropped:
        with open(path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(kept)
        print(f"файл переписан: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
