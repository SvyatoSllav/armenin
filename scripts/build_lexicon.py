"""Частотный лексикон из списка EANC -> data/lexicon.sqlite (F5.2-С1).

Порядок изучения слов задаётся частотой в корпусе, а не ощущением автора:
первая тысяча лемм покрывает около 72% текста, вторая добавляет ещё ~8 (D-03).

Вход: TSV «лемма<TAB>частота» (частотный список Восточноармянского
национального корпуса), путь берётся из manifest.corpora.frequency_list.
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
from pathlib import Path

from scripts.common import die, environment, setup_logging

TOP_DEFAULT = 5000

SCHEMA = """
CREATE TABLE IF NOT EXISTS lexicon (
  lemma TEXT PRIMARY KEY,
  rank INTEGER NOT NULL,
  frequency REAL,
  ipa TEXT,
  translation TEXT
);
CREATE INDEX IF NOT EXISTS lexicon_rank ON lexicon (rank);
"""


def read_frequency_list(path: Path) -> list[tuple[str, float]]:
    if not path.exists():
        die(
            f"нет частотного списка {path}. Положите TSV «лемма<TAB>частота» "
            "по пути из manifest.corpora.frequency_list"
        )
    rows: list[tuple[str, float]] = []
    with open(path, encoding="utf-8", newline="") as fh:
        for record in csv.reader(fh, delimiter="\t"):
            if len(record) < 2 or not record[0].strip():
                continue
            try:
                rows.append((record[0].strip(), float(record[1])))
            except ValueError:
                continue
    return sorted(rows, key=lambda item: -item[1])


def load_stoplist(path: Path | None) -> set[str]:
    if path is None or not path.exists():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Построить лексикон из частотного списка")
    parser.add_argument("--top", type=int, default=TOP_DEFAULT)
    parser.add_argument("--stoplist", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)
    setup_logging()

    config, pack = environment(args.config)
    source = config.root / pack.manifest.get("corpora", {}).get("frequency_list", "")
    rows = read_frequency_list(source)
    stoplist = load_stoplist(args.stoplist)
    g2p = pack.g2p()

    target = config.data_dir / "lexicon.sqlite"
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target)
    conn.executescript(SCHEMA)
    conn.execute("DELETE FROM lexicon")

    rank = 0
    for lemma, frequency in rows:
        if lemma in stoplist or not any(ch.isalpha() for ch in lemma):
            continue
        phones = g2p.phones_only(lemma)
        if any(not pack.inventory.has(phone) for phone in phones):
            continue  # мусор и иноязычные вкрапления в список не попадают
        rank += 1
        conn.execute(
            "INSERT OR REPLACE INTO lexicon (lemma, rank, frequency, ipa) VALUES (?,?,?,?)",
            (lemma, rank, frequency, " ".join(phones)),
        )
        if rank >= args.top:
            break
    conn.commit()
    conn.close()
    print(f"лексикон построен: {rank} лемм -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
