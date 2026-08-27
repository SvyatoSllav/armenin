"""Пороги уверенности из распределений на речи носителей (F3.6-С1).

Размеченного корпуса ошибок не существует, поэтому граница «уже ошибка / ещё
норма» выводится из того, как выглядит уверенность распознавателя на речи
носителей: порог фонемы = 5-й перцентиль её распределения. Ложное замечание
дороже пропущенного (D-13), поэтому гейт этапа Ф3 — FPR < 5%.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from core.analysis.analyzer import build_analyzer
from core.types import AnalysisRequest, Mode, VerdictStatus
from scripts.common import environment, percentile, read_common_voice, setup_logging

DEFAULT_CLIPS = 2000
PERCENTILE = 5


def collect(analyzer, clips) -> tuple[dict[str, list[float]], dict[str, int]]:
    """Прогнать клипы носителей и собрать распределения уверенности."""
    confidences: dict[str, list[float]] = defaultdict(list)
    counters = {"clips": 0, "verdicts": 0, "false_positive": 0, "unsure": 0}
    for clip in clips:
        report = analyzer.analyze(AnalysisRequest(clip.path, clip.text, Mode.PHRASE))
        if report.quality != "ok":
            continue
        counters["clips"] += 1
        for verdict in report.verdicts:
            counters["verdicts"] += 1
            if verdict.status is VerdictStatus.UNSURE:
                counters["unsure"] += 1
                continue
            if verdict.status is VerdictStatus.CORRECT and verdict.confidence is not None:
                confidences[verdict.target].append(verdict.confidence)
            else:
                # носитель по определению не ошибается: это ложное замечание
                counters["false_positive"] += 1
    return confidences, counters


def build_thresholds(confidences: dict[str, list[float]], base) -> dict:
    return {
        phone: round(percentile(values, PERCENTILE), 4)
        for phone, values in confidences.items()
        if len(values) >= 20
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Калибровка порогов на носителях")
    parser.add_argument("--clips", type=int, default=DEFAULT_CLIPS)
    parser.add_argument("--split", default="validated")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="не записывать thresholds.json")
    args = parser.parse_args(argv)
    setup_logging()

    config, pack = environment(args.config)
    corpus = config.root / pack.manifest["corpora"]["common_voice"]
    clips = read_common_voice(corpus, args.split, args.clips)
    analyzer = build_analyzer(config, pack, "interactive")

    confidences, counters = collect(analyzer, clips)
    thresholds = build_thresholds(confidences, pack.thresholds())
    fpr = counters["false_positive"] / counters["verdicts"] if counters["verdicts"] else 0.0

    report = {
        "generated_by": "scripts/calibrate.py",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus": str(corpus),
        "clips": counters["clips"],
        "percentile": PERCENTILE,
        "default": pack.thresholds().default,
        "delta_substitution": pack.thresholds().delta_substitution,
        "per_phone": thresholds,
        "fpr": round(fpr, 4),
        "unsure_share": round(counters["unsure"] / max(1, counters["verdicts"]), 4),
    }
    print(json.dumps({k: v for k, v in report.items() if k != "per_phone"}, ensure_ascii=False, indent=2))
    print(f"порогов посчитано: {len(thresholds)}")
    print(f"FPR на носителях: {fpr:.1%} (гейт Ф3: < 5%)")

    if args.dry_run:
        return 0
    target = pack.root / pack.manifest["files"]["thresholds"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"записано: {target}")
    return 0 if fpr < 0.05 else 1


if __name__ == "__main__":
    raise SystemExit(main())
