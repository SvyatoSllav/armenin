"""Эталонные зоны VOT по речи носителей (F3.6-С3).

По каждому смычному собираются перцентили p5/p50/p95, из них строятся границы
трёх зон шкалы: звонкий / без придыхания / с придыханием. Без этого файла
шкала VOT в интерфейсе не показывается — выдумывать зоны нельзя.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from core.analysis.analyzer import build_analyzer
from core.analysis.vot import VotMeterImpl
from core.types import AnalysisRequest, Mode, PhoneInterval
from scripts.common import environment, percentile, read_common_voice, setup_logging

DEFAULT_CLIPS = 500
MIN_SAMPLES = 15


def measure(analyzer, meter, clips) -> dict[str, list[float]]:
    values: dict[str, list[float]] = defaultdict(list)
    for clip in clips:
        report = analyzer.analyze(AnalysisRequest(clip.path, clip.text, Mode.PHRASE))
        if report.alignment != "ok":
            continue
        for verdict in report.verdicts:
            if verdict.t_start_ms is None or verdict.vot_ms is None:
                continue
            values[verdict.target].append(verdict.vot_ms)
    return values


def zones(samples: dict[str, list[float]], contrasts) -> dict:
    """Границы зон: середины между медианами соседних рядов одного места."""
    result = {}
    for phone, values in samples.items():
        if len(values) < MIN_SAMPLES:
            continue
        p5, p50, p95 = (percentile(values, point) for point in (5, 50, 95))
        contrast = contrasts.for_phone(phone)
        neighbours = contrast.confused_with if contrast else []
        medians = {
            other: percentile(samples[other], 50)
            for other in neighbours
            if len(samples.get(other, [])) >= MIN_SAMPLES
        }
        result[phone] = {
            "p5": round(p5, 1), "p50": round(p50, 1), "p95": round(p95, 1),
            "samples": len(values),
            "zones": _bounds(p50, medians),
        }
    return result


def _bounds(median: float, neighbours: dict[str, float]) -> dict:
    others = sorted(neighbours.values())
    lower = [value for value in others if value < median]
    upper = [value for value in others if value > median]
    voiced_max = (median + lower[-1]) / 2 if lower else min(0.0, median - 20)
    aspirated_min = (median + upper[0]) / 2 if upper else median + 20
    plain_max = aspirated_min - 1
    return {
        "voiced_max": round(voiced_max, 1),
        "plain_max": round(plain_max, 1),
        "aspirated_min": round(aspirated_min, 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Эталонные VOT по носителям")
    parser.add_argument("--clips", type=int, default=DEFAULT_CLIPS)
    parser.add_argument("--split", default="validated")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)
    setup_logging()

    config, pack = environment(args.config)
    corpus = config.root / pack.manifest["corpora"]["common_voice"]
    clips = read_common_voice(corpus, args.split, args.clips)
    analyzer = build_analyzer(config, pack, "interactive")

    samples = measure(analyzer, VotMeterImpl(), clips)
    payload = {
        "generated_by": "scripts/measure_native_vot.py",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus": str(corpus),
        "phones": zones(samples, pack.contrasts()),
    }
    target = pack.root / pack.manifest["files"]["native_vot"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"зоны VOT посчитаны для {len(payload['phones'])} фонем -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
