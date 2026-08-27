"""Гейт ОПТ-0: замена компонента принимается только по четырём метрикам.

    FPR на носителях          < 5%   и не вырос относительно базы
    Чувствительность к подменам > 80% и не упала
    Согласие живого носителя   > 70%  и не снизилось
    Задержки                   ≤ 10 с / ≤ 3 с

Нарушение любого условия — откат замены. Скрипт меряет то, для чего есть
данные, и честно сообщает, что померить не удалось: недостающий замер
не считается пройденным.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from core.analysis.analyzer import build_analyzer
from core.config import load_config
from core.pack import load_pack
from core.types import AnalysisRequest, Mode, VerdictStatus
from scripts.common import read_common_voice, setup_logging


@dataclass
class Metric:
    name: str
    value: float | None
    threshold: float
    higher_is_better: bool
    baseline: float | None = None
    tolerance: float = 0.01
    note: str = ""

    @property
    def measured(self) -> bool:
        return self.value is not None

    @property
    def absolute_ok(self) -> bool:
        if self.value is None:
            return False
        return self.value >= self.threshold if self.higher_is_better else self.value <= self.threshold

    @property
    def relative_ok(self) -> bool:
        if self.value is None:
            return False
        if self.baseline is None:
            return True
        if self.higher_is_better:
            return self.value >= self.baseline - self.tolerance
        return self.value <= self.baseline + self.tolerance

    @property
    def passed(self) -> bool:
        return self.absolute_ok and self.relative_ok

    def render(self) -> str:
        if not self.measured:
            return f"  {self.name}: НЕ ИЗМЕРЕНО — {self.note}"
        base = "" if self.baseline is None else f" | база {self.baseline:.3f}"
        mark = "ok" if self.passed else "ПРОВАЛ"
        return f"  {self.name}: {self.value:.3f} (порог {self.threshold}){base} — {mark}"


@dataclass
class GateResult:
    metrics: list[Metric] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(metric.passed for metric in self.metrics)


def measure_fpr(analyzer, corpus: Path, split: str, limit: int) -> float | None:
    """Ложные замечания на речи носителей: носитель по определению не ошибается."""
    if not (corpus / f"{split}.tsv").exists():
        return None
    clips = read_common_voice(corpus, split, limit)
    wrong = seen = 0
    for clip in clips:
        report = analyzer.analyze(AnalysisRequest(clip.path, clip.text, Mode.PHRASE))
        if str(report.quality) != "ok":
            continue
        seen += report.seen
        wrong += report.wrong
    return wrong / seen if seen else None


def measure_sensitivity(analyzer, manifest: Path) -> tuple[float | None, float | None]:
    """Доля пойманных подмен и доля ложных замечаний на правильной синтетике."""
    if not manifest.exists():
        return None, None
    caught = total = false_alarm = clean = 0
    with open(manifest, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            word_phones_target = row["target"]
            wrong_report = analyzer.analyze(
                AnalysisRequest(Path(row["wrong_wav"]), row["word"], Mode.PHRASE)
            )
            total += 1
            if any(
                v.target == word_phones_target and v.status is VerdictStatus.SUBSTITUTED
                for v in wrong_report.verdicts
            ):
                caught += 1
            clean_report = analyzer.analyze(
                AnalysisRequest(Path(row["correct_wav"]), row["word"], Mode.PHRASE)
            )
            clean += 1
            if any(
                v.target == word_phones_target and v.status is VerdictStatus.SUBSTITUTED
                for v in clean_report.verdicts
            ):
                false_alarm += 1
    if not total:
        return None, None
    return caught / total, (false_alarm / clean if clean else None)


def measure_agreement(store) -> float | None:
    """Согласие носителя: доля вердиктов без пометки disagree (F3.5-С3)."""
    row = store.one(
        "SELECT COUNT(*) AS total, SUM(feedback = 'agree') AS agreed"
        " FROM verdicts WHERE feedback IS NOT NULL"
    )
    if not row or not row["total"]:
        return None
    return (row["agreed"] or 0) / row["total"]


def measure_latency(analyzer, corpus: Path, split: str, limit: int) -> float | None:
    if not (corpus / f"{split}.tsv").exists():
        return None
    clips = read_common_voice(corpus, split, limit)
    durations = []
    for clip in clips:
        started = time.perf_counter()
        analyzer.analyze(AnalysisRequest(clip.path, clip.text, Mode.PHRASE))
        durations.append(time.perf_counter() - started)
    return statistics.mean(durations) if durations else None


def build_gate(config, pack, store, baseline: dict, limit: int) -> GateResult:
    gate = config("optimization.gate", {})
    tolerance = float(gate.get("tolerance_pp", 0.01))
    analyzer = build_analyzer(config, pack, "interactive")
    corpus = config.root / pack.manifest["corpora"]["common_voice"]

    fpr = measure_fpr(analyzer, corpus, "validated", limit)
    sensitivity, synthetic_fpr = measure_sensitivity(
        analyzer, config.data_dir / "synthetic" / "manifest.csv"
    )
    agreement = measure_agreement(store)
    phrase_latency = measure_latency(analyzer, corpus, "validated", min(10, limit))

    result = GateResult(
        [
            Metric("FPR на носителях", fpr, float(gate.get("max_fpr", 0.05)), False,
                   baseline.get("fpr"), tolerance,
                   "нет корпуса Common Voice в data/corpora"),
            Metric("Чувствительность к подменам", sensitivity,
                   float(gate.get("min_sensitivity", 0.8)), True,
                   baseline.get("sensitivity"), tolerance,
                   "нет синтетики: запустите scripts/make_synthetic.py"),
            Metric("Согласие носителя", agreement, float(gate.get("min_agreement", 0.7)), True,
                   baseline.get("agreement"), tolerance,
                   "нет размеченных вердиктов (agree/disagree)"),
            Metric("Задержка разбора, с", phrase_latency,
                   float(gate.get("max_phrase_latency_s", 10)), False,
                   (baseline.get("latency") or {}).get("mean_s"), 0.0,
                   "нет корпуса для замера"),
        ]
    )
    if synthetic_fpr is not None:
        result.metrics.append(
            Metric("Ложные замечания на правильной синтетике", synthetic_fpr, 0.05, False,
                   baseline.get("synthetic_fpr"), tolerance)
        )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Гейт ОПТ-0 для замены компонента")
    parser.add_argument("--config", type=Path, default=None, help="конфигурация кандидата")
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--save-baseline", action="store_true")
    args = parser.parse_args(argv)
    setup_logging()

    config = load_config(args.config)
    pack = load_pack(config.pack_dir, config("course.l1"), config.data_dir)
    from server.db import Store

    store = Store(config.data_dir)
    store.conn

    baseline_path = args.baseline or config.path("optimization.baseline", "data/baseline.json")
    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}
    if not baseline:
        print("базовая линия не найдена — сравнение только с абсолютными порогами")

    result = build_gate(config, pack, store, baseline, args.limit)
    print("\nГейт ОПТ-0:")
    for metric in result.metrics:
        print(metric.render())

    unmeasured = [m.name for m in result.metrics if not m.measured]
    if unmeasured:
        print("\nНе измерено (гейт не пройден):", ", ".join(unmeasured))
    print("\nИТОГ:", "принять замену" if result.passed else "ОТКАТ")

    if args.save_baseline and result.passed:
        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            **{m.name: m.value for m in result.metrics},
        }
        baseline_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"базовая линия обновлена: {baseline_path}")
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
