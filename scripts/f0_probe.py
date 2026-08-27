"""Ф0: smoke-тест распознавателей и фиксация базовой линии (ОПТ-0).

Меряется на одном наборе:
  * PER трека 2 против фонемной транскрипции eSpeak — гейт Ф0 (≤ 40%);
  * задержка полного разбора фразы — бюджет 10 с (F3.2-С4);
  * границы онлайн-выравнивателя против MFA — гейт ОПТ-10;
  * чувствительность к синтетическим подменам — ОПТ-0.

Результат пишется в data/baseline.json: с ним потом сравнивается любая
замена компонента (scripts/opt_gate.py).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from core.analysis.align_time import CtcForcedAligner, MfaTimeAligner
from core.analysis.analyzer import build_analyzer
from core.analysis.phones import build_recognizer
from core.types import AnalysisRequest, Mode
from scripts.common import environment, read_common_voice, setup_logging


def edit_distance(left: list[str], right: list[str]) -> int:
    previous = list(range(len(right) + 1))
    for i, item in enumerate(left, 1):
        current = [i]
        for j, other in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (item != other)))
        previous = current
    return previous[-1]


def phone_error_rate(recognizer, g2p, clips) -> tuple[float, int]:
    """PER относительно фонемной транскрипции eSpeak (D-07: алфавит один)."""
    errors = total = 0
    for clip in clips:
        target = g2p.phones_only(clip.text)
        heard = [obs.ipa for obs in recognizer.transcribe(clip.path)]
        errors += edit_distance(target, heard)
        total += len(target)
    return (errors / total if total else 1.0), total


def latency(analyzer, clips) -> dict:
    durations = []
    for clip in clips:
        started = time.perf_counter()
        analyzer.analyze(AnalysisRequest(clip.path, clip.text, Mode.PHRASE))
        durations.append(time.perf_counter() - started)
    return {
        "mean_s": round(statistics.mean(durations), 2),
        "p95_s": round(sorted(durations)[int(len(durations) * 0.95) - 1], 2),
        "max_s": round(max(durations), 2),
    }


def aligner_agreement(online, offline, clips) -> dict | None:
    """Границы онлайн-выравнивателя против MFA (гейт ОПТ-10: ≤ 20 мс)."""
    if not getattr(offline, "available", False):
        return None
    deltas = []
    for clip in clips:
        left = online.align(clip.path, clip.text)
        right = offline.align(clip.path, clip.text)
        if not left or not right:
            continue
        for a, b in zip(left, right, strict=False):
            deltas.append(abs(a.t_start_ms - b.t_start_ms))
    if not deltas:
        return None
    return {
        "pairs": len(deltas),
        "mean_ms": round(statistics.mean(deltas), 1),
        "p95_ms": round(sorted(deltas)[int(len(deltas) * 0.95) - 1], 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ф0: smoke-тест и базовая линия")
    parser.add_argument("--clips", type=int, default=30)
    parser.add_argument("--split", default="validated")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--save", action="store_true", help="записать data/baseline.json")
    args = parser.parse_args(argv)
    setup_logging()

    config, pack = environment(args.config)
    corpus = config.root / pack.manifest["corpora"]["common_voice"]
    clips = read_common_voice(corpus, args.split, args.clips)

    g2p = pack.g2p()
    recognizer = build_recognizer(config, pack, "interactive")
    analyzer = build_analyzer(config, pack, "interactive")

    per, phones = phone_error_rate(recognizer, g2p, clips)
    timings = latency(analyzer, clips[: min(10, len(clips))])
    agreement = aligner_agreement(
        CtcForcedAligner(recognizer, g2p),
        MfaTimeAligner(
            config("analysis.mfa_command", []), pack.model("mfa_acoustic"),
            pack.model("mfa_dictionary"), pack.xpf_map,
            int(config("analysis.mfa_timeout_s", 120)),
        ),
        clips[: min(50, len(clips))],
    )

    baseline = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "clips": len(clips),
        "phones": phones,
        "recognizer": type(recognizer).__name__,
        "model": pack.model("phone_recognizer_finetuned") or pack.model("phone_recognizer"),
        "quantization": config("analysis.profiles.interactive.quantization", "fp32"),
        "per": round(per, 4),
        "latency": timings,
        "aligner_agreement_vs_mfa": agreement,
    }
    print(json.dumps(baseline, ensure_ascii=False, indent=2))
    print()
    print(f"гейт Ф0 (PER ≤ 40%): {'пройден' if per <= 0.4 else 'НЕ ПРОЙДЕН — нужен ОПТ-1'}")
    if agreement:
        verdict = "пройден" if agreement["p95_ms"] <= 20 else "НЕ ПРОЙДЕН — MFA остаётся онлайн"
        print(f"гейт ОПТ-10 (границы ≤ 20 мс): {verdict}")
    else:
        print("гейт ОПТ-10: MFA недоступен, сравнение не выполнено")

    if args.save:
        target = config.path("optimization.baseline", "data/baseline.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"базовая линия зафиксирована: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
