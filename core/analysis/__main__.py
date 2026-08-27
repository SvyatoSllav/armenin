"""CLI конвейера: `python -m core.analysis запись.wav "целевой текст"`.

Гейт этапа Ф3 требует, чтобы конвейер работал как самостоятельный инструмент
до появления экрана «Фраза». Вывод — тот же JSON, что отдаёт POST /api/attempts.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from core.analysis.analyzer import build_analyzer
from core.config import load_config
from core.pack import load_pack
from core.types import AnalysisRequest, Mode


def report_to_dict(report, pack) -> dict:
    contrasts = pack.contrasts()
    return {
        "quality": str(report.quality),
        "quality_reason": report.quality_reason,
        "alignment": report.alignment,
        "target_text": report.target_text,
        "duration_ms": report.duration_ms,
        "target_ipa": [phone.ipa for phone in report.target_phones],
        "heard_ipa": [obs.ipa for obs in report.heard],
        "words": [
            {"text": w.text, "char_start": w.char_start, "char_end": w.char_end,
             "has_error": w.has_error}
            for w in report.words
        ],
        "verdicts": [
            {
                "idx": v.idx, "target": v.target, "heard": v.heard, "status": str(v.status),
                "confidence": round(v.confidence, 3) if v.confidence is not None else None,
                "t_start_ms": v.t_start_ms, "t_end_ms": v.t_end_ms,
                "char_start": v.char_start, "char_end": v.char_end, "word_idx": v.word_idx,
                "contrast_id": v.contrast_id, "vot_ms": v.vot_ms,
                "instruction": (
                    contrasts.by_id(v.contrast_id).instruction if v.contrast_id else None
                ),
            }
            for v in report.verdicts
        ],
        "summary": {
            "seen": report.seen, "wrong": report.wrong, "unsure": report.unsure,
            "ok_share": round(report.ok_share, 3),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Пофонемный разбор одной записи")
    parser.add_argument("wav", type=Path, help="запись (любой формат, читаемый ffmpeg)")
    parser.add_argument("text", help="целевой текст на изучаемом языке")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    config = load_config(args.config)
    pack = load_pack(config.pack_dir, config("course.l1"), config.data_dir)
    analyzer = build_analyzer(config, pack)
    report = analyzer.analyze(AnalysisRequest(args.wav, args.text, Mode.PHRASE))
    json.dump(report_to_dict(report, pack), sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
