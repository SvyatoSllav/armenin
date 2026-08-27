"""Конфигурация приложения: config.yaml поверх встроенных умолчаний."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent

DEFAULTS: dict[str, Any] = {
    "app": {"host": "127.0.0.1", "port": 8017, "data_dir": "data", "keep_recordings": False},
    "course": {
        "pack": "hy-east",
        "course": "hy-east.ru",
        "l1": "ru",
        "new_cards_per_day": 15,
    },
    "analysis": {
        "phone_recognizer": "wav2vec2",
        "wav2vec2_model": "facebook/wav2vec2-lv-60-espeak-cv-ft",
        "allosaurus_model": "latest",
        "time_aligner": ["mfa"],
        "mfa_command": ["conda", "run", "-n", "mfa", "mfa"],
        "mfa_acoustic": "armenian_cv",
        "mfa_dictionary": "armenian_cv",
        "mfa_timeout_s": 120,
        "budget_s": 10,
        "vot": True,
    },
    "asr": {
        "backend": "faster-whisper",
        "model": "Chillarmo/whisper-small-hy-AM-ct2",
        "compute_type": "int8",
        "language": "hy",
    },
    "tts": {"backend": "mms", "model": "facebook/mms-tts-hye", "cache_dir": "data/tts_cache"},
    "llm": {
        "base_url": "",
        "api_key_env": "HAYEREN_LLM_KEY",
        "model": "",
        "timeout_s": 10,
        "max_tokens": 300,
    },
    "dialogue": {"analysis": "full", "silence_ms": 800, "history_turns": 8},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (over or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


class Config:
    def __init__(self, data: dict[str, Any], root: Path = ROOT) -> None:
        self.data = data
        self.root = root

    # доступ вида cfg("analysis.budget_s")
    def __call__(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def path(self, dotted: str, default: str = "") -> Path:
        value = self(dotted, default)
        p = Path(value)
        return p if p.is_absolute() else self.root / p

    @property
    def data_dir(self) -> Path:
        return self.path("app.data_dir", "data")

    @property
    def pack_dir(self) -> Path:
        return self.root / "packs" / self("course.pack")

    @property
    def content_dir(self) -> Path:
        return self.root / "content"

    @property
    def course_dir(self) -> Path:
        return self.content_dir / self("course.course")

    @property
    def llm_api_key(self) -> str:
        return os.environ.get(self("llm.api_key_env", "HAYEREN_LLM_KEY"), "")


def load_config(path: Path | None = None, root: Path = ROOT) -> Config:
    if path is None:
        env = os.environ.get("HAYEREN_CONFIG")
        path = Path(env) if env else root / "config.yaml"
    data = DEFAULTS
    if path and Path(path).exists():
        with open(path, encoding="utf-8") as fh:
            data = _merge(DEFAULTS, yaml.safe_load(fh) or {})
    return Config(data, root)
