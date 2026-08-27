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
    # Какой язык изучается, какие модели и голоса — не дело ядра:
    # эти значения приходят из config.default.yaml и config.yaml (F5.1-С2).
    "course": {"pack": "", "course": "", "l1": "", "new_cards_per_day": 15},
    "analysis": {
        "phone_recognizer": "wav2vec2",
        "wav2vec2_model": "",
        "allosaurus_model": "latest",
        "quantization": "fp32",
        # ОПТ-10: онлайн-путь выравнивания живёт в процессе; MFA остаётся
        # инструментом офлайн-скриптов (нарезка ABX, калибровка, эталонные VOT).
        "time_aligner": ["ctc_fa"],
        "mfa_command": ["conda", "run", "-n", "mfa", "mfa"],
        "mfa_acoustic": "",
        "mfa_dictionary": "",
        "mfa_timeout_s": 120,
        "budget_s": 10,
        "vot": True,
        # ОПТ-5: цена единичной ошибки на интерактивном пути на порядок выше,
        # чем в фоновой статистике, поэтому конфигурации разные.
        "profiles": {
            "interactive": {"phone_recognizer": "wav2vec2", "quantization": "fp32", "repeats": 1},
            "background": {"phone_recognizer": "wav2vec2", "quantization": "fp32", "repeats": 1},
        },
        # ОПТ-8: личный порог поверх популяционного, но не ниже него.
        "personal_thresholds": {"enabled": True, "min_verdicts": 150, "percentile": 5},
    },
    "asr": {
        "backend": "faster-whisper",
        "model": "",
        "compute_type": "int8",
        "language": "",
        # ОПТ-11: реплика с низкой уверенностью в конвейер не идёт.
        "min_avg_logprob": -1.0,
        # ОПТ-4: вторая, независимая расшифровка реплики.
        "cross_check": {
            "enabled": False,
            "base_url": "",
            "api_key_env": "",
            "model": "whisper-large-v3",
            "timeout_s": 20,
            "max_distance": 0.0,
        },
    },
    "tts": {
        "backend": "mms",
        "model": "",
        "cache_dir": "data/tts_cache",
        # ОПТ-6: фиксированный контент озвучивается один раз качественным
        # облачным голосом и хранится вечно; локальный TTS — только диалог.
        "premium": {
            "enabled": False,
            "provider": "",
            "base_url": "",
            "api_key_env": "",
            "voice": "",
            "model": "",
        },
    },
    "llm": {
        "base_url": "",
        "api_key_env": "",
        "model": "",
        "timeout_s": 10,
        "max_tokens": 300,
    },
    "dialogue": {"analysis": "full", "silence_ms": 800, "history_turns": 8},
    # ОПТ-0: базовая линия фиксируется один раз и хранится файлом; любая замена
    # компонента проверяется против неё скриптом scripts/opt_gate.py.
    "optimization": {
        "baseline": "data/baseline.json",
        "gate": {
            "max_fpr": 0.05,
            "min_sensitivity": 0.8,
            "min_agreement": 0.7,
            "max_phrase_latency_s": 10,
            "max_turn_latency_s": 3,
            "tolerance_pp": 0.01,
        },
    },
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
        return os.environ.get(self("llm.api_key_env", ""), "")


def _read(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_config(path: Path | None = None, root: Path = ROOT) -> Config:
    """Три слоя: умолчания ядра -> config.default.yaml (в git) -> config.yaml.

    Языковые значения живут только во втором и третьем слоях: в ядре их нет,
    иначе добавление второго языка потребовало бы правок кода (F5.1-С2).
    """
    if path is None:
        env = os.environ.get("CONFIG_PATH") or os.environ.get("APP_CONFIG")
        path = Path(env) if env else root / "config.yaml"
    data = _merge(DEFAULTS, _read(root / "config.default.yaml"))
    return Config(_merge(data, _read(Path(path))), root)
