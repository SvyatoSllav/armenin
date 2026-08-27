"""Синтез речи: локальный для диалога, премиальный для фиксированного контента.

ОПТ-6: словарь, фразы и примеры заметок озвучиваются один раз качественным
облачным голосом и хранятся файлами вечно — это разовые деньги за постоянное
качество. Локальный mms-tts остаётся для реплик собеседника, где голос
одноразовый.

ОПТ-7: минимальные пары и эталоны контрастов синтезом не озвучиваются вообще —
только записи носителей. Синтез, который сам не воспроизводит контраст
надёжно, учит неверному.
"""

from __future__ import annotations

import hashlib
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

# Источники аудио в порядке приоритета (F5.2-С3 + ОПТ-6).
SOURCE_NATIVE = "native"
SOURCE_PREMIUM = "premium_tts"
SOURCE_LOCAL = "tts"


class TtsUnavailable(RuntimeError):
    """Ни один синтезатор не отработал."""


def cache_name(text: str, prefix: str = "a") -> str:
    return f"{prefix}-{hashlib.md5(text.encode('utf-8')).hexdigest()[:10]}.wav"


@dataclass(slots=True)
class Synthesis:
    path: Path
    source: str


class LocalTts:
    """mms-tts (VITS) с запасным путём espeak-ng."""

    def __init__(self, backend: str, model_id: str, cache_dir: Path, voice: str) -> None:
        self.backend = backend
        self.model_id = model_id
        self.cache_dir = cache_dir
        self.voice = voice

    def synth(self, text: str, out_path: Path) -> Path | None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if self.backend == "none":
            return None
        if self.backend == "mms" and self._synth_mms(text, out_path):
            return out_path
        return self._synth_espeak(text, out_path)

    def _synth_mms(self, text: str, out_path: Path) -> bool:
        try:
            import numpy as np
            import soundfile as sf
            import torch
            from transformers import AutoTokenizer, VitsModel

            tokenizer = AutoTokenizer.from_pretrained(self.model_id, cache_dir=self.cache_dir)
            model = VitsModel.from_pretrained(self.model_id, cache_dir=self.cache_dir)
            inputs = tokenizer(text, return_tensors="pt")
            with torch.no_grad():
                waveform = model(**inputs).waveform[0].numpy()
            sf.write(str(out_path), np.asarray(waveform), model.config.sampling_rate)
            return True
        except Exception as exc:  # noqa: BLE001 — синтез не критичен
            log.info("mms-tts недоступен (%s): используется espeak-ng", exc)
            return False

    def _synth_espeak(self, text: str, out_path: Path) -> Path | None:
        result = subprocess.run(
            ["espeak-ng", "-v", self.voice, "-s", "130", "-w", str(out_path), text],
            capture_output=True, check=False,
        )
        if result.returncode != 0:
            log.warning("espeak-ng не синтезировал: %s", result.stderr[:200])
            return None
        return out_path


class PremiumTts:
    """Облачный голос для фиксированного контента (ОПТ-6).

    Поддерживаются OpenAI-совместимый `/audio/speech` и ElevenLabs.
    Результат кладётся в каталог контента и живёт вечно — повторный синтез
    того же текста денег не стоит.
    """

    def __init__(self, provider: str, base_url: str, api_key: str, voice: str,
                 model: str, timeout_s: float = 60) -> None:
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.voice = voice
        self.model = model
        self.timeout_s = timeout_s

    @property
    def configured(self) -> bool:
        return bool(self.provider and self.api_key and self.base_url)

    def synth(self, text: str, out_path: Path) -> Path | None:
        if not self.configured:
            return None
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            audio = self._request(text)
        except Exception as exc:  # noqa: BLE001 — облако не обязано быть доступным
            log.warning("премиальный TTS не отработал (%s)", exc)
            return None
        raw = out_path.with_suffix(".raw")
        raw.write_bytes(audio)
        converted = _to_wav(raw, out_path)
        raw.unlink(missing_ok=True)
        return converted

    def _request(self, text: str) -> bytes:
        if self.provider == "elevenlabs":
            response = httpx.post(
                f"{self.base_url}/text-to-speech/{self.voice}",
                json={"text": text, "model_id": self.model or "eleven_multilingual_v2"},
                headers={"xi-api-key": self.api_key},
                timeout=self.timeout_s,
            )
        else:
            response = httpx.post(
                f"{self.base_url}/audio/speech",
                json={"model": self.model, "voice": self.voice, "input": text,
                      "response_format": "wav"},
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=self.timeout_s,
            )
        response.raise_for_status()
        return response.content


def _to_wav(source: Path, target: Path) -> Path | None:
    result = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(source),
         "-ac", "1", "-ar", "16000", str(target)],
        capture_output=True, check=False,
    )
    return target if result.returncode == 0 and target.exists() else None


class ContentVoice:
    """Озвучка фиксированного контента по приоритету источников (F5.2-С3, ОПТ-6).

    Клип носителя > премиальный облачный TTS > локальный TTS.
    Для минимальных пар и эталонов контрастов синтез запрещён (ОПТ-7):
    там допускается только источник `native`.
    """

    def __init__(self, native_lookup, premium: PremiumTts, local: LocalTts,
                 out_dir: Path) -> None:
        self._native = native_lookup
        self._premium = premium
        self._local = local
        self.out_dir = out_dir

    def voice_for(self, text: str, natives_only: bool = False) -> Synthesis | None:
        native = self._native(text) if self._native else None
        if native is not None:
            return Synthesis(native, SOURCE_NATIVE)
        if natives_only:
            log.info("для %r нет записи носителя, синтез запрещён (ОПТ-7)", text)
            return None
        target = self.out_dir / cache_name(text)
        if target.exists():
            return Synthesis(target, SOURCE_PREMIUM if self._premium.configured else SOURCE_LOCAL)
        premium = self._premium.synth(text, target)
        if premium is not None:
            return Synthesis(premium, SOURCE_PREMIUM)
        local = self._local.synth(text, target)
        return Synthesis(local, SOURCE_LOCAL) if local is not None else None
