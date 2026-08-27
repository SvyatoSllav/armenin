"""PhoneRecognizer — трек 2: запись -> услышанные фонемы с постериорами (F3.2).

Алфавит распознавателя совпадает с алфавитом G2P (D-07), поэтому целевая
и услышанная цепочки сравниваются напрямую, без таблиц соответствия.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from core.analysis.audio import read_wav
from core.types import PhoneObservation

log = logging.getLogger(__name__)

FRAME_MS = 20
BLANK_TOKENS = ("<pad>", "<s>", "</s>", "<unk>", "|", "")


class ModelUnavailable(RuntimeError):
    """Модель распознавателя не установлена или не загружается."""


class RecognizerAlphabet:
    """Перевод алфавита распознавателя в инвентарь пакета и обратно."""

    def __init__(self, mapping: dict[str, str]) -> None:
        self._to_inventory = dict(mapping)
        self._to_tokens: dict[str, list[str]] = {}
        for token, phone in mapping.items():
            self._to_tokens.setdefault(phone, []).append(token)

    def phone(self, token: str) -> str:
        return self._to_inventory.get(token, token)

    def tokens_for(self, phone: str) -> list[str]:
        """Все токены распознавателя, означающие эту фонему (включая её саму)."""
        return [phone, *self._to_tokens.get(phone, ())]


@dataclass(slots=True)
class Segment:
    token_id: int
    frame_start: int
    frame_end: int


def _collapse_frames(ids: np.ndarray) -> list[Segment]:
    """Кадры CTC -> отрезки одинаковых токенов (свёртка повторов)."""
    segments: list[Segment] = []
    for frame, token_id in enumerate(ids):
        if segments and segments[-1].token_id == token_id:
            segments[-1].frame_end = frame + 1
            continue
        segments.append(Segment(int(token_id), frame, frame + 1))
    return segments


class Wav2Vec2PhoneRecognizer:
    """Реализация протокола PhoneRecognizer поверх CTC-модели фонем."""

    def __init__(
        self,
        model_id: str,
        alphabet: RecognizerAlphabet | None = None,
        quantization: str = "fp32",
    ) -> None:
        self.model_id = model_id
        self.alphabet = alphabet or RecognizerAlphabet({})
        self.quantization = quantization
        self._cache_key: tuple | None = None
        self._cache = None

    @cached_property
    def _bundle(self):
        try:
            import torch
            from transformers import AutoModelForCTC, AutoProcessor
        except ImportError as exc:
            raise ModelUnavailable(
                "не установлены torch/transformers — трек 2 недоступен; "
                "поставьте их или укажите analysis.phone_recognizer: none"
            ) from exc
        try:
            processor = AutoProcessor.from_pretrained(self.model_id)
            model = AutoModelForCTC.from_pretrained(self.model_id).eval()
        except Exception as exc:  # noqa: BLE001 — сеть, кэш, отсутствие весов
            raise ModelUnavailable(f"модель {self.model_id!r} не загружается: {exc}") from exc
        return torch, processor, apply_quantization(model, self.quantization)

    @cached_property
    def _vocab(self) -> dict[int, str]:
        _, processor, _ = self._bundle
        tokenizer = getattr(processor, "tokenizer", processor)
        return {index: token for token, index in tokenizer.get_vocab().items()}

    def transcribe(self, wav: Path) -> list[PhoneObservation]:
        return self._observations(self._probabilities(wav))

    def emission(self, wav: Path):
        """Логарифмические вероятности CTC для выравнивания по времени (ОПТ-10).

        Прямой проход по записи уже выполнен для вердиктов — здесь он
        переиспользуется, поэтому онлайн-выравнивание не стоит ничего.
        """
        import numpy as np

        probabilities = self._probabilities(wav)
        return np.log(np.maximum(probabilities, 1e-12))

    def token_ids(self, phones: list[str]) -> list[int | None]:
        """Символы инвентаря -> идентификаторы словаря модели."""
        by_token = {token: index for index, token in self._vocab.items()}
        ids: list[int | None] = []
        for phone in phones:
            candidates = [by_token[t] for t in self.alphabet.tokens_for(phone) if t in by_token]
            ids.append(candidates[0] if candidates else None)
        return ids

    @property
    def blank_id(self) -> int:
        by_token = {token: index for index, token in self._vocab.items()}
        return by_token.get("<pad>", 0)

    def _observations(self, probabilities: np.ndarray) -> list[PhoneObservation]:
        best_ids = probabilities.argmax(axis=-1)
        observations: list[PhoneObservation] = []
        for segment in _collapse_frames(best_ids):
            token = self._vocab.get(segment.token_id, "")
            if token in BLANK_TOKENS:
                continue
            window = probabilities[segment.frame_start : segment.frame_end]
            alternatives = self._alternatives(window)
            observations.append(
                PhoneObservation(
                    ipa=self.alphabet.phone(token),
                    confidence=float(window[:, segment.token_id].mean()),
                    second_best=self._second_best(window, segment.token_id),
                    frame_start=segment.frame_start,
                    frame_end=segment.frame_end,
                    alternatives=alternatives,
                )
            )
        return observations

    def _alternatives(self, window: np.ndarray, top_k: int = 8) -> dict[str, float]:
        """Постериоры лучших кандидатов на этом отрезке, в символах инвентаря."""
        averaged = window.mean(axis=0)
        best = np.argpartition(averaged, -top_k)[-top_k:]
        alternatives: dict[str, float] = {}
        for token_id in best:
            token = self._vocab.get(int(token_id), "")
            if token in BLANK_TOKENS:
                continue
            phone = self.alphabet.phone(token)
            alternatives[phone] = max(alternatives.get(phone, 0.0), float(averaged[token_id]))
        return alternatives

    def _second_best(self, window: np.ndarray, best_id: int) -> str | None:
        averaged = window.mean(axis=0).copy()
        averaged[best_id] = -1.0
        token = self._vocab.get(int(averaged.argmax()), "")
        return None if token in BLANK_TOKENS else self.alphabet.phone(token)

    def posteriors(self, wav: Path, phones: list[str]) -> dict[str, np.ndarray]:
        """Покадровые постериоры названных фонем — нужны правилам вердиктов.

        Фонема инвентаря может быть записана в словаре модели несколькими
        токенами; берётся максимум по ним.
        """
        probabilities = self._probabilities(wav)
        by_token = {token: index for index, token in self._vocab.items()}
        result = {}
        for phone in phones:
            columns = [by_token[t] for t in self.alphabet.tokens_for(phone) if t in by_token]
            if columns:
                result[phone] = probabilities[:, columns].max(axis=1)
        return result

    def _probabilities(self, wav: Path) -> np.ndarray:
        """Постериоры по кадрам. Результат последнего файла кэшируется:
        один прямой проход обслуживает и вердикты, и выравнивание по времени."""
        key = (str(wav), wav.stat().st_mtime_ns if wav.exists() else 0)
        if self._cache_key == key and self._cache is not None:
            return self._cache
        torch, processor, model = self._bundle
        samples, rate = read_wav(wav)
        inputs = processor(samples, sampling_rate=rate, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits[0]
        probabilities = torch.softmax(logits.float(), dim=-1).numpy()
        self._cache_key, self._cache = key, probabilities
        return probabilities


class AllosaurusPhoneRecognizer:
    """Запасной распознаватель (D-07): свой инвентарь -> маппинг через пакет."""

    def __init__(self, model: str, mapping: dict[str, str]) -> None:
        self.model = model
        self.mapping = mapping

    @cached_property
    def _recognizer(self):
        try:
            from allosaurus.app import read_recognizer
        except ImportError as exc:
            raise ModelUnavailable("allosaurus не установлен") from exc
        return read_recognizer(self.model)

    def transcribe(self, wav: Path) -> list[PhoneObservation]:
        raw = self._recognizer.recognize(str(wav), timestamp=True, lang_id="hye")
        observations = []
        for line in raw.strip().splitlines():
            start_s, duration_s, phone = line.split()
            mapped = self.mapping.get(phone, phone)
            frame_start = int(float(start_s) * 1000 / FRAME_MS)
            frame_end = frame_start + max(1, int(float(duration_s) * 1000 / FRAME_MS))
            observations.append(
                PhoneObservation(mapped, 1.0, None, frame_start, frame_end)
            )
        return observations


class NullPhoneRecognizer:
    """Заглушка: разбор произношения выключен конфигом."""

    def transcribe(self, wav: Path) -> list[PhoneObservation]:
        raise ModelUnavailable(
            "фонемный распознаватель отключён (analysis.phone_recognizer: none)"
        )


class EnsemblePhoneRecognizer:
    """ОПТ-3: две независимые модели; расхождение фонем означает `unsure`.

    Согласие даёт обычный вердикт по правилам F3.2, расхождение помечает
    наблюдение как неподтверждённое — правило D-13 в чистом виде.
    """

    def __init__(self, primary, secondary, aligner=None) -> None:
        self.primary = primary
        self.secondary = secondary
        self._aligner = aligner or _default_aligner()

    def transcribe(self, wav: Path) -> list[PhoneObservation]:
        primary = self.primary.transcribe(wav)
        try:
            secondary = self.secondary.transcribe(wav)
        except ModelUnavailable as exc:
            log.warning("вторая модель ансамбля недоступна (%s): работает одна", exc)
            return primary
        return self._merge(primary, secondary)

    def _merge(
        self, primary: list[PhoneObservation], secondary: list[PhoneObservation]
    ) -> list[PhoneObservation]:
        ops = self._aligner.align([o.ipa for o in primary], [o.ipa for o in secondary])
        agreed = {
            op.target_idx for op in ops if op.kind == "MATCH" and op.target_idx is not None
        }
        for index, observation in enumerate(primary):
            observation.agreed = index in agreed
        return primary

    def posteriors(self, wav: Path, phones: list[str]):
        return self.primary.posteriors(wav, phones)

    def emission(self, wav: Path):
        return self.primary.emission(wav)

    def token_ids(self, phones: list[str]) -> list[int | None]:
        return self.primary.token_ids(phones)

    @property
    def blank_id(self) -> int:
        return self.primary.blank_id


def _default_aligner():
    from core.analysis.align_seq import NeedlemanWunschAligner

    return NeedlemanWunschAligner()


def apply_quantization(model, mode: str):
    """ОПТ-2: квантизация трека 2. По умолчанию не применяется.

    Дизайн чувствителен не к PER, а к форме распределения постериоров — на них
    стоят пороги D-13 и правило разности ≥ 0.2. Поэтому режим включается
    только после замера через scripts/opt_gate.py, а лестница эскалации идёт
    от самого щадящего варианта (линейные слои энкодера) к полному int8.
    """
    if mode in ("fp32", "", None):
        return model
    try:
        import torch
        from torch import nn
    except ImportError:
        return model
    if mode == "fp16":
        return model.half()
    targets = {nn.Linear}
    if mode == "int8_encoder":
        encoder = getattr(model, "wav2vec2", model)
        torch.ao.quantization.quantize_dynamic(encoder, targets, dtype=torch.qint8, inplace=True)
        return model
    if mode == "int8":
        return torch.ao.quantization.quantize_dynamic(model, targets, dtype=torch.qint8)
    log.warning("неизвестный режим квантизации %r — остаётся fp32", mode)
    return model


def build_recognizer(config, pack, profile: str | None = None):
    """Собрать распознаватель по конфигу профиля (ОПТ-5).

    profile=None — общие настройки analysis.*; иначе поверх них накладывается
    analysis.profiles.<profile>.
    """
    settings = dict(config("analysis", {}))
    settings.pop("profiles", None)
    if profile:
        settings.update(config(f"analysis.profiles.{profile}", {}) or {})
    backend = settings.get("phone_recognizer", "wav2vec2")
    quantization = settings.get("quantization", "fp32")
    if backend == "none":
        return NullPhoneRecognizer()
    if backend == "allosaurus":
        return _allosaurus(config, pack)
    primary = _wav2vec2(config, pack, quantization)
    if backend == "ensemble":
        return EnsemblePhoneRecognizer(primary, _allosaurus(config, pack))
    return primary


def _wav2vec2(config, pack, quantization: str) -> Wav2Vec2PhoneRecognizer:
    model_id = pack.model("phone_recognizer_finetuned") or pack.model("phone_recognizer")
    return Wav2Vec2PhoneRecognizer(
        model_id or config("analysis.wav2vec2_model"),
        RecognizerAlphabet(pack.recognizer_map),
        quantization,
    )


def _allosaurus(config, pack) -> AllosaurusPhoneRecognizer:
    return AllosaurusPhoneRecognizer(config("analysis.allosaurus_model", "latest"), pack.xpf_map)
