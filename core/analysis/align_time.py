"""TimeAligner: привязка фонем ко времени через MFA (F3.2, слайс 4).

MFA живёт в отдельном conda-окружении и вызывается внешним процессом (D-08);
обмен — файлами TextGrid. Падение выравнивателя не является исключением:
контракт возвращает None, а разбор продолжается без таймингов (F3.2-С3).
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from core.types import PhoneInterval

log = logging.getLogger(__name__)

_INTERVAL_BLOCK = re.compile(
    r"intervals\s*\[\d+\]:\s*xmin\s*=\s*([\d.]+)\s*xmax\s*=\s*([\d.]+)\s*text\s*=\s*\"([^\"]*)\"",
    re.S,
)
_TIER_NAME = re.compile(r'name\s*=\s*"([^"]*)"')
SILENCE_LABELS = {"", "sil", "sp", "spn", "<eps>"}


@dataclass(slots=True)
class TextGridTier:
    name: str
    intervals: list[tuple[float, float, str]]


def parse_textgrid(text: str) -> list[TextGridTier]:
    """Разбор TextGrid (длинный текстовый формат Praat/MFA)."""
    tiers: list[TextGridTier] = []
    chunks = text.split("item [")
    for chunk in chunks[1:]:
        name_match = _TIER_NAME.search(chunk)
        if not name_match:
            continue
        intervals = [
            (float(start), float(end), label.strip())
            for start, end, label in _INTERVAL_BLOCK.findall(chunk)
        ]
        tiers.append(TextGridTier(name_match.group(1), intervals))
    return tiers


def phone_tier(tiers: list[TextGridTier]) -> TextGridTier | None:
    """Ярус фонем: MFA называет его 'phones'; иначе берётся самый дробный."""
    named = next((t for t in tiers if t.name.lower().startswith("phone")), None)
    if named is not None:
        return named
    return max(tiers, key=lambda t: len(t.intervals), default=None)


class MfaTimeAligner:
    """Реализация протокола TimeAligner поверх внешнего процесса MFA."""

    def __init__(
        self,
        command: list[str],
        acoustic: str,
        dictionary: str,
        phone_map: dict[str, str | None],
        timeout_s: int = 120,
    ) -> None:
        self.command = list(command)
        self.acoustic = acoustic
        self.dictionary = dictionary
        self.phone_map = phone_map
        self.timeout_s = timeout_s

    @property
    def available(self) -> bool:
        return bool(self.command) and shutil.which(self.command[0]) is not None

    def align(self, wav: Path, text: str) -> list[PhoneInterval] | None:
        if not self.available:
            log.info("MFA не найден (%s): выравнивание по времени пропущено", self.command[:1])
            return None
        with tempfile.TemporaryDirectory(prefix="mfa-") as tmp:
            work = Path(tmp)
            grid = self._run(work, wav, text)
            if grid is None:
                return None
            return self._intervals(grid.read_text(encoding="utf-8"))

    def _run(self, work: Path, wav: Path, text: str) -> Path | None:
        local_wav = work / "utt.wav"
        shutil.copyfile(wav, local_wav)
        (work / "utt.lab").write_text(text, encoding="utf-8")
        output = work / "utt.TextGrid"
        argv = [
            *self.command, "align_one", "--clean", "--quiet", "--single_speaker",
            str(local_wav), str(work / "utt.lab"),
            self.dictionary, self.acoustic, str(output),
        ]
        try:
            result = subprocess.run(
                argv, capture_output=True, text=True, timeout=self.timeout_s, check=False
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            log.warning("MFA не запустился: %s", exc)
            return None
        if result.returncode != 0 or not output.exists():
            log.warning("MFA завершился с ошибкой: %s", result.stderr.strip()[:300])
            return None
        return output

    def _intervals(self, grid_text: str) -> list[PhoneInterval] | None:
        tier = phone_tier(parse_textgrid(grid_text))
        if tier is None:
            log.warning("в TextGrid нет яруса фонем")
            return None
        intervals = []
        for start, end, label in tier.intervals:
            if label.lower() in SILENCE_LABELS:
                continue
            phone = self.phone_map.get(label, label)
            if phone is None:
                continue
            intervals.append(PhoneInterval(phone, int(start * 1000), int(end * 1000)))
        return intervals or None


class CtcForcedAligner:
    """Онлайн-выравниватель по эмиссии собственного трека 2 (ОПТ-10).

    `mfa align_one` тратит 5–15 с на старт процесса на каждой записи —
    бюджет 10 с рвётся без участия нейросетей. Здесь выравнивание идёт
    в процессе, поверх уже посчитанной эмиссии CTC, в том же алфавите,
    что и вердикты (D-07), поэтому не требует ни романизации, ни таблиц
    соответствия — в отличие от torchaudio MMS_FA, чей словарь латинский.
    """

    def __init__(self, recognizer, g2p, frame_ms: int = 20) -> None:
        self._recognizer = recognizer
        self._g2p = g2p
        self.frame_ms = frame_ms

    @property
    def available(self) -> bool:
        return hasattr(self._recognizer, "emission") and hasattr(self._recognizer, "token_ids")

    def align(self, wav: Path, text: str) -> list[PhoneInterval] | None:
        if not self.available:
            return None
        try:
            import torch
            from torchaudio.functional import forced_align, merge_tokens
        except ImportError as exc:
            log.info("torchaudio недоступен (%s): онлайн-выравнивание пропущено", exc)
            return None
        phones = self._g2p.to_phones(text)
        ids = self._recognizer.token_ids([phone.ipa for phone in phones])
        pairs = [(phone, token) for phone, token in zip(phones, ids, strict=True) if token is not None]
        if not pairs:
            return None
        try:
            emission = torch.from_numpy(self._recognizer.emission(wav)).unsqueeze(0)
            targets = torch.tensor([[token for _, token in pairs]], dtype=torch.int32)
            aligned, scores = forced_align(emission, targets, blank=self._recognizer.blank_id)
            spans = merge_tokens(aligned[0], scores[0], blank=self._recognizer.blank_id)
        except Exception as exc:  # noqa: BLE001 — отказ выравнивания не роняет разбор
            log.warning("выравнивание по эмиссии не отработало: %s", exc)
            return None
        return self._intervals(spans, pairs, int(emission.size(1)))

    def _intervals(self, spans, pairs, total_frames: int) -> list[PhoneInterval] | None:
        """Отрезки токенов -> границы фонем; кадр CTC равен frame_ms.

        CTC «пикует»: токен занимает один-два кадра, а остальное отдаёт пустому
        символу. Для прослушивания фрагмента и замера VOT нужны реальные
        границы, поэтому соседние пики разделяются по середине промежутка.
        """
        if len(spans) != len(pairs):
            log.debug("выравнивание дало %d отрезков на %d фонем", len(spans), len(pairs))
        count = min(len(spans), len(pairs))
        if count == 0:
            return None
        intervals = []
        for index in range(count):
            span = spans[index]
            start = span.start if index == 0 else _midpoint(spans[index - 1].end, span.start)
            end = (
                total_frames if index == count - 1
                else _midpoint(span.end, spans[index + 1].start)
            )
            phone = pairs[index][0]
            intervals.append(
                PhoneInterval(
                    phone.ipa, int(start * self.frame_ms), int(max(end, start + 1) * self.frame_ms),
                    phone.word_idx,
                )
            )
        return intervals


def _midpoint(left: int, right: int) -> int:
    return (left + right) // 2 if right > left else right


class MmsFaTimeAligner:
    """torchaudio MMS_FA — резервный онлайн-выравниватель (ОПТ-10).

    Его словарь латинский, поэтому нелатинская письменность требует
    романизации (пакет `uroman`). Без неё выравниватель честно отдаёт None.
    """

    def __init__(self, romanizer=None) -> None:
        self._romanizer = romanizer

    def align(self, wav: Path, text: str) -> list[PhoneInterval] | None:
        try:
            import torch
            import torchaudio
            from torchaudio.pipelines import MMS_FA as bundle
        except ImportError as exc:
            log.info("torchaudio/MMS_FA недоступен: %s", exc)
            return None
        words = self._romanize(text)
        if words is None:
            return None
        try:
            waveform, rate = torchaudio.load(str(wav))
            if rate != bundle.sample_rate:
                waveform = torchaudio.functional.resample(waveform, rate, bundle.sample_rate)
            model = bundle.get_model()
            tokenizer = bundle.get_tokenizer()
            aligner = bundle.get_aligner()
            with torch.inference_mode():
                emission, _ = model(waveform)
                spans = aligner(emission[0], tokenizer(words))
        except Exception as exc:  # noqa: BLE001
            log.warning("MMS_FA не отработал: %s", exc)
            return None
        ratio = waveform.size(1) / emission.size(1) / bundle.sample_rate * 1000
        intervals = []
        for word_idx, word_spans in enumerate(spans):
            for span in word_spans:
                intervals.append(
                    PhoneInterval("", int(span.start * ratio), int(span.end * ratio), word_idx)
                )
        return intervals or None

    def _romanize(self, text: str) -> list[str] | None:
        if self._romanizer is None:
            try:
                import uroman  # noqa: PLC0415 — необязательная зависимость

                self._romanizer = uroman.Uroman()
            except ImportError:
                log.info("для MMS_FA нужна романизация: pip install uroman")
                return None
        return self._romanizer.romanize_string(text).lower().split()
