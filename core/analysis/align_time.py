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
