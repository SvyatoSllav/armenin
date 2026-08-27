"""G2P: целевой текст -> цепочка фонем со спанами букв (F3.2, слайс 1).

Фонемы даёт eSpeak (его алфавит совпадает с алфавитом трека 2, D-07);
спаны букв даёт таблица правил пакета. Две цепочки сшиваются выравниванием,
расхождение пишется в лог — как требует «правило посимвольного маппинга» (L4d).
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache

from core.analysis.align_seq import NeedlemanWunschAligner
from core.types import TargetPhone

log = logging.getLogger(__name__)

STRESS_MARKS = "ˈˌ'"


class G2PUnavailable(RuntimeError):
    """Бэкенд G2P не установлен — язык не может быть обработан."""


@dataclass(slots=True)
class Word:
    text: str
    char_start: int
    char_end: int
    index: int


@dataclass(slots=True)
class RulePhone:
    ipa: str
    char_start: int
    char_end: int


def split_words(text: str, ignore: str) -> list[Word]:
    """Слова с абсолютными позициями в исходной строке."""
    words: list[Word] = []
    start: int | None = None
    for position, char in enumerate(text):
        if char in ignore:
            if start is not None:
                words.append(Word(text[start:position], start, position, len(words)))
                start = None
            continue
        if start is None:
            start = position
    if start is not None:
        words.append(Word(text[start:], start, len(text), len(words)))
    return words


class EspeakBackend:
    """Обёртка над espeak-ng: слово -> строка IPA. Ленивая и кэширующая."""

    def __init__(self, voice: str, with_stress: bool) -> None:
        self.voice = voice
        self.with_stress = with_stress
        self._phonemizer = self._load_phonemizer()
        if self._phonemizer is None and shutil.which("espeak-ng") is None:
            raise G2PUnavailable(
                "не найден ни phonemizer, ни исполняемый espeak-ng — установите espeak-ng"
            )

    def _load_phonemizer(self):
        try:
            from phonemizer.backend import EspeakBackend as PhonemizerEspeak

            return PhonemizerEspeak(self.voice, with_stress=self.with_stress)
        except Exception as exc:  # noqa: BLE001 — падаем на CLI, это штатный путь
            log.info("phonemizer недоступен (%s), используется espeak-ng CLI", exc)
            return None

    def phonemize(self, words: list[str]) -> list[str]:
        if not words:
            return []
        if self._phonemizer is not None:
            return [line.strip() for line in self._phonemizer.phonemize(words, strip=True)]
        return [self._phonemize_cli(word) for word in words]

    def _phonemize_cli(self, word: str) -> str:
        result = subprocess.run(
            ["espeak-ng", "-v", self.voice, "-q", "--ipa"],
            input=word, capture_output=True, text=True, check=False, timeout=20,
        )
        if result.returncode != 0:
            raise G2PUnavailable(f"espeak-ng вернул {result.returncode}: {result.stderr.strip()}")
        return result.stdout.strip()


class EspeakG2P:
    """Реализация протокола G2P поверх данных пакета."""

    def __init__(self, pack) -> None:
        self._pack = pack
        settings = pack.manifest.get("g2p", {})
        self._strip_stress = bool(settings.get("strip_stress", True))
        self._trusted = set(settings.get("trust_rules", ()))
        self._backend = EspeakBackend(settings.get("voice", ""), bool(settings.get("with_stress", True)))
        self._aligner = NeedlemanWunschAligner()

    def to_phones(self, text: str) -> list[TargetPhone]:
        words = split_words(text, self._pack.rules.ignore)
        spoken = self._backend.phonemize([word.text for word in words])
        phones: list[TargetPhone] = []
        for word, ipa in zip(words, spoken, strict=True):
            phones.extend(self._word_phones(word, ipa))
        return phones

    def phones_only(self, text: str) -> list[str]:
        return [phone.ipa for phone in self.to_phones(text)]

    def _word_phones(self, word: Word, ipa: str) -> list[TargetPhone]:
        spoken = self._tokenize(ipa)
        by_rules = self._rule_phones(word)
        spans = self._transfer_spans(spoken, by_rules, word)
        phones = self._apply_trusted_rules(spoken, spans, by_rules, word)
        return [
            TargetPhone(phone, word.index, span[0], span[1])
            for phone, span in zip(phones, spans, strict=True)
        ]

    def _apply_trusted_rules(
        self, spoken: list[str], spans: list[tuple[int, int]], by_rules: list[RulePhone],
        word: Word,
    ) -> list[str]:
        """Для «доверенных» букв фонему берёт таблица правил, а не eSpeak.

        eSpeak передаёт разные буквы одним символом там, где язык их различает;
        на таких парах стоят целые контрасты, поэтому решение отдаётся данным
        пакета (manifest.g2p.trust_rules).
        """
        if not self._trusted:
            return spoken
        trusted_spans = {
            (rule.char_start, rule.char_end): rule.ipa
            for rule in by_rules
            if word.text[rule.char_start - word.char_start : rule.char_end - word.char_start].lower()
            in self._trusted
        }
        return [trusted_spans.get(span, phone) for phone, span in zip(spoken, spans, strict=True)]

    def _tokenize(self, ipa: str) -> list[str]:
        cleaned = "".join(ch for ch in ipa if ch not in STRESS_MARKS) if self._strip_stress else ipa
        return [token for token in self._pack.inventory.tokenize(cleaned) if not token.isspace()]

    def _rule_phones(self, word: Word) -> list[RulePhone]:
        """Цепочка по таблице правил: источник спанов букв."""
        rules = self._pack.rules
        phones: list[RulePhone] = []
        position = 0
        while position < len(word.text):
            exception = self._matching_exception(word.text, position)
            if exception is not None:
                width = len(exception.graphemes)
                phones.extend(
                    RulePhone(phone, word.char_start + position, word.char_start + position + width)
                    for phone in exception.phones
                )
                position += width
                continue
            letter = word.text[position]
            phone = rules.letters.get(letter.lower())
            if phone is not None:
                phones.append(
                    RulePhone(phone, word.char_start + position, word.char_start + position + 1)
                )
            position += 1
        return phones

    def _matching_exception(self, word_text: str, position: int):
        for exception in self._pack.rules.exceptions_for(initial=position == 0):
            if word_text.lower().startswith(exception.graphemes, position):
                return exception
        return None

    def _transfer_spans(
        self, spoken: list[str], by_rules: list[RulePhone], word: Word
    ) -> list[tuple[int, int]]:
        """Спаны правил переносятся на фонемы eSpeak через выравнивание цепочек."""
        fallback = (word.char_start, word.char_end)
        if not by_rules:
            return [fallback] * len(spoken)
        ops = self._aligner.align([p.ipa for p in by_rules], spoken)
        spans: list[tuple[int, int] | None] = [None] * len(spoken)
        mismatches = 0
        for op in ops:
            if op.kind in ("MATCH", "SUB") and op.heard_idx is not None and op.target_idx is not None:
                rule_phone = by_rules[op.target_idx]
                spans[op.heard_idx] = (rule_phone.char_start, rule_phone.char_end)
                mismatches += op.kind == "SUB"
            elif op.kind in ("INS", "DEL"):
                mismatches += 1
        if mismatches:
            log.debug(
                "расхождение правил и eSpeak в слове %r: %d операций", word.text, mismatches
            )
        return self._fill_gaps(spans, by_rules, fallback)

    def _fill_gaps(
        self,
        spans: list[tuple[int, int] | None],
        by_rules: list[RulePhone],
        fallback: tuple[int, int],
    ) -> list[tuple[int, int]]:
        """Фонема без своей буквы (вставной гласный) наследует соседнюю границу."""
        filled: list[tuple[int, int]] = []
        for index, span in enumerate(spans):
            if span is not None:
                filled.append(span)
                continue
            neighbour = next((s for s in spans[index + 1 :] if s is not None), None)
            previous = filled[-1] if filled else None
            if previous is not None:
                filled.append((previous[1], previous[1]))
            elif neighbour is not None:
                filled.append((neighbour[0], neighbour[0]))
            else:
                filled.append(fallback)
        return filled


class CachedG2P:
    """ОПТ-9: фонемы и спаны букв считаются один раз и хранятся в БД.

    Функция детерминированная, поэтому кэш безопасен: пересчёт нужен только
    при смене версии пакета — ключ кэша это учитывает.
    """

    def __init__(self, inner, cache, version: str) -> None:
        self._inner = inner
        self._cache = cache
        self._version = version

    def to_phones(self, text: str) -> list[TargetPhone]:
        stored = self._cache.get(self._version, text)
        if stored is not None:
            return [TargetPhone(*item) for item in stored]
        phones = self._inner.to_phones(text)
        self._cache.put(
            self._version, text,
            [(p.ipa, p.word_idx, p.char_start, p.char_end) for p in phones],
        )
        return phones

    def phones_only(self, text: str) -> list[str]:
        return [phone.ipa for phone in self.to_phones(text)]


@lru_cache(maxsize=8)
def _cached_backend(voice: str, with_stress: bool) -> EspeakBackend:
    return EspeakBackend(voice, with_stress)
