"""Pack & Content Loader — языковой пакет (F5.1).

Ядро обращается к языковым данным только через этот модуль. Ни одной языковой
константы здесь нет: всё читается из каталога `packs/<code>/`.
"""

from __future__ import annotations

import csv
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from core.types import Contrast, LexEntry, Pair, Thresholds, VotZones


class PackError(Exception):
    """Нарушение схемы пакета: сообщение всегда называет файл и поле (F5.1-С1)."""

    def __init__(self, file: str, field_name: str, message: str) -> None:
        super().__init__(f"{file} :: {field_name} — {message}")
        self.file = file
        self.field = field_name
        self.message = message


@dataclass(slots=True)
class Phoneme:
    symbol: str
    display: str
    kind: str
    features: dict[str, Any] = field(default_factory=dict)


class PhonemeInventory:
    """Инвентарь фонем пакета и разбор строк IPA на символы инвентаря."""

    def __init__(self, phonemes: list[Phoneme], foreign_expected: list[str]) -> None:
        self._by_symbol = {p.symbol: p for p in phonemes}
        self._foreign = set(foreign_expected)
        self._known = sorted(
            set(self._by_symbol) | self._foreign, key=len, reverse=True
        )

    @property
    def symbols(self) -> set[str]:
        return set(self._by_symbol)

    def has(self, symbol: str) -> bool:
        return symbol in self._by_symbol

    def display(self, symbol: str) -> str:
        phoneme = self._by_symbol.get(symbol)
        return phoneme.display if phoneme else symbol

    def features(self, symbol: str) -> dict[str, Any]:
        phoneme = self._by_symbol.get(symbol)
        return dict(phoneme.features) if phoneme else {}

    def tokenize(self, ipa: str) -> list[str]:
        """Строка IPA -> список символов инвентаря (жадно, длинные символы раньше).

        Незнакомый символ возвращается как есть — это сигнал, а не повод падать.
        """
        tokens: list[str] = []
        position = 0
        while position < len(ipa):
            match = next(
                (s for s in self._known if ipa.startswith(s, position)), None
            )
            if match:
                tokens.append(match)
                position += len(match)
                continue
            if not ipa[position].isspace():
                tokens.append(ipa[position])
            position += 1
        return tokens


@dataclass(slots=True)
class GraphemeException:
    graphemes: str
    phones: list[str]
    position: str = "any"


@dataclass(slots=True)
class GraphemeRules:
    letters: dict[str, str]
    exceptions: list[GraphemeException]
    ignore: str

    def exceptions_for(self, initial: bool) -> list[GraphemeException]:
        wanted = "initial" if initial else "non_initial"
        return [e for e in self.exceptions if e.position in ("any", wanted)]


class ContrastMapImpl:
    """Карта контрастов пары языков; реализует протокол ContrastMap."""

    def __init__(self, contrasts: list[Contrast], pairs: dict[str, list[Pair]]) -> None:
        self._by_id = {c.id: c for c in contrasts}
        self._pairs = pairs

    def by_id(self, contrast_id: str) -> Contrast | None:
        return self._by_id.get(contrast_id)

    def for_pair(self, target: str, heard: str) -> Contrast | None:
        """Контраст, объясняющий подмену target -> heard, иначе None."""
        for contrast in self._by_id.values():
            if contrast.target == target and heard in contrast.confused_with:
                return contrast
        return None

    def for_phone(self, target: str) -> Contrast | None:
        return next((c for c in self._by_id.values() if c.target == target), None)

    def all(self) -> list[Contrast]:
        return list(self._by_id.values())

    def pairs(self, contrast_id: str) -> list[Pair]:
        return list(self._pairs.get(contrast_id, ()))


@dataclass(slots=True)
class Phrase:
    id: str
    contrast_id: str
    text: str
    translation: str
    unverified: bool = False


@dataclass(slots=True)
class Topic:
    id: str
    title: str
    unit_refs: list[str]
    cefr: str
    prompt: str
    opening: str


class Lexicon:
    """Частотный лексикон EANC (`data/lexicon.sqlite`), собранный build_lexicon.py."""

    def __init__(self, db_path: Path) -> None:
        self.path = db_path
        self._conn: sqlite3.Connection | None = None

    @property
    def available(self) -> bool:
        return self.path.exists()

    def _connection(self) -> sqlite3.Connection | None:
        if not self.available:
            return None
        if self._conn is None:
            self._conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def entry(self, lemma: str) -> LexEntry | None:
        conn = self._connection()
        if conn is None:
            return None
        row = conn.execute(
            "SELECT lemma, rank, ipa, translation FROM lexicon WHERE lemma = ?", (lemma,)
        ).fetchone()
        return LexEntry(**dict(row)) if row else None

    def rank(self, lemma: str) -> int | None:
        entry = self.entry(lemma)
        return entry.rank if entry else None

    def top(self, limit: int) -> list[LexEntry]:
        conn = self._connection()
        if conn is None:
            return []
        rows = conn.execute(
            "SELECT lemma, rank, ipa, translation FROM lexicon ORDER BY rank LIMIT ?",
            (limit,),
        ).fetchall()
        return [LexEntry(**dict(row)) for row in rows]

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


class LanguagePack:
    """Загруженный языковой пакет: данные языка и пары языков."""

    def __init__(self, root: Path, l1: str, manifest: dict[str, Any], data_dir: Path) -> None:
        self.root = root
        self.l1 = l1
        self.manifest = manifest
        self.code: str = manifest["code"]
        self.inventory = _load_inventory(root, manifest)
        self.rules = _load_grapheme_rules(root, manifest)
        self.xpf_map = _load_yaml(root / manifest["files"]["xpf_map"]).get("map", {})
        self.recognizer_map = _load_recognizer_map(root, manifest)
        self._contrasts = _load_contrast_map(root, manifest, l1)
        self._phrases = _load_phrases(root, manifest)
        self._topics = _load_topics(root, manifest)
        self._thresholds = _load_thresholds(root, manifest)
        self._vot_zones = _load_vot_zones(root, manifest)
        self.lexicon = Lexicon(data_dir / "lexicon.sqlite")
        self._g2p: Any | None = None
        self._g2p_cache: Any | None = None

    # --- языковые данные ---------------------------------------------------

    def g2p(self) -> Any:
        """G2P, собранный по данным пакета (контракт L4a `LanguagePack.g2p`).

        Импорт локальный: модуль данных не должен зависеть от движка на уровне файла.
        """
        if self._g2p is None:
            from core.analysis.g2p import CachedG2P, EspeakG2P

            engine = EspeakG2P(self)
            if self._g2p_cache is not None:
                version = f"{self.code}:{self.manifest.get('version', '0')}"
                engine = CachedG2P(engine, self._g2p_cache, version)
            self._g2p = engine
        return self._g2p

    def attach_g2p_cache(self, cache) -> None:
        """Подключить хранилище кэша G2P (ОПТ-9). Вызывается до первого g2p()."""
        self._g2p_cache = cache
        self._g2p = None

    def contrasts(self, l1: str | None = None) -> ContrastMapImpl:
        if l1 not in (None, self.l1):
            raise PackError("manifest.yaml", "contrasts", f"пакет загружен для l1={self.l1}")
        return self._contrasts

    def minimal_pairs(self, contrast_id: str, l1: str | None = None) -> list[Pair]:
        return self.contrasts(l1).pairs(contrast_id)

    def thresholds(self) -> Thresholds:
        return self._thresholds

    def vot_zones(self, phone: str) -> VotZones | None:
        return self._vot_zones.get(phone)

    def phrases(self, contrast_id: str | None = None) -> list[Phrase]:
        if contrast_id is None:
            return list(self._phrases)
        return [p for p in self._phrases if p.contrast_id == contrast_id]

    def phrase(self, phrase_id: str) -> Phrase | None:
        return next((p for p in self._phrases if p.id == phrase_id), None)

    def topics(self) -> list[Topic]:
        return list(self._topics)

    def topic(self, topic_id: str) -> Topic | None:
        return next((t for t in self._topics if t.id == topic_id), None)

    def base_prompt(self) -> str:
        return _load_yaml(self.root / self.manifest["files"]["topics"]).get("base_prompt", "")

    def normalization(self, language: str) -> dict[str, Any]:
        return self.manifest.get("normalization", {}).get(language, {})

    def example_marker(self) -> str:
        return self.manifest.get("content", {}).get("example_marker", "ex")

    def model(self, role: str) -> str | None:
        return self.manifest.get("models", {}).get(role)

    # --- валидация ---------------------------------------------------------

    def validate(self) -> list[PackError]:
        """Проверки F5.1-С1. Пустой список = пакет пригоден к работе."""
        issues: list[PackError] = []
        issues += self._validate_contrast_phones()
        issues += self._validate_contrast_cards()
        issues += self._validate_phrases()
        issues += self._validate_g2p_alphabet()
        return issues

    def _validate_contrast_phones(self) -> list[PackError]:
        file = f"contrasts.{self.l1}.yaml"
        issues = []
        known = self.inventory.symbols | set(self.manifest.get("foreign_expected", []))
        for contrast in self._contrasts.all():
            if not self.inventory.has(contrast.target):
                issues.append(PackError(file, f"{contrast.id}.target", f"фонемы {contrast.target!r} нет в инвентаре"))
            for heard in contrast.confused_with:
                if heard and heard not in known and not _is_foreign(heard, self.inventory):
                    issues.append(
                        PackError(file, f"{contrast.id}.confused_with", f"неизвестный символ {heard!r}")
                    )
            for grapheme in contrast.graphemes:
                if grapheme not in self.rules.letters:
                    issues.append(
                        PackError(file, f"{contrast.id}.graphemes", f"буквы {grapheme!r} нет в grapheme_rules")
                    )
        return issues

    def _validate_contrast_cards(self) -> list[PackError]:
        file = f"contrasts.{self.l1}.yaml"
        issues = []
        for contrast in self._contrasts.all():
            if not contrast.instruction.strip():
                issues.append(PackError(file, f"{contrast.id}.instruction", "пустая инструкция"))
            if not self._contrasts.pairs(contrast.id):
                issues.append(
                    PackError(f"minimal_pairs.{self.l1}.csv", contrast.id, "нет ни одной минимальной пары")
                )
        return issues

    def _validate_phrases(self) -> list[PackError]:
        issues = []
        for phrase in self._phrases:
            if self._contrasts.by_id(phrase.contrast_id) is None:
                issues.append(
                    PackError("phrases.yaml", f"{phrase.id}.contrast_id", f"нет контраста {phrase.contrast_id!r}")
                )
        return issues

    def _validate_g2p_alphabet(self) -> list[PackError]:
        """G2P на тестовых словах пакета выдаёт только фонемы инвентаря."""
        words = [pair.a for c in self._contrasts.all() for pair in self._contrasts.pairs(c.id)]
        if not words:
            return []
        try:
            g2p = self.g2p()
        except Exception as exc:  # noqa: BLE001 — отсутствие espeak это тоже нарушение пакета
            return [PackError("manifest.yaml", "g2p.backend", f"G2P недоступен: {exc}")]
        issues = []
        for word in words[:40]:
            for phone in g2p.to_phones(word):
                if not self.inventory.has(phone.ipa):
                    issues.append(
                        PackError("phonemes.yaml", "phonemes", f"G2P выдал {phone.ipa!r} на слове {word!r}")
                    )
        return issues


def _is_foreign(symbol: str, inventory: PhonemeInventory) -> bool:
    return symbol in inventory.tokenize(symbol)


# --------------------------------------------------------------------------
# загрузка файлов пакета
# --------------------------------------------------------------------------


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise PackError(path.name, "-", "файл не найден")
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _load_inventory(root: Path, manifest: dict) -> PhonemeInventory:
    data = _load_yaml(root / manifest["files"]["phonemes"])
    phonemes = [
        Phoneme(item["espeak"], item.get("display", item["espeak"]), item.get("type", "c"), item.get("features", {}))
        for item in data.get("phonemes", [])
    ]
    if not phonemes:
        raise PackError("phonemes.yaml", "phonemes", "инвентарь пуст")
    return PhonemeInventory(phonemes, data.get("foreign_expected", []))


def _load_grapheme_rules(root: Path, manifest: dict) -> GraphemeRules:
    data = _load_yaml(root / manifest["files"]["grapheme_rules"])
    exceptions = [
        GraphemeException(item["graphemes"], list(item["phones"]), item.get("position", "any"))
        for item in data.get("exceptions", [])
    ]
    return GraphemeRules(dict(data.get("letters", {})), exceptions, data.get("ignore", " "))


def _contrast_from(item: dict) -> Contrast:
    return Contrast(
        id=item["id"],
        target=item["target"],
        confused_with=list(item.get("confused_with", [])),
        weight=int(item.get("weight", 1)),
        graphemes=list(item.get("graphemes", [])),
        instruction=str(item.get("instruction", "")).strip(),
        acoustic_cue=item.get("acoustic_cue", "none"),
        min_observations=int(item.get("min_observations", 8)),
    )


def _load_contrast_map(root: Path, manifest: dict, l1: str) -> ContrastMapImpl:
    contrasts_path = root / manifest["files"]["contrasts"].format(l1=l1)
    with open(contrasts_path, encoding="utf-8") as fh:
        contrasts = [_contrast_from(item) for item in yaml.safe_load(fh) or []]
    pairs: dict[str, list[Pair]] = {}
    pairs_path = root / manifest["files"]["minimal_pairs"].format(l1=l1)
    if pairs_path.exists():
        with open(pairs_path, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                pairs.setdefault(row["contrast_id"], []).append(
                    Pair(row["a"], row["b"], row.get("gloss_a", ""), row.get("gloss_b", ""))
                )
    return ContrastMapImpl(contrasts, pairs)


def _load_phrases(root: Path, manifest: dict) -> list[Phrase]:
    data = _load_yaml(root / manifest["files"]["phrases"])
    return [
        Phrase(
            item["id"], item["contrast_id"], item["text"],
            item.get("translation", ""), bool(item.get("unverified", False)),
        )
        for item in data.get("phrases", [])
    ]


def _load_topics(root: Path, manifest: dict) -> list[Topic]:
    data = _load_yaml(root / manifest["files"]["topics"])
    return [
        Topic(
            item["id"], item["title"], list(item.get("unit_refs", [])),
            item.get("cefr", ""), item.get("prompt", ""), item.get("opening", ""),
        )
        for item in data.get("topics", [])
    ]


def _load_recognizer_map(root: Path, manifest: dict) -> dict[str, str]:
    """Карта «символ распознавателя -> символ инвентаря» (D-07, с нормализацией)."""
    name = manifest["files"].get("recognizer_map")
    if not name:
        return {}
    data = _load_yaml(root / name)
    return {str(k): str(v) for k, v in data.get("map", {}).items()}


def _load_thresholds(root: Path, manifest: dict) -> Thresholds:
    defaults = manifest.get("thresholds", {})
    fallback = Thresholds(
        per_phone={},
        default=float(defaults.get("default", 0.5)),
        delta_substitution=float(defaults.get("delta_substitution", 0.2)),
        source="default",
    )
    path = root / manifest["files"]["thresholds"]
    if not path.exists():
        return fallback
    data = json.loads(path.read_text(encoding="utf-8"))
    return Thresholds(
        per_phone={k: float(v) for k, v in data.get("per_phone", {}).items()},
        default=float(data.get("default", fallback.default)),
        delta_substitution=float(data.get("delta_substitution", fallback.delta_substitution)),
        source=str(path),
    )


def _load_vot_zones(root: Path, manifest: dict) -> dict[str, VotZones]:
    path = root / manifest["files"]["native_vot"]
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    zones = {}
    for phone, item in data.get("phones", {}).items():
        bounds = item.get("zones", {})
        zones[phone] = VotZones(
            voiced_max=float(bounds["voiced_max"]),
            plain_max=float(bounds["plain_max"]),
            aspirated_min=float(bounds["aspirated_min"]),
        )
    return zones


def load_pack(pack_dir: Path, l1: str, data_dir: Path) -> LanguagePack:
    """Загрузить пакет. Валидацию вызывает тот, кто стартует приложение."""
    manifest = _load_yaml(pack_dir / "manifest.yaml")
    for key in ("code", "files", "g2p"):
        if key not in manifest:
            raise PackError("manifest.yaml", key, "обязательное поле отсутствует")
    return LanguagePack(pack_dir, l1, manifest, data_dir)
