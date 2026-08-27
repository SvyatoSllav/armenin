"""Валидатор языкового пакета (F5.1-С1): каждая объявленная проверка ловится."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from core.pack import PackError, load_pack


@pytest.fixture
def broken_pack(tmp_path, config):
    """Копия пакета, которую можно ломать."""
    target = tmp_path / "packs" / "hy-east"
    shutil.copytree(config.pack_dir, target)
    return target


def load(pack_dir: Path):
    return load_pack(pack_dir, "ru", pack_dir.parent.parent / "data")


def edit_contrasts(pack_dir: Path, mutate) -> None:
    path = pack_dir / "contrasts.ru.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")


def fields_of(issues: list[PackError]) -> list[str]:
    return [issue.field for issue in issues]


def test_reference_pack_is_valid(pack):
    assert pack.validate() == []


def test_phoneme_outside_inventory_is_caught(broken_pack):
    edit_contrasts(broken_pack, lambda data: data[0].__setitem__("target", "Q"))

    issues = load(broken_pack).validate()

    assert any(issue.field.endswith(".target") for issue in issues)
    assert "aspirated-p" in issues[0].field


def test_empty_instruction_is_caught(broken_pack):
    edit_contrasts(broken_pack, lambda data: data[0].__setitem__("instruction", "  "))

    assert any(issue.field.endswith(".instruction") for issue in load(broken_pack).validate())


def test_contrast_without_minimal_pairs_is_caught(broken_pack):
    edit_contrasts(broken_pack, lambda data: data[0].__setitem__("id", "brand-new"))

    issues = load(broken_pack).validate()

    assert any("минимальн" in issue.message for issue in issues)


def test_unknown_grapheme_is_caught(broken_pack):
    edit_contrasts(broken_pack, lambda data: data[0].__setitem__("graphemes", ["Ж"]))

    assert any(issue.field.endswith(".graphemes") for issue in load(broken_pack).validate())


def test_phrase_pointing_at_missing_contrast_is_caught(broken_pack):
    path = broken_pack / "phrases.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["phrases"][0]["contrast_id"] = "nonexistent"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")

    assert any("nonexistent" in issue.message for issue in load(broken_pack).validate())


def test_error_message_names_file_and_field(broken_pack):
    edit_contrasts(broken_pack, lambda data: data[0].__setitem__("instruction", ""))

    issue = next(i for i in load(broken_pack).validate() if i.field.endswith(".instruction"))

    assert issue.file.endswith(".yaml")
    assert str(issue)


def test_missing_manifest_field_stops_loading(broken_pack):
    path = broken_pack / "manifest.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    del data["files"]
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")

    with pytest.raises(PackError):
        load(broken_pack)


def test_thresholds_fall_back_to_manifest_defaults(pack):
    thresholds = pack.thresholds()

    assert thresholds.source == "default"
    assert 0 < thresholds.default < 1


def test_inventory_tokenizes_multichar_symbols(pack):
    assert pack.inventory.tokenize("tʰets") == ["tʰ", "e", "ts"]


def test_contrast_lookup_works_both_ways(pack):
    contrast = pack.contrasts().for_pair("pʰ", "p")

    assert contrast is not None
    assert pack.contrasts().by_id(contrast.id) is contrast
