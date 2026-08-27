"""Направление зависимостей (стандарт .lattice/standards/architecture.md)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "core"
SERVER = ROOT / "server"

ENGINES = {
    "core.course": {"core.srs", "core.analysis", "server"},
    "core.srs": {"core.course", "core.analysis", "server"},
    "core.analysis": {"core.course", "core.srs", "server"},
}


def imports_of(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module)
    return found


def module_name(path: Path) -> str:
    return ".".join(path.relative_to(ROOT).with_suffix("").parts)


@pytest.mark.parametrize("path", sorted(CORE.rglob("*.py")), ids=lambda p: p.name)
def test_core_does_not_import_server(path):
    assert not any(name.startswith("server") for name in imports_of(path)), path


@pytest.mark.parametrize("path", sorted(CORE.rglob("*.py")), ids=lambda p: p.name)
def test_core_does_not_import_web_framework(path):
    forbidden = {"fastapi", "starlette", "uvicorn"}

    assert not (imports_of(path) & forbidden), path


@pytest.mark.parametrize("path", sorted(CORE.rglob("*.py")), ids=lambda p: p.name)
def test_engines_do_not_import_each_other(path):
    name = module_name(path)
    for engine, forbidden in ENGINES.items():
        if not name.startswith(engine):
            continue
        for imported in imports_of(path):
            assert not any(imported.startswith(prefix) for prefix in forbidden), (
                f"{name} импортирует {imported}"
            )


def test_store_has_no_business_logic():
    """Store знает только про схему и файлы: ни курса, ни повторений, ни фонем."""
    text = (SERVER / "db.py").read_text(encoding="utf-8")

    for token in ("import fsrs", "from core.course", "from core.srs", "from core.analysis"):
        assert token not in text
