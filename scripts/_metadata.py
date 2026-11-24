"""Shared project, citation, and manuscript metadata parsers for repo scripts."""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import re
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised by Python 3.10
    import tomli as tomllib


CANONICAL_REPOSITORY = "https://github.com/D-sudoasd/AbsSAXS"
CONCEPT_DOI = "10.5281/zenodo.19687103"
CONCEPT_DOI_URL = f"https://doi.org/{CONCEPT_DOI}"


def read_utf8(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_pyproject(
    pyproject_path: Path,
    *,
    reader: Callable[[Path], str] = read_utf8,
) -> dict[str, Any]:
    return tomllib.loads(reader(pyproject_path))


def read_pyproject_version(
    root: Path,
    *,
    reader: Callable[[Path], str] = read_utf8,
) -> str:
    pyproject = load_pyproject(root / "pyproject.toml", reader=reader)
    try:
        version = pyproject["project"]["version"]
    except KeyError as exc:
        raise ValueError("pyproject.toml is missing project.version") from exc
    if not isinstance(version, str) or not version.strip():
        raise ValueError("pyproject.toml project.version is not a non-empty string")
    return version.strip()


def parse_package_version(text: str) -> str | None:
    match = re.search(r'(?m)^__version__\s*=\s*(["\'])([^"\']+)\1\s*$', text)
    return match.group(2) if match is not None else None


def read_package_version(
    root: Path,
    *,
    reader: Callable[[Path], str] = read_utf8,
) -> str | None:
    init_path = root / "src" / "saxsabs" / "__init__.py"
    if not init_path.is_file():
        return None
    return parse_package_version(reader(init_path))


def parse_yaml_scalar(text: str, key: str) -> str | None:
    match = re.search(rf"(?m)^{re.escape(key)}:\s*(.+?)\s*$", text)
    if match is None:
        return None
    value = match.group(1).strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    return value or None


def extract_paper_front_matter(paper_text: str) -> str | None:
    match = re.match(r"\A---\s*\n(.*?)\n---\s*\n", paper_text, re.DOTALL)
    return match.group(1) if match is not None else None


def parse_paper_title(paper_text: str) -> str | None:
    front_matter = extract_paper_front_matter(paper_text)
    if front_matter is None:
        return None
    return parse_yaml_scalar(front_matter, "title")


def read_json_object(
    path: Path,
    *,
    reader: Callable[[Path], str] = read_utf8,
) -> dict[str, Any]:
    payload = json.loads(reader(path))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return payload
