"""Fail closed before publishing a version tag as a GitHub Release."""

from __future__ import annotations

import argparse
from datetime import date
import importlib.util
import os
from pathlib import Path
import re
import sys


def _load_metadata_helper():
    if __package__:
        from . import _metadata

        return _metadata
    cached = sys.modules.get("_saxsabs_scripts_metadata")
    if cached is not None:
        return cached
    helper_path = Path(__file__).resolve().with_name("_metadata.py")
    spec = importlib.util.spec_from_file_location("_saxsabs_scripts_metadata", helper_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load shared metadata helper from {helper_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_metadata = _load_metadata_helper()


class ReleaseMetadataError(ValueError):
    """Raised when a tagged release still contains provisional metadata."""


FINAL_RELEASE_MESSAGE = "Cite the version-specific archive record for this release."


def _yaml_scalar(text: str, key: str) -> str:
    value = _metadata.parse_yaml_scalar(text, key)
    if value is None:
        if re.search(rf"(?m)^{re.escape(key)}:\s*", text) is not None:
            raise ReleaseMetadataError(f"CITATION.cff has an empty {key}")
        raise ReleaseMetadataError(f"CITATION.cff is missing {key}")
    return value


def _paper_title(paper: str) -> str:
    front_matter = _metadata.extract_paper_front_matter(paper)
    if front_matter is None:
        raise ReleaseMetadataError("paper/paper.md has no parseable YAML front matter")
    title = _metadata.parse_yaml_scalar(front_matter, "title")
    if title is None:
        if re.search(r"(?m)^title:\s*", front_matter) is not None:
            raise ReleaseMetadataError("paper/paper.md has an empty title")
        raise ReleaseMetadataError("paper/paper.md has no title")
    return title


def _dated_changelog_release(changelog: str, version: str) -> date:
    headings = re.findall(
        rf"(?m)^## \[{re.escape(version)}\] - (.+?)\s*$",
        changelog,
    )
    if len(headings) != 1:
        raise ReleaseMetadataError(
            f"CHANGELOG must contain exactly one heading for version {version}"
        )
    value = headings[0].strip()
    if value.casefold() == "unreleased":
        raise ReleaseMetadataError(f"finalize the CHANGELOG date for {version} before tagging")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ReleaseMetadataError(
            f"CHANGELOG release date {value!r} is not a valid ISO calendar date"
        ) from exc
    if parsed.isoformat() != value:
        raise ReleaseMetadataError(
            f"CHANGELOG release date {value!r} must use zero-padded YYYY-MM-DD"
        )
    return parsed


def _package_version(root: Path) -> str:
    init_path = root / "src" / "saxsabs" / "__init__.py"
    if not init_path.is_file():
        raise ReleaseMetadataError("src/saxsabs/__init__.py is missing")
    version = _metadata.read_package_version(root)
    if version is None:
        raise ReleaseMetadataError("src/saxsabs/__init__.py is missing __version__")
    return version


def validate_release_metadata(root: Path, tag: str) -> tuple[str, date]:
    """Validate tag, package __version__, changelog, CFF, CodeMeta, Zenodo, and paper identity."""
    try:
        version = _metadata.read_pyproject_version(root)
    except ValueError as exc:
        raise ReleaseMetadataError(str(exc)) from exc
    if _package_version(root) != version:
        raise ReleaseMetadataError(
            "src/saxsabs/__init__.py __version__ does not match project.version"
        )

    expected_tag = f"v{version}"
    if tag != expected_tag:
        raise ReleaseMetadataError(f"release tag {tag!r} does not match {expected_tag!r}")

    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    release_date = _dated_changelog_release(changelog, version)

    citation = (root / "CITATION.cff").read_text(encoding="utf-8")
    if _yaml_scalar(citation, "message") != FINAL_RELEASE_MESSAGE:
        raise ReleaseMetadataError(
            "CITATION.cff message is not the finalized release citation instruction"
        )
    if _yaml_scalar(citation, "version") != version:
        raise ReleaseMetadataError("CITATION.cff version does not match project.version")
    citation_date = _yaml_scalar(citation, "date-released")
    try:
        parsed_citation_date = date.fromisoformat(citation_date)
    except ValueError as exc:
        raise ReleaseMetadataError(
            f"CITATION.cff date-released {citation_date!r} is not a valid ISO calendar date"
        ) from exc
    if parsed_citation_date != release_date or citation_date != release_date.isoformat():
        raise ReleaseMetadataError(
            "CITATION.cff date-released does not match the dated CHANGELOG heading"
        )

    codemeta = _metadata.read_json_object(root / "codemeta.json")
    if codemeta.get("version") != version:
        raise ReleaseMetadataError("codemeta.json version does not match project.version")

    zenodo = _metadata.read_json_object(root / ".zenodo.json")
    if zenodo.get("version") != version:
        raise ReleaseMetadataError(".zenodo.json version does not match project.version")
    paper_title = _paper_title((root / "paper" / "paper.md").read_text(encoding="utf-8"))
    if zenodo.get("title") != paper_title:
        raise ReleaseMetadataError(".zenodo.json title does not match the JOSS paper title")

    return version, release_date


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--tag", default=os.environ.get("GITHUB_REF_NAME", ""))
    args = parser.parse_args()
    try:
        version, release_date = validate_release_metadata(args.root, args.tag)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"release metadata invalid: {exc}\n")
    print(f"release_metadata=PASS version={version} date={release_date.isoformat()}")


if __name__ == "__main__":
    main()
