from __future__ import annotations

import json
from pathlib import Path

from conftest import load_repo_script

readiness = load_repo_script("check_submission_readiness.py")


def test_generated_directory_scan_prunes_contents_and_git(tmp_path, monkeypatch):
    _write(tmp_path / "build" / "deep" / "__pycache__" / "large.pyc")
    _write(tmp_path / "src" / "__pycache__" / "large.pyc")
    _write(tmp_path / ".git" / "objects" / "build" / "pack")
    _write(tmp_path / "pkg.egg-info" / "nested" / "PKG-INFO")
    visited = []
    original_walk = readiness.os.walk

    def measured_walk(*args, **kwargs):
        for item in original_walk(*args, **kwargs):
            visited.append(Path(item[0]).relative_to(tmp_path))
            yield item

    monkeypatch.setattr(readiness.os, "walk", measured_walk)
    assert readiness.generated_directories(tmp_path) == [
        Path("build"), Path("pkg.egg-info"), Path("src/__pycache__")
    ]
    assert visited == [Path("."), Path("src")]


def _write(path: Path, text: str = "present") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _minimal_ready_repository(root: Path) -> Path:
    sections = "\n\n".join(
        f"# {section}\n\nSection text [@reference].\n\n![Workflow](fig_workflow.png)"
        if section == "Summary"
        else f"# {section}\n\nSection text."
        for section in readiness.REQUIRED_SECTIONS
    )
    paper = f"""---
title: Test paper
authors:
  - name: Test Author
    email: author@example.org
    corresponding: true
    affiliation: '1'
affiliations:
  - index: 1
    name: Test Institute
date: 26 August 2026
bibliography: paper.bib
---

{sections}
"""
    _write(root / "paper" / "paper.md", paper)
    _write(
        root / "paper" / "paper.bib",
        "@misc{reference,\n  title = {Reference}\n}\n",
    )
    _write(root / "pyproject.toml", '[project]\nversion = "2.0.0"\n')
    _write(root / "src" / "saxsabs" / "__init__.py", '__version__ = "2.0.0"\n')
    canonical = readiness.CANONICAL_REPOSITORY
    concept_doi = "10.5281/zenodo.19687103"
    _write(
        root / "CITATION.cff",
        'version: "2.0.0"\n'
        f'repository-code: "{canonical}"\n'
        f'url: "{canonical}"\n',
    )
    _write(
        root / "codemeta.json",
        json.dumps(
            {
                "version": "2.0.0",
                "identifier": canonical,
                "url": canonical,
                "codeRepository": canonical,
            }
        ),
    )
    _write(
        root / ".zenodo.json",
        json.dumps(
            {
                "title": "Test paper",
                "version": "2.0.0",
                "related_identifiers": [
                    {"relation": "isSupplementTo", "identifier": canonical},
                    {
                        "relation": "isVersionOf",
                        "identifier": concept_doi,
                        "scheme": "doi",
                    },
                ],
            }
        ),
    )
    _write(root / "CHANGELOG.md", "## [2.0.0] - Unreleased\n")
    _write(root / "README.md", "[License](LICENSE)\n")
    for relative in (
        "LICENSE",
        "CONTRIBUTING.md",
        "CODE_OF_CONDUCT.md",
        "docs/api.md",
        "paper/fig_workflow.png",
    ):
        _write(root / relative)

    confirmations = root / "confirmations.json"
    _write(
        confirmations,
        json.dumps(
            {
                "public_history_confirmed": True,
                "repository_identity_confirmed": True,
                "research_use_confirmed": True,
                "authorship_confirmed": True,
                "ai_disclosure_confirmed": True,
                "funding_and_coi_confirmed": True,
                "ci_run_url": "https://github.com/D-sudoasd/AbsSAXS/actions/runs/12345",
                "submitted_branch": "joss-submission",
                "submitted_commit": "a" * 40,
                "confirmed_on": "2026-08-26",
                "research_evidence_reference": "editor-visible workflow record 2026-08-20",
            }
        ),
    )
    return confirmations


def test_reference_and_readme_target_parsers():
    assert readiness.citation_keys(
        "Text [@alpha; @beta]. Contact author@example.org. @gamma agrees."
    ) == {"alpha", "beta", "gamma"}
    assert readiness.bibliography_keys("@misc{alpha,\n}\n@article{beta,\n}\n") == {
        "alpha",
        "beta",
    }
    assert readiness.local_readme_targets(
        "[Docs](docs/api.md) ![Hero](assets/hero.svg) "
        '<a href="https://example.org">external</a>'
    ) == {"docs/api.md", "assets/hero.svg"}
    assert readiness.markdown_heading_anchors("# Quick start\n\n## Quick start\n") == {
        "quick-start",
        "quick-start-1",
    }
    assert readiness.local_readme_anchors(
        '<a href="#quick-start">Start</a> [Docs](#documentation)'
    ) == {"quick-start", "documentation"}


def _mock_clean_git(monkeypatch):
    def fake_git_output(*arguments: str) -> str | None:
        values = {
            ("branch", "--show-current"): "joss-submission",
            ("rev-parse", "HEAD"): "a" * 40,
            ("status", "--porcelain=v1", "--untracked-files=all"): "",
        }
        return values.get(arguments)

    monkeypatch.setattr(readiness, "git_output", fake_git_output)


def test_strict_gate_passes_with_complete_evidence_record(tmp_path, monkeypatch, capsys):
    confirmations = _minimal_ready_repository(tmp_path)
    monkeypatch.setattr(readiness, "ROOT", tmp_path)
    monkeypatch.setattr(readiness, "PAPER", tmp_path / "paper" / "paper.md")
    monkeypatch.setattr(readiness, "paper_word_count", lambda: 900)
    read_counts = {}
    original_read = readiness.read

    def counted_read(path):
        read_counts[path.name] = read_counts.get(path.name, 0) + 1
        return original_read(path)

    monkeypatch.setattr(readiness, "read", counted_read)
    _mock_clean_git(monkeypatch)
    monkeypatch.setattr(
        readiness.sys,
        "argv",
        [
            "check_submission_readiness.py",
            "--as-of",
            "2026-08-26",
            "--manual-confirmations",
            str(confirmations),
        ],
    )

    monkeypatch.setattr(readiness, "current_date", lambda: readiness.date(2026, 8, 25))
    assert readiness.main() == 1
    assert "strict mode cannot use future submission date" in capsys.readouterr().out

    monkeypatch.setattr(readiness, "current_date", lambda: readiness.date(2026, 8, 26))
    read_counts.clear()
    assert readiness.main() == 0
    metadata_counts = {
        name: read_counts[name] for name in ("CITATION.cff", "codemeta.json", ".zenodo.json")
    }
    assert metadata_counts == {
        "CITATION.cff": 1, "codemeta.json": 1, ".zenodo.json": 1,
    }


def test_strict_gate_accepts_confirmed_main_after_merge(tmp_path, monkeypatch):
    confirmations = _minimal_ready_repository(tmp_path)
    payload = json.loads(confirmations.read_text(encoding="utf-8"))
    payload["submitted_branch"] = "main"
    payload["submitted_commit"] = "c" * 40
    confirmations.write_text(json.dumps(payload), encoding="utf-8")

    monkeypatch.setattr(readiness, "ROOT", tmp_path)
    monkeypatch.setattr(readiness, "PAPER", tmp_path / "paper" / "paper.md")
    monkeypatch.setattr(readiness, "paper_word_count", lambda: 900)
    monkeypatch.setattr(readiness, "current_date", lambda: readiness.date(2026, 8, 26))

    def main_git_output(*arguments: str) -> str | None:
        values = {
            ("branch", "--show-current"): "main",
            ("rev-parse", "HEAD"): "c" * 40,
            ("status", "--porcelain=v1", "--untracked-files=all"): "",
        }
        return values.get(arguments)

    monkeypatch.setattr(readiness, "git_output", main_git_output)
    monkeypatch.setattr(
        readiness.sys,
        "argv",
        [
            "check_submission_readiness.py",
            "--as-of",
            "2026-08-26",
            "--manual-confirmations",
            str(confirmations),
        ],
    )

    assert readiness.main() == 0


def test_strict_gate_rejects_branch_not_confirmed(tmp_path, monkeypatch, capsys):
    confirmations = _minimal_ready_repository(tmp_path)
    payload = json.loads(confirmations.read_text(encoding="utf-8"))
    payload["submitted_branch"] = "main"
    confirmations.write_text(json.dumps(payload), encoding="utf-8")

    monkeypatch.setattr(readiness, "ROOT", tmp_path)
    monkeypatch.setattr(readiness, "PAPER", tmp_path / "paper" / "paper.md")
    monkeypatch.setattr(readiness, "paper_word_count", lambda: 900)
    monkeypatch.setattr(readiness, "current_date", lambda: readiness.date(2026, 8, 26))
    _mock_clean_git(monkeypatch)
    monkeypatch.setattr(
        readiness.sys,
        "argv",
        [
            "check_submission_readiness.py",
            "--as-of",
            "2026-08-26",
            "--manual-confirmations",
            str(confirmations),
        ],
    )

    assert readiness.main() == 1
    assert (
        "current branch 'joss-submission' does not match confirmed submitted branch 'main'"
        in capsys.readouterr().out
    )


def test_strict_gate_rejects_missing_evidence_record(tmp_path, monkeypatch, capsys):
    _minimal_ready_repository(tmp_path)
    monkeypatch.setattr(readiness, "ROOT", tmp_path)
    monkeypatch.setattr(readiness, "PAPER", tmp_path / "paper" / "paper.md")
    monkeypatch.setattr(readiness, "paper_word_count", lambda: 900)
    _mock_clean_git(monkeypatch)
    monkeypatch.setattr(readiness, "current_date", lambda: readiness.date(2026, 8, 26))
    monkeypatch.setattr(
        readiness.sys,
        "argv",
        ["check_submission_readiness.py", "--as-of", "2026-08-26"],
    )

    assert readiness.main() == 1
    assert "strict mode requires --manual-confirmations JSON" in capsys.readouterr().out


def test_strict_gate_rejects_dirty_or_mismatched_checkout(tmp_path, monkeypatch, capsys):
    confirmations = _minimal_ready_repository(tmp_path)
    monkeypatch.setattr(readiness, "ROOT", tmp_path)
    monkeypatch.setattr(readiness, "PAPER", tmp_path / "paper" / "paper.md")
    monkeypatch.setattr(readiness, "paper_word_count", lambda: 900)

    def dirty_git_output(*arguments: str) -> str | None:
        values = {
            ("branch", "--show-current"): "joss-submission",
            ("rev-parse", "HEAD"): "b" * 40,
            ("status", "--porcelain=v1", "--untracked-files=all"): " M paper/paper.md",
        }
        return values.get(arguments)

    monkeypatch.setattr(readiness, "git_output", dirty_git_output)
    monkeypatch.setattr(readiness, "current_date", lambda: readiness.date(2026, 8, 26))
    monkeypatch.setattr(
        readiness.sys,
        "argv",
        [
            "check_submission_readiness.py",
            "--as-of",
            "2026-08-26",
            "--manual-confirmations",
            str(confirmations),
        ],
    )

    assert readiness.main() == 1
    output = capsys.readouterr().out
    assert "commit does not match current HEAD" in output
    assert "requires a clean Git worktree" in output


def test_markdown_anchors_ignore_fenced_code_blocks_and_preserve_gfm_hyphens():
    md = (
        "# Real Heading\n\n"
        "```bash\n"
        "# Comment that is not a heading\n"
        "# Real Heading\n"
        "```\n\n"
        "~~~\n"
        "## Another fake heading\n"
        "~~~\n\n"
        "## A & B\n"
    )
    anchors = readiness.markdown_heading_anchors(md)
    assert anchors == {"real-heading", "a--b"}


def test_dynamic_paper_image_check_verifies_referenced_figures(tmp_path, monkeypatch, capsys):
    confirmations = _minimal_ready_repository(tmp_path)
    paper_path = tmp_path / "paper" / "paper.md"
    paper_path.write_text(
        paper_path.read_text(encoding="utf-8") + "\n![Demo](fig_kfactor_demo.png)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(readiness, "ROOT", tmp_path)
    monkeypatch.setattr(readiness, "PAPER", paper_path)
    monkeypatch.setattr(readiness, "paper_word_count", lambda: 900)
    monkeypatch.setattr(readiness, "current_date", lambda: readiness.date(2026, 8, 26))
    _mock_clean_git(monkeypatch)
    monkeypatch.setattr(
        readiness.sys,
        "argv",
        [
            "check_submission_readiness.py",
            "--manual-confirmations",
            str(confirmations),
        ],
    )

    assert readiness.main() == 1
    assert "missing or empty paper image: fig_kfactor_demo.png" in capsys.readouterr().out

    _write(tmp_path / "paper" / "fig_kfactor_demo.png")
    # Also proves omitting --as-of resolves through current_date().
    assert readiness.main() == 0

    real_paper = (Path(__file__).resolve().parents[1] / "paper" / "paper.md").read_text(
        encoding="utf-8"
    )
    assert readiness.local_paper_images(real_paper) == {
        "fig_workflow.png",
        "fig_kfactor_demo.png",
    }


def test_non_object_confirmations_and_package_version_mismatch_fail_closed(
    tmp_path, monkeypatch, capsys
):
    confirmations = _minimal_ready_repository(tmp_path)
    confirmations.write_text("[]", encoding="utf-8")
    (tmp_path / "src" / "saxsabs" / "__init__.py").write_text(
        '__version__ = "1.9.9"\n',
        encoding="utf-8",
    )
    # Unquoted YAML scalar in CITATION.cff should still parse cleanly.
    canonical = readiness.CANONICAL_REPOSITORY
    (tmp_path / "CITATION.cff").write_text(
        f"version: 2.0.0\nrepository-code: {canonical}\nurl: {canonical}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(readiness, "ROOT", tmp_path)
    monkeypatch.setattr(readiness, "PAPER", tmp_path / "paper" / "paper.md")
    monkeypatch.setattr(readiness, "paper_word_count", lambda: 900)
    monkeypatch.setattr(readiness, "current_date", lambda: readiness.date(2026, 8, 26))
    _mock_clean_git(monkeypatch)
    monkeypatch.setattr(
        readiness.sys,
        "argv",
        [
            "check_submission_readiness.py",
            "--as-of",
            "2026-08-26",
            "--manual-confirmations",
            str(confirmations),
        ],
    )

    assert readiness.main() == 1
    out = capsys.readouterr().out
    assert "manual confirmations JSON must contain an object" in out
    assert "version metadata disagree" in out
    assert "CITATION.cff has no version" not in out


def test_paper_word_count_splits_only_on_references_heading(monkeypatch):
    class FakeCompleted:
        stdout = (
            "Summary\n\n"
            "References to prior standards appear in the body prose here.\n\n"
            "References\n\n"
            "Excluded bibliography citation entry one two three.\n"
        )

    monkeypatch.setattr(readiness.shutil, "which", lambda _name: "/usr/bin/pandoc")
    monkeypatch.setattr(readiness.subprocess, "run", lambda *args, **kwargs: FakeCompleted())
    # Body tokens: Summary + 10 body words = 11 (not truncated at "References to prior...").
    assert readiness.paper_word_count() == 11
