from __future__ import annotations

import importlib.metadata
import importlib.util
from datetime import date
from pathlib import Path
import re
import sys

import pytest

from conftest import load_repo_script
from saxsabs import __version__, read_external_1d_profile


ROOT = Path(__file__).resolve().parents[1]
_metadata = load_repo_script("_metadata.py")


def test_release_version_metadata_is_consistent(monkeypatch):
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    codemeta = _metadata.read_json_object(ROOT / "codemeta.json")
    zenodo = _metadata.read_json_object(ROOT / ".zenodo.json")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    paper = (ROOT / "paper" / "paper.md").read_text(encoding="utf-8")

    assert _metadata.read_pyproject_version(ROOT) == __version__
    assert _metadata.read_package_version(ROOT) == __version__
    assert _metadata.parse_yaml_scalar(citation, "version") == __version__
    assert codemeta["version"] == __version__
    assert zenodo["version"] == __version__
    spec = importlib.util.spec_from_file_location(
        "saxsabs_workbench_version_metadata_test",
        ROOT / "SASAbs.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert module.APP_VERSION == __version__

    class MissingSourceVersionPath:
        def __init__(self, *_parts):
            pass

        def resolve(self):
            return self

        @property
        def parent(self):
            return self

        def __truediv__(self, _part):
            return self

        def read_text(self, **_kwargs):
            raise OSError("source tree unavailable")

    version_fn = module._read_package_version
    version_module = sys.modules.get(version_fn.__module__, module)
    monkeypatch.setattr(version_module, "Path", MissingSourceVersionPath)
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda distribution: __version__ if distribution == "saxsabs" else "",
    )
    assert version_fn() == __version__
    changelog_heading = re.search(
        rf"(?m)^## \[{re.escape(__version__)}\] - (?:Unreleased|\d{{4}}-\d{{2}}-\d{{2}})$",
        changelog,
    )
    assert changelog_heading is not None
    heading_value = changelog_heading.group(0).rsplit(" - ", 1)[1]
    if heading_value != "Unreleased":
        assert date.fromisoformat(heading_value).isoformat() == heading_value
    assert '"Development Status :: 4 - Beta"' in pyproject
    assert '"Development Status :: 5 - Production/Stable"' not in pyproject
    assert f'"Concept DOI" = "{_metadata.CONCEPT_DOI_URL}"' in pyproject
    assert "\nDOI = " not in pyproject
    canonical = _metadata.CANONICAL_REPOSITORY
    concept_doi = _metadata.CONCEPT_DOI
    assert _metadata.parse_yaml_scalar(citation, "repository-code") == canonical
    assert _metadata.parse_yaml_scalar(citation, "url") == canonical
    assert concept_doi not in citation
    assert codemeta["identifier"] == canonical
    assert codemeta["url"] == canonical
    assert codemeta["codeRepository"] == canonical
    assert zenodo["related_identifiers"] == [
        {
            "relation": "isSupplementTo",
            "identifier": canonical,
        },
        {
            "relation": "isVersionOf",
            "identifier": concept_doi,
            "scheme": "doi",
        },
    ]
    paper_title = _metadata.parse_paper_title(paper)
    assert paper_title is not None
    assert zenodo["title"] == paper_title


def test_source_distribution_manifest_includes_release_metadata():
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    included = {
        line.removeprefix("include ").strip()
        for line in manifest
        if line.startswith("include ")
    }
    assert {
        "CHANGELOG.md",
        "CITATION.cff",
        "codemeta.json",
        ".zenodo.json",
        "CODE_OF_CONDUCT.md",
        "CONTRIBUTING.md",
        "LICENSE",
        "SASAbs.py",
        "saxs_mpl_style.py",
        "saxs_gui_help.py",
        ".github/workflows/ci.yml",
        ".github/workflows/release.yml",
    } <= included
    assert "recursive-include assets *.md *.png *.svg *.txt" in manifest
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"Pillow>=' in pyproject


def test_release_smoke_isolated_from_checkout_source():
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(
        encoding="utf-8"
    )
    ci_workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    example = (
        ROOT / "examples" / "minimal_2d" / "run_minimal_2d_pipeline.py"
    ).read_text(encoding="utf-8")

    assert 'smoke_dir="$(mktemp -d)"' in workflow
    assert 'cd "$smoke_dir"' in workflow
    assert '"site-packages" not in module_path.parts' in workflow
    assert 'python scripts/validate_release_metadata.py --tag "$GITHUB_REF_NAME"' in workflow
    assert "$RUNNER_TEMP/saxsabs-release-smoke" in workflow
    assert ".release-smoke" not in workflow
    for wf in (workflow, ci_workflow):
        assert "import saxs_gui_help" in wf
        assert '"$smoke_workbench" --version' in wf
        assert "run_minimal_2d_pipeline.py --output-dir outputs" in wf
    for lint_target in ("saxs_gui_help.py", "saxsabs_workbench.py", "saxsabs_workbench.pyw", "examples"):
        assert lint_target in workflow
    assert "sys.path.insert" not in example


def test_api_docs_cover_batch_cli_fluorescence_options():
    from saxsabs.cli import build_parser

    api_doc = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
    parser = build_parser()
    subcommands = next(
        action.choices
        for action in parser._actions
        if hasattr(action, "choices") and isinstance(action.choices, dict)
    )
    for command_name in ("calibrate-1d-batch", "calibrate-2d-batch"):
        subparser = subcommands[command_name]
        options = [
            opt
            for action in subparser._actions
            for opt in action.option_strings
            if opt.startswith("--") and opt != "--help"
        ]
        missing = [opt for opt in options if opt not in api_doc]
        assert missing == [], f"{command_name} CLI options missing from docs/api.md: {missing}"


def test_ci_runs_for_submission_branch_and_manual_dispatch():
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    assert "branches: [main, joss-submission]" in workflow
    assert "workflow_dispatch:" in workflow


def test_submission_readiness_gate_is_packaged_and_fail_closed(tmp_path: Path):
    script = (ROOT / "scripts" / "check_submission_readiness.py").read_text(
        encoding="utf-8"
    )
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")

    assert 'paper.count("[Author input required before submission:")' in script
    assert "750 <= words <= 1750" in script
    assert "EARLIEST_SUBMISSION_DATE = date(2026, 8, 26)" in script
    assert "corresponding_count != 1 and not args.allow_author_placeholders" in script
    assert "author_email_present = bool(" in script
    assert "paper has missing bibliography keys" in script
    assert "README local target does not exist" in script
    assert "generated cache/build directories remain" in script
    assert "strict mode requires --manual-confirmations JSON" in script
    assert '"repository_identity_confirmed"' in script
    assert "no valid Actions run URL for the " in script
    assert "manual confirmation commit does not match current HEAD" in script
    assert "strict mode requires a clean Git worktree" in script
    assert "recursive-include scripts *.py" in manifest

    # Verify Workbench K-only provenance enforcement through runtime APIs rather than
    # grepping root SASAbs.py source text (compatible with modularized saxsabs.workbench).
    import SASAbs

    app = SASAbs.SAXSAbsWorkbenchApp.__new__(SASAbs.SAXSAbsWorkbenchApp)
    base_profile = {
        "intensity_state": "relative",
        "operator_provenance": {
            "intensity_state": "relative",
            "corrections_applied": '["thickness"]',
        },
    }
    with pytest.raises(ValueError, match="K-only scaling requires positive thickness_cm provenance"):
        app.require_relative_external_profile_for_scaling(
            base_profile, "sample.dat", correction_mode="k_only"
        )

    missing_source = {
        "intensity_state": "relative",
        "operator_provenance": {
            "intensity_state": "relative",
            "corrections_applied": '["thickness"]',
            "thickness_cm": "0.10",
        },
    }
    with pytest.raises(ValueError, match="K-only scaling requires thickness_source provenance"):
        app.require_relative_external_profile_for_scaling(
            missing_source, "sample.dat", correction_mode="k_only"
        )

    profile_path = tmp_path / "relative_with_thickness.csv"
    profile_path.write_text(
        "# intensity_state: relative\n"
        '# corrections_applied: ["thickness"]\n'
        "# Thickness_cm: 0.12\n"
        "# Thickness_source: micrometer\n"
        "q,i\n0.01,10.0\n0.02,8.0\n0.03,6.0\n",
        encoding="utf-8",
    )
    parsed = read_external_1d_profile(profile_path)
    assert parsed["operator_provenance"]["thickness_cm"] == "0.12"
    assert parsed["operator_provenance"]["thickness_source"] == "micrometer"
    assessment = app.require_relative_external_profile_for_scaling(
        parsed, profile_path.name, correction_mode="k_only"
    )
    assert assessment.state.value == "relative"


def test_shared_metadata_helper_matches_shipped_files():
    assert (ROOT / "scripts" / "_metadata.py").is_file()
    assert _metadata.read_pyproject_version(ROOT) == __version__
    assert _metadata.read_package_version(ROOT) == __version__
    assert _metadata.parse_paper_title((ROOT / "paper" / "paper.md").read_text(encoding="utf-8"))
    for script_name in (
        "check_submission_readiness.py",
        "validate_release_metadata.py",
        "build_release_notes.py",
    ):
        script = load_repo_script(script_name)
        assert script._metadata.read_pyproject_version(ROOT) == __version__
