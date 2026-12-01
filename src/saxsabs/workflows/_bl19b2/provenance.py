"""BL19B2 processing signature, software/git provenance, and PowerShell rerun builder."""

from __future__ import annotations

import datetime as _dt
import json
import math
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .common import (
    BL19B2Abs2DConfig,
    FORMULA_VERSION,
    MaskInfo,
    ProvenancePaths,
    ReferencePaths,
    RunControlInputs,
    SCHEMA_VERSION,
    StandardCalibration,
    UNCERTAINTY_MASK_POLICY,
    _facade_attr,
    _file_sha256,
    _json_safe,
    _optional_path_text,
    _package_version,
    _processing_signature_digest,
    _stable_file_fingerprint,
    _staged_frame_path,
    _write_json,
)
from .control_inputs import (
    _control_inputs_provenance_payload,
    _control_inputs_signature_payload,
    _load_run_control_inputs,
)
from .uncertainty import (
    _k_calibration_contract,
    _k_estimation_diagnostics,
    _uncertainty_input_payload,
)


def build_processing_signature(
    config: BL19B2Abs2DConfig,
    *,
    mask_info: MaskInfo,
    calibration: StandardCalibration,
    safe_poni_path: Path,
    reference_paths: ReferencePaths,
    reference_identities: dict[str, dict[str, Any]] | None = None,
    control_inputs: RunControlInputs | None = None,
) -> tuple[str, dict[str, Any]]:
    monitor_mode = str(config.monitor_mode).strip().lower()
    if control_inputs is None:
        load_controls = _facade_attr("_load_run_control_inputs", _load_run_control_inputs)
        control_inputs = load_controls(config)
    fingerprint_fn = _facade_attr("_stable_file_fingerprint", _stable_file_fingerprint)

    def _reference_sha256(name: str, path: Path) -> str:
        if reference_identities is not None:
            identity = reference_identities.get(name)
            if identity is None or not isinstance(identity.get("sha256"), str):
                raise ValueError(f"missing captured source identity for {name}")
            return str(identity["sha256"])
        return str(fingerprint_fn(path)["sha256"])

    reference_payload = {
        "dark": {
            "path": str(reference_paths.dark),
            "sha256": _reference_sha256("dark", reference_paths.dark),
        },
        "background": {
            "path": str(reference_paths.background),
            "sha256": _reference_sha256("background", reference_paths.background),
        },
        "standard": {
            "path": str(reference_paths.standard),
            "sha256": _reference_sha256("standard", reference_paths.standard),
        },
        "direct": {
            "path": str(reference_paths.direct or ""),
            "sha256": str(fingerprint_fn(reference_paths.direct)["sha256"])
            if reference_paths.direct is not None and reference_paths.direct.is_file()
            else "",
        },
    }
    payload = {
        "run_control_inputs": _control_inputs_signature_payload(control_inputs),
        "schema": SCHEMA_VERSION,
        "formula_version": FORMULA_VERSION,
        "geometry_source": (
            "pydidas_cali_yaml" if config.pydidas_cali_yaml is not None else "poni"
        ),
        "safe_poni_checksum_sha256": _file_sha256(safe_poni_path),
        "monitor_mode": monitor_mode,
        "normalization_formula": (
            "exposure_s * MON * ABS" if monitor_mode == "rate" else "MON * ABS"
        ),
        "dark_scaling": "exposure_matched",
        "uncertainty_mask_policy": UNCERTAINTY_MASK_POLICY,
        "mu_cm_inv": config.mu_cm_inv,
        "sample_thickness_cm": config.sample_thickness_cm,
        "transmission_abs_uncertainty": config.transmission_abs_uncertainty,
        **_uncertainty_input_payload(config),
        "alpha": float(config.alpha),
        "q_window": [float(config.q_window[0]), float(config.q_window[1])],
        "npt": int(config.npt),
        "dtype": config.dtype,
        "standard_key": config.standard_key,
        "standard_thickness_cm": float(calibration.standard_thickness_cm),
        "standard_thickness_source": calibration.standard_thickness_source,
        "standard_calibration": _k_calibration_contract(calibration, require_complete=True),
        "correct_solid_angle_for_k": bool(config.correct_solid_angle_for_k),
        "polarization_factor": config.polarization_factor,
        "mask_checksum_sha256": mask_info.checksum_sha256,
        "dark_hot_pixel_threshold": float(config.dark_hot_pixel_threshold),
        "reference_files": reference_payload,
    }
    return _processing_signature_digest(payload), payload


def _provenance_paths(out_root: Path) -> ProvenancePaths:
    config_dir = out_root / "config"
    return ProvenancePaths(
        run_command=config_dir / "run_command.ps1",
        processing_environment=config_dir / "processing_environment.json",
        code_state=config_dir / "code_state.txt",
        provenance_summary=config_dir / "provenance_summary.json",
    )


def collect_software_versions() -> dict[str, Any]:
    try:
        import saxsabs

        saxsabs_version = getattr(saxsabs, "__version__", None)
    except Exception:
        saxsabs_version = _package_version("saxsabs")
    packages = {
        "saxsabs": saxsabs_version,
        "numpy": np.__version__,
        "pyFAI": _package_version("pyFAI"),
        "fabio": _package_version("fabio"),
        "h5py": _package_version("h5py"),
        "tifffile": _package_version("tifffile"),
        "matplotlib": _package_version("matplotlib"),
    }
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
    }


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _git_output(args: list[str], cwd: Path, *, timeout_s: int = 30) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
    except Exception as exc:
        return f"<git command failed: {exc}>"
    text = (result.stdout or "").strip()
    if result.returncode != 0:
        err = (result.stderr or "").strip()
        return text or f"<git {' '.join(args)} failed: {err}>"
    return text


def collect_code_state(repo_root: Path | None = None) -> dict[str, Any]:
    root = Path(repo_root) if repo_root is not None else _default_repo_root()
    if not (root / ".git").exists():
        return {
            "repo_root": str(root),
            "available": False,
            "status": "unknown",
            "reason": ".git directory not found",
        }
    status_short = _git_output(["status", "--short"], root)
    dirty = bool(status_short.strip())
    untracked_files = (
        _git_output(["ls-files", "--others", "--exclude-standard"], root) if dirty else ""
    )
    untracked_snapshots: list[dict[str, str]] = []
    for rel_path in [line.strip() for line in untracked_files.splitlines() if line.strip()]:
        candidate = root / rel_path
        if candidate.suffix.lower() not in (".py", ".md", ".yml", ".yaml", ".toml", ".txt"):
            continue
        try:
            if candidate.is_file() and candidate.stat().st_size <= 256_000:
                untracked_snapshots.append(
                    {
                        "path": rel_path,
                        "content": candidate.read_text(encoding="utf-8", errors="replace"),
                    }
                )
        except OSError:
            continue
    return {
        "repo_root": str(root),
        "available": True,
        "branch": _git_output(["branch", "--show-current"], root),
        "commit": _git_output(["rev-parse", "HEAD"], root),
        "status": "dirty" if dirty else "clean",
        "status_short": status_short,
        "diff_stat": _git_output(["diff", "--stat"], root) if dirty else "",
        "diff": _git_output(["diff"], root, timeout_s=120) if dirty else "",
        "untracked_files": untracked_files,
        "untracked_file_snapshots": untracked_snapshots,
    }


def format_code_state_text(code_state: dict[str, Any]) -> str:
    lines = [
        "# SAXSAbs code state",
        f"generated_at: {_dt.datetime.now().isoformat(timespec='seconds')}",
        f"repo_root: {code_state.get('repo_root', '')}",
        f"available: {code_state.get('available', '')}",
        f"branch: {code_state.get('branch', '')}",
        f"commit: {code_state.get('commit', '')}",
        f"status: {code_state.get('status', '')}",
        "",
        "## git status --short",
        str(code_state.get("status_short", "")),
        "",
        "## git diff --stat",
        str(code_state.get("diff_stat", "")),
        "",
        "## untracked files",
        str(code_state.get("untracked_files", "")),
        "",
        "## git diff",
        str(code_state.get("diff", "")),
        "",
        "## untracked file snapshots",
    ]
    for item in code_state.get("untracked_file_snapshots", []) or []:
        lines.extend(
            [
                f"### {item.get('path', '')}",
                "```",
                str(item.get("content", "")),
                "```",
                "",
            ]
        )
    return "\n".join(lines)


def _ps_single_quote(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _format_cli_float(value: float) -> str:
    """Format a finite float losslessly so rerun commands preserve signatures."""
    numeric = float(value)
    if math.isfinite(numeric) and numeric.is_integer() and abs(numeric) < 1e15:
        return str(int(numeric))
    return repr(numeric)


def _rerun_hash_preflight_lines(
    *, variable: str, path: Path, expected_sha256: str, label: str
) -> list[str]:
    expected_variable = f"expected{variable[0].upper()}{variable[1:]}Sha256"
    actual_variable = f"actual{variable[0].upper()}{variable[1:]}Sha256"
    return [
        f"${variable} = {_ps_single_quote(path)}",
        f"${expected_variable} = {_ps_single_quote(expected_sha256)}",
        (
            f"if (-not (Test-Path -LiteralPath ${variable} -PathType Leaf)) "
            f"{{ throw {_ps_single_quote(label + ' is missing or not a file')} }}"
        ),
        (
            f"${actual_variable} = (Get-FileHash -Algorithm SHA256 "
            f"-LiteralPath ${variable}).Hash.ToLowerInvariant()"
        ),
        (
            f"if (${actual_variable} -ne ${expected_variable}) "
            f"{{ throw {_ps_single_quote(label + ' SHA256 mismatch')} }}"
        ),
    ]


def build_rerun_command(
    config: BL19B2Abs2DConfig,
    *,
    poni_path: Path | None = None,
    control_inputs: RunControlInputs | None = None,
) -> str:
    qmin, qmax = config.q_window
    monitor_mode = str(config.monitor_mode).strip().lower()
    lines = ["$env:PYTHONPATH='src'"]
    if control_inputs is not None:
        include = control_inputs.include_manifest
        derivation = control_inputs.thickness_derivation
        if include is not None:
            include_path = Path(
                config.include_manifest_path
                or include.copied_path
                or include.source_path
            )
            lines.extend(
                _rerun_hash_preflight_lines(
                    variable="includeManifest",
                    path=include_path,
                    expected_sha256=include.sha256,
                    label="include manifest",
                )
            )
        if derivation is not None:
            derivation_path = Path(
                config.thickness_derivation_path
                or derivation.copied_path
                or derivation.source_path
            )
            lines.extend(
                _rerun_hash_preflight_lines(
                    variable="thicknessDerivation",
                    path=derivation_path,
                    expected_sha256=derivation.sha256,
                    label="thickness derivation",
                )
            )
    lines.extend(
        [
            f"& {_ps_single_quote(sys.executable)} -m saxsabs.cli bl19b2-abs2d `",
            f"  --input-root {_ps_single_quote(Path(config.input_root))} `",
        ]
    )
    if config.pydidas_cali_yaml is not None:
        lines.append(
            f"  --pydidas-cali-yaml {_ps_single_quote(Path(config.pydidas_cali_yaml))} `"
        )
    else:
        source_poni = Path(poni_path) if poni_path is not None else Path(config.poni_path)
        lines.append(f"  --poni {_ps_single_quote(source_poni)} `")
    if config.mask_path is not None:
        lines.append(f"  --mask {_ps_single_quote(Path(config.mask_path))} `")
    if config.dark_path is not None:
        lines.append(f"  --dark {_ps_single_quote(Path(config.dark_path))} `")
    if config.background_path is not None:
        lines.append(f"  --background {_ps_single_quote(Path(config.background_path))} `")
    if config.standard_path is not None:
        lines.append(f"  --standard {_ps_single_quote(Path(config.standard_path))} `")
    if config.direct_path is not None:
        lines.append(f"  --direct-beam {_ps_single_quote(Path(config.direct_path))} `")
    if config.include_manifest_path is not None:
        lines.append(
            f"  --include-manifest {_ps_single_quote(Path(config.include_manifest_path))} `"
        )
    if config.thickness_derivation_path is not None:
        lines.append(
            "  --thickness-derivation-json "
            f"{_ps_single_quote(Path(config.thickness_derivation_path))} `"
        )
    lines.extend(
        [
            f"  --output-root {_ps_single_quote(config.resolved_output_root())} `",
            f"  --monitor-mode {monitor_mode} `",
            f"  --alpha {_format_cli_float(config.alpha)} `",
            f"  --qmin {_format_cli_float(qmin)} `",
            f"  --qmax {_format_cli_float(qmax)} `",
            f"  --npt {int(config.npt)} `",
            f"  --dtype {config.dtype} `",
            f"  --standard-key {_ps_single_quote(config.standard_key)} `",
            (
                "  --correct-solid-angle-for-k `"
                if config.correct_solid_angle_for_k
                else "  --no-correct-solid-angle-for-k `"
            ),
            (
                "  --no-polarization-correction `"
                if config.polarization_factor is None
                else f"  --polarization-factor {_format_cli_float(config.polarization_factor)} `"
            ),
            f"  --dark-hot-pixel-threshold {_format_cli_float(config.dark_hot_pixel_threshold)}",
        ]
    )
    lines[-1] += " `"
    if config.mu_cm_inv is not None:
        lines.append(f"  --mu {_format_cli_float(config.mu_cm_inv)}")
    else:
        lines.append(
            f"  --sample-thickness-cm {_format_cli_float(config.sample_thickness_cm)}"
        )
    if config.transmission_abs_uncertainty is not None:
        lines[-1] += " `"
        lines.append(
            "  --transmission-abs-uncertainty "
            f"{_format_cli_float(config.transmission_abs_uncertainty)}"
        )
    uncertainty_cli = (
        (
            "--standard-transmission-abs-uncertainty",
            config.standard_transmission_abs_uncertainty,
        ),
        (
            "--standard-monitor-relative-standard-uncertainty",
            config.standard_monitor_relative_standard_uncertainty,
        ),
        (
            "--calibration-background-monitor-relative-standard-uncertainty",
            config.calibration_background_monitor_relative_standard_uncertainty,
        ),
        ("--system-coverage-factor", config.system_coverage_factor),
        (
            "--monitor-relative-standard-uncertainty",
            config.monitor_relative_standard_uncertainty,
        ),
        (
            "--sample-thickness-relative-standard-uncertainty",
            config.sample_thickness_relative_standard_uncertainty,
        ),
        (
            "--standard-thickness-relative-standard-uncertainty",
            config.standard_thickness_relative_standard_uncertainty,
        ),
        ("--mu-relative-standard-uncertainty", config.mu_relative_standard_uncertainty),
        ("--alpha-standard-uncertainty", config.alpha_standard_uncertainty),
    )
    for option, value in uncertainty_cli:
        if value is not None:
            lines[-1] += " `"
            lines.append(f"  {option} {_format_cli_float(value)}")
    if config.standard_thickness_cm is not None:
        lines[-1] += " `"
        lines.append(
            f"  --standard-thickness-cm {_format_cli_float(config.standard_thickness_cm)}"
        )

    execution_options = []
    if config.max_frames is not None:
        execution_options.append(f"--max-frames {int(config.max_frames)}")
    if config.dry_run:
        execution_options.append("--dry-run")
    if config.overwrite:
        execution_options.append("--overwrite")
    if not config.write_preview:
        execution_options.append("--no-preview")
    for option in execution_options:
        lines[-1] += " `"
        lines.append(f"  {option}")
    return "\n".join(lines) + "\n"


def write_provenance_package(
    *,
    config: BL19B2Abs2DConfig,
    safe_poni_path: Path,
    reference_paths: ReferencePaths,
    mask_info: MaskInfo,
    calibration: StandardCalibration,
    processing_signature: str,
    signature_payload: dict[str, Any],
    counts: dict[str, int],
    software_versions: dict[str, Any],
    code_state: dict[str, Any],
    run_status: str,
    control_inputs: RunControlInputs | None = None,
    compute_info: dict[str, Any] | None = None,
) -> ProvenancePaths:
    out_root = config.resolved_output_root()
    paths = _provenance_paths(out_root)
    package_root = out_root.resolve()

    def generated(path: Path) -> str:
        return path.resolve().relative_to(package_root).as_posix()

    paths.run_command.parent.mkdir(parents=True, exist_ok=True)
    if control_inputs is None:
        load_controls = _facade_attr("_load_run_control_inputs", _load_run_control_inputs)
        control_inputs = load_controls(config)
    paths.run_command.write_text(
        build_rerun_command(
            config,
            poni_path=safe_poni_path,
            control_inputs=control_inputs,
        ),
        encoding="utf-8",
    )
    _write_json(paths.processing_environment, software_versions)
    paths.code_state.write_text(format_code_state_text(code_state), encoding="utf-8")
    summary = {
        "run_control_inputs": _control_inputs_provenance_payload(control_inputs),
        "schema": SCHEMA_VERSION,
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "run_status": run_status,
        "input_root": str(Path(config.input_root)),
        "output_root": str(out_root),
        "source_poni_path": _optional_path_text(config.poni_path),
        "pydidas_cali_yaml": _optional_path_text(config.pydidas_cali_yaml),
        "safe_poni_path": generated(safe_poni_path),
        "references": {
            "dark": str(reference_paths.dark),
            "background": str(reference_paths.background),
            "standard": str(reference_paths.standard),
            "direct": str(reference_paths.direct or ""),
            "user_mask": str(reference_paths.mask or ""),
        },
        "mask": {
            "npy": generated(mask_info.npy_path),
            "edf": generated(mask_info.edf_path),
            "checksum_sha256": mask_info.checksum_sha256,
            "user_mask_pixels": mask_info.user_mask_pixels,
            "detector_mask_pixels": mask_info.detector_mask_pixels,
            "dark_hot_pixels": mask_info.dark_hot_pixels,
            "combined_mask_pixels": mask_info.combined_mask_pixels,
        },
        "processing_signature": processing_signature,
        "processing_signature_payload": signature_payload,
        "uncertainty_inputs": _uncertainty_input_payload(config),
        "k_estimation_diagnostics": _json_safe(
            _k_estimation_diagnostics(calibration)
        ),
        "standard_calibration": {
            **_k_calibration_contract(calibration, require_complete=True),
            "q_min_overlap": calibration.q_min_overlap,
            "q_max_overlap": calibration.q_max_overlap,
            "points_used": calibration.points_used,
            "points_total": calibration.points_total,
            "standard_thickness_cm": calibration.standard_thickness_cm,
            "standard_thickness_source": calibration.standard_thickness_source,
        },
        "counts": dict(counts),
        "software_versions": software_versions,
        **({"compute": dict(compute_info)} if compute_info is not None else {}),
        "code_state": {
            "status": code_state.get("status"),
            "branch": code_state.get("branch"),
            "commit": code_state.get("commit"),
            "repo_root": code_state.get("repo_root"),
            "details": str(paths.code_state),
        },
        "files": {
            "run_command": generated(paths.run_command),
            "processing_environment": generated(paths.processing_environment),
            "code_state": generated(paths.code_state),
            "provenance_summary": generated(paths.provenance_summary),
        },
    }
    _write_json(paths.provenance_summary, summary)
    return paths


def build_provenance_metadata(
    *,
    provenance_paths: ProvenancePaths,
    software_versions: dict[str, Any],
    code_state: dict[str, Any],
) -> dict[str, Any]:
    return {
        "software_versions": software_versions,
        "code_state_ref": str(provenance_paths.code_state),
        "code_state_status": code_state.get("status", "unknown"),
        "provenance": {
            "run_command": str(provenance_paths.run_command),
            "processing_environment": str(provenance_paths.processing_environment),
            "code_state": str(provenance_paths.code_state),
            "provenance_summary": str(provenance_paths.provenance_summary),
        },
    }


def update_metadata_provenance(
    metadata_path: Path,
    *,
    provenance_paths: ProvenancePaths,
    software_versions: dict[str, Any],
    code_state: dict[str, Any],
) -> None:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["last_resume_validation"] = {
        "validated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "validated_by": build_provenance_metadata(
            provenance_paths=provenance_paths,
            software_versions=software_versions,
            code_state=code_state,
        ),
    }
    staged = _staged_frame_path(metadata_path)
    try:
        _write_json(staged, metadata)
        staged.replace(metadata_path)
    finally:
        staged.unlink(missing_ok=True)
