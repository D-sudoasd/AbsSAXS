"""BL19B2 journaled publication recovery and existing-output resume validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from saxsabs.io.detector_images import load_detector_image
from .common import (
    FORMULA_VERSION,
    INTENSITY_UNIT,
    OutputPaths,
    SCHEMA_VERSION,
    UNCERTAINTY_MASK_POLICY,
    _PreMutationValidationError,
    _UNCERTAINTY_DATASETS,
    _array_sha256,
    _facade_attr,
    _file_sha256,
    _frame_signature,
    _processing_signature_digest,
    _staged_frame_path,
    _write_json,
)
from .geometry import _source_identity, build_output_paths
from .outputs import _edf_optional_float, write_preview_png
from .uncertainty import _k_calibration_contract


def _validate_resumed_array(
    image: np.ndarray,
    *,
    metadata: dict[str, Any],
    label: str,
    package_root: Path | None = None,
) -> None:
    arr = np.asarray(image)
    image_meta = metadata.get("output_image", {})
    expected_shape = tuple(image_meta.get("shape", ()))
    expected_dtype = str(image_meta.get("dtype", ""))
    expected_sha = str(image_meta.get("sha256", ""))
    if not expected_shape or arr.shape != expected_shape:
        raise ValueError(f"existing {label} shape mismatch: {arr.shape} vs {expected_shape}")
    if not expected_dtype or arr.dtype.name != expected_dtype:
        raise ValueError(
            f"existing {label} dtype mismatch: {arr.dtype.name} vs {expected_dtype}"
        )
    if not expected_sha or _array_sha256(arr) != expected_sha:
        raise ValueError(f"existing {label} detector image checksum mismatch")
    finite = np.isfinite(arr)
    if np.all(finite):
        return
    raw_mask_path = Path(str(metadata.get("mask", {}).get("npy", "")))
    mask_path = (
        raw_mask_path
        if raw_mask_path.is_absolute() or package_root is None
        else package_root / raw_mask_path
    )
    try:
        mask = np.load(mask_path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"existing {label} contains non-finite values and mask is unreadable"
        ) from exc
    if mask.shape != arr.shape or np.any(~finite[mask == 0]):
        raise ValueError(f"existing {label} contains non-finite unmasked detector values")


def _package_root_from_output_paths(paths: OutputPaths) -> Path:
    """Infer package root without confusing an input folder named ``metadata``."""
    metadata_path = paths.metadata.resolve()
    h5_path = paths.h5.resolve()
    edf_path = paths.edf.resolve()
    for candidate in (paths.metadata.parent, *paths.metadata.parents):
        if candidate.name.casefold() == "metadata":
            root = candidate.parent.resolve()
            try:
                metadata_path.relative_to(root / "metadata")
                h5_path.relative_to(root / "images_h5")
                edf_path.relative_to(root / "images_edf")
            except ValueError:
                continue
            return root
    raise ValueError(f"cannot infer BL19B2 package root from metadata path: {paths.metadata}")


def _resolve_generated_output_path(
    value: str,
    *,
    package_root: Path,
    expected: Path,
    label: str,
) -> Path:
    """Resolve a generated output pointer while accepting old absolute packages."""
    recorded = Path(value)
    resolved = (
        recorded if recorded.is_absolute() else package_root / recorded
    ).resolve()
    if resolved != expected.resolve():
        raise ValueError(f"existing output path mismatch for {label}: {value!r}")
    return resolved


def _validate_existing_outputs(paths: OutputPaths, metadata: dict[str, Any]) -> np.ndarray:
    package_root = _package_root_from_output_paths(paths)
    outputs = metadata.get("outputs", {})
    external_k_contract = _k_calibration_contract(
        metadata.get("absolute_calibration", {}),
        require_complete=True,
    )
    for key, expected_path in (
        ("hdf5", paths.h5),
        ("edf", paths.edf),
        ("metadata", paths.metadata),
    ):
        recorded = str(outputs.get(key, ""))
        if not recorded:
            raise ValueError(f"existing output path mismatch for {key}: {recorded!r}")
        _resolve_generated_output_path(
            recorded,
            package_root=package_root,
            expected=expected_path,
            label=key,
        )
    for label, path, key in (
        ("HDF5", paths.h5, "hdf5_sha256"),
        ("EDF", paths.edf, "edf_sha256"),
    ):
        expected = str(outputs.get(key, ""))
        if not expected or _file_sha256(path) != expected:
            raise ValueError(f"existing {label} file checksum mismatch or missing")

    try:
        import h5py

        with h5py.File(str(paths.h5), "r") as h5:
            entry = h5["entry"]
            dataset = h5["entry/data/I_abs_2d"]
            if entry.attrs.get("schema") != SCHEMA_VERSION:
                raise ValueError("existing HDF5 internal schema mismatch")
            if entry.attrs.get("formula_version") != FORMULA_VERSION:
                raise ValueError("existing HDF5 formula version mismatch")
            if entry.attrs.get("processing_signature") != metadata.get("processing_signature"):
                raise ValueError("existing HDF5 processing signature mismatch")
            if entry.attrs.get("frame_signature") != metadata.get("frame_signature"):
                raise ValueError("existing HDF5 frame signature mismatch")
            selection = metadata.get("sample_selection") or {}
            derivation = metadata.get("thickness", {}).get("derivation") or {}
            if str(entry.attrs.get("include_manifest_sha256", "")) != str(
                selection.get("sha256", "")
            ):
                raise ValueError("existing HDF5 include manifest checksum mismatch")
            if str(entry.attrs.get("thickness_derivation_sha256", "")) != str(
                derivation.get("sha256", "")
            ):
                raise ValueError("existing HDF5 thickness derivation checksum mismatch")
            if dataset.attrs.get("units") != INTENSITY_UNIT:
                raise ValueError("existing HDF5 intensity unit mismatch")
            embedded_raw = h5["entry/metadata_json"][()]
            if isinstance(embedded_raw, bytes):
                embedded_raw = embedded_raw.decode("utf-8")
            embedded_metadata = json.loads(str(embedded_raw))
            embedded_k_contract = _k_calibration_contract(
                embedded_metadata.get("absolute_calibration", {}),
                require_complete=True,
            )
            if embedded_k_contract != external_k_contract:
                raise ValueError("existing HDF5 K calibration uncertainty mismatch")
            if embedded_metadata.get("uncertainty") != metadata.get("uncertainty"):
                raise ValueError("existing HDF5 uncertainty metadata mismatch")
            attr_k_contract = json.loads(str(entry.attrs.get("k_calibration_json", "")))
            if attr_k_contract != external_k_contract:
                raise ValueError("existing HDF5 K calibration attribute mismatch")
            h5_image = dataset[()]
            uncertainty_group = h5["entry/data/uncertainty"]
            if uncertainty_group.attrs.get("schema") != SCHEMA_VERSION:
                raise ValueError("existing HDF5 uncertainty schema mismatch")
            if uncertainty_group.attrs.get("formula_version") != FORMULA_VERSION:
                raise ValueError("existing HDF5 uncertainty formula version mismatch")
            expected_mask_policy = str(
                metadata.get("uncertainty", {}).get(
                    "mask_policy", UNCERTAINTY_MASK_POLICY
                )
            )
            if uncertainty_group.attrs.get("mask_policy") != expected_mask_policy:
                raise ValueError("existing HDF5 uncertainty mask policy mismatch")
            uncertainty_status = str(
                metadata.get("uncertainty", {}).get("status", "unknown")
            )
            if uncertainty_group.attrs.get("status") != uncertainty_status:
                raise ValueError("existing HDF5 uncertainty status mismatch")
            expanded_status = str(
                metadata.get("uncertainty", {}).get(
                    "expanded_status", "unavailable"
                )
            )
            if uncertainty_group.attrs.get("expanded_status") != expanded_status:
                raise ValueError("existing HDF5 expanded uncertainty status mismatch")
            for dataset_name in _UNCERTAINTY_DATASETS:
                uncertainty_ds = uncertainty_group[dataset_name]
                values = uncertainty_ds[()]
                if values.shape != h5_image.shape:
                    raise ValueError(
                        f"existing HDF5 uncertainty shape mismatch for {dataset_name}"
                    )
                if values.dtype.name != "float64":
                    raise ValueError(
                        f"existing HDF5 uncertainty dtype mismatch for {dataset_name}"
                    )
                if uncertainty_ds.attrs.get("units") != INTENSITY_UNIT:
                    raise ValueError(
                        f"existing HDF5 uncertainty unit mismatch for {dataset_name}"
                    )
                if np.any(np.isinf(values)) or np.any(np.isfinite(values) & (values < 0)):
                    raise ValueError(
                        f"existing HDF5 uncertainty values invalid for {dataset_name}"
                    )
                requires_finite = (
                    uncertainty_status == "complete" and dataset_name != "expanded"
                ) or (expanded_status == "available" and dataset_name == "expanded")
                if requires_finite and not np.all(np.isfinite(values)):
                    raise ValueError(
                        f"existing complete HDF5 uncertainty contains unknown {dataset_name}"
                    )
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"existing HDF5 output is unreadable or incomplete: {paths.h5}"
        ) from exc
    _validate_resumed_array(
        h5_image,
        metadata=metadata,
        label="HDF5",
        package_root=package_root,
    )

    try:
        loaded_edf = load_detector_image(paths.edf, dtype=None)
        header = loaded_edf.header
        edf_image = np.asarray(loaded_edf.data)
        if header.get("SAXSAbsSchema") != SCHEMA_VERSION:
            raise ValueError("existing EDF internal schema mismatch")
        if header.get("FormulaVersion") != FORMULA_VERSION:
            raise ValueError("existing EDF formula version mismatch")
        if header.get("ProcessingSignature") != metadata.get("processing_signature"):
            raise ValueError("existing EDF processing signature mismatch")
        if header.get("FrameSignature") != metadata.get("frame_signature"):
            raise ValueError("existing EDF frame signature mismatch")
        selection = metadata.get("sample_selection") or {}
        derivation = metadata.get("thickness", {}).get("derivation") or {}
        if header.get("IncludeManifestSHA256", "") != str(selection.get("sha256", "")):
            raise ValueError("existing EDF include manifest checksum mismatch")
        if header.get("ThicknessDerivationSHA256", "") != str(
            derivation.get("sha256", "")
        ):
            raise ValueError("existing EDF thickness derivation checksum mismatch")
        if header.get("IntensityUnit") != INTENSITY_UNIT:
            raise ValueError("existing EDF intensity unit mismatch")
        expected_k_headers = {
            "KFactor": _edf_optional_float(external_k_contract["k_factor"]),
            "KStd": _edf_optional_float(external_k_contract["k_std"]),
            "KStdMeaning": str(external_k_contract["k_std_semantics"]).replace(";", ""),
            "KStatStdU": _edf_optional_float(
                external_k_contract["k_statistical_standard_uncertainty"]
            ),
            "KStandardU": _edf_optional_float(
                external_k_contract["k_standard_uncertainty"]
            ),
            "KExpandedU": _edf_optional_float(
                external_k_contract["k_expanded_uncertainty"]
            ),
            "KCoverage": _edf_optional_float(external_k_contract["coverage_factor"]),
        }
        for key, expected in expected_k_headers.items():
            if header.get(key) != expected:
                raise ValueError(f"existing EDF K calibration uncertainty mismatch for {key}")
        expected_uncertainty_status = str(
            metadata.get("uncertainty", {}).get("status", "unknown")
        )
        if header.get("UncertaintyStatus") != expected_uncertainty_status:
            raise ValueError("existing EDF uncertainty status mismatch")
        expected_expanded_status = str(
            metadata.get("uncertainty", {}).get("expanded_status", "unavailable")
        )
        if header.get("ExpandedUStatus") != expected_expanded_status:
            raise ValueError("existing EDF expanded uncertainty status mismatch")
        uncertainty_pointer = Path(str(header.get("UncertaintyHDF5", "")))
        if (
            uncertainty_pointer.is_absolute()
            and uncertainty_pointer.resolve() != paths.h5.resolve()
        ) or (
            not uncertainty_pointer.is_absolute()
            and (package_root / uncertainty_pointer).resolve() != paths.h5.resolve()
        ):
            raise ValueError("existing EDF uncertainty HDF5 pointer mismatch")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, ValueError) and "existing EDF" in str(exc):
            raise
        raise ValueError(
            f"existing EDF output is unreadable or incomplete: {paths.edf}"
        ) from exc
    _validate_resumed_array(
        edf_image,
        metadata=metadata,
        label="EDF",
        package_root=package_root,
    )
    return h5_image


def _validate_metadata_processing_signature(metadata: dict[str, Any]) -> None:
    payload = metadata.get("processing_signature_payload")
    if not isinstance(payload, dict):
        raise ValueError("existing processing_signature_payload is missing or invalid")
    recorded_signature = metadata.get("processing_signature")
    if recorded_signature != _processing_signature_digest(payload):
        raise ValueError("existing processing signature payload digest mismatch")
    run_controls = payload.get("run_control_inputs")
    if not isinstance(run_controls, dict):
        raise ValueError("existing processing signature lacks run_control_inputs")

    selection = metadata.get("sample_selection")
    signed_selection = run_controls.get("include_manifest")
    if signed_selection is None:
        if selection is not None:
            raise ValueError("existing include manifest metadata/signature mismatch")
    elif not isinstance(signed_selection, dict) or not isinstance(selection, dict):
        raise ValueError("existing include manifest metadata/signature mismatch")
    else:
        for field_name in ("sha256", "row_count"):
            if selection.get(field_name) != signed_selection.get(field_name):
                raise ValueError(
                    f"existing include manifest {field_name} metadata/signature mismatch"
                )

    derivation = metadata.get("thickness", {}).get("derivation")
    signed_derivation = run_controls.get("thickness_derivation")
    if signed_derivation is None:
        if derivation is not None:
            raise ValueError("existing thickness derivation metadata/signature mismatch")
    elif not isinstance(signed_derivation, dict) or not isinstance(derivation, dict):
        raise ValueError("existing thickness derivation metadata/signature mismatch")
    else:
        for field_name in ("sha256", "fixed_thickness_cm", "payload"):
            if derivation.get(field_name) != signed_derivation.get(field_name):
                raise ValueError(
                    f"existing thickness derivation {field_name} metadata/signature mismatch"
                )


def _frame_qc_row_from_metadata(
    *,
    source: Path,
    rel: Path,
    paths: OutputPaths,
    expected_signature: str | None = None,
    require_preview: bool = False,
) -> dict[str, Any]:
    try:
        metadata = json.loads(paths.metadata.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"existing BL19B2 output metadata is unreadable for {rel}: {paths.metadata}"
        ) from exc
    if metadata.get("schema") != SCHEMA_VERSION:
        raise ValueError(
            "existing BL19B2 output metadata schema mismatch for "
            f"{rel}: expected {SCHEMA_VERSION}, got {metadata.get('schema')!r}"
        )
    validate_sig_fn = _facade_attr(
        "_validate_metadata_processing_signature",
        _validate_metadata_processing_signature,
    )
    source_identity_fn = _facade_attr("_source_identity", _source_identity)
    validate_outputs_fn = _facade_attr(
        "_validate_existing_outputs", _validate_existing_outputs
    )
    write_preview_fn = _facade_attr("write_preview_png", write_preview_png)

    validate_sig_fn(metadata)
    if (
        expected_signature is not None
        and metadata.get("processing_signature") != expected_signature
    ):
        raise ValueError(
            "existing BL19B2 output processing_signature mismatch for "
            f"{rel}: expected {expected_signature}, got {metadata.get('processing_signature')!r}"
        )
    uncertainty = metadata.get("uncertainty")
    if not isinstance(uncertainty, dict):
        raise ValueError(
            f"existing BL19B2 output uncertainty metadata is missing or invalid for {rel}"
        )
    if metadata.get("formula_version") != FORMULA_VERSION:
        raise ValueError(
            "existing BL19B2 output formula version mismatch for "
            f"{rel}: expected {FORMULA_VERSION}, got {metadata.get('formula_version')!r}"
        )
    current_source_identity = source_identity_fn(source)
    if metadata.get("source_identity") != current_source_identity:
        raise ValueError(f"existing BL19B2 output source identity mismatch for {rel}")
    expected_frame_signature = _frame_signature(
        str(metadata.get("processing_signature", "")),
        current_source_identity,
    )
    if metadata.get("frame_signature") != expected_frame_signature:
        raise ValueError(f"existing BL19B2 output frame signature mismatch for {rel}")
    verified_image = validate_outputs_fn(paths, metadata)
    package_root = _package_root_from_output_paths(paths)
    outputs = metadata.get("outputs", {})
    qc = metadata.get("qc", {})
    normalization = metadata.get("normalization", {})
    thickness = metadata.get("thickness", {})
    calibration = metadata.get("absolute_calibration", {})
    mask = metadata.get("mask", {})
    warnings = metadata.get("warnings", [])
    warning_text = (
        " | ".join(str(item) for item in warnings)
        if isinstance(warnings, list)
        else str(warnings)
    )
    raw_preview = str(outputs.get("preview") or paths.preview)
    preview_path = Path(raw_preview)
    if not preview_path.is_absolute():
        preview_path = package_root / preview_path
    if require_preview:
        _resolve_generated_output_path(
            str(preview_path),
            package_root=package_root,
            expected=paths.preview,
            label="preview",
        )
        preview_valid = preview_path.is_file()
        if preview_valid:
            try:
                from PIL import Image

                with Image.open(preview_path) as preview_image:
                    preview_image.verify()
                preview_sha = metadata.get("outputs", {}).get("preview_sha256")
                # Legacy previews have no content binding. Rebuild them once
                # from verified pixels before recording a reusable checksum.
                preview_valid = bool(preview_sha) and _file_sha256(preview_path) == preview_sha
            except (OSError, ValueError):
                preview_valid = False
        if not preview_valid:
            mask_path = Path(str(mask.get("npy", "")))
            if not mask_path.is_absolute():
                mask_path = package_root / mask_path
            temporary = _staged_frame_path(preview_path)
            if not write_preview_fn(
                temporary,
                verified_image,
                detector_mask=np.load(mask_path, allow_pickle=False),
                intensity_limits=(qc["p01"], qc["p995"]),
            ):
                raise ValueError(f"required preview could not be regenerated for {rel}")
            temporary.replace(preview_path)
            metadata["outputs"]["preview_sha256"] = _file_sha256(preview_path)
            metadata_stage = _staged_frame_path(paths.metadata)
            _write_json(metadata_stage, metadata)
            metadata_stage.replace(paths.metadata)
        # A previous preview repair may have been interrupted before replacing
        # its final file. The verified final pair makes these private stages obsolete.
        _staged_frame_path(paths.preview).unlink(missing_ok=True)
        _staged_frame_path(paths.metadata).unlink(missing_ok=True)
    preview = str(preview_path)
    if not preview_path.exists():
        preview = ""

    def output_path(key: str, expected: Path) -> str:
        raw = str(outputs.get(key) or expected)
        path = Path(raw)
        return str(path if path.is_absolute() else package_root / path)

    return {
        "relative_path": str(rel),
        "status": "success_existing",
        "hdf5": output_path("hdf5", paths.h5),
        "edf": output_path("edf", paths.edf),
        "metadata": output_path("metadata", paths.metadata),
        "preview": preview,
        "processing_signature": metadata.get("processing_signature", ""),
        "mask": str(mask.get("npy", "")),
        "k_factor": calibration.get("k_factor", ""),
        "k_std": calibration.get("k_std", ""),
        "k_statistical_standard_uncertainty": calibration.get(
            "k_statistical_standard_uncertainty", ""
        ),
        "k_standard_uncertainty": calibration.get("k_standard_uncertainty", ""),
        "k_expanded_uncertainty": calibration.get("k_expanded_uncertainty", ""),
        "coverage_factor": calibration.get("coverage_factor", ""),
        "thickness_cm": thickness.get("thickness_cm", ""),
        "norm_sample": normalization.get("norm_sample", ""),
        "transmission_abs": normalization.get("transmission_abs", ""),
        "uncertainty_status": uncertainty.get("status", ""),
        **qc,
        "warnings": warning_text,
    }


def _frame_journal_path(paths: OutputPaths) -> Path:
    return paths.metadata.with_name(f".saxsabs-pending-{paths.metadata.name}")


def _frame_members(paths: OutputPaths, write_preview: bool) -> dict[str, Path]:
    members = {"hdf5": paths.h5, "edf": paths.edf}
    if write_preview:
        members["preview"] = paths.preview
    # The sidecar is the commit record and is always published last.
    members["metadata"] = paths.metadata
    return members


def _cleanup_writing_stage(paths: OutputPaths) -> None:
    """Remove uncommitted per-frame staging files and journal safely."""
    for target in (paths.h5, paths.edf, paths.preview, paths.metadata):
        _staged_frame_path(target).unlink(missing_ok=True)
    journal_path = _frame_journal_path(paths)
    _staged_frame_path(journal_path).unlink(missing_ok=True)
    journal_path.unlink(missing_ok=True)


def _recover_frame_publication(
    paths: OutputPaths,
    *,
    source: Path,
    processing_signature: str,
    overwrite: bool = False,
) -> None:
    """Recover only this workflow's journaled writes, under the package lock."""
    journal_path = _frame_journal_path(paths)
    _staged_frame_path(journal_path).unlink(missing_ok=True)
    if not journal_path.exists():
        return
    try:
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"unreadable interrupted frame journal: {journal_path}") from exc
    if not isinstance(journal, dict):
        raise ValueError(f"invalid interrupted frame journal: {journal_path}")
    if journal.get("state") == "writing":
        # Publication never began. Discard uncommitted staging regardless of
        # whether the user changed configuration before retrying.
        _cleanup_writing_stage(paths)
        return
    if journal.get("processing_signature") != processing_signature:
        if overwrite:
            _cleanup_writing_stage(paths)
            return
        raise ValueError(f"interrupted frame processing signature mismatch: {source}")
    members = _frame_members(paths, bool(journal.get("write_preview", False)))
    if (
        journal.get("state") != "prepared"
        or not isinstance(journal.get("sha256"), dict)
        or set(journal["sha256"]) != set(members)
    ):
        raise ValueError(f"invalid interrupted frame journal: {journal_path}")
    metadata_stage = _staged_frame_path(paths.metadata)
    metadata_path = metadata_stage if metadata_stage.exists() else paths.metadata
    if not metadata_path.is_file():
        raise ValueError(f"interrupted frame metadata missing: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    source_identity_fn = _facade_attr("_source_identity", _source_identity)
    if metadata.get("source_identity") != source_identity_fn(source):
        raise ValueError(f"interrupted frame source identity mismatch: {source}")
    # Verify the whole prepared set before moving any member. A crash can leave
    # some members at their final paths and the remainder in staging.
    for name, target in members.items():
        staged = _staged_frame_path(target)
        candidate = staged if staged.exists() else target
        if not candidate.exists():
            raise ValueError(f"interrupted frame output missing: {candidate}")
        if candidate.is_symlink() or _file_sha256(candidate) != journal["sha256"][name]:
            raise ValueError(f"interrupted frame checksum mismatch: {candidate}")
        if staged.exists() and target.exists() and not journal.get("overwrite", False):
            if _file_sha256(target) != journal["sha256"][name]:
                raise FileExistsError(
                    f"unexpected existing output during frame recovery: {target}"
                )
    for target in members.values():
        staged = _staged_frame_path(target)
        if staged.exists():
            staged.replace(target)
    journal_path.unlink()


def _has_existing_formal_package(out_root: Path) -> bool:
    if (out_root / ".saxsabs-incomplete").exists():
        return True
    if (out_root / "manifests" / "processing_manifest.csv").exists():
        return True
    metadata_dir = out_root / "metadata"
    if metadata_dir.is_dir():
        return any(path.is_file() for path in metadata_dir.rglob("*.json"))
    return False


def _precheck_existing_formal_outputs(
    *,
    out_root: Path,
    input_root: Path,
    valid_samples: list[Path],
    processing_signature: str,
) -> None:
    """Fail closed before mutating config/manifests when existing outputs disagree."""
    provenance_summary = out_root / "config" / "provenance_summary.json"
    if provenance_summary.is_file():
        try:
            summary_doc = json.loads(provenance_summary.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _PreMutationValidationError(
                f"existing BL19B2 provenance summary is unreadable: {provenance_summary}"
            ) from exc
        if isinstance(summary_doc, dict):
            existing_sig = summary_doc.get("processing_signature")
            if existing_sig and existing_sig != processing_signature:
                raise _PreMutationValidationError(
                    "existing BL19B2 output processing_signature mismatch: "
                    f"expected {processing_signature}, got {existing_sig!r}"
                )

    validate_sig_fn = _facade_attr(
        "_validate_metadata_processing_signature",
        _validate_metadata_processing_signature,
    )
    for source in valid_samples:
        rel = source.relative_to(input_root)
        paths = build_output_paths(source, input_root=input_root, output_root=out_root)
        if _frame_journal_path(paths).exists():
            continue
        existing = [
            path for path in (paths.h5, paths.edf, paths.metadata) if path.exists()
        ]
        if not existing:
            continue
        if len(existing) != 3:
            existing_text = "; ".join(str(path) for path in existing)
            raise _PreMutationValidationError(
                "incomplete existing BL19B2 output set with overwrite=False for "
                f"{rel}: {existing_text}"
            )
        try:
            metadata = json.loads(paths.metadata.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _PreMutationValidationError(
                f"existing BL19B2 output metadata is unreadable for {rel}: {paths.metadata}"
            ) from exc
        if not isinstance(metadata, dict):
            raise _PreMutationValidationError(
                f"existing BL19B2 output metadata is unreadable for {rel}: {paths.metadata}"
            )
        if metadata.get("schema") != SCHEMA_VERSION:
            raise _PreMutationValidationError(
                "existing BL19B2 output metadata schema mismatch for "
                f"{rel}: expected {SCHEMA_VERSION}, got {metadata.get('schema')!r}"
            )
        try:
            validate_sig_fn(metadata)
        except ValueError as exc:
            raise _PreMutationValidationError(str(exc)) from exc
        if metadata.get("processing_signature") != processing_signature:
            raise _PreMutationValidationError(
                "existing BL19B2 output processing_signature mismatch for "
                f"{rel}: expected {processing_signature}, "
                f"got {metadata.get('processing_signature')!r}"
            )
        if not isinstance(metadata.get("uncertainty"), dict):
            raise _PreMutationValidationError(
                f"existing BL19B2 output uncertainty metadata is missing or invalid for {rel}"
            )
        if metadata.get("formula_version") != FORMULA_VERSION:
            raise _PreMutationValidationError(
                "existing BL19B2 output formula version mismatch for "
                f"{rel}: expected {FORMULA_VERSION}, got {metadata.get('formula_version')!r}"
            )
