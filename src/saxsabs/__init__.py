"""saxsabs: SAXS absolute intensity calibration utilities."""

from .core.normalization import compute_norm_factor, monitor_norm_formula
from .core.calibration import KFactorEstimationResult, estimate_k_factor_robust
from .core.mu_calculator import (
    XRAYDB_VERSION,
    MuResult,
    calculate_mu,
    mu_rho_single,
    parse_composition_string,
)
from .core.material_attenuation import (
    MaterialAttenuationResult,
    NIST_30_KEV_TABLE,
    NOMINAL_MATERIALS,
    calculate_material_attenuation,
    calculate_nominal_material_attenuation,
    derive_fixed_thickness,
    identify_nominal_material,
    parse_weight_composition_string,
)
from .core.intensity_state import (
    IntensityState,
    IntensityStateAssessment,
    assess_intensity_state,
    require_absolute_input_for_buffer_subtraction,
    require_absolute_input_for_fluorescence_subtraction,
    require_relative_input_for_absolute_scaling,
)
from .core.buffer_subtraction import BufferSubtractionResult, subtract_buffer
from .core.fluorescence_subtraction import (
    FluorescenceMethod,
    FluorescenceSubtractionResult,
    parse_fluorescence_method,
    subtract_fluorescence,
)
from .core.preflight import evaluate_preflight_gate, PreflightGateSummary
from .core.execution_policy import (
    RunPolicy,
    parse_run_policy,
    should_skip_all_existing,
)
from .core.reference_matching import (
    build_reference_library,
    reference_score,
    select_best_reference,
    ReferenceEntry,
)
from .core.session_grouper import (
    AcquisitionGroup,
    cluster_by_acquisition_time,
)
from .core.detector_reduction import (
    NetDetectorImage,
    NormalizedDetectorFrame,
    build_nist_net_image,
    normalize_detector_frame,
    validate_blank_transmission,
)
from .core.calibration_context import CalibrationContext, sha256_file
from .core.uncertainty import AbsoluteUncertaintyBudget, propagate_absolute_uncertainty
from .core.discovery import (
    AssetRole,
    DatasetDiscoverySummary,
    DiscoveredAsset,
    ReferencePairing,
    discover_dataset,
    pair_sample_references,
)
from .core.calibration_profile import (
    CALIBRATION_PROFILE_SCHEMA,
    CalibrationAssetCache,
    CalibrationProfile,
)
from .core.calibration_engine import (
    BatchItemReport,
    BatchRunSummary,
    CalibrationSession,
    SUPPORTED_1D_OUTPUT_FORMATS,
)
from .core.compute import (
    ComputeCapabilities,
    ComputePolicy,
    GPUDeviceInfo,
    PyFAIMethodResolution,
    compute_vram_batch_size,
    detect_compute_capabilities,
    query_gpu_vram_bytes,
    reduce_detector_batch_gpu,
    reduce_detector_frame_gpu,
    resolve_compute_policy,
    resolve_pyfai_method,
    resolve_workers,
    run_hardware_benchmark,
)
from .core.porod_invariant import (
    BatchPorodInvariantResult,
    PorodInvariantResult,
    compute_porod_invariant,
    compute_porod_invariant_batch,
)
from .io.parsers import (
    parse_header_values,
    parse_header_values_with_meta,
    profile_intensity,
    profile_uncertainty,
    read_cansas1d_xml,
    read_external_1d_profile,
    read_nxcansas_h5,
    extract_acquisition_timestamp,
)
from .io.writers import write_cansas1d_xml, write_nxcansas_h5
from .io.calibrated2d import (
    Calibrated2DExportConfig,
    Calibrated2DExportResult,
    build_absolute_detector_image,
    make_sample_id,
    write_calibrated2d_package,
)
from .constants import (
    NIST_SRM3600_DATA,
    NIST_SRM3600_UNCERTAINTY,
    NIST_SRM3600_COVERAGE_FACTOR,
    STANDARD_REGISTRY,
    StandardReference,
    get_reference_data,
    water_dsdw,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    # normalization
    "compute_norm_factor",
    "monitor_norm_formula",
    # calibration
    "KFactorEstimationResult",
    "estimate_k_factor_robust",
    # standards
    "NIST_SRM3600_DATA",
    "NIST_SRM3600_UNCERTAINTY",
    "NIST_SRM3600_COVERAGE_FACTOR",
    "STANDARD_REGISTRY",
    "StandardReference",
    "get_reference_data",
    "water_dsdw",
    # mu calculator
    "MuResult",
    "XRAYDB_VERSION",
    "calculate_mu",
    "mu_rho_single",
    "parse_composition_string",
    "MaterialAttenuationResult",
    "NIST_30_KEV_TABLE",
    "NOMINAL_MATERIALS",
    "calculate_material_attenuation",
    "calculate_nominal_material_attenuation",
    "derive_fixed_thickness",
    "identify_nominal_material",
    "parse_weight_composition_string",
    # correction-state safety
    "IntensityState",
    "IntensityStateAssessment",
    "assess_intensity_state",
    "require_absolute_input_for_buffer_subtraction",
    "require_absolute_input_for_fluorescence_subtraction",
    "require_relative_input_for_absolute_scaling",
    # buffer subtraction
    "BufferSubtractionResult",
    "subtract_buffer",
    "FluorescenceMethod",
    "FluorescenceSubtractionResult",
    "parse_fluorescence_method",
    "subtract_fluorescence",
    # I/O
    "parse_header_values",
    "parse_header_values_with_meta",
    "read_external_1d_profile",
    "profile_intensity",
    "profile_uncertainty",
    "read_cansas1d_xml",
    "read_nxcansas_h5",
    "extract_acquisition_timestamp",
    "write_cansas1d_xml",
    "write_nxcansas_h5",
    "Calibrated2DExportConfig",
    "Calibrated2DExportResult",
    "build_absolute_detector_image",
    "make_sample_id",
    "write_calibrated2d_package",
    # preflight & execution policy (batch support)
    "evaluate_preflight_gate",
    "PreflightGateSummary",
    "RunPolicy",
    "parse_run_policy",
    "should_skip_all_existing",
    # reference matching (BG/Dark auto-match)
    "build_reference_library",
    "reference_score",
    "select_best_reference",
    "ReferenceEntry",
    # detector reduction and calibration provenance
    "NetDetectorImage",
    "NormalizedDetectorFrame",
    "build_nist_net_image",
    "normalize_detector_frame",
    "validate_blank_transmission",
    "CalibrationContext",
    "sha256_file",
    "AbsoluteUncertaintyBudget",
    "propagate_absolute_uncertainty",
    # 机时 / session grouping
    "AcquisitionGroup",
    "cluster_by_acquisition_time",
    # smart discovery, reusable profiles, caching & unified calibration session
    "AssetRole",
    "DatasetDiscoverySummary",
    "DiscoveredAsset",
    "ReferencePairing",
    "discover_dataset",
    "pair_sample_references",
    "CALIBRATION_PROFILE_SCHEMA",
    "CalibrationAssetCache",
    "CalibrationProfile",
    "BatchItemReport",
    "BatchRunSummary",
    "CalibrationSession",
    "SUPPORTED_1D_OUTPUT_FORMATS",
    # GPU / multi-core compute backend & Porod invariant
    "ComputeCapabilities",
    "ComputePolicy",
    "GPUDeviceInfo",
    "PyFAIMethodResolution",
    "compute_vram_batch_size",
    "detect_compute_capabilities",
    "query_gpu_vram_bytes",
    "reduce_detector_batch_gpu",
    "reduce_detector_frame_gpu",
    "resolve_compute_policy",
    "resolve_pyfai_method",
    "resolve_workers",
    "run_hardware_benchmark",
    "BatchPorodInvariantResult",
    "PorodInvariantResult",
    "compute_porod_invariant",
    "compute_porod_invariant_batch",
]
