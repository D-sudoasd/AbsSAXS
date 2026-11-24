from saxsabs.core import (
    AcquisitionGroup,
    ReferenceEntry,
    build_reference_library,
    cluster_by_acquisition_time,
    reference_score,
    select_best_reference,
)


def test_core_reexports_recent_batch_helpers():
    assert AcquisitionGroup.__name__ == "AcquisitionGroup"
    assert ReferenceEntry.__name__ == "ReferenceEntry"
    assert callable(cluster_by_acquisition_time)
    assert callable(build_reference_library)
    assert callable(reference_score)
    assert callable(select_best_reference)


def test_io_reexports_header_meta_helpers():
    import saxsabs.io as io
    from saxsabs.io.detector_images import load_detector_image
    from saxsabs.io.parsers import extract_acquisition_timestamp, parse_header_values_with_meta

    assert io.parse_header_values_with_meta is parse_header_values_with_meta
    assert io.extract_acquisition_timestamp is extract_acquisition_timestamp
    assert io.load_detector_image is load_detector_image
    assert callable(io.load_detector_pixels)
    assert callable(io.load_detector_header)
    assert callable(io.close_image_handle)


def test_top_level_reexports_scientific_safety_contracts():
    import saxsabs

    assert saxsabs.NIST_30_KEV_TABLE.energy_kev == 30.0
    assert callable(saxsabs.calculate_material_attenuation)
    assert callable(saxsabs.derive_fixed_thickness)
    assert callable(saxsabs.assess_intensity_state)
    assert callable(saxsabs.require_relative_input_for_absolute_scaling)
    assert callable(saxsabs.require_absolute_input_for_fluorescence_subtraction)
    assert isinstance(saxsabs.XRAYDB_VERSION, str)
    assert saxsabs.XRAYDB_VERSION


def test_top_level_reexports_symmetric_io_readers_and_profile_accessors():
    import saxsabs
    from saxsabs.io.parsers import (
        profile_intensity,
        profile_uncertainty,
        read_cansas1d_xml,
        read_nxcansas_h5,
    )

    for name, expected in (
        ("read_cansas1d_xml", read_cansas1d_xml),
        ("read_nxcansas_h5", read_nxcansas_h5),
        ("profile_intensity", profile_intensity),
        ("profile_uncertainty", profile_uncertainty),
    ):
        assert getattr(saxsabs, name) is expected
        assert name in saxsabs.__all__


def test_workflows_package_exposes_bl19b2_entrypoints_lazily():
    import saxsabs.workflows as workflows
    from saxsabs.workflows.bl19b2_abs2d import BL19B2Abs2DConfig, run_bl19b2_abs2d
    from saxsabs.workflows.bl19b2_integrate1d import (
        Integrate1DConfig,
        run_bl19b2_integrate1d,
    )

    assert workflows.BL19B2Abs2DConfig is BL19B2Abs2DConfig
    assert workflows.run_bl19b2_abs2d is run_bl19b2_abs2d
    assert workflows.Integrate1DConfig is Integrate1DConfig
    assert workflows.run_bl19b2_integrate1d is run_bl19b2_integrate1d
    for name in (
        "BL19B2Abs2DConfig",
        "run_bl19b2_abs2d",
        "Integrate1DConfig",
        "run_bl19b2_integrate1d",
    ):
        assert name in workflows.__all__


def test_import_saxsabs_and_workflows_loads_zero_optional_dependencies():
    import os
    from pathlib import Path
    import subprocess
    import sys

    src_dir = Path(__file__).resolve().parents[1] / "src"
    env = {**os.environ, "PYTHONPATH": str(src_dir)}
    code = (
        "import sys, saxsabs, saxsabs.workflows; "
        "optional = ('matplotlib', 'h5py', 'fabio', 'pyFAI', 'tifffile', 'PIL', 'yaml', 'tkinter'); "
        "loaded = [m for m in optional if m in sys.modules]; "
        "assert not loaded, f'unexpected optional deps loaded: {loaded}'; "
        "assert 'saxsabs.workflows.bl19b2_abs2d' not in sys.modules; "
        "assert 'saxsabs.workflows.bl19b2_integrate1d' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
