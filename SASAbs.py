"""SAXSAbs Workbench — GUI for SAXS absolute intensity calibration.

Part of the saxsabs package.
Repository: https://github.com/D-sudoasd/AbsSAXS
License: BSD-3-Clause
"""
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk, filedialog, messagebox
import argparse
import hashlib
import os
import sys
import logging
import numpy as np
import fabio
import pyFAI
import matplotlib
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from pathlib import Path
import traceback
import math
import pandas as pd
import datetime
import importlib.metadata as importlib_metadata
from io import StringIO
import re
import unicodedata
import json
import concurrent.futures
import threading
import uuid
from types import SimpleNamespace

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

try:
    from saxs_gui_help import ContextToolTip, apply_help_text, install_context_help
except ImportError:
    _help_path = Path(__file__).resolve().parent / "saxs_gui_help.py"
    if not _help_path.is_file():
        raise
    import importlib.util as _help_importlib_util

    _help_spec = _help_importlib_util.spec_from_file_location("saxs_gui_help", _help_path)
    if _help_spec is None or _help_spec.loader is None:
        raise ImportError(f"Cannot load GUI help module: {_help_path}")
    _help_module = _help_importlib_util.module_from_spec(_help_spec)
    sys.modules[_help_spec.name] = _help_module
    try:
        _help_spec.loader.exec_module(_help_module)
    except Exception:
        sys.modules.pop(_help_spec.name, None)
        raise
    ContextToolTip = _help_module.ContextToolTip
    apply_help_text = _help_module.apply_help_text
    install_context_help = _help_module.install_context_help

APP_NAME = "SAXSAbs Workbench"


def _read_package_version() -> str:
    """Keep the legacy GUI version aligned with the packaged library version."""
    version_file = Path(__file__).resolve().parent / "src" / "saxsabs" / "__init__.py"
    try:
        text = version_file.read_text(encoding="utf-8")
    except OSError:
        text = ""
    match = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if match:
        return match.group(1)
    try:
        metadata_version = importlib_metadata.version("saxsabs")
        if metadata_version:
            return metadata_version
    except Exception:
        pass
    try:
        import saxsabs

        package_version = getattr(saxsabs, "__version__", None)
    except Exception:
        package_version = None
    return str(package_version) if package_version else "unknown"


APP_VERSION = _read_package_version()
DEFAULT_STANDARD_THICKNESS_MM = 1.055
DEFAULT_SAMPLE_MU_CM_INV = None
DEFAULT_SAMPLE_THICKNESS_MODE = "fixed"
WORKBENCH_FORMULA_VERSION = "v3_nist_blank_exposure_matched"
MAX_BATCH_WORKERS = 32
MAX_OUTPUT_STEM_LENGTH = 120
DEFAULT_LEGACY_RESUME_ENABLED = False
WORKBENCH_MIN_SIZE = (900, 600)
OUTPUT_FORMAT_TOKENS = ("tsv", "csv", "cansas_xml", "nxcansas_h5")
EXTERNAL_1D_FILE_PATTERN = "*.dat *.txt *.chi *.csv *.xml *.h5 *.hdf5 *.hdf *.nxs"

logger = logging.getLogger(__name__)
SUPPORTED_LANGUAGES = ("en", "zh")

I18N = {
    "en": {
        "app_title": f"{APP_NAME} v{APP_VERSION}",
        "header_title": APP_NAME,
        "header_subtitle": "Absolute-intensity calibration",
        "theme_toggle": "Theme",
        "calibration_load": "Load calibration…",
        "calibration_empty": "No calibration loaded",
        "calibration_active": "Active K = {value}",
        "workflow_unchecked": "Add files and run Preflight before processing.",
        "workflow_READY": "READY · Preflight passed. Processing is available.",
        "workflow_CAUTION": "CAUTION · Review the warnings in the report before processing.",
        "workflow_BLOCKED": "BLOCKED · Review the report and correct the inputs.",
        "workflow_running": "Processing…",
        "workflow_completed": "Processing completed. Review the output and report.",
        "workflow_failed": "Processing failed. Review the report and run Preflight again.",
        "view_report": "View report",
        "result_plot": "Calibration plot",
        "result_report": "Activity report",
        "plot_empty_title": "Calibration results",
        "plot_empty_text": "Select input files, then run K calibration.\nMeasured and reference curves appear here.",
        "show_details": "Show details",
        "hide_details": "Hide details",
        "theme_unavailable": "unavailable",
        "lang_toggle_to_zh": "中文",
        "lang_toggle_to_en": "English",
        'tab1': '1  Calibration',
        'tab2': '2  Detector processing',
        'tab3': '3  External 1D',
        'tab4': 'Help',
        't1_guide_title': 'Calibration workflow',
        "t1_guide_text": "① Select standard/background/dark/geometry files\n② Verify auto-loaded Time, I0, T\n③ Set standard thickness (mm)\n④ Run calibration to obtain K\n⑤ Check Std Dev and valid points",
        "t1_files_title": "1. Calibration Files (Required)",
        "t1_phys_title": "2. Physical Parameters",
        't1_run_btn': 'Run K calibration',
        "t1_hist_btn": "K History",
        "t1_report_title": "Analysis Report",
        "t1_plot_tip": "Plot: dashed=net signal; blue=K-corrected; orange=reference markers",
        "plot_preset_label": "Figure preset:",
        "plot_format_label": "Format:",
        "plot_export_btn": "Export Figure",
        "plot_export_title": "Export publication figure",
        "plot_export_success": "Figure exported: {path}",
        "plot_export_error": "Figure export failed:\n{err}",
        "tip_plot_preset": "Controls figure size, DPI, font size, line width, and export layout.",
        "tip_plot_format": "PNG/TIFF are high-DPI raster formats; PDF/SVG/EPS are vector formats.",
        "tip_plot_export": "Save the current plot with the selected publication preset and tight bounding box.",
        "t2_guide_title": "Batch Workflow",
        "t2_guide_text": "① Ensure K, BG/Dark, and poni are ready\n② Enter the fixed thickness required for formal output\n③ Select one or more integration modes\n④ Add sample files and run dry-check\n⑤ Start batch and review batch_report.csv",
        "t2_mid_title": "Sample Queue",
        "t2_add_btn": "Add Files",
        "t2_add_folder_btn": "Add Folder",
        "t2_clear_btn": "Clear Queue",
        't2_check_btn': 'Preflight',
        't2_group_btn': 'Detect groups',
        't2_run_btn': 'Start processing',
        "t3_guide_title": "External 1D Workflow",
        "t3_guide_text": "① Obtain K in Tab1\n② Select pipeline mode (scaled/raw)\n③ Import external 1D files\n④ Select correction formula and X-axis type\n⑤ Dry-check then batch-export absolute intensity",
        "t3_mid_title": "External 1D Queue",
        "t3_add_btn": "Add 1D Files",
        "t3_clear_btn": "Clear Queue",
        't3_check_btn': 'Preflight',
        't3_run_btn': 'Start processing',
        "queue_files": "Queue files",
        "queue_dedup": "deduplicated",
        "out_auto_prefix": "Output directories will be created",
        "out_write_prefix": "Output directories under",
        "out_none_mode": "Output: no integration mode selected",
        "msg_help_title": "Help",
        "msg_help_copied": "Help text has been copied to clipboard.",
        "msg_preview_title": "Dry Check",
        "msg_ext_done_title": "External 1D Completed",
        "msg_ext_error_title": "External 1D Error",
        "msg_calib_error_title": "Calibration Error",
        "msg_k_history_title": "K History",
        "msg_batch_error_title": "Batch Processing Error",
        "msg_iq_preview_error_title": "I-Q Preview Error",
        "msg_ichi_preview_error_title": "I-chi Preview Error",
        "msg_warning_title": "Warning",
        "msg_input_error_title": "Input Error",
        "confirm_clear_title": "Confirm clear",
        "confirm_clear_t2_queue": "Clear the current Tab2 sample queue? This does not delete files on disk.",
        "confirm_clear_t3_queue": "Clear the current Tab3 1D queue? This does not delete files on disk.",
        "confirm_clear_ref_lib": "Clear all auto BG/Dark reference candidates? This does not delete files on disk.",
        "help_panel_title": "Program Help",
        "help_panel_intro": "Goal: obtain a reliable K factor in Tab1, then process robust batches in Tab2.",
        "help_scroll_label": "Help text:",
        "help_copy_btn": "Copy Help Text",
        "help_copy_tooltip": "Copy full help text for sharing or records.",
        "hint_prefix": "Note",
        "session_error_title": "Session Error",
        "session_error_body": "Failed to read session:\n{err}",
        "session_loaded_title": "Session Loaded",
        # --- Tab1 labels ---
        "lbl_t1_std_file": "Standard image:",
        "lbl_t1_bg_file": "Background:",
        "lbl_t1_dark_file": "Dark image:",
        "lbl_t1_poni_file": "Geometry (.poni):",
        "lbl_i0_semantic": "I0 mode:",
        "cb_solid_angle": "SolidAngle correction",
        # --- Tab1 hints ---
        "hint_t1_files": "Standard recommended: Glassy Carbon (GC); BG/Dark/poni must share the same geometry and energy.",
        "hint_t1_phys": "Time(s)=exposure; I0=incident monitor; T=transmission (0 < T ≤ 1). Normalisation follows selected I0 mode.",
        # --- Tab1 tooltips ---
        "tip_t1_guide": "Follow steps 1–5 to avoid missing key parameters.",
        "tip_t1_std_entry": "Standard sample 2D image for absolute calibration (GC is recommended, but other validated standards are supported).",
        "tip_t1_std_btn": "Browse to select standard file.",
        "tip_t1_bg_entry": "Empty-cell / air / background 2D image for subtraction.",
        "tip_t1_bg_btn": "Browse to select background image.",
        "tip_t1_bg_multi": "Multi-select BG images & average (normalised); for capillary blanks / repeats.",
        "tip_t1_dark_entry": "Detector dark-current / electronic noise image.",
        "tip_t1_dark_btn": "Browse to select dark image.",
        "tip_t1_poni_entry": "pyFAI geometry file; controls q conversion accuracy.",
        "tip_t1_poni_btn": "Browse to select .poni file.",
        "tip_t1_std_exp": "Standard exposure time (s).",
        "tip_t1_std_i0": "Standard I0 (monitor reading).",
        "tip_t1_std_t": "Standard transmission T; must satisfy 0 < T ≤ 1.",
        "tip_t1_std_thk": "Standard thickness (mm); for volume normalisation.",
        "tip_t1_bg_exp": "Background exposure time (s).",
        "tip_t1_bg_i0": "Background I0 (monitor reading).",
        "tip_t1_bg_t": "Background transmission T; must satisfy 0 < T ≤ 1.",
        "tip_t1_norm_mode": "rate: I0 is count rate; integrated: I0 is integrated counts.",
        "tip_t1_norm_hint": "Choose according to beamline output. Wrong choice adds exposure-related systematic error.",
        "tip_t1_solid_angle": "Shared by Tab1 calibration & Tab2 batch. Must be consistent or K is invalid.",
        "tip_t1_calibrate": "Run 2D background subtraction, 1D integration, and reference matching; writes the K factor.",
        "tip_t1_history": "View historical K factor trend to monitor instrument drift.",
        "tip_t1_report": "Displays calibration key metrics: K, valid points, Q overlap range and dispersion.",
        "tip_t1_plot": "If the blue line tracks the orange reference markers, K calibration quality is good.",
        # --- Tab2 labels ---
        "lf_t2_global": "1. Global Settings",
        "lbl_t2_k_factor": "K factor:",
        "lbl_t2_bg_file": "Background:",
        "lbl_t2_i0_semantic": "I0 mode:",
        "lf_t2_thickness": "2. Thickness Strategy",
        "rb_t2_auto_thk": "Auto thickness (d = −ln(T)/μ)",
        "lbl_t2_mu": " μ(cm⁻¹):",
        "btn_t2_mu_est": "μ est.",
        "rb_t2_fix_thk": "Fixed thickness (mm):",
        "lf_t2_integration": "3. Integration Modes (post BG subtraction)",
        "cb_t2_full_ring": "I-Q full ring",
        "cb_t2_sector": "I-Q sector",
        "btn_t2_iq_preview": "Preview I-Q",
        "lbl_t2_multi_sector": " Multi-sector:",
        "lbl_t2_sector_example": " e.g. -25~25;45~65",
        "cb_t2_sec_save_each": "Save sectors separately",
        "cb_t2_sec_save_sum": "Save merged sector",
        "cb_t2_texture": "I-chi texture",
        "btn_t2_chi_preview": "Preview I-chi",
        "lf_t2_correction": "4. Correction Parameters",
        "cb_t2_solid_angle": "Apply Solid Angle correction",
        "lbl_t2_error_model": "Error model:",
        "lbl_t2_mask": "Mask file:",
        "lbl_t2_flat": "Flat file:",
        "lf_t2_execution": "5. Reference Matching & Execution",
        "rb_t2_ref_fixed": "Fixed BG/Dark",
        "rb_t2_ref_auto": "Auto-match BG/Dark",
        "btn_t2_bg_lib": "BG Library",
        "btn_t2_dark_lib": "Dark Library",
        "btn_t2_bg_lib_folder": "BG Folder",
        "btn_t2_dark_lib_folder": "Dark Folder",
        "btn_t2_clear_lib": "Clear Lib",
        "lbl_t2_workers": "Workers:",
        "cb_t2_resume": "Resume (skip existing output)",
        "cb_t2_overwrite": "Force overwrite",
        "cb_t2_strict": "Strict instrument consistency",
        "cb_t2_export_cal2d": "Export calibrated 2D package",
        "cb_t2_cal2d_flat": "Apply flat into exported 2D",
        "lbl_t2_cal2d_dtype": "Cal2D dtype:",
        "lbl_t2_tolerance": "Tolerance(%):",
        "lbl_t2_outdir": "Output dir:",
        # --- Tab2 hints ---
        "hint_t2_global": "K from Tab1. I0 mode selects normalisation formula; BG path for quick confirmation.",
        "hint_t2_thickness": (
            "Formal output uses fixed thickness; each frame still uses its own T "
            "for normalization."
        ),
        "hint_t2_integration": "Multi-select & output to different folders: full-ring / sector / texture run simultaneously.",
        "hint_t2_correction": "Recommend enabling solid angle. Optional mask / flat / polarisation & error model.",
        "hint_t2_execution": "Fix BG/Dark, or auto-match the closest BG/Dark by metadata.",
        "hint_t2_queue": "Add multiple files. Dry Check verifies headers and fixed thickness.",
        # --- Tab2 tooltips ---
        "tip_t2_guide": "Pre-check before running batch significantly reduces mid-run failures.",
        "tip_t2_k_factor": "Absolute intensity scale factor. Must be > 0.",
        "tip_t2_bg_label": "Current background path (shared from Tab1).",
        "tip_t2_norm_mode": "Global: rate means I0 is count rate; integrated means I0 is integrated counts.",
        "tip_t2_norm_hint": "Affects normalisation factors in both calibration and batch.",
        "tip_t2_auto_thk": (
            "Disabled for formal output; per-frame Beer-Lambert thickness is "
            "diagnostic-only."
        ),
        "tip_t2_mu": "Read-only diagnostic linear attenuation coefficient, unit cm⁻¹.",
        "tip_t2_mu_est": (
            "Open the provenance-aware NIST 30 keV or xraydb/Elam diagnostic calculator."
        ),
        "tip_t2_fix_thk": "Required for formal constant-thickness and in-situ processing.",
        "tip_t2_fix_thk_val": "Uniform thickness for all samples, in mm.",
        "tip_t2_mu_label": "Larger μ → smaller thickness for same T.",
        "tip_t2_full": "Recommended for isotropic samples. Can be combined with other modes.",
        "tip_t2_sector": "Integrate a specified azimuthal sector, highlighting directional structure.",
        "tip_t2_sec_min": "Sector start angle (°). Supports wrap-around ±180° (e.g. 170 to −170).",
        "tip_t2_sec_max": "Sector end angle (°). Same as start (mod 360) is invalid.",
        "tip_t2_sec_preview": "Open 2D preview of I-Q integration region (sector or full ring).",
        "tip_t2_sec_multi": "Multi-sector list. '-25~25;45~65' or '-25,25 45,65'; empty = use single sector above.",
        "tip_t2_sec_each": "Each sector outputs to its own subfolder (sector_XX_*).",
        "tip_t2_sec_sum": "Merge all sectors by pixel weight into one I-Q and save separately.",
        "tip_t2_texture": "Output I vs azimuthal angle chi in a given q range. Runs alongside I-Q.",
        "tip_t2_qmin": "Texture analysis q minimum (Å⁻¹).",
        "tip_t2_qmax": "Texture analysis q maximum (Å⁻¹), must exceed q_min.",
        "tip_t2_chi_preview": "Open 2D preview of I-chi q-ring band range.",
        "tip_t2_solid_angle": "Must match Tab1 calibration. Mismatch will block batch.",
        "tip_t2_error_model": "azimuthal: azimuthal scatter; poisson: counting stats; none: no errors.",
        "tip_t2_polarization": "Enable only when the beam polarization factor is known. Disabled passes None; enabled values must be -1 to 1.",
        "tip_t2_mask": "Mask image: non-zero pixels are excluded.",
        "tip_t2_flat": "Flat-field correction image (optional).",
        "tip_t2_ref_fixed": "All samples use Tab1 BG/Dark.",
        "tip_t2_ref_auto": "Auto-select BG & Dark closest in exposure/I0/T/time.",
        "tip_t2_bg_lib": "Select background file library for auto-matching.",
        "tip_t2_dark_lib": "Select dark file library for auto-matching.",
        "tip_t2_bg_lib_folder": "Recursively add background candidates from a folder.",
        "tip_t2_dark_lib_folder": "Recursively add dark candidates from a folder.",
        "tip_t2_clear_lib": "Clear BG/Dark libraries.",
        "tip_t2_workers": "Parallel threads; 1 = serial. Suggest 1–8.",
        "tip_t2_resume": "Skip existing output files; supports resume after interruption.",
        "tip_t2_overwrite": "Ignore existing output and recalculate.",
        "tip_t2_strict": "Check energy/wavelength/distance/pixel/size consistency; stop on mismatch.",
        "tip_t2_tolerance": "Consistency tolerance %, e.g. 0.5 means 0.5%.",
        "tip_t2_export_cal2d": "Write detector-space absolute-calibrated 2D EDF plus PONI, mask and metadata for pyFAI/pydidas reintegration.",
        "tip_t2_cal2d_flat": "If enabled, flat correction is baked into the exported 2D image. Do not pass flat again to pyFAI.",
        "tip_t2_cal2d_dtype": "Float32 is compact; float64 preserves more numerical precision.",
        "tip_t2_add": "Multi-select 2D image files (.tif/.tiff/.edf/.cbf).",
        "tip_t2_add_folder": "Recursively add 2D image files from a folder (.tif/.tiff/.edf/.cbf).",
        "tip_t2_clear": "Clear queue; does not delete files on disk.",
        "tip_t2_check": "Check each file's exp/mon/T, fixed thickness, instrument identity, and enabled fluorescence settings before processing.",
        "tip_t2_group": "Group queued files by acquisition time, update queue information, and record group count/IDs in the batch manifest; it does not change output routing or BG/Dark matching.",
        "tip_t2_listbox": "Current sample queue.",
        "tip_t2_run": "Run batch. Single-file failure does not abort the batch.",
        "tip_t2_progress": "Batch processing progress.",
        "tip_t2_outdir": "Optional. Empty = output next to sample files.",
        "tip_t2_out_label": "Output files and batch_report.csv will be written here.",
        # --- Tab3 labels ---
        "lf_t3_global": "1. Global & Formula",
        "lbl_t3_k_factor": "K factor:",
        "lbl_t3_pipeline": "Pipeline:",
        "rb_t3_scaled": "Scale only",
        "rb_t3_raw": "Raw 1D full correction",
        "rb_t3_kd_formula": "Ext. 1D w/o thickness: I_abs = I_rel × K / d",
        "lbl_t3_thk": "Fixed thickness(mm):",
        "rb_t3_k_formula": "Ext. 1D w/ thickness: I_abs = I_rel × K",
        "lbl_t3_x_type": "X-axis type:",
        "lbl_t3_i0_semantic": "I0 mode:",
        "lf_t3_execution": "2. Execution Strategy",
        "cb_t3_resume": "Resume (skip existing output)",
        "cb_t3_overwrite": "Force overwrite",
        "lbl_t3_formats": "Supported: .dat .txt .chi .csv .xml .h5 .hdf5 .hdf .nxs (need X & I columns; Error optional)",
        "lf_t3_raw_params": "3. Raw 1D Correction Params (raw pipeline)",
        "btn_t3_meta_from_batch": "Generate metadata from Tab2 report",
        "cb_t3_meta_thk": "Prefer thk_mm from metadata",
        "cb_t3_sync_bg": "Sync BG params with Tab1 global (bg_exp/bg_i0/bg_t)",
        "lbl_t3_sample_params": "Sample fixed params exp/i0/T:",
        "lbl_t3_bg_params": "BG fixed params exp/i0/T:",
        "lbl_t3_outdir": "Output dir:",
        # --- Tab3 hints ---
        "hint_t3_global": "K from Tab1. Choose pipeline, then formula. Raw pipeline uses exp/I0/T and BG1D/Dark1D.",
        "hint_t3_execution": "Run Dry Check first. Exists-only resume is disabled for formal output.",
        "hint_t3_raw": "Only active when pipeline = Raw 1D. Can use Tab2's batch_report.csv or metadata.csv directly.",
        "hint_t3_queue": "Click 'Dry Check' to verify column parsing for each file.",
        # --- Tab3 tooltips ---
        "tip_t3_guide": "For data already integrated in pyFAI or other software; absolute calibration only.",
        "tip_t3_k": "Must be > 0. Uses latest Tab1 calibration value.",
        "tip_t3_scaled": "For external 1D already BG-subtracted & normalised; just apply absolute scale.",
        "tip_t3_raw": "For external 1D with raw integrated intensity; full 1D-level BG subtraction & normalisation here.",
        "tip_t3_kd": "For external integrated result still in relative intensity (not divided by thickness).",
        "tip_t3_thk": "Only used in K/d mode. Unit: mm.",
        "tip_t3_k_only": "For external integrated result already divided by thickness.",
        "tip_t3_x_mode": "'auto' requires explicit Q units (Å⁻¹, nm⁻¹, or m⁻¹) or Chi. q_nm⁻¹ and q_m⁻¹ are converted to Å⁻¹; 2theta requires wavelength; unknown axes are blocked.",
        "tip_t3_resume": "Skip if output exists; for resuming large batches.",
        "tip_t3_overwrite": "Ignore existing results and recalculate.",
        "tip_t3_meta": "Optional. Supports metadata.csv or Tab2's batch_report.csv.",
        "tip_t3_bg1d": "Required (raw pipeline). BG 1D integrated the same way as the sample.",
        "tip_t3_dark1d": "Optional. Not supplied → treated as zero.",
        "tip_t3_meta_from_batch": "One-click: generate Tab3 metadata.csv from Tab2 batch_report.csv; auto-fill path.",
        "tip_t3_meta_thk": "If enabled and sample's metadata has thk_mm, overrides fixed thickness.",
        "tip_t3_sync_bg": "When enabled, Tab3 BG params auto-update from Tab1/global, avoiding stale values.",
        "tip_t3_add": "Multi-select external relative 1D integration result files.",
        "tip_t3_clear": "Clear queue only; does not delete files on disk.",
        "tip_t3_check": "Check column recognition, point count, and X-axis type inference.",
        "tip_t3_listbox": "Current external 1D file list for conversion.",
        "tip_t3_run": "Batch-convert external 1D relative intensity to absolute using chosen formula.",
        "tip_t3_progress": "External 1D batch progress.",
        "tip_t3_outdir": "Optional. Empty = output next to first input file.",
        # --- Window titles ---
        "title_t3_dryrun": "External 1D Dry Check Results",
        "title_k_history": "K Factor History Trend",
        "title_t2_dryrun": "Batch Dry Check Results",
        "title_iq_preview": "I-Q 2D Preview – {name}",
        "title_ichi_preview": "I-chi 2D Preview – {name}",
        "title_mu_tool": "Universal μ Calculator (any energy)",
        # --- Standard selector ---
        "lbl_t1_std_type": "Standard:",
        "opt_std_srm3600": "NIST SRM 3600 (GC)",
        "opt_std_water": "Water (H\u2082O)",
        "opt_std_lupolen": "Lupolen (user curve)",
        "opt_std_custom": "Custom (user file)",
        "lbl_t1_water_temp": "Water T (°C):",
        "lbl_t1_std_ref_file": "Ref. curve file:",
        "hint_t1_std_water": "Water: q-independent, dΣ/dΩ = 0.01632 cm\u207b\xb9 at 20 \u00b0C (Orthaber et al. 2000)",
        "hint_t1_std_lupolen": "Lupolen: batch-dependent; load your beamline calibration curve.",
        # --- Buffer subtraction ---
        "lf_t3_buffer": "Buffer / Solvent Subtraction",
        "cb_t3_buffer_enable": "Enable buffer subtraction",
        "lbl_t3_buffer_file": "Buffer 1D file:",
        "lbl_t3_alpha": "\u03b1 (scale):",
        "lbl_t3_buffer_status": "(not loaded)",
        "lf_t3_fluo": "Fluorescence subtraction",
        "cb_t3_fluo_enable": "Enable fluorescence subtraction",
        "lbl_t3_fluo_method": "Method:",
        "lbl_t3_fluo_f0": "F0 (cm\u207b\xb9):",
        "lbl_t3_fluo_file": "Measured F(q) file:",
        "lbl_t3_fluo_status": "(not loaded)",
        "lf_t2_fluo": "Fluorescence subtraction (1D)",
        "cb_t2_fluo_enable": "Enable fluorescence subtraction",
        "lbl_t2_alpha": "BG \u03b1-scale:",
        "cb_t2_buffer_enable": "Enable BG \u03b1-scaling",
        # --- Output format ---
        "lbl_output_format": "Output format:",
        "opt_fmt_tsv": "TSV (tab-separated)",
        "opt_fmt_csv": "CSV (comma-separated)",
        "opt_fmt_cansas_xml": "canSAS 1D XML",
        "opt_fmt_nxcansas_h5": "NXcanSAS HDF5",
        # --- Mu tool new keys ---
        "lbl_mu_energy": "Energy (keV):",
        "lbl_mu_energy_or_wl": "or wavelength (Å):",
        "lbl_mu_preset": "Preset material:",
        "lbl_mu_custom_comp": "Custom (El:wt%, ...)",
        "lbl_mu_result_murho": "\u03bc/\u03c1 (cm\xb2/g):",
        "lbl_mu_result_mu": "\u03bc_linear (cm\u207b\xb9):",
        "btn_mu_add_row": "+ Element",
        "btn_mu_del_row": "- Element",
        "lbl_mu_contrib": "Element contributions",
        # --- Messagebox bodies ---
        "msg_meta_gen_title": "Metadata Generated",
        "msg_batch_done_title": "Batch Completed",
        "msg_batch_done_body": (
            "Robust batch processing completed.\n"
            "Samples succeeded: {sample_success}\n"
            "Samples partially successful: {sample_partial}\n"
            "Samples skipped: {sample_skip}\n"
            "Samples failed: {sample_fail}\n"
            "Mode summary:\n{mode_summary}\n"
            "Output directories:\n{dir_summary}\n"
            "Report: {report}\n"
            "Cal2D manifest: {cal2d_manifest}\n"
            "Tab3 metadata: {tab3_metadata}\n"
            "Metadata: {meta}"
        ),
        "msg_batch_no_1d": "No 1D, sector, or texture integration was run.",
        "msg_not_enabled": "not enabled",
        "msg_export_failed": "export failed",
        "msg_k_history_empty": "No K history yet; run calibration first.",
        "msg_k_history_file_empty": "History file is empty.",
        "msg_k_history_read_error": "Failed to read history: {e}",
        # --- Dry-run panel labels ---
        "pre_k_factor": "K factor:",
        "pre_pipeline": "Pipeline:",
        "pre_corr_mode": "Correction mode:",
        "pre_fixed_thk": "Fixed thickness(mm):",
        "pre_x_mode": "X-axis mode:",
        "pre_i0_semantic": "I0 mode:",
        "pre_warning_header": "[Dry-Check Warnings]",
        "pre_pass_t3": "[Dry-Check Passed] No obvious issues with parameters.",
        "pre_i0_norm": "I0 normalisation mode:",
        "pre_integ_mode": "Integration mode:",
        "pre_integ_none": "None",
        "pre_sector_output": "Sector output:",
        "pre_sector_list": "Sector list:",
        "pre_ref_mode": "Reference mode:",
        "pre_error_model": "Error model:",
        "pre_workers": "Workers:",
        "pre_pass_t2": "[Dry-Check Passed] No obvious configuration issues.",
        # --- Status / health labels ---
        "status_ok": "OK",
        "status_fail": "FAIL",
        "status_no_match": "No match",
        "status_match_fail": "Match failed",
        # --- Lib info ---
        "var_bg_lib": "BG lib: {n}",
        "var_dark_lib": "Dark lib: {n}",
        # --- Mu tool ---
        "lbl_mu_wt_pct": "Wt% fraction",
        "lbl_mu_density": "Density ρ (g/cm³):",
        "btn_mu_apply": "Apply to batch",
        # --- File row labels (Tab3) ---
        "lbl_t3_bg1d_file": "BG 1D file:",
        "lbl_t3_dark1d_file": "Dark 1D file:",
        "lbl_t3_meta_csv": "Metadata CSV:",
        "status_ready": "Ready",
        "tip_browse_file": "Browse for a file.",
        "tip_browse_dir": "Browse for a directory.",
        "tip_output_format": "Choose the exported file format. The internal format token is kept stable for reproducible reports; canSAS XML and NXcanSAS HDF5 require a Q (Å⁻¹) axis.",
        "lbl_t2_fluo_method": "Method:",
        "lbl_t2_fluo_f0": "F0 (cm⁻¹):",
        "lbl_t2_fluo_f0_uncertainty": "u(F0):",
        "lbl_t2_fluo_beta": "β:",
        "lbl_t2_fluo_beta_uncertainty": "u(β):",
        "lbl_t2_fluo_qmin": "qmin (Å⁻¹):",
        "lbl_t2_fluo_qmax": "qmax (Å⁻¹):",
        "lbl_t2_fluo_file": "Measured F(q) file:",
        "lbl_t3_fluo_beta_uncertainty": "u(β):",
        "lbl_t3_fluo_qmin": "qmin (Å⁻¹):",
        "lbl_t3_fluo_qmax": "qmax (Å⁻¹):",
        "tip_t2_fluo_method": "Fluorescence model: constant, high-q estimate, or measured absolute F(q).",
        "tip_t2_fluo_f0": "Constant fluorescence F0 in cm⁻¹; required for the constant method.",
        "tip_t2_fluo_f0_uncertainty": "Standard uncertainty u(F0) in cm⁻¹; leave blank when unknown.",
        "tip_t2_fluo_beta": "Scale factor β applied to the fluorescence term; must be > 0.",
        "tip_t2_fluo_beta_uncertainty": "Standard uncertainty u(β); leave blank when unknown.",
        "tip_t2_fluo_qmin": "Lower bound of the high-q estimation window in Å⁻¹.",
        "tip_t2_fluo_qmax": "Upper bound of the high-q estimation window in Å⁻¹; must exceed qmin.",
        "tip_t2_fluo_file": "Measured fluorescence F(q) must be an absolute Q profile in cm⁻¹.",
        "tip_t3_fluo_beta_uncertainty": "Standard uncertainty u(β); leave blank when unknown.",
        "tip_t3_fluo_qmin": "Lower bound of the high-q estimation window in Å⁻¹.",
        "tip_t3_fluo_qmax": "Upper bound of the high-q estimation window in Å⁻¹; must exceed qmin.",
        # --- Report messages ---
        "rpt_start_calib": "Start calibration (robust mode)...",
        "rpt_i0_norm_mode": "I0 normalisation mode: {mode} (norm={formula})",
        "rpt_solid_angle": "SolidAngle correction: {state}",
        "rpt_calib_ok": "Calibration succeeded (robust estimate)",
        # --- Ext 1D done messagebox ---
        "msg_ext_done_body": "External 1D absolute calibration completed.\nSuccess: {ok}\nSkipped: {skip}\nFailed: {fail}\nOutput dir: {out_dir}\nReport: {report}\nMeta: {meta}",
        # --- Dry-run warnings (Tab3) ---
        "warn_k_le_zero": "K factor ≤ 0.",
        "warn_kd_thk_le_zero": "K/d mode: fixed thickness must be > 0 mm.",
        "warn_meta_read_fail": "metadata CSV read failed: {e}",
        "warn_raw_no_meta": "Raw pipeline: no metadata CSV; fixed sample params will be used for all.",
        "warn_raw_no_bg1d": "Raw pipeline: BG 1D file is missing.",
        "warn_bg1d_read_fail": "BG 1D read failed: {e}",
        "warn_dark1d_read_fail": "Dark 1D read failed: {e}",
        "warn_bg_norm_invalid": "BG normalisation factor ≤ 0; check BG exp/i0/T.",
        # --- Dry-run warnings (Tab2) ---
        "warn_no_integ_mode": "No integration mode selected (check at least one).",
        "warn_sector_no_output": "Sector mode: no output selected (save each / merge).",
        "warn_sector_angle_invalid": "Sector angle range invalid: {e}",
        "warn_texture_q_invalid": "Texture q range invalid: qmin must be < qmax.",
        "warn_auto_thk_mu": "Auto thickness mode: μ must be > 0.",
        "warn_fix_thk_le_zero": "Fixed thickness must be > 0 mm.",
        "warn_auto_bg_empty": "Auto-match mode: BG library is empty.",
        "warn_auto_dark_empty": "Auto-match mode: Dark library is empty.",
        "warn_inst_issues": "Instrument consistency found {n} issues (see details below).",
        "warn_bg_norm_mismatch": "BG_Norm vs sample Norm_s magnitude mismatch (BG/sample median={ratio:.3g}, BG_Norm={bg_norm:.6g}, SampleMed={med:.6g}).",
        # --- Dry-run ext 1D status/reason ---
        "reason_norm_invalid": "Sample normalisation factor invalid (exp/i0/T)",
        "reason_thk_invalid": "Thickness invalid (fixed thickness or metadata thk_mm)",
        # --- Ext 1D messagebox ---
        "msg_t3_queue_empty": "Queue is empty; please add external 1D files first.",
        "msg_t2_queue_empty": "Queue is empty; please add sample files before Dry Check.",
        # --- Preview info labels ---
        "info_iq_sector": "Sector mode({n}): {desc}",
        "info_iq_full": "Full ring (valid pixels)",
        "info_iq_title": "Tab2 I-Q Integration Preview",
        "info_ichi_title": "Tab2 I-chi (q-ring) Preview",
        "info_iq_line1": "Sample: {name} | Mode: {mode} | Coverage: {pct:.2f}%",
        "info_iq_line2": "Angle convention (pyFAI chi): 0° right, +90° down, -90° up, ±180° left.",
        "info_ichi_line1": "Sample: {name} | q range: [{qmin:.4g}, {qmax:.4g}] Å⁻¹ | Coverage: {pct:.2f}%",
        "info_ichi_line2": "q-map unit: {src} (corresponds to Tab2 radial_chi q selection).",
        # --- Mu tool messagebox ---
        "msg_mu_wt_warn": "Total wt% = {w_tot}",
        "msg_mu_fail": "μ estimation failed: {e}",
        "status_batch_running": "Batch is running...",
        "status_batch_completed": "Batch completed.",
        "status_batch_failed": "Batch failed; review the error details.",
    },
    "zh": {
        "app_title": f"{APP_NAME} v{APP_VERSION}",
        "header_title": APP_NAME,
        "header_subtitle": "SAXS 绝对强度标定",
        "theme_toggle": "主题",
        "calibration_load": "加载标定记录…",
        "calibration_empty": "尚未加载标定记录",
        "calibration_active": "当前 K = {value}",
        "workflow_unchecked": "添加文件并完成预检查后，即可开始处理。",
        "workflow_READY": "READY · 预检查通过，可以开始处理。",
        "workflow_CAUTION": "CAUTION · 请先查看报告中的警告。",
        "workflow_BLOCKED": "BLOCKED · 请查看报告并修正输入。",
        "workflow_running": "正在处理…",
        "workflow_completed": "处理完成，请查看输出和报告。",
        "workflow_failed": "处理失败，请查看报告并重新预检查。",
        "view_report": "查看报告",
        "result_plot": "标定曲线",
        "result_report": "运行报告",
        "plot_empty_title": "比较标准样与参考曲线",
        "plot_empty_text": "选择输入文件并运行 K 因子标定。\n测量曲线与参考曲线将在此显示。",
        "show_details": "展开详情",
        "hide_details": "收起详情",
        "theme_unavailable": "不可用",
        "lang_toggle_to_zh": "中文",
        "lang_toggle_to_en": "English",
        'tab1': '1  标定',
        'tab2': '2  探测器数据处理',
        'tab3': '3  外部一维曲线',
        'tab4': '帮助',
        't1_guide_title': '标定流程',
        "t1_guide_text": "① 选择标准样/本底/暗场/几何文件\n② 核对自动读取的 Time、I0、T\n③ 填写标准样厚度(mm)\n④ 点击运行标定，得到 K 因子\n⑤ 查看报告中的 Std Dev 与点数",
        "t1_files_title": "1. 标定文件（必须）",
        "t1_phys_title": "2. 物理参数（核心输入）",
        't1_run_btn': '运行 K 因子标定',
        "t1_hist_btn": "K 历史",
        "t1_report_title": "分析报告（建议重点看 Std Dev）",
        "t1_plot_tip": "图示说明：虚线=净信号；蓝线=K 校正后；橙色=参考点",
        "plot_preset_label": "图像预设:",
        "plot_format_label": "格式:",
        "plot_export_btn": "导出图像",
        "plot_export_title": "导出论文级图像",
        "plot_export_success": "图像已导出: {path}",
        "plot_export_error": "图像导出失败:\n{err}",
        "tip_plot_preset": "控制图像尺寸、DPI、字号、线宽和导出版式。",
        "tip_plot_format": "PNG/TIFF 是高分辨率位图；PDF/SVG/EPS 是矢量格式。",
        "tip_plot_export": "按当前预设保存图像，并自动使用 tight bounding box 避免标签裁切。",
        "t2_guide_title": "批处理工作流（推荐顺序）",
        "t2_guide_text": "① 先确认 K 因子和 BG/暗场/poni 已就绪\n② 输入正式输出所需的固定厚度\n③ 选择一个或多个积分模式（可同时勾选）\n④ 添加样品文件并点击预检查\n⑤ 启动批处理并查看 batch_report.csv",
        "t2_mid_title": "样品队列",
        "t2_add_btn": "添加文件",
        "t2_add_folder_btn": "添加文件夹",
        "t2_clear_btn": "清空队列",
        "t2_check_btn": "预检查",
        "t2_group_btn": "检测机时分组",
        't2_run_btn': '开始处理',
        "t3_guide_title": "外部 1D 绝对强度校正流程",
        "t3_guide_text": "① 先在 Tab1 得到可信 K 因子\n② 选择流程：仅比例缩放 / 原始1D完整校正\n③ 导入外部1D文件（原始模式还需 BG1D/Dark1D 与参数）\n④ 选择校正公式（K/d 或 K）与 X 轴类型\n⑤ 先预检查，再批量输出绝对强度表格",
        "t3_mid_title": "外部 1D 文件队列",
        "t3_add_btn": "添加1D文件",
        "t3_clear_btn": "清空队列",
        "t3_check_btn": "预检查",
        't3_run_btn': '开始处理',
        "queue_files": "队列文件",
        "queue_dedup": "去重后",
        "out_auto_prefix": "输出目录将自动创建",
        "out_write_prefix": "输出目录将写入",
        "out_none_mode": "输出目录: 未选择积分模式",
        "msg_help_title": "帮助",
        "msg_help_copied": "帮助文本已复制到剪贴板。",
        "msg_preview_title": "预检查",
        "msg_ext_done_title": "外部1D校正完成",
        "msg_ext_error_title": "外部1D校正错误",
        "msg_calib_error_title": "标定错误",
        "msg_k_history_title": "K 历史",
        "msg_batch_error_title": "批处理错误",
        "msg_iq_preview_error_title": "I-Q 预览错误",
        "msg_ichi_preview_error_title": "I-chi 预览错误",
        "msg_warning_title": "警告",
        "msg_input_error_title": "输入错误",
        "confirm_clear_title": "确认清空",
        "confirm_clear_t2_queue": "确认清空当前 Tab2 样品队列？这不会删除磁盘文件。",
        "confirm_clear_t3_queue": "确认清空当前 Tab3 1D 队列？这不会删除磁盘文件。",
        "confirm_clear_ref_lib": "确认清空所有自动 BG/Dark 候选库？这不会删除磁盘文件。",
        "help_panel_title": "程序帮助（新手版）",
        "help_panel_intro": "目标：先在 Tab1 得到可靠 K 因子，再在 Tab2 做稳健批处理。",
        "help_scroll_label": "帮助文本（可滚动）：",
        "help_copy_btn": "复制帮助文本",
        "help_copy_tooltip": "复制完整帮助内容，方便发给同事或存档。",
        "hint_prefix": "注释",
        "session_error_title": "会话错误",
        "session_error_body": "读取会话失败:\n{err}",
        "session_loaded_title": "会话已加载",
        # --- Tab1 labels ---
        "lbl_t1_std_file": "标准样图像:",
        "lbl_t1_bg_file": "背景图像:",
        "lbl_t1_dark_file": "暗场图像:",
        "lbl_t1_poni_file": "几何文件 (.poni):",
        "lbl_i0_semantic": "I0 语义:",
        "cb_solid_angle": "SolidAngle修正",
        # --- Tab1 hints ---
        "hint_t1_files": "标准样建议用玻璃碳（GC）；背景/暗场/poni 应与样品保持同一实验几何与能量。",
        "hint_t1_phys": "Time(s)=曝光时间；I0=入射强度监测值；T=透过率（0 < T ≤ 1）。归一化按下方 I0 语义选择公式。",
        # --- Tab1 tooltips ---
        "tip_t1_guide": "按 1~5 步执行，基本不会漏关键参数。",
        "tip_t1_std_entry": "用于绝对强度标定的标准样二维图像（推荐 GC，也支持其他已验证标准样）。",
        "tip_t1_std_btn": "点击选择标准样文件。",
        "tip_t1_bg_entry": "空样品/空气或本底散射图像，用于 2D 本底扣除。",
        "tip_t1_bg_btn": "点击选择背景图像。",
        "tip_t1_bg_multi": "多选背景图并合并扣除（归一化后平均），适用于空毛细管/空白重复。",
        "tip_t1_dark_entry": "探测器暗电流/本底噪声图像。",
        "tip_t1_dark_btn": "点击选择暗场图像。",
        "tip_t1_poni_entry": "pyFAI 几何标定文件，决定 q 转换精度。",
        "tip_t1_poni_btn": "点击选择 .poni 文件。",
        "tip_t1_std_exp": "标准样曝光时间（秒）。",
        "tip_t1_std_i0": "标准样 I0（监测器读数）。",
        "tip_t1_std_t": "标准样透过率 T，必须满足 0 < T ≤ 1。",
        "tip_t1_std_thk": "标准样厚度（mm），用于体积归一化。",
        "tip_t1_bg_exp": "背景图曝光时间（秒）。",
        "tip_t1_bg_i0": "背景图 I0（监测器读数）。",
        "tip_t1_bg_t": "背景图透过率 T，必须满足 0 < T ≤ 1。",
        "tip_t1_norm_mode": "rate: I0 是每秒计数率；integrated: I0 是曝光积分计数。",
        "tip_t1_norm_hint": "请按线站实际输出选择。选错会引入曝光时间相关系统误差。",
        "tip_t1_solid_angle": "Tab1标定与Tab2批处理共用此设置。两者必须一致，否则 K 因子无效。",
        "tip_t1_calibrate": "执行 2D 扣背景、1D 积分和参考曲线匹配，自动写入 K 因子。",
        "tip_t1_history": "查看历史 K 因子趋势，监控仪器漂移。",
        "tip_t1_report": "会显示标定关键指标：K、有效点数、Q 重叠区间和离散度。",
        "tip_t1_plot": "若蓝线与橙色参考点趋势一致，通常说明 K 标定质量较好。",
        # --- Tab2 labels ---
        "lf_t2_global": "1. 全局配置",
        "lbl_t2_k_factor": "K 因子:",
        "lbl_t2_bg_file": "背景文件:",
        "lbl_t2_i0_semantic": "I0 语义:",
        "lf_t2_thickness": "2. 厚度策略",
        "rb_t2_auto_thk": "自动厚度 (d = -ln(T)/μ)",
        "lbl_t2_mu": " μ(cm⁻¹):",
        "btn_t2_mu_est": "μ估算",
        "rb_t2_fix_thk": "固定厚度 (mm):",
        "lf_t2_integration": "3. 积分模式（2D 扣背景后）",
        "cb_t2_full_ring": "I-Q 全环",
        "cb_t2_sector": "I-Q 扇区",
        "btn_t2_iq_preview": "预览I-Q",
        "lbl_t2_multi_sector": " 多扇区:",
        "lbl_t2_sector_example": " 例:-25~25;45~65",
        "cb_t2_sec_save_each": "分扇区分别保存",
        "cb_t2_sec_save_sum": "扇区合并保存",
        "cb_t2_texture": "I-chi 织构",
        "btn_t2_chi_preview": "预览I-chi",
        "lf_t2_correction": "4. 修正参数",
        "cb_t2_solid_angle": "应用 Solid Angle 修正",
        "lbl_t2_error_model": "误差模型:",
        "lbl_t2_mask": "Mask 文件:",
        "lbl_t2_flat": "Flat 文件:",
        "lf_t2_execution": "5. 参考匹配与执行",
        "rb_t2_ref_fixed": "固定 BG/Dark",
        "rb_t2_ref_auto": "自动匹配 BG/Dark",
        "btn_t2_bg_lib": "选择 BG 库",
        "btn_t2_dark_lib": "选择 Dark 库",
        "btn_t2_bg_lib_folder": "BG文件夹",
        "btn_t2_dark_lib_folder": "Dark文件夹",
        "btn_t2_clear_lib": "清空库",
        "lbl_t2_workers": "并行线程:",
        "cb_t2_resume": "断点续跑(跳过已存在输出)",
        "cb_t2_overwrite": "强制覆盖输出",
        "cb_t2_strict": "严格仪器一致性校验",
        "cb_t2_export_cal2d": "导出校正后2D数据包",
        "cb_t2_cal2d_flat": "将 flat 写入导出2D",
        "lbl_t2_cal2d_dtype": "Cal2D精度:",
        "lbl_t2_tolerance": "阈值(%):",
        "lbl_t2_outdir": "输出根目录:",
        # --- Tab2 hints ---
        "hint_t2_global": "K 因子来自 Tab1 标定结果。I0 语义决定归一化公式；BG 路径仅用于快速确认。",
        "hint_t2_thickness": "正式输出使用固定厚度；每帧仍使用自己的 T 做透射归一化。",
        "hint_t2_integration": "可多选并一次性输出到不同文件夹：全环/扇区/织构可同时运行。",
        "hint_t2_correction": "建议开启 solid angle。可选 mask/flat/polarization 与误差模型。",
        "hint_t2_execution": "可固定 BG/Dark，或按元数据自动匹配最接近的 BG/Dark。",
        "hint_t2_queue": '可一次添加多个文件。先点"预检查"，确认头信息与固定厚度。',
        # --- Tab2 tooltips ---
        "tip_t2_guide": "先预检查再正式跑批，可显著减少中途失败。",
        "tip_t2_k_factor": "绝对强度比例因子。必须大于 0。",
        "tip_t2_bg_label": "当前启用的背景图路径（由 Tab1 共享）。",
        "tip_t2_norm_mode": "全局生效：rate 表示 I0 为计数率；integrated 表示 I0 为积分计数。",
        "tip_t2_norm_hint": "该设置会影响标定与批处理的所有归一化因子。",
        "tip_t2_auto_thk": "正式输出已禁用；逐帧 Beer-Lambert 厚度仅用于诊断。",
        "tip_t2_mu": "只读诊断线性衰减系数 mu，单位 cm^-1。",
        "tip_t2_mu_est": "打开带溯源的 NIST 30 keV 或 xraydb/Elam 诊断计算器。",
        "tip_t2_fix_thk": "恒厚与原位样品的正式处理必须使用固定厚度。",
        "tip_t2_fix_thk_val": "所有样品统一厚度值，单位 mm。",
        "tip_t2_mu_label": "mu 越大，按同样 T 算出的厚度越小。",
        "tip_t2_full": "对各向同性样品优先推荐。可与其他模式同时勾选。",
        "tip_t2_sector": "仅对指定方位角扇区积分，突出方向性结构。可多选并行输出。",
        "tip_t2_sec_min": "扇区起始角（度）。支持跨 ±180°（例如 170 到 -170）。",
        "tip_t2_sec_max": "扇区结束角（度）。与起始角相同（模360）无效。",
        "tip_t2_sec_preview": "弹出2D窗口预览 I-Q 积分区域（扇区或全环），用于确认选区。",
        "tip_t2_sec_multi": "多扇区列表。支持 `-25~25;45~65`、`-25,25 45,65` 等格式；留空时使用上方单扇区。",
        "tip_t2_sec_each": "每个扇区输出到独立子文件夹（sector_XX_*）。",
        "tip_t2_sec_sum": "将所有扇区按像素权重合并成一条 I-Q，并单独输出。",
        "tip_t2_texture": "在给定 q 范围内输出 I 随方位角 chi 的分布。可与 I-Q 同时输出。",
        "tip_t2_qmin": "织构分析 q 最小值（A^-1）。",
        "tip_t2_qmax": "织构分析 q 最大值（A^-1），需大于 q_min。",
        "tip_t2_chi_preview": "弹出2D窗口预览 I-chi 使用的 q 环带范围。",
        "tip_t2_solid_angle": "必须与 Tab1 标定时保持一致。若不一致程序会阻断批处理。",
        "tip_t2_error_model": "azimuthal: 方位离散；poisson: 计数统计；none: 不计算误差。",
        "tip_t2_polarization": "仅在已知束线偏振因子时启用。未启用时传入 None；启用后数值必须在 -1 到 1。",
        "tip_t2_mask": "掩膜图：非零像素视为无效区域。",
        "tip_t2_flat": "平场校正图（可选）。",
        "tip_t2_ref_fixed": "全批次统一使用 Tab1 指定的 BG/Dark。",
        "tip_t2_ref_auto": "按曝光/I0/T/时间与样品最接近原则自动选 BG 和 Dark。",
        "tip_t2_bg_lib": "选择可供自动匹配的背景文件集合。",
        "tip_t2_dark_lib": "选择可供自动匹配的暗场文件集合。",
        "tip_t2_bg_lib_folder": "递归添加文件夹中的背景候选图像。",
        "tip_t2_dark_lib_folder": "递归添加文件夹中的暗场候选图像。",
        "tip_t2_clear_lib": "清空 BG/Dark 库。",
        "tip_t2_workers": "并行线程数，1 表示串行。建议 1~8。",
        "tip_t2_resume": "已存在输出文件时自动跳过，支持中断后续跑。",
        "tip_t2_overwrite": "忽略已存在输出并重新计算。",
        "tip_t2_strict": "检查能量/波长/距离/像素/尺寸一致性，不一致则停止。",
        "tip_t2_tolerance": "一致性阈值百分比，例如 0.5 表示 0.5%。",
        "tip_t2_export_cal2d": "导出 detector-space 绝对强度2D图、PONI、mask 和 metadata，供 pyFAI/pydidas 后续重新积分。",
        "tip_t2_cal2d_flat": "开启后 flat 会烧入导出2D图；后续 pyFAI 不应再次传入 flat。",
        "tip_t2_cal2d_dtype": "float32 文件更小；float64 保留更多数值精度。",
        "tip_t2_add": "支持多选二维图像（.tif/.tiff/.edf/.cbf）。",
        "tip_t2_add_folder": "递归添加文件夹中的二维图像（.tif/.tiff/.edf/.cbf）。",
        "tip_t2_clear": "清空队列，不会删除磁盘文件。",
        "tip_t2_check": "批量检查每个文件的 exp/mon/T、固定厚度、仪器身份和已启用的荧光设置。",
        "tip_t2_group": "按采集时间对队列文件分组，更新队列信息，并在 batch manifest 中记录分组数量/ID；不会改变输出路由或 BG/Dark 匹配。",
        "tip_t2_listbox": "显示当前待处理样品列表。",
        "tip_t2_run": "执行批处理。单文件失败不会中断整批。",
        "tip_t2_progress": "显示批处理进度。",
        "tip_t2_outdir": "可选。不填时默认输出到样品所在目录。",
        "tip_t2_out_label": "输出文件与 batch_report.csv 会写入该目录。",
        # --- Tab3 labels ---
        "lf_t3_global": "1. 全局与公式",
        "lbl_t3_k_factor": "K 因子:",
        "lbl_t3_pipeline": "流程:",
        "rb_t3_scaled": "仅比例缩放",
        "rb_t3_raw": "原始1D完整校正",
        "rb_t3_kd_formula": "外部1D未除厚度: I_abs = I_rel * K / d",
        "lbl_t3_thk": "固定厚度(mm):",
        "rb_t3_k_formula": "外部1D已除厚度: I_abs = I_rel * K",
        "lbl_t3_x_type": "X轴类型:",
        "lbl_t3_i0_semantic": "I0语义:",
        "lf_t3_execution": "2. 执行策略",
        "cb_t3_resume": "断点续跑(跳过已存在输出)",
        "cb_t3_overwrite": "强制覆盖输出",
        "lbl_t3_formats": "支持格式: .dat .txt .chi .csv .xml .h5 .hdf5 .hdf .nxs（列至少包含 X 与 I；Error 可选）",
        "lf_t3_raw_params": "3. 原始1D校正参数（raw流程）",
        "btn_t3_meta_from_batch": "由 Tab2 报告生成 metadata",
        "cb_t3_meta_thk": "优先使用 metadata 中的 thk_mm",
        "cb_t3_sync_bg": "BG参数跟随 Tab1 全局(bg_exp/bg_i0/bg_t)",
        "lbl_t3_sample_params": "样品固定参数 exp/i0/T:",
        "lbl_t3_bg_params": "BG固定参数 exp/i0/T:",
        "lbl_t3_outdir": "输出根目录:",
        # --- Tab3 hints ---
        "hint_t3_global": "K 来自 Tab1。先选流程，再选公式。原始1D流程会用到 exp/I0/T 与 BG1D/Dark1D。",
        "hint_t3_execution": "正式运行前先做预检查。正式输出不启用仅按存在性跳过的续跑。",
        "hint_t3_raw": "仅当流程=原始1D完整校正时生效。可直接使用 Tab2 的 batch_report.csv 或 metadata.csv。",
        "hint_t3_queue": '建议先点"预检查"确认每个文件的列解析情况。',
        # --- Tab3 tooltips ---
        "tip_t3_guide": "适合你在 pyFAI/其他软件完成积分后，仅在本程序做绝对标定。",
        "tip_t3_k": "必须 >0。优先使用 Tab1 最新标定值。",
        "tip_t3_scaled": "适合外部1D已做过本底/归一化，仅需绝对强度映射。",
        "tip_t3_raw": "适合外部1D是原始积分强度，需要在本页完成1D级扣本底和归一化。",
        "tip_t3_kd": "适用于外部积分结果仍是相对强度（尚未除厚度）。",
        "tip_t3_thk": "仅在 K/d 模式下使用。单位 mm。",
        "tip_t3_k_only": "适用于外部积分结果已经做了厚度归一化。",
        "tip_t3_x_mode": "auto 要求明确的 Q 单位(Å⁻¹、nm⁻¹或m⁻¹)或 Chi；q_nm⁻¹和q_m⁻¹会换算为Å⁻¹，2theta必须提供波长，未知轴阻止输出。",
        "tip_t3_resume": "输出存在时跳过，适合大批量中断后继续。",
        "tip_t3_overwrite": "忽略已存在结果并重算。",
        "tip_t3_meta": "可选。支持 metadata.csv，或直接选择 Tab2 的 batch_report.csv。",
        "tip_t3_bg1d": "必填（raw流程）。与样品同积分方式得到的 BG 1D。",
        "tip_t3_dark1d": "可选。未提供则按 0 处理。",
        "tip_t3_meta_from_batch": "从 Tab2 的 batch_report.csv 一键生成 Tab3 可用 metadata.csv，并自动回填路径。",
        "tip_t3_meta_thk": "开启后，若某样品 metadata 含 thk_mm，则覆盖固定厚度。",
        "tip_t3_sync_bg": "开启后 Tab3 的 BG 参数会随 Tab1/全局变化自动更新，避免陈旧值。",
        "tip_t3_add": "支持多选外部 relative 1D 积分结果文件。",
        "tip_t3_clear": "仅清空队列，不删除磁盘文件。",
        "tip_t3_check": "检查列识别、点数和坐标类型推断。",
        "tip_t3_listbox": "当前待转换的外部1D文件列表。",
        "tip_t3_run": "将外部1D相对强度按选定公式批量转换为绝对强度。",
        "tip_t3_progress": "显示外部1D批处理进度。",
        "tip_t3_outdir": "可选。不填时默认输出到首个输入文件所在目录。",
        # --- Window titles ---
        "title_t3_dryrun": "外部1D预检查结果",
        "title_k_history": "K 因子历史趋势",
        "title_t2_dryrun": "批处理预检查结果",
        "title_iq_preview": "I-Q 2D预览 - {name}",
        "title_ichi_preview": "I-chi 2D预览 - {name}",
        "title_mu_tool": "通用 μ 计算器（任意能量）",
        # --- 标准样选择 ---
        "lbl_t1_std_type": "标准样品:",
        "opt_std_srm3600": "NIST SRM 3600 (GC)",
        "opt_std_water": "纯水 (H\u2082O)",
        "opt_std_lupolen": "Lupolen (用户曲线)",
        "opt_std_custom": "自定义 (用户文件)",
        "lbl_t1_water_temp": "水温 (°C):",
        "lbl_t1_std_ref_file": "参考曲线文件:",
        "hint_t1_std_water": "水标准: q无关, dΣ/dΩ=0.01632 cm\u207b\xb9 (20 \u00b0C) (Orthaber et al. 2000)",
        "hint_t1_std_lupolen": "Lupolen: 批次相关; 请加载光束线标定曲线。",
        # --- 缓冲液扣除 ---
        "lf_t3_buffer": "缓冲液/溶剂扣除",
        "cb_t3_buffer_enable": "启用缓冲液扣除",
        "lbl_t3_buffer_file": "缓冲液1D文件:",
        "lbl_t3_alpha": "\u03b1 (缩放):",
        "lbl_t3_buffer_status": "(未加载)",
        "lf_t3_fluo": "荧光扣除",
        "cb_t3_fluo_enable": "启用荧光扣除",
        "lbl_t3_fluo_method": "方法:",
        "lbl_t3_fluo_f0": "F0 (cm\u207b\xb9):",
        "lbl_t3_fluo_file": "实测 F(q) 文件:",
        "lbl_t3_fluo_status": "(未加载)",
        "lf_t2_fluo": "荧光扣除（1D）",
        "cb_t2_fluo_enable": "启用荧光扣除",
        "lbl_t2_alpha": "背景 \u03b1缩放:",
        "cb_t2_buffer_enable": "启用背景 \u03b1-缩放",
        # --- 输出格式 ---
        "lbl_output_format": "输出格式:",
        "opt_fmt_tsv": "TSV (制表符分隔)",
        "opt_fmt_csv": "CSV (逗号分隔)",
        "opt_fmt_cansas_xml": "canSAS 1D XML",
        "opt_fmt_nxcansas_h5": "NXcanSAS HDF5",
        # --- μ 计算器新键 ---
        "lbl_mu_energy": "能量 (keV):",
        "lbl_mu_energy_or_wl": "或波长 (Å):",
        "lbl_mu_preset": "预设材料:",
        "lbl_mu_custom_comp": "自定义 (El:wt%, ...)",
        "lbl_mu_result_murho": "\u03bc/\u03c1 (cm\xb2/g):",
        "lbl_mu_result_mu": "\u03bc_linear (cm\u207b\xb9):",
        "btn_mu_add_row": "+ 元素",
        "btn_mu_del_row": "- 元素",
        "lbl_mu_contrib": "各元素贡献",
        # --- Messagebox bodies ---
        "msg_meta_gen_title": "metadata 已生成",
        "msg_batch_done_title": "批处理完成",
        "msg_batch_done_body": (
            "稳健批处理完成。\n"
            "样品成功: {sample_success}\n"
            "样品部分成功: {sample_partial}\n"
            "样品已跳过: {sample_skip}\n"
            "样品失败: {sample_fail}\n"
            "模式统计:\n{mode_summary}\n"
            "输出目录:\n{dir_summary}\n"
            "报告: {report}\n"
            "Cal2D manifest: {cal2d_manifest}\n"
            "Tab3 metadata: {tab3_metadata}\n"
            "元数据: {meta}"
        ),
        "msg_batch_no_1d": "未运行 1D、扇区或织构积分。",
        "msg_not_enabled": "未启用",
        "msg_export_failed": "导出失败",
        "msg_k_history_empty": "尚无 K 历史记录，请先运行一次标定。",
        "msg_k_history_file_empty": "历史文件为空。",
        "msg_k_history_read_error": "读取历史失败: {e}",
        # --- Dry-run panel labels ---
        "pre_k_factor": "K 因子:",
        "pre_pipeline": "流程:",
        "pre_corr_mode": "校正模式:",
        "pre_fixed_thk": "固定厚度(mm):",
        "pre_x_mode": "X轴模式:",
        "pre_i0_semantic": "I0语义:",
        "pre_warning_header": "[预检查警告]",
        "pre_pass_t3": "[预检查通过] 参数未见明显问题。",
        "pre_i0_norm": "I0 归一化模式:",
        "pre_integ_mode": "积分模式:",
        "pre_integ_none": "无",
        "pre_sector_output": "扇区输出:",
        "pre_sector_list": "扇区列表:",
        "pre_ref_mode": "参考模式:",
        "pre_error_model": "误差模型:",
        "pre_workers": "并行线程:",
        "pre_pass_t2": "[预检查通过] 未发现明显配置问题。",
        # --- Status / health labels ---
        "status_ok": "正常",
        "status_fail": "失败",
        "status_no_match": "无匹配",
        "status_match_fail": "匹配失败",
        # --- Lib info ---
        "var_bg_lib": "BG库: {n}",
        "var_dark_lib": "Dark库: {n}",
        # --- Mu tool ---
        "lbl_mu_wt_pct": "质量分数 (wt%)",
        "lbl_mu_density": "密度 rho (g/cm3):",
        "btn_mu_apply": "应用到批处理",
        # --- File row labels (Tab3) ---
        "lbl_t3_bg1d_file": "BG 1D 文件:",
        "lbl_t3_dark1d_file": "Dark 1D 文件:",
        "lbl_t3_meta_csv": "Metadata CSV:",
        "status_ready": "就绪",
        "tip_browse_file": "点击选择文件。",
        "tip_browse_dir": "点击选择文件夹。",
        "tip_output_format": "选择导出文件格式；内部格式 token 保持稳定，便于复现和读取报告。canSAS XML 和 NXcanSAS HDF5 要求 Q (Å⁻¹) 轴。",
        "lbl_t2_fluo_method": "方法:",
        "lbl_t2_fluo_f0": "F0 (cm⁻¹):",
        "lbl_t2_fluo_f0_uncertainty": "u(F0):",
        "lbl_t2_fluo_beta": "β:",
        "lbl_t2_fluo_beta_uncertainty": "u(β):",
        "lbl_t2_fluo_qmin": "qmin (Å⁻¹):",
        "lbl_t2_fluo_qmax": "qmax (Å⁻¹):",
        "lbl_t2_fluo_file": "实测 F(q) 文件:",
        "lbl_t3_fluo_beta_uncertainty": "u(β):",
        "lbl_t3_fluo_qmin": "qmin (Å⁻¹):",
        "lbl_t3_fluo_qmax": "qmax (Å⁻¹):",
        "tip_t2_fluo_method": "荧光模型：常数、高 q 估计或实测绝对 F(q)。",
        "tip_t2_fluo_f0": "常数荧光 F0，单位 cm⁻¹；constant 方法必须填写。",
        "tip_t2_fluo_f0_uncertainty": "F0 的标准不确定度 u(F0)，单位 cm⁻¹；未知时留空。",
        "tip_t2_fluo_beta": "荧光项缩放因子 β，必须 > 0。",
        "tip_t2_fluo_beta_uncertainty": "β 的标准不确定度 u(β)，未知时留空。",
        "tip_t2_fluo_qmin": "高 q 估计窗口下限，单位 Å⁻¹。",
        "tip_t2_fluo_qmax": "高 q 估计窗口上限，单位 Å⁻¹；必须大于 qmin。",
        "tip_t2_fluo_file": "实测荧光 F(q) 必须是单位 cm⁻¹ 的绝对 Q 曲线。",
        "tip_t3_fluo_beta_uncertainty": "β 的标准不确定度 u(β)，未知时留空。",
        "tip_t3_fluo_qmin": "高 q 估计窗口下限，单位 Å⁻¹。",
        "tip_t3_fluo_qmax": "高 q 估计窗口上限，单位 Å⁻¹；必须大于 qmin。",
        # --- Report messages ---
        "rpt_start_calib": "开始标定（稳健模式）...",
        "rpt_i0_norm_mode": "I0 归一化模式: {mode} (norm={formula})",
        "rpt_solid_angle": "SolidAngle 修正: {state}",
        "rpt_calib_ok": "标定成功（稳健估计）",
        # --- Ext 1D done messagebox ---
        "msg_ext_done_body": "外部1D绝对强度校正完成。\n成功: {ok}\n跳过: {skip}\n失败: {fail}\n输出目录: {out_dir}\n报告: {report}\n元数据: {meta}",
        # --- Dry-run warnings (Tab3) ---
        "warn_k_le_zero": "K 因子 <= 0。",
        "warn_kd_thk_le_zero": "K/d 模式下固定厚度必须 > 0 mm。",
        "warn_meta_read_fail": "metadata CSV 读取失败: {e}",
        "warn_raw_no_meta": "raw流程未提供 metadata CSV，将全部使用固定样品参数。",
        "warn_raw_no_bg1d": "raw流程缺少 BG 1D 文件。",
        "warn_bg1d_read_fail": "BG 1D 读取失败: {e}",
        "warn_dark1d_read_fail": "Dark 1D 读取失败: {e}",
        "warn_bg_norm_invalid": "BG 归一化因子 <=0，请检查 BG exp/i0/T。",
        # --- Dry-run warnings (Tab2) ---
        "warn_no_integ_mode": "未选择积分模式（至少勾选一种）。",
        "warn_sector_no_output": "扇区模式未勾选任何输出（分别保存/合并保存）。",
        "warn_sector_angle_invalid": "扇区角度范围无效：{e}",
        "warn_texture_q_invalid": "织构 q 范围无效：qmin 必须 < qmax。",
        "warn_auto_thk_mu": "自动厚度模式下 mu 必须 > 0。",
        "warn_fix_thk_le_zero": "固定厚度必须 > 0 mm。",
        "warn_auto_bg_empty": "自动匹配模式下 BG 库为空。",
        "warn_auto_dark_empty": "自动匹配模式下 Dark 库为空。",
        "warn_inst_issues": "仪器一致性发现 {n} 项问题（见下方详情）。",
        "warn_bg_norm_mismatch": "BG_Norm 与样品 Norm_s 量级差异过大 (BG/样品中位={ratio:.3g}, BG_Norm={bg_norm:.6g}, SampleMed={med:.6g})。",
        # --- Dry-run ext 1D status/reason ---
        "reason_norm_invalid": "样品归一化因子无效（exp/i0/T）",
        "reason_thk_invalid": "厚度无效（固定厚度或metadata thk_mm）",
        # --- Ext 1D messagebox ---
        "msg_t3_queue_empty": "队列为空，请先添加外部1D文件。",
        "msg_t2_queue_empty": "队列为空，请先添加样品文件再做预检查。",
        # --- Preview info labels ---
        "info_iq_sector": "扇区模式({n}): {desc}",
        "info_iq_full": "全环 (有效像素)",
        "info_iq_title": "Tab2 I-Q 积分区域预览",
        "info_ichi_title": "Tab2 I-chi (q环带) 预览",
        "info_iq_line1": "样品: {name} | 模式: {mode} | 覆盖像素: {pct:.2f}%",
        "info_iq_line2": "角度定义（pyFAI chi）：0°向右，+90°向下，-90°向上，±180°向左。",
        "info_ichi_line1": "样品: {name} | q区间: [{qmin:.4g}, {qmax:.4g}] A^-1 | 覆盖像素: {pct:.2f}%",
        "info_ichi_line2": "q 映射单位: {src}（用于对应 Tab2 radial_chi 的 q 选区）。",
        # --- Mu tool messagebox ---
        "msg_mu_wt_warn": "总 wt% = {w_tot}",
        "msg_mu_fail": "μ 估算失败: {e}",
        "status_batch_running": "批处理运行中……",
        "status_batch_completed": "批处理完成。",
        "status_batch_failed": "批处理失败，请查看错误详情。",
    },
}

# Safety-critical copy is kept together so the legacy bilingual dictionaries
# cannot silently drift back to the scientifically ambiguous labels.
I18N["en"].update({
    "lbl_k_record_readonly": "Read-only; from Tab1 (preflight must verify it)",
    "lbl_mu_data_source": "Data source and model",
    "title_mu_tool": "Material \u03bc calculator and provenance",
    "opt_mu_source_nist": "NIST 30 keV composition model (recommended)",
    "opt_mu_source_elam": "xraydb/Elam diagnostic",
    "cb_mu_porosity_risk": "Porosity/EBM risk",
    "btn_mu_apply": "Calculate \u03bc (diagnostic only)",
    "btn_mu_export_json": "Export provenance JSON",
    "title_mu_export": "Export material attenuation provenance",
    "msg_mu_export_requires_calculation": "Calculate mu before exporting provenance.",
    "msg_mu_geometry_changed": (
        "The PONI path, content, or photon energy changed after calculation. "
        "Recalculate mu before exporting provenance."
    ),
    "msg_mu_export_success": "Provenance JSON exported:\n{path}",
    "warn_k_missing_invalid": "K factor is missing or not a finite positive number.",
    "lbl_mu_density": "Density \u03c1 (Elam only, g/cm3):",
    "tip_t2_k_factor": (
        "Read-only K from Tab1. Formal output still requires the active complete "
        "CalibrationRecord to pass preflight identity checks."
    ),
    "tip_t3_k_factor": (
        "Read-only K from Tab1. Default or legacy K values cannot pass formal preflight."
    ),
    "t3_guide_text": (
        "1. Obtain a provenance-backed K in Tab1\n"
        "2. Import an explicitly relative external 1D profile\n"
        "3. Choose K/d or K scaling and X-axis semantics\n"
        "4. Dry-check correction state and calibration identity\n"
        "5. Export absolute intensity with a correction ledger"
    ),
    "hint_t3_global": (
        "Formal output accepts reduced relative (scaled) profiles only. Raw-count "
        "correction is disabled until it shares the validated 2D reduction kernel."
    ),
    "lf_t3_raw_params": "3. Disabled legacy raw-1D parameters",
    "rb_t2_auto_thk": "Disabled diagnostic: per-frame Beer-Lambert",
    "hint_t2_thickness": (
        "Formal output requires fixed d for constant-thickness/in-situ samples; every "
        "frame still uses its own T for normalization. Per-frame d is diagnostic-only."
    ),
    "tip_t2_auto_thk": (
        "Disabled for formal output. Diagnostic d=-ln(T)/mu can turn T drift into false "
        "thickness drift for constant-thickness in-situ series."
    ),
    "tip_t2_fix_thk": (
        "Recommended for constant-thickness and in-situ series. Per-frame T normalization "
        "remains active."
    ),
    "cb_t2_resume": "Disabled: exists-only resume",
    "tip_t2_resume": (
        "Disabled because ordinary 1D outputs were skipped by existence only, without "
        "processing-signature or content validation."
    ),
    "cb_t3_resume": "Disabled: exists-only resume",
    "hint_t3_execution": (
        "Dry Check is mandatory before running. Exists-only resume is disabled for formal "
        "output."
    ),
    "tip_t3_resume": (
        "Disabled because it has no processing-signature or content validation."
    ),
    "lbl_mu_source": (
        "Source: xraydb mu_elam / Elam database (diagnostic composition model)"
    ),
    "rb_t3_raw": "Disabled: legacy raw 1D correction",
    "hint_t3_raw": (
        "Formal raw-1D correction is disabled until dark-exposure matching and the NIST "
        "blank convention share the validated 2D reduction kernel."
    ),
    "tip_t3_raw": (
        "Disabled for scientific safety. Reintegrate a strict calibrated-2D package or "
        "provide an explicitly relative external profile."
    ),
    "tip_t2_mu_est": (
        "Open the provenance-aware diagnostic calculator: bundled NIST 30 keV "
        "composition snapshot or xraydb/Elam comparison."
    ),
    "tip_t2_mu": (
        "Read-only diagnostic mu. Formal fixed-thickness output does not consume this "
        "field or its provenance."
    ),
    "tip_t2_mu_label": (
        "Diagnostic attenuation result only; fixed d is the formal thickness input."
    ),
    "lbl_t3_alpha_uncertainty": "u(\u03b1), optional:",
    "hint_t3_alpha_uncertainty": (
        "Leave u(\u03b1) blank when unknown; combined uncertainty stays NaN and is "
        "never assumed to be zero."
    ),
    "lbl_t3_fluo_f0_uncertainty": "u(F0), optional:",
    "lbl_t3_fluo_beta": "\u03b2 (scale):",
    "lbl_t3_fluo_window": "High-q window:",
    "hint_t3_fluo": (
        "Opt-in additive correction on absolute cm^-1 after K/thickness and optional "
        "buffer. High-q methods are valid only where elastic SAXS is negligible."
    ),
})
I18N["zh"].update({
    "lbl_k_record_readonly": "\u53ea\u8bfb\uff1b\u7531 Tab1 \u751f\u6210\uff08\u987b\u901a\u8fc7\u9884\u68c0\uff09",
    "lbl_mu_data_source": "\u6570\u636e\u6e90\u4e0e\u6a21\u578b",
    "title_mu_tool": "\u6750\u6599 \u03bc \u8ba1\u7b97\u4e0e\u6eaf\u6e90",
    "opt_mu_source_nist": "NIST 30 keV \u6210\u5206\u6a21\u578b\uff08\u63a8\u8350\uff09",
    "opt_mu_source_elam": "xraydb/Elam \u8bca\u65ad\u6a21\u578b",
    "cb_mu_porosity_risk": "\u5b54\u9699/EBM \u98ce\u9669",
    "btn_mu_apply": "\u8ba1\u7b97 \u03bc\uff08\u4ec5\u8bca\u65ad\uff09",
    "btn_mu_export_json": "\u5bfc\u51fa\u6eaf\u6e90 JSON",
    "title_mu_export": "\u5bfc\u51fa\u6750\u6599\u8870\u51cf\u6eaf\u6e90",
    "msg_mu_export_requires_calculation": "\u8bf7\u5148\u8ba1\u7b97 mu\uff0c\u518d\u5bfc\u51fa\u6eaf\u6e90\u3002",
    "msg_mu_geometry_changed": (
        "\u8ba1\u7b97\u540e PONI \u8def\u5f84\u3001\u6587\u4ef6\u5185\u5bb9\u6216\u5149\u5b50\u80fd\u91cf\u5df2\u53d8\u66f4\u3002"
        "\u8bf7\u91cd\u65b0\u8ba1\u7b97 mu \u540e\u518d\u5bfc\u51fa\u6eaf\u6e90\u3002"
    ),
    "msg_mu_export_success": "\u6eaf\u6e90 JSON \u5df2\u5bfc\u51fa\uff1a\n{path}",
    "warn_k_missing_invalid": "K \u56e0\u5b50\u7f3a\u5931\u6216\u4e0d\u662f\u6709\u9650\u6b63\u6570\u3002",
    "lbl_mu_density": "\u5bc6\u5ea6 \u03c1\uff08\u4ec5 Elam\uff0cg/cm3\uff09:",
    "tip_t2_k_factor": (
        "K \u4e3a Tab1 \u53ea\u8bfb\u7ed3\u679c\u3002\u6b63\u5f0f\u8f93\u51fa\u4ecd\u5fc5\u987b\u7531\u5f53\u524d\u5b8c\u6574 CalibrationRecord "
        "\u901a\u8fc7\u9884\u68c0\u8eab\u4efd\u6821\u9a8c\u3002"
    ),
    "tip_t3_k_factor": (
        "K \u4e3a Tab1 \u53ea\u8bfb\u7ed3\u679c\uff1b\u9ed8\u8ba4\u503c\u6216\u65e7\u7248\u65e0\u6eaf\u6e90 K \u65e0\u6cd5\u901a\u8fc7\u6b63\u5f0f\u9884\u68c0\u3002"
    ),
    "t3_guide_text": (
        "1. \u5148\u5728 Tab1 \u83b7\u5f97\u6709\u6eaf\u6e90 K\n"
        "2. \u5bfc\u5165\u660e\u786e\u6807\u8bb0\u4e3a relative \u7684\u5916\u90e8 1D\n"
        "3. \u9009\u62e9 K/d \u6216 K \u7f29\u653e\u53ca X \u8f74\u8bed\u4e49\n"
        "4. \u9884\u68c0\u6821\u6b63\u72b6\u6001\u4e0e\u6807\u5b9a\u8eab\u4efd\n"
        "5. \u5bfc\u51fa\u5e26\u6821\u6b63 ledger \u7684\u7edd\u5bf9\u5f3a\u5ea6"
    ),
    "hint_t3_global": (
        "\u6b63\u5f0f\u8f93\u51fa\u53ea\u63a5\u53d7\u5df2\u5f52\u4e00\u5316\u7684 relative\uff08scaled\uff09\u66f2\u7ebf\u3002"
        "raw counts \u6821\u6b63\u5728\u5171\u4eab\u5df2\u9a8c\u8bc1 2D \u6838\u5fc3\u524d\u4fdd\u6301\u7981\u7528\u3002"
    ),
    "lf_t3_raw_params": "3. \u5df2\u7981\u7528\u7684\u65e7\u7248 raw 1D \u53c2\u6570",
    "rb_t2_auto_thk": "\u5df2\u7981\u7528\u8bca\u65ad\uff1a\u9010\u5e27 Beer-Lambert",
    "hint_t2_thickness": (
        "\u539f\u4f4d/\u6052\u539a\u6837\u54c1\u7684\u6b63\u5f0f\u8f93\u51fa\u5fc5\u987b\u4f7f\u7528\u56fa\u5b9a d\uff1b"
        "\u6bcf\u5e27\u4ecd\u4f7f\u7528\u5404\u81ea T \u505a\u900f\u5c04\u5f52\u4e00\u5316\u3002"
        "\u9010\u5e27 d=-ln(T)/mu \u4ec5\u4f5c\u8bca\u65ad\u3002"
    ),
    "tip_t2_auto_thk": (
        "\u6b63\u5f0f\u8f93\u51fa\u5df2\u7981\u7528\u3002\u5bf9\u6052\u539a\u539f\u4f4d\u5e8f\u5217\uff0cT \u6f02\u79fb\u4f1a\u88ab\u8bef\u5f53\u6210\u539a\u5ea6\u6f02\u79fb\u3002"
    ),
    "tip_t2_fix_thk": (
        "\u63a8\u8350\u7528\u4e8e\u539f\u4f4d\u548c\u6052\u539a\u5e8f\u5217\uff1b\u56fa\u5b9a d \u4e0d\u4f1a\u5173\u95ed\u9010\u5e27 T \u900f\u5c04\u5f52\u4e00\u5316\u3002"
    ),
    "cb_t2_resume": "\u5df2\u7981\u7528\uff1a\u4ec5\u6309\u5b58\u5728\u6027\u7eed\u8dd1",
    "tip_t2_resume": (
        "\u666e\u901a1D\u4ec5\u6309\u6587\u4ef6\u5b58\u5728\u6027\u8df3\u8fc7\uff0c\u4e0d\u6821\u9a8c\u7b7e\u540d\u6216\u5185\u5bb9\uff1b\u6821\u6b632D\u5305\u53e6\u6709\u72ec\u7acb\u5b8c\u6574\u6027\u6821\u9a8c\u3002"
        "\u9664\u975e\u5df2\u5ba1\u8ba1\u65e7\u8f93\u51fa\uff0c\u5426\u5219\u4fdd\u6301\u5173\u95ed\u3002"
    ),
    "cb_t3_resume": "\u5df2\u7981\u7528\uff1a\u4ec5\u6309\u5b58\u5728\u6027\u7eed\u8dd1",
    "hint_t3_execution": (
        "\u6b63\u5f0f\u8fd0\u884c\u524d\u5fc5\u987b\u9884\u68c0\u67e5\u3002\u65e7\u7248\u7eed\u8dd1\u53ea\u68c0\u67e5\u8f93\u51fa\u662f\u5426\u5b58\u5728\uff0c\u9ed8\u8ba4\u5173\u95ed\u3002"
    ),
    "tip_t3_resume": (
        "\u65e7\u7248/\u4e0d\u5b89\u5168\uff1a\u4ec5\u6309\u8f93\u51fa\u5b58\u5728\u6027\u8df3\u8fc7\uff0c\u4e0d\u6821\u9a8c\u5904\u7406\u7b7e\u540d\u6216\u6587\u4ef6\u5185\u5bb9\u3002"
        "\u9664\u975e\u5df2\u5ba1\u8ba1\u65e7\u8f93\u51fa\uff0c\u5426\u5219\u4fdd\u6301\u5173\u95ed\u3002"
    ),
    "lbl_mu_source": (
        "\u6765\u6e90\uff1axraydb mu_elam / Elam \u6570\u636e\u5e93\uff08\u8bca\u65ad\u6027\u6210\u5206\u6a21\u578b\uff09"
    ),
    "rb_t3_raw": "\u5df2\u7981\u7528\uff1a\u65e7\u7248 raw 1D \u6821\u6b63",
    "hint_t3_raw": (
        "\u5728\u6697\u573a\u66dd\u5149\u5339\u914d\u4e0e NIST blank \u7ea6\u5b9a\u7edf\u4e00\u5230\u5df2\u9a8c\u8bc1 2D \u6838\u5fc3\u524d\uff0c"
        "\u7981\u6b62\u7528 raw 1D \u8def\u5f84\u4ea7\u751f\u6b63\u5f0f\u7edd\u5bf9\u5f3a\u5ea6\u3002"
    ),
    "tip_t3_raw": (
        "\u51fa\u4e8e\u79d1\u5b66\u5b89\u5168\u5df2\u7981\u7528\u3002\u8bf7\u91cd\u79ef\u5206\u4e25\u683c\u6821\u6b632D\u5305\uff0c"
        "\u6216\u8f93\u5165\u663e\u5f0f\u6807\u8bb0\u4e3a relative \u7684\u5916\u90e81D\u3002"
    ),
    "tip_t2_mu_est": (
        "\u6253\u5f00\u5e26\u6eaf\u6e90\u7684\u8bca\u65ad\u8ba1\u7b97\u5668\uff1a\u5185\u7f6e NIST 30 keV \u6210\u5206\u5feb\u7167\uff0c"
        "\u6216 xraydb/Elam \u5bf9\u7167\u3002"
    ),
    "tip_t2_mu": (
        "\u53ea\u8bfb\u8bca\u65ad mu\u3002\u6b63\u5f0f\u56fa\u5b9a\u539a\u5ea6\u8f93\u51fa\u4e0d\u4f7f\u7528\u6b64\u503c\u53ca\u5176\u6eaf\u6e90\u3002"
    ),
    "tip_t2_mu_label": (
        "\u4ec5\u663e\u793a\u8bca\u65ad\u8870\u51cf\u7ed3\u679c\uff1b\u6b63\u5f0f\u539a\u5ea6\u8f93\u5165\u4e3a\u56fa\u5b9a d\u3002"
    ),
    "lbl_t3_alpha_uncertainty": "u(\u03b1)\uff08\u53ef\u9009\uff09:",
    "hint_t3_alpha_uncertainty": (
        "u(\u03b1) \u672a\u77e5\u65f6\u7559\u7a7a\uff1b\u5408\u6210\u4e0d\u786e\u5b9a\u5ea6\u4fdd\u6301 NaN\uff0c\u7edd\u4e0d\u9ed8\u8ba4\u4e3a 0\u3002"
    ),
    "lbl_t3_fluo_f0_uncertainty": "u(F0)\uff08\u53ef\u9009\uff09:",
    "lbl_t3_fluo_beta": "\u03b2 (\u7f29\u653e):",
    "lbl_t3_fluo_window": "\u9ad8 q \u7a97\u53e3:",
    "hint_t3_fluo": (
        "\u7edd\u5bf9 cm^-1 \u4e0a\u7684\u53ef\u9009\u52a0\u6027\u6263\u9664\uff0c\u4f4d\u4e8e K/\u539a\u5ea6\u4e0e\u53ef\u9009 buffer \u4e4b\u540e\u3002"
        "\u4ec5\u5f53\u9ad8 q \u7a97\u5185\u5f39\u6027 SAXS \u53ef\u5ffd\u7565\u65f6\uff0chigh-q \u65b9\u6cd5\u624d\u6210\u7acb\u3002"
    ),
})

apply_help_text(I18N)
I18N["en"].update({
    "header_subtitle": "SAXS Absolute-Intensity Calibration · 1D & 2D Workbench",
    "profile_open": "Profiles…",
    "calibration_badge_empty": "● No calibration",
    "calibration_badge_active": "● Active K = {value}",
    "t1_autofill_btn": "Auto-detect folder…",
    "t1_autofill_title": "Auto-detect Calibration Folder",
    "t1_step_files": "1. Files ({n}/4)",
    "t1_step_params": "2. Parameters",
    "t1_step_calibrate": "3. Calibrate K",
    "kpi_k_label": "K FACTOR",
    "kpi_spread_label": "STD DEV",
    "kpi_qrange_label": "Q RANGE (Å⁻¹)",
    "kpi_points_label": "POINTS",
    "report_copy_btn": "Copy report",
    "msg_report_copied": "Activity report has been copied to clipboard.",
    "t2_step1": "1. Calibration & Files",
    "t2_step2": "2. Thickness & Modes",
    "t2_step3": "3. Preflight",
    "t2_step4": "4. Process",
    "t3_step1": "1. Calibration & 1D",
    "t3_step2": "2. Formula & Axis",
    "t3_step3": "3. Preflight",
    "t3_step4": "4. Export",
    "badge_unchecked": "PREFLIGHT NEEDED",
    "badge_READY": "READY",
    "badge_CAUTION": "CAUTION",
    "badge_BLOCKED": "BLOCKED",
    "badge_running": "RUNNING",
    "badge_completed": "COMPLETED",
    "badge_failed": "FAILED",
    "profile_dialog_title": "Calibration Profiles & Workflow Presets",
    "profile_section_file": "Reusable Calibration Profile (.json)",
    "profile_section_presets": "Quick Workflow Presets (non-measured modes only)",
    "profile_save_btn": "Save Profile…",
    "profile_load_btn": "Load Profile…",
    "profile_apply_preset_btn": "Apply Preset",
    "profile_name_label": "Profile name:",
    "profile_desc_label": "Notes:",
    "profile_saved_msg": "Workbench profile saved to:\n{path}",
    "profile_loaded_msg": "Workbench profile loaded: {name}",
    "profile_preset_applied": "Applied workflow preset: {name}",
    "preset_iso_2d": "Isotropic 2D → 1D (SRM 3600 · Full-ring · Azimuthal)",
    "preset_aniso_2d": "Anisotropic 2D (Full-ring + Sector + I-chi Texture)",
    "preset_cal2d_pkg": "Calibrated 2D Package Export (EDF + PONI + Mask)",
    "preset_ext_1d": "External 1D Relative Scaling (K/d · Auto Q)",
    "help_jump_overview": "Overview",
    "help_jump_tab1": "Tab 1: Calibration",
    "help_jump_tab2": "Tab 2: 2D Batch",
    "help_jump_tab3": "Tab 3: External 1D",
    "help_jump_faq": "Troubleshooting",
    "help_jump_outputs": "Outputs",
    "bg_not_selected": "(not selected)",
    "status_telemetry": "Standard: {std}  ·  I0: {mode}",
    "t2_guide_text": "1. Load calibration and sample files → 2. Set thickness and integration\n"
                     "3. Run Preflight → 4. Process and review the report",
    "t3_guide_text": "1. Load calibration and relative-intensity profiles → 2. Select K/d or K\n"
                     "3. Run Preflight → 4. Export absolute intensity and review the report",
    "help_panel_intro": "Hover over a control to see its help. You can also select it with Tab, "
                        "then press F1. Press Esc to close the help.",
})
I18N["zh"].update({
    "header_subtitle": "SAXS 绝对强度标定 · 一维与二维批处理工作台",
    "profile_open": "配置预设…",
    "calibration_badge_empty": "● 未标定",
    "calibration_badge_active": "● 当前 K = {value}",
    "t1_autofill_btn": "自动识别目录…",
    "t1_autofill_title": "自动识别标定目录",
    "t1_step_files": "1. 文件 ({n}/4)",
    "t1_step_params": "2. 参数",
    "t1_step_calibrate": "3. 标定 K",
    "kpi_k_label": "K 因子",
    "kpi_spread_label": "离散度",
    "kpi_qrange_label": "Q 区间 (Å⁻¹)",
    "kpi_points_label": "有效点数",
    "report_copy_btn": "复制报告",
    "msg_report_copied": "运行报告已复制到剪贴板。",
    "t2_step1": "1. 标定与文件",
    "t2_step2": "2. 厚度与模式",
    "t2_step3": "3. 预检查",
    "t2_step4": "4. 批处理",
    "t3_step1": "1. 标定与曲线",
    "t3_step2": "2. 公式与坐标",
    "t3_step3": "3. 预检查",
    "t3_step4": "4. 导出",
    "badge_unchecked": "待预检",
    "badge_READY": "就绪",
    "badge_CAUTION": "注意",
    "badge_BLOCKED": "已阻断",
    "badge_running": "运行中",
    "badge_completed": "已完成",
    "badge_failed": "失败",
    "profile_dialog_title": "标定配置与工作流预设",
    "profile_section_file": "可复用标定配置文件 (.json)",
    "profile_section_presets": "快捷工作流预设（仅配置非实测模式）",
    "profile_save_btn": "保存当前配置…",
    "profile_load_btn": "加载已保存配置…",
    "profile_apply_preset_btn": "套用预设",
    "profile_name_label": "配置名称:",
    "profile_desc_label": "说明:",
    "profile_saved_msg": "工作台配置已保存至:\n{path}",
    "profile_loaded_msg": "已加载工作台配置: {name}",
    "profile_preset_applied": "已套用工作流预设: {name}",
    "preset_iso_2d": "各向同性 2D → 1D（SRM 3600 · 全环 · 方位角误差）",
    "preset_aniso_2d": "各向异性 2D（全环 + 扇区 + I-chi 织构）",
    "preset_cal2d_pkg": "校正 2D 数据包导出（EDF + PONI + Mask）",
    "preset_ext_1d": "外部 1D 相对强度换算（K/d · 自动 Q 轴）",
    "help_jump_overview": "概览",
    "help_jump_tab1": "Tab1 标定",
    "help_jump_tab2": "Tab2 二维批处理",
    "help_jump_tab3": "Tab3 外部一维",
    "help_jump_faq": "常见问题",
    "help_jump_outputs": "输出文件",
    "bg_not_selected": "（未选择）",
    "status_telemetry": "标准样: {std}  ·  I0: {mode}",
    "t2_guide_text": "1. 加载标定记录和样品文件 → 2. 设置厚度与积分方式\n"
                     "3. 完成预检查 → 4. 处理数据并查看报告",
    "t3_guide_text": "1. 加载标定记录和相对强度曲线 → 2. 选择 K/d 或 K\n"
                     "3. 完成预检查 → 4. 导出绝对强度并查看报告",
    "help_panel_intro": "将鼠标停在按钮或输入栏上即可查看说明；也可按 Tab 选中控件，"
                        "再按 F1 查看。按 Esc 收起说明。",
})

try:
    from saxs_ui_kit import apply_ios_theme, promote_primary_buttons, toggle_theme

    def theme_backend_available():
        return True

except Exception:
    # ---- sv_ttk Sun-Valley theme (lightweight Win11-style) ----
    try:
        import sv_ttk as _sv_ttk
    except ImportError:
        _sv_ttk = None

    def theme_backend_available():
        return _sv_ttk is not None

    def apply_ios_theme(root):
        if _sv_ttk is not None:
            _sv_ttk.set_theme("light")
            return True
        if root is not None:
            try:
                root._saxsabs_theme_unavailable = True
            except Exception:
                pass
        return False

    def promote_primary_buttons(root):
        return None  # sv_ttk handles Accent.TButton natively

    def toggle_theme(root):
        if _sv_ttk is None:
            app = getattr(root, "_app_ref", None)
            if app is not None:
                callback = getattr(app, "_report_theme_unavailable", None)
                if callback is not None:
                    callback()
            else:
                try:
                    root._saxsabs_theme_unavailable = True
                except Exception:
                    pass
            return False
        _sv_ttk.toggle_theme()
        # update native tk widgets after theme switch
        app = getattr(root, '_app_ref', None)
        if app is not None:
            app._sync_native_widget_colors()
        return True

ToolTip = ContextToolTip

try:
    from saxs_core import load_session, session_geometry
except Exception:
    def load_session(path):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return _validate_session_payload(payload)

    def session_geometry(session_payload):
        if not isinstance(session_payload, dict):
            return {}
        geom = session_payload.get("geometry", {})
        return geom if isinstance(geom, dict) else {}


def _validate_session_payload(payload):
    """Validate session fields before they can mutate Workbench state.

    Session files are user-authored provenance inputs.  Missing optional fields
    remain backward compatible, while present schema, numeric, and geometry
    values are rejected explicitly instead of being coerced to NaN or silently
    interpreted relative to the process CWD.
    """
    if not isinstance(payload, dict):
        raise ValueError("session payload must be a JSON object")
    schema = payload.get("schema")
    if schema is not None and str(schema).strip() not in {
        "saxsabs.session.v1",
        "saxsabs.workbench.session.v1",
    }:
        raise ValueError(f"unsupported session schema: {schema!r}")
    geometry = payload.get("geometry")
    if geometry is not None:
        if not isinstance(geometry, dict):
            raise ValueError("session geometry must be an object")
        for key in ("px_mm", "wl_A", "dist_mm"):
            if key not in geometry or geometry[key] is None:
                continue
            try:
                value = float(geometry[key])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"session geometry {key} must be numeric") from exc
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"session geometry {key} must be finite and > 0")
    calibration = payload.get("calibration", {})
    if calibration is not None and not isinstance(calibration, dict):
        raise ValueError("session calibration must be an object")
    calibration = calibration if isinstance(calibration, dict) else {}
    k_value = calibration.get("k_factor", payload.get("k_factor"))
    if k_value is not None:
        try:
            k_numeric = float(k_value)
        except (TypeError, ValueError) as exc:
            raise ValueError("session k_factor must be numeric") from exc
        if not np.isfinite(k_numeric) or k_numeric <= 0:
            raise ValueError("session k_factor must be finite and > 0")
    path_fields = {
        "data_path",
        "poni_path",
        "bg_path",
        "dark_path",
        "std_path",
        "calibration_record_path",
        "record_path",
    }
    for key in path_fields:
        value = payload.get(key)
        if value is not None and not isinstance(value, (str, Path)):
            raise ValueError(f"session {key} must be a path string")
    for key in path_fields:
        value = calibration.get(key)
        if value is not None and not isinstance(value, (str, Path)):
            raise ValueError(f"session calibration {key} must be a path string")
    return payload

try:
    import saxs_mpl_style
except Exception:
    _style_path = Path(__file__).resolve().parent / "saxs_mpl_style.py"
    if _style_path.exists():
        try:
            import importlib.util as _importlib_util

            _style_spec = _importlib_util.spec_from_file_location("saxs_mpl_style", _style_path)
            if _style_spec is None or _style_spec.loader is None:
                raise ImportError(f"Cannot load Matplotlib style module: {_style_path}")
            saxs_mpl_style = _importlib_util.module_from_spec(_style_spec)
            sys.modules.setdefault("saxs_mpl_style", saxs_mpl_style)
            _style_spec.loader.exec_module(saxs_mpl_style)
        except Exception:
            saxs_mpl_style = None
    else:
        saxs_mpl_style = None

    if saxs_mpl_style is None:
        class _SaxsMplStyleFallback:
            PRESET_LABELS = {
                "raw_inspection": "Raw inspection",
                "publication": "Publication",
            }
            SCIENCE_COLORS = {
                "blue": "#2b6cb0",
                "orange": "#dd6b20",
                "gray": "#4a5568",
            }

            @staticmethod
            def apply_nature_style(*_args, **_kwargs):
                return None

            @classmethod
            def preset_choices(cls):
                return cls.PRESET_LABELS.items()

            @staticmethod
            def create_figure(**kwargs):
                from matplotlib.figure import Figure

                kwargs.pop("preset", None)
                kwargs.setdefault("figsize", (7.2, 5.0))
                kwargs.setdefault("dpi", 100)
                return Figure(**kwargs)

            @staticmethod
            def style_axes(ax, xlabel=None, ylabel=None, **_kwargs):
                if xlabel:
                    ax.set_xlabel(xlabel)
                if ylabel:
                    ax.set_ylabel(ylabel)
                return ax

            @staticmethod
            def style_legend(ax, loc="best", **_kwargs):
                handles, _labels = ax.get_legend_handles_labels()
                return ax.legend(loc=loc) if handles else None

            @staticmethod
            def style_colorbar(colorbar, label=None, **_kwargs):
                if label:
                    colorbar.set_label(label)
                return colorbar

            @staticmethod
            def save_figure(fig, path, **_kwargs):
                fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04)
                return Path(path)

        saxs_mpl_style = _SaxsMplStyleFallback()

try:
    from saxsabs.core.calibration import estimate_k_factor_robust
except Exception:
    estimate_k_factor_robust = None

try:
    from saxsabs.constants import (
        NIST_SRM3600_DATA,
        STANDARD_REGISTRY,
        get_reference_data,
        water_dsdw,
    )
except Exception:
    NIST_SRM3600_DATA = np.array([
        [0.008, 35.0], [0.010, 34.2], [0.020, 30.8], [0.030, 28.8],
        [0.040, 27.5], [0.050, 26.8], [0.060, 26.3], [0.080, 25.4],
        [0.100, 23.6], [0.120, 20.8], [0.150, 15.8], [0.180, 10.9],
        [0.200, 8.4],  [0.220, 6.5],  [0.250, 4.2]
    ])
    STANDARD_REGISTRY = None
    get_reference_data = None
    water_dsdw = None

try:
    from saxsabs.core.mu_calculator import (
        XRAYDB_VERSION,
        calculate_mu,
        mu_rho_single,
        parse_composition_string,
        MATERIAL_PRESETS,
    )
except Exception:
    XRAYDB_VERSION = "unavailable"
    calculate_mu = None
    mu_rho_single = None
    parse_composition_string = None
    MATERIAL_PRESETS = None

try:
    from saxsabs.core.material_attenuation import (
        NIST_30_KEV_TABLE,
        NOMINAL_MATERIALS,
        WT_FRACTION_BASIS,
        calculate_material_attenuation,
        calculate_nominal_material_attenuation,
        identify_nominal_material,
        parse_weight_composition_string,
        provenance_sha256,
    )
except ImportError:
    NIST_30_KEV_TABLE = None
    NOMINAL_MATERIALS = {}
    WT_FRACTION_BASIS = "wt_fraction"
    calculate_material_attenuation = None
    calculate_nominal_material_attenuation = None
    identify_nominal_material = None
    parse_weight_composition_string = None
    provenance_sha256 = None

try:
    from saxsabs.core.buffer_subtraction import subtract_buffer
except Exception:
    subtract_buffer = None

try:
    from saxsabs.core.fluorescence_subtraction import (
        combine_sequential_standard_uncertainties,
        parse_fluorescence_method,
        subtract_fluorescence,
    )
except Exception:
    subtract_fluorescence = None
    combine_sequential_standard_uncertainties = None
    parse_fluorescence_method = None

try:
    from saxsabs.core.execution_policy import (
        parse_run_policy,
        resolve_output_path_for_write,
        should_skip_all_existing,
    )
except Exception:
    parse_run_policy = None
    resolve_output_path_for_write = None

    def should_skip_all_existing(existing_flags, policy):
        if not existing_flags:
            return False
        resume_enabled = bool(getattr(policy, "resume_enabled", False))
        overwrite_existing = bool(getattr(policy, "overwrite_existing", False))
        if overwrite_existing:
            return False
        if not resume_enabled:
            return False
        return all(bool(x) for x in existing_flags)

try:
    from saxsabs.core.preflight import evaluate_preflight_gate
except Exception:
    evaluate_preflight_gate = None

try:
    from saxsabs.core.workbench_preflight_gate import (
        approve_preflight,
        choose_initial_window_geometry,
        format_mu_for_batch,
        require_current_preflight,
    )
except Exception:
    approve_preflight = None
    choose_initial_window_geometry = None
    format_mu_for_batch = None
    require_current_preflight = None

try:
    from saxsabs.core.intensity_state import (
        require_absolute_input_for_buffer_subtraction,
        require_absolute_input_for_fluorescence_subtraction,
        require_relative_input_for_absolute_scaling,
        serialize_correction_ledger,
    )
except ImportError:
    require_absolute_input_for_buffer_subtraction = None
    require_absolute_input_for_fluorescence_subtraction = None
    require_relative_input_for_absolute_scaling = None
    serialize_correction_ledger = None

try:
    from saxsabs.io.writers import write_cansas1d_xml, write_nxcansas_h5
except Exception:
    write_cansas1d_xml = None
    write_nxcansas_h5 = None

try:
    from saxsabs.io.parsers import (
        profile_intensity as _core_profile_intensity,
        profile_uncertainty as _core_profile_uncertainty,
        read_external_1d_profile as _core_read_external_1d_profile,
    )
except Exception:
    _core_profile_intensity = None
    _core_profile_uncertainty = None
    _core_read_external_1d_profile = None

try:
    from saxsabs.io.parsers import (
        canonicalize_q_unit as _core_canonicalize_q_unit,
        q_axis_kind as _core_q_axis_kind,
    )
except Exception:
    _core_canonicalize_q_unit = None
    _core_q_axis_kind = None


def _profile_intensity(profile):
    if _core_profile_intensity is not None:
        return _core_profile_intensity(profile)
    for key in ("intensity", "i_abs", "i_rel"):
        if key in profile:
            return np.asarray(profile[key], dtype=np.float64)
    raise KeyError("profile has no intensity array")


def _profile_uncertainty(profile):
    if _core_profile_uncertainty is not None:
        return _core_profile_uncertainty(profile)
    for key in ("uncertainty", "err_abs", "err_rel"):
        if key in profile:
            return np.asarray(profile[key], dtype=np.float64)
    raise KeyError("profile has no uncertainty array")

try:
    from saxsabs.io.calibrated2d import (
        SCHEMA_VERSION as CALIBRATED2D_SCHEMA_VERSION,
        Calibrated2DExportConfig,
        build_absolute_detector_image,
        make_sample_id,
        write_calibrated2d_package,
    )
except Exception:
    CALIBRATED2D_SCHEMA_VERSION = None
    Calibrated2DExportConfig = None
    build_absolute_detector_image = None
    make_sample_id = None
    write_calibrated2d_package = None

try:
    from saxsabs.io.detector_images import (
        load_detector_header as _core_load_detector_header,
        load_detector_image as _core_load_detector_image,
    )
except Exception:
    _core_load_detector_header = None
    _core_load_detector_image = None


def _close_detector_handle(image):
    close = getattr(image, "close", None)
    if callable(close):
        close()


def _workbench_load_detector_image(path, *, dtype=np.float64):
    """Copy pixels/header through the shared loader, keeping fabio.open patchable."""
    if _core_load_detector_image is not None:
        return _core_load_detector_image(path, dtype=dtype, open_image_fn=fabio.open)
    image = fabio.open(path)
    try:
        raw = getattr(image, "data", None)
        if raw is None:
            raise ValueError(f"detector image has no pixel data: {path}")
        if dtype is None:
            data = np.array(raw, copy=True)
        else:
            data = np.array(raw, dtype=dtype, copy=True, order="C")
        header = dict(getattr(image, "header", None) or {})
        return SimpleNamespace(data=data, header=header)
    finally:
        _close_detector_handle(image)


def _workbench_load_detector_header(path):
    if _core_load_detector_header is not None:
        return _core_load_detector_header(path, open_image_fn=fabio.open)
    image = fabio.open(path)
    try:
        return dict(getattr(image, "header", None) or {})
    finally:
        _close_detector_handle(image)


def _workbench_load_detector_pixels(path, *, dtype=np.float64):
    return _workbench_load_detector_image(path, dtype=dtype).data


def _calibrated2d_package_paths(root_dir, sample_id):
    root = Path(root_dir)
    return {
        "image": root / "images" / f"{sample_id}_cal2d.edf",
        "mask_npy": root / "masks" / f"{sample_id}_mask.npy",
        "mask_edf": root / "masks" / f"{sample_id}_mask.edf",
        "poni": root / "geometry" / f"{sample_id}.poni",
        "metadata": root / "metadata" / f"{sample_id}_cal2d.json",
    }


_CAL2D_EXPECTED_UNSET = object()


def _cal2d_contract_value(value):
    if isinstance(value, dict):
        return {str(key): _cal2d_contract_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_cal2d_contract_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _allocate_calibrated2d_rerun_id(root_dir, sample_id, max_attempts=9999):
    """Allocate one collision-free package ID without touching an existing five-file set."""
    if not any(path.exists() for path in _calibrated2d_package_paths(root_dir, sample_id).values()):
        return sample_id
    for index in range(1, int(max_attempts) + 1):
        candidate = f"{sample_id}_rerun{index}"
        paths = _calibrated2d_package_paths(root_dir, candidate)
        if not any(path.exists() for path in paths.values()):
            return candidate
    raise FileExistsError(
        f"could not allocate calibrated 2D rerun package after {max_attempts} attempts: {sample_id}"
    )


def _validate_existing_calibrated2d_package(
    root_dir,
    sample_id,
    *,
    expected_image=None,
    expected_mask=_CAL2D_EXPECTED_UNSET,
    expected_poni_path=None,
    expected_metadata=None,
):
    paths = _calibrated2d_package_paths(root_dir, sample_id)
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise ValueError(
            "incomplete existing calibrated 2D package; missing files: " + "; ".join(missing)
        )

    for label, package_path in paths.items():
        try:
            size = package_path.stat().st_size
        except OSError as exc:
            raise ValueError(
                f"unreadable existing calibrated 2D package file ({label}): {package_path}: {exc}"
            ) from exc
        if size <= 0:
            raise ValueError(
                f"truncated existing calibrated 2D package file ({label}): {package_path} is empty"
            )

    metadata_path = paths["metadata"]
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError) as exc:
        raise ValueError(
            f"invalid existing calibrated 2D metadata: {metadata_path}: {exc}"
        ) from exc
    if metadata.get("schema") != CALIBRATED2D_SCHEMA_VERSION:
        raise ValueError(
            "invalid existing calibrated 2D metadata schema: "
            f"{metadata.get('schema')!r}"
        )

    try:
        image_data = np.asarray(_workbench_load_detector_pixels(paths["image"], dtype=None))
    except Exception as exc:
        raise ValueError(f"unreadable calibrated 2D EDF image: {paths['image']}: {exc}") from exc
    if image_data.ndim != 2 or image_data.size == 0 or not np.any(np.isfinite(image_data)):
        raise ValueError("invalid calibrated 2D EDF image: expected a non-empty finite 2D array")

    try:
        mask_npy = np.asarray(np.load(paths["mask_npy"], allow_pickle=False))
    except Exception as exc:
        raise ValueError(f"unreadable calibrated 2D NPY mask: {paths['mask_npy']}: {exc}") from exc
    try:
        mask_edf = np.asarray(_workbench_load_detector_pixels(paths["mask_edf"], dtype=None))
    except Exception as exc:
        raise ValueError(f"unreadable calibrated 2D EDF mask: {paths['mask_edf']}: {exc}") from exc
    if mask_npy.ndim != 2 or mask_edf.ndim != 2:
        raise ValueError("invalid calibrated 2D masks: expected 2D arrays")
    if image_data.shape != mask_npy.shape or image_data.shape != mask_edf.shape:
        raise ValueError(
            "calibrated 2D package shape mismatch: "
            f"image={image_data.shape}, mask_npy={mask_npy.shape}, mask_edf={mask_edf.shape}"
        )
    for label, mask_data in (("mask_npy", mask_npy), ("mask_edf", mask_edf)):
        try:
            is_binary = bool(np.all(np.isin(mask_data, (0, 1))))
        except (TypeError, ValueError):
            is_binary = False
        if not is_binary:
            raise ValueError(f"invalid calibrated 2D {label}: mask values must be 0 or 1")
    if not np.array_equal(mask_npy, mask_edf):
        raise ValueError("calibrated 2D mask content mismatch between mask_npy and mask_edf")

    try:
        poni_text = paths["poni"].read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"unreadable calibrated 2D PONI: {paths['poni']}: {exc}") from exc
    if "poni_version:" not in poni_text.lower() or "detector:" not in poni_text.lower():
        raise ValueError("invalid calibrated 2D PONI: missing poni_version or Detector")

    qc = metadata.get("qc")
    if isinstance(qc, dict):
        expected_image_shape = qc.get("image_shape")
        expected_mask_shape = qc.get("mask_shape")
        if expected_image_shape is not None and tuple(expected_image_shape) != image_data.shape:
            raise ValueError("calibrated 2D metadata/image shape mismatch")
        if expected_mask_shape is not None and tuple(expected_mask_shape) != mask_npy.shape:
            raise ValueError("calibrated 2D metadata/mask shape mismatch")

    files = metadata.get("files")
    if not isinstance(files, dict):
        raise ValueError("invalid existing calibrated 2D metadata: missing files mapping")
    expected_refs = {
        "calibrated_image": paths["image"],
        "mask_npy": paths["mask_npy"],
        "mask_edf": paths["mask_edf"],
        "poni": paths["poni"],
    }
    for key, expected in expected_refs.items():
        reference = files.get(key)
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError(f"invalid existing calibrated 2D metadata: missing files.{key}")
        resolved = (metadata_path.parent / reference).resolve()
        if resolved != expected.resolve():
            raise ValueError(
                f"invalid existing calibrated 2D metadata reference for {key}: {reference}"
            )

    if expected_image is not None:
        expected_image_data = np.asarray(expected_image)
        if expected_image_data.shape != image_data.shape:
            raise ValueError(
                "calibrated 2D current image shape mismatch: "
                f"existing={image_data.shape}, current={expected_image_data.shape}"
            )
        dtype_name = (
            (expected_metadata or {}).get("source", {}).get("cal2d_dtype")
            if isinstance(expected_metadata, dict)
            else None
        )
        try:
            expected_image_data = expected_image_data.astype(
                np.dtype(dtype_name or image_data.dtype),
                copy=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid current calibrated 2D dtype: {dtype_name!r}") from exc
        if not np.array_equal(image_data, expected_image_data, equal_nan=True):
            raise ValueError("calibrated 2D image content mismatch with current calculation")

    if expected_mask is not _CAL2D_EXPECTED_UNSET:
        if expected_mask is None:
            current_mask = np.zeros(image_data.shape, dtype=np.uint8)
        else:
            current_mask = np.asarray(expected_mask)
            if current_mask.shape != image_data.shape:
                raise ValueError(
                    "calibrated 2D current mask shape mismatch: "
                    f"existing={image_data.shape}, current={current_mask.shape}"
                )
            current_mask = np.where(current_mask != 0, 1, 0).astype(np.uint8)
        if not np.array_equal(mask_npy, current_mask):
            raise ValueError("calibrated 2D mask content mismatch with current mask")

    if expected_poni_path is not None:
        current_poni = Path(expected_poni_path)
        if not current_poni.is_file():
            raise ValueError(f"current calibrated 2D PONI is not a regular file: {current_poni}")
        try:
            poni_matches = paths["poni"].read_bytes() == current_poni.read_bytes()
        except OSError as exc:
            raise ValueError(f"unable to compare current calibrated 2D PONI: {exc}") from exc
        if not poni_matches:
            raise ValueError("calibrated 2D PONI content mismatch with current geometry")

    if expected_metadata is not None:
        if not isinstance(expected_metadata, dict):
            raise ValueError("current calibrated 2D metadata contract must be a mapping")
        binding_keys = (
            "calibration_context_fingerprint",
            "normalization",
            "background",
            "integration_policy",
            "flat_path",
            "source",
        )
        for key in binding_keys:
            if key not in expected_metadata:
                raise ValueError(f"current calibrated 2D metadata contract is missing {key}")
            if _cal2d_contract_value(metadata.get(key)) != _cal2d_contract_value(
                expected_metadata[key]
            ):
                raise ValueError(f"calibrated 2D metadata binding mismatch for {key}")
    return paths

# Core normalization + parsing (used to deduplicate GUI logic)
try:
    from saxsabs.core.normalization import compute_norm_factor as _core_compute_norm_factor
except Exception:
    _core_compute_norm_factor = None

try:
    from saxsabs.core.detector_reduction import (
        normalize_detector_frame,
        validate_blank_transmission,
    )
except Exception:
    normalize_detector_frame = None
    validate_blank_transmission = None

try:
    from saxsabs.core.calibration_context import (
        CalibrationContext,
        builtin_reference_identity,
        canonical_reference_sha256,
        normalize_standard_key,
        sha256_file,
    )
except Exception:
    CalibrationContext = None
    builtin_reference_identity = None
    canonical_reference_sha256 = None
    normalize_standard_key = None
    sha256_file = None

try:
    from saxsabs.core.calibration_record import (
        CALIBRATION_RECORD_SCHEMA,
        build_calibration_uncertainty_payload as _core_build_calibration_uncertainty_payload,
        read_calibration_record as _core_read_calibration_record,
        resolve_sample_thickness_config as _core_resolve_sample_thickness_config,
        write_calibration_record as _core_write_calibration_record,
    )
except Exception:
    CALIBRATION_RECORD_SCHEMA = "saxsabs.workbench_calibration_record.v1"
    _core_build_calibration_uncertainty_payload = None
    _core_read_calibration_record = None
    _core_resolve_sample_thickness_config = None
    _core_write_calibration_record = None

try:
    from saxsabs.io.parsers import parse_header_values as _core_parse_header_values
except Exception:
    _core_parse_header_values = None

# Reference matching (BG/Dark auto-match) - extracted
try:
    from saxsabs.core.reference_matching import (
        build_reference_library as _core_build_reference_library,
        reference_score as _core_reference_score,
        select_best_reference as _core_select_best_reference,
    )
except Exception:
    _core_build_reference_library = None
    _core_reference_score = None
    _core_select_best_reference = None

# 机时 / session grouper
try:
    from saxsabs.core.session_grouper import (
        cluster_by_acquisition_time as _core_cluster_by_acquisition_time,
        AcquisitionGroup as _CoreAcquisitionGroup,
    )
except Exception:
    _core_cluster_by_acquisition_time = None
    _CoreAcquisitionGroup = None

# Optional smart dataset discovery & reusable calibration profile system
try:
    from saxsabs.core.discovery import discover_dataset as _core_discover_dataset
except Exception:
    _core_discover_dataset = None

try:
    from saxsabs.core.calibration_profile import (
        CALIBRATION_PROFILE_SCHEMA as _CORE_CALIBRATION_PROFILE_SCHEMA,
        CalibrationProfile as _CoreCalibrationProfile,
    )
except Exception:
    _CORE_CALIBRATION_PROFILE_SCHEMA = "saxsabs.calibration_profile.v1"
    _CoreCalibrationProfile = None

FLOAT_PATTERN = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
HC_KEV_A = 12.398419843320025  # E(keV) * lambda(A)
MONITOR_NORM_MODES = ("rate", "integrated")

class SAXSAbsWorkbenchApp:
    def __init__(self, root, language="en"):
        # Select the interactive backend only when a real Tk workbench is starting.
        matplotlib.use("TkAgg")
        self.root = root
        self.language = (language or "en").strip().lower()
        if self.language not in SUPPORTED_LANGUAGES:
            self.language = "en"
        self.root.title(self.tr("app_title"))
        geometry = None
        if choose_initial_window_geometry is not None:
            geometry = choose_initial_window_geometry(
                self.root.winfo_screenwidth(),
                self.root.winfo_screenheight(),
                minimum_width=WORKBENCH_MIN_SIZE[0],
                minimum_height=WORKBENCH_MIN_SIZE[1],
            )
            self.root.geometry(geometry.tk_geometry)
        else:
            self.root.geometry("960x620")
        self.root.minsize(*self._window_min_size_for_geometry(geometry))
        
        # Apply shared scientific plot defaults globally.
        saxs_mpl_style.apply_nature_style("raw_inspection")
        
        self.set_style(initialize_theme=True)
        self._tooltips = []
        self._output_format_combos = []
        self._workflow_status_vars = {}
        self._workflow_status_labels = {}
        self._workflow_badges = {}
        self._workflow_display_states = {}
        self._scroll_frames = []
        self._themed_badges = []
        self._themed_hairlines = []
        self._themed_brand_bars = []
        self._card_frames = []
        self._step_badges = {}
        self._kpi_vars = {}
        self._auxiliary_figures = []
        self._pol_entries = []

        # === Top Brand Header Bar ===
        self._header_shell = ttk.Frame(self.root, style="Header.TFrame", padding=(14, 10, 14, 10))
        self._header_shell.pack(fill="x")
        self._header_shell.columnconfigure(1, weight=1)

        brand_bar = tk.Frame(
            self._header_shell,
            width=4,
            background=self._ui_colors["accent"],
            highlightthickness=0,
            borderwidth=0,
        )
        brand_bar.grid(row=0, column=0, rowspan=2, sticky="ns", padx=(0, 11), pady=(2, 2))
        self._themed_brand_bars.append(brand_bar)

        title_row = ttk.Frame(self._header_shell, style="Header.TFrame")
        title_row.grid(row=0, column=1, sticky="w")
        self.lbl_header_title = ttk.Label(
            title_row, text=self.tr("header_title"), style="HeaderTitle.TLabel"
        )
        self.lbl_header_title.pack(side="left")
        self._version_badge = self._make_badge(
            title_row, text=f"v{APP_VERSION}", variant="accent"
        )
        self._version_badge.pack(side="left", padx=(8, 0), pady=(2, 0))

        self.lbl_header_subtitle = ttk.Label(
            self._header_shell, text=self.tr("header_subtitle"), style="HeaderSub.TLabel"
        )
        self.lbl_header_subtitle.grid(row=1, column=1, sticky="w", pady=(2, 0))
        self._register_i18n_widget(self.lbl_header_subtitle, "header_subtitle")

        header_actions = ttk.Frame(self._header_shell, style="Header.TFrame")
        header_actions.grid(row=0, column=2, sticky="e")

        self.btn_profile = ttk.Button(
            header_actions,
            text=self.tr("profile_open"),
            command=self.open_profile_manager,
            style="Secondary.TButton",
        )
        self.btn_profile.pack(side="left", padx=(6, 0))
        self._register_i18n_widget(self.btn_profile, "profile_open")
        self.add_tooltip(self.btn_profile, "tip_profile_dialog")

        self.btn_calibration_load = ttk.Button(
            header_actions,
            text=self.tr("calibration_load"),
            command=self._browse_calibration_record,
            style="Secondary.TButton",
        )
        self.btn_calibration_load.pack(side="left", padx=(6, 0))
        self._register_i18n_widget(self.btn_calibration_load, "calibration_load")

        self.btn_lang = ttk.Button(
            header_actions,
            text=self._lang_button_text(),
            width=8,
            command=self.toggle_language,
            style="Secondary.TButton",
        )
        self.btn_lang.pack(side="left", padx=(6, 0))

        self.btn_theme = ttk.Button(
            header_actions,
            text=self.tr("theme_toggle"),
            command=lambda: toggle_theme(self.root),
            style="Secondary.TButton",
        )
        self.btn_theme.pack(side="left", padx=(6, 0))
        if not theme_backend_available():
            self.btn_theme.configure(
                state="disabled",
                text=f"{self.tr('theme_toggle')} ({self.tr('theme_unavailable')})",
            )

        self._calibration_summary_var = tk.StringVar(value=self.tr("calibration_badge_empty"))
        self._calibration_badge = self._make_badge(
            self._header_shell,
            textvariable=self._calibration_summary_var,
            variant="neutral",
        )
        self._calibration_badge.grid(row=1, column=2, sticky="e", pady=(4, 0))
        self.add_tooltip(self._calibration_badge, "tip_calibration_badge")

        header_line = tk.Frame(
            self.root, height=1, background=self._ui_colors["border"], highlightthickness=0
        )
        header_line.pack(fill="x")
        self._themed_hairlines.append(header_line)

        # === 全局共享状态 ===
        self.global_vars = {
            "k_factor": tk.StringVar(value=""),
            "poni_path": tk.StringVar(),
            "bg_path": tk.StringVar(),
            "dark_path": tk.StringVar(),
            "bg_exp": tk.DoubleVar(value=1.0),
            "bg_i0": tk.DoubleVar(value=1.0),
            "bg_t": tk.DoubleVar(value=1.0),
            "monitor_mode": tk.StringVar(value="rate"),
            "apply_solid_angle": tk.BooleanVar(value=True),
            "k_solid_angle": tk.StringVar(value="unknown"),
            "mask_path": tk.StringVar(),
            "flat_path": tk.StringVar(),
            "polarization_enabled": tk.BooleanVar(value=False),
            "polarization_factor": tk.DoubleVar(value=0.0),
        }
        self.global_vars["k_factor"].trace_add("write", self._refresh_calibration_summary)
        self.global_vars["monitor_mode"].trace_add("write", self._refresh_status_telemetry)
        self.global_vars["bg_path"].trace_add("write", self._refresh_bg_display_summary)
        self.global_vars["polarization_enabled"].trace_add(
            "write", self._sync_polarization_entries
        )
        self.calibration_context = None
        self.calibration_record_provenance_complete = None
        self.calibration_record_source_files_verified = None
        self.calibration_k_value = None
        self.calibration_uncertainty = None
        self.calibration_record_path = None
        self.session_geometry_fallback = {}
        self.t2_preflight_approval = None
        self.t2_preflight_fingerprint = None
        self.t2_preflight_level = None
        self.t3_preflight_approval = None
        self.t3_preflight_fingerprint = None
        self.t3_preflight_level = None

        # === 布局 ===
        self.nb = ttk.Notebook(root)

        self.tab1 = ttk.Frame(self.nb)
        self.tab2 = ttk.Frame(self.nb)
        self.tab3 = ttk.Frame(self.nb)
        self.tab_help = ttk.Frame(self.nb)

        self.nb.add(self.tab1, text=self.tr("tab1"))
        self.nb.add(self.tab2, text=self.tr("tab2"))
        self.nb.add(self.tab3, text=self.tr("tab3"))
        self.nb.add(self.tab_help, text=self.tr("tab4"))

        # --- Elevated Status Bar ---
        status_line = tk.Frame(
            self.root, height=1, background=self._ui_colors["border"], highlightthickness=0
        )
        status_line.pack(fill="x", side="bottom")
        self._themed_hairlines.append(status_line)

        self._status_bar_frame = ttk.Frame(self.root, style="StatusBar.TFrame", padding=(12, 4))
        self._status_bar_frame.pack(fill="x", side="bottom")
        self._status_bar_frame.columnconfigure(0, weight=1)
        self._status_var = tk.StringVar(value=self.tr("status_ready"))
        self._status_bar = ttk.Label(
            self._status_bar_frame,
            textvariable=self._status_var,
            style="Status.TLabel",
            anchor="w",
        )
        self._status_bar.grid(row=0, column=0, sticky="ew")
        self._telemetry_var = tk.StringVar(value="")
        self._status_telemetry_lbl = ttk.Label(
            self._status_bar_frame,
            textvariable=self._telemetry_var,
            style="StatusMeta.TLabel",
            anchor="e",
        )
        self._status_telemetry_lbl.grid(row=0, column=1, sticky="e", padx=(12, 0))
        self.nb.pack(expand=1, fill="both", padx=10, pady=(4, 6))

        self.init_tab1_k_calc()
        self.init_tab2_batch()
        self.init_tab3_external_1d()
        self.init_tab_help()
        self._refresh_status_telemetry()
        self._refresh_bg_display_summary()
        self._refresh_step_indicators()
        promote_primary_buttons(self.root)
        install_context_help(self.root)
        self._sync_native_widget_colors()
        self.root.bind_all("<MouseWheel>", self._on_workbench_mousewheel, add="+")
        self.root.bind_all("<Button-4>", self._on_workbench_mousewheel, add="+")
        self.root.bind_all("<Button-5>", self._on_workbench_mousewheel, add="+")
        self.root.bind_all("<FocusIn>", self._on_workbench_focus, add="+")

    def _refresh_calibration_summary(self, *_args):
        target = getattr(self, "_calibration_summary_var", None)
        badge = getattr(self, "_calibration_badge", None)
        if target is None:
            return
        raw = self.global_vars["k_factor"].get()
        active = False
        formatted_value = ""
        try:
            value = float(raw)
            if math.isfinite(value) and value > 0:
                active = True
                formatted_value = f"{value:.6g}"
                text = self.tr("calibration_badge_active").format(value=formatted_value)
            else:
                text = self.tr("calibration_badge_empty")
        except (TypeError, ValueError):
            text = self.tr("calibration_badge_empty")
        target.set(text)
        if badge is not None:
            self._set_badge_variant(badge, "success" if active else "neutral")
        if hasattr(self, "_kpi_vars") and "k" in self._kpi_vars:
            self._kpi_vars["k"].set(formatted_value if active else "—")
        self._refresh_step_indicators()

    def _refresh_status_telemetry(self, *_args):
        target = getattr(self, "_telemetry_var", None)
        if target is None:
            return
        std_key = (
            self.t1_std_type.get()
            if hasattr(self, "t1_std_type") and self.t1_std_type.get()
            else "SRM3600"
        )
        mode = self.global_vars["monitor_mode"].get() if hasattr(self, "global_vars") else "rate"
        target.set(self.tr("status_telemetry").format(std=std_key, mode=mode))

    def _refresh_bg_display_summary(self, *_args):
        target = getattr(self, "_t2_bg_display_var", None)
        if target is None:
            return
        raw = str(self.global_vars["bg_path"].get() or "").strip()
        if not raw:
            target.set(self.tr("bg_not_selected"))
            return
        parts = [p.strip() for p in raw.split(";") if p.strip()]
        if len(parts) == 1:
            target.set(Path(parts[0]).name)
        else:
            target.set(f"{Path(parts[0]).name} (+{len(parts) - 1})")

    def _refresh_step_indicators(self, *_args):
        """Update live readiness step chips on Tab 1, Tab 2, and Tab 3 without altering state."""
        if not hasattr(self, "_step_badges"):
            return
        k_active = False
        try:
            k_val = float(self.global_vars["k_factor"].get())
            k_active = math.isfinite(k_val) and k_val > 0
        except (TypeError, ValueError, KeyError, AttributeError):
            k_active = False

        # Tab 1 steps
        if "t1" in self._step_badges and hasattr(self, "t1_files"):
            filled = sum(
                1
                for key in ("std", "bg", "dark", "poni")
                if str(self.t1_files[key].get() or "").strip()
            )
            b_files, b_params, b_cal = self._step_badges["t1"]
            b_files.configure(text=self.tr("t1_step_files").format(n=filled))
            b_params.configure(text=self.tr("t1_step_params"))
            b_cal.configure(text=self.tr("t1_step_calibrate"))
            self._set_badge_variant(b_files, "success" if filled == 4 else ("accent" if filled > 0 else "neutral"))
            self._set_badge_variant(b_params, "accent" if filled == 4 and not k_active else ("success" if k_active else "neutral"))
            self._set_badge_variant(b_cal, "success" if k_active else "neutral")

        # Tab 2 steps
        if "t2" in self._step_badges:
            b1, b2, b3, b4 = self._step_badges["t2"]
            b1.configure(text=self.tr("t2_step1"))
            b2.configure(text=self.tr("t2_step2"))
            b3.configure(text=self.tr("t2_step3"))
            b4.configure(text=self.tr("t2_step4"))
            has_files = bool(getattr(self, "t2_files", []))
            try:
                has_thk = float(self.t2_fixed_thk.get()) > 0
            except Exception:
                has_thk = False
            state = self._workflow_display_states.get("t2", "unchecked")
            self._set_badge_variant(b1, "success" if (k_active and has_files) else ("accent" if (k_active or has_files) else "neutral"))
            self._set_badge_variant(b2, "success" if has_thk else ("accent" if has_files else "neutral"))
            self._set_badge_variant(
                b3,
                "success" if state in {"READY", "completed"} else (
                    "warning" if state == "CAUTION" else (
                        "error" if state == "BLOCKED" else "neutral"
                    )
                ),
            )
            self._set_badge_variant(
                b4,
                "success" if state == "completed" else (
                    "accent" if state == "running" else (
                        "error" if state == "failed" else "neutral"
                    )
                ),
            )

        # Tab 3 steps
        if "t3" in self._step_badges:
            b1, b2, b3, b4 = self._step_badges["t3"]
            b1.configure(text=self.tr("t3_step1"))
            b2.configure(text=self.tr("t3_step2"))
            b3.configure(text=self.tr("t3_step3"))
            b4.configure(text=self.tr("t3_step4"))
            has_files = bool(getattr(self, "t3_files", []))
            mode = self.t3_corr_mode.get() if hasattr(self, "t3_corr_mode") else "k_over_d"
            try:
                formula_ready = mode == "k_only" or float(self.t3_fixed_thk.get()) > 0
            except Exception:
                formula_ready = False
            state = self._workflow_display_states.get("t3", "unchecked")
            self._set_badge_variant(b1, "success" if (k_active and has_files) else ("accent" if (k_active or has_files) else "neutral"))
            self._set_badge_variant(b2, "success" if formula_ready else ("accent" if has_files else "neutral"))
            self._set_badge_variant(
                b3,
                "success" if state in {"READY", "completed"} else (
                    "warning" if state == "CAUTION" else (
                        "error" if state == "BLOCKED" else "neutral"
                    )
                ),
            )
            self._set_badge_variant(
                b4,
                "success" if state == "completed" else (
                    "accent" if state == "running" else (
                        "error" if state == "failed" else "neutral"
                    )
                ),
            )

    def _browse_calibration_record(self):
        path = filedialog.askopenfilename(
            parent=self.root, title=self.tr("calibration_load"),
            filetypes=[("Calibration record", "*.json")],
        )
        if not path:
            return
        try:
            self.load_calibration_record(path)
            self.report(f"Loaded calibration record: {path}")
        except Exception as exc:
            self.show_error("msg_calib_error_title", str(exc))
            self.report(f"[ERROR] {exc}")

    def _show_activity_report(self):
        self.nb.select(self.tab1)
        self.result_nb.select(self.report_panel)

    def _copy_activity_report(self):
        if not hasattr(self, "txt_report"):
            return
        content = self.txt_report.get("1.0", "end-1c")
        self.root.clipboard_clear()
        self.root.clipboard_append(content)
        self.root.update()
        self.show_info("result_report", self.tr("msg_report_copied"))

    def tr(self, key):
        lang_pack = I18N.get(self.language, I18N["en"])
        return lang_pack.get(key, key)

    def _lang_button_text(self):
        return self.tr("lang_toggle_to_zh") if self.language == "en" else self.tr("lang_toggle_to_en")

    @staticmethod
    def _window_min_size_for_geometry(geometry):
        if geometry is None:
            return WORKBENCH_MIN_SIZE
        return (
            min(WORKBENCH_MIN_SIZE[0], int(geometry.width)),
            min(WORKBENCH_MIN_SIZE[1], int(geometry.height)),
        )

    def toggle_language(self):
        self.language = "zh" if self.language == "en" else "en"
        self.refresh_ui_language()

    def refresh_ui_language(self):
        self._prune_dead_widgets()
        self.root.title(self.tr("app_title"))
        if hasattr(self, "lbl_header_title"):
            self.lbl_header_title.configure(text=self.tr("header_title"))
        if hasattr(self, "btn_theme"):
            theme_text = self.tr("theme_toggle")
            if not theme_backend_available():
                theme_text = f"{theme_text} ({self.tr('theme_unavailable')})"
            self.btn_theme.configure(text=theme_text)
        if hasattr(self, "btn_lang"):
            self.btn_lang.configure(text=self._lang_button_text())
        if hasattr(self, "nb"):
            self.nb.tab(self.tab1, text=self.tr("tab1"))
            self.nb.tab(self.tab2, text=self.tr("tab2"))
            self.nb.tab(self.tab3, text=self.tr("tab3"))
            self.nb.tab(self.tab_help, text=self.tr("tab4"))
        if hasattr(self, "_i18n_widgets"):
            for widget, key in self._i18n_widgets:
                try:
                    widget.configure(text=self.tr(key))
                except Exception:
                    pass
        if hasattr(self, "_i18n_tooltips"):
            for tt, key in self._i18n_tooltips:
                try:
                    tt.text = self.tr(key)
                except Exception:
                    pass
        if hasattr(self, "_i18n_hints"):
            for lbl, key in self._i18n_hints:
                try:
                    lbl.configure(text=f"{self.tr('hint_prefix')}: {self.tr(key)}")
                except Exception:
                    pass
        if hasattr(self, "t1_std_combo") and hasattr(self, "t1_std_type"):
            standard_options = (
                "opt_std_srm3600",
                "opt_std_water",
                "opt_std_lupolen",
                "opt_std_custom",
            )
            values = [self.tr(key) for key in standard_options]
            self.t1_std_combo.configure(values=values)
            self._t1_std_option_map = {
                self.tr("opt_std_srm3600"): "SRM3600",
                self.tr("opt_std_water"): "Water_20C",
                self.tr("opt_std_lupolen"): "Lupolen",
                self.tr("opt_std_custom"): "Custom",
            }
            standard_key = str(self.t1_std_type.get() or "SRM3600")
            display_by_key = {
                "SRM3600": self.tr("opt_std_srm3600"),
                "Water_20C": self.tr("opt_std_water"),
                "Lupolen": self.tr("opt_std_lupolen"),
                "Custom": self.tr("opt_std_custom"),
            }
            self.t1_std_combo.set(display_by_key.get(standard_key, values[0]))
        self._refresh_output_format_combos()
        if hasattr(self, "_status_var"):
            try:
                current_status = str(self._status_var.get())
                if current_status in {
                    I18N["en"].get("status_ready"),
                    I18N["zh"].get("status_ready"),
                }:
                    self._status_var.set(self.tr("status_ready"))
            except Exception:
                pass
        self._refresh_workbench_job_status_text()
        self._refresh_calibration_summary()
        self._refresh_status_telemetry()
        self._refresh_bg_display_summary()
        if hasattr(self, "t2_bg_lib_info"):
            self.t2_bg_lib_info.set(
                self.tr("var_bg_lib").format(n=len(getattr(self, "t2_bg_candidates", [])))
            )
        if hasattr(self, "t2_dark_lib_info"):
            self.t2_dark_lib_info.set(
                self.tr("var_dark_lib").format(n=len(getattr(self, "t2_dark_candidates", [])))
            )
        for tab, state in getattr(self, "_workflow_display_states", {}).copy().items():
            self._update_workflow_display(tab, state)
        self._refresh_step_indicators()
        for button, shown in getattr(self, "_disclosure_widgets", []):
            button.configure(text=self.tr("hide_details" if shown[0] else "show_details"))
        if hasattr(self, "result_nb"):
            self.result_nb.tab(self.plot_panel, text=self.tr("result_plot"))
            self.result_nb.tab(self.report_panel, text=self.tr("result_report"))
            self._refresh_empty_plot_text()
        self.refresh_help_text()
        # Language changes only redraw labels and derived display text.  They
        # do not alter the scientific configuration that the last Dry Check
        # approved, so retain both in-memory approvals here.
        self.refresh_queue_status(invalidate=False)
        self.refresh_external_1d_status(invalidate=False)

    def _register_i18n_widget(self, widget, key):
        if not hasattr(self, "_i18n_widgets"):
            self._i18n_widgets = []
        self._i18n_widgets.append((widget, key))

    def _output_format_labels(self):
        return [self.tr(f"opt_fmt_{token}") for token in OUTPUT_FORMAT_TOKENS]

    def _output_format_label(self, token):
        token = str(token or "tsv").strip().lower()
        if token not in OUTPUT_FORMAT_TOKENS:
            token = "tsv"
        return self.tr(f"opt_fmt_{token}")

    def _configure_output_format_combo(self, combo, token_var):
        """Show localized format labels while retaining stable internal tokens."""
        display_var = tk.StringVar(value=self._output_format_label(token_var.get()))
        combo.configure(textvariable=display_var, values=self._output_format_labels())

        def _on_format_selected(_event=None):
            selected = str(display_var.get())
            for token in OUTPUT_FORMAT_TOKENS:
                if selected == self.tr(f"opt_fmt_{token}"):
                    token_var.set(token)
                    break
            else:
                # A stale label should never leak into the processing contract.
                token_var.set("tsv")
                display_var.set(self._output_format_label("tsv"))

        combo.bind("<<ComboboxSelected>>", _on_format_selected, add="+")
        if not hasattr(self, "_output_format_combos"):
            self._output_format_combos = []
        self._output_format_combos.append((combo, token_var, display_var))
        return display_var

    def _refresh_output_format_combos(self):
        alive = []
        for combo, token_var, display_var in getattr(self, "_output_format_combos", []):
            try:
                combo.configure(values=self._output_format_labels())
                token = str(token_var.get() or "tsv").strip().lower()
                if token not in OUTPUT_FORMAT_TOKENS:
                    token = "tsv"
                    token_var.set(token)
                display_var.set(self._output_format_label(token))
                alive.append((combo, token_var, display_var))
            except Exception:
                pass
        self._output_format_combos = alive

    def _fmt_queue_info(self, total, uniq):
        if total == uniq:
            return f"{self.tr('queue_files')}: {uniq}"
        return f"{self.tr('queue_files')}: {total} ({self.tr('queue_dedup')} {uniq})"

    def split_path_list(self, raw):
        if raw is None:
            return []
        s = str(raw).strip()
        if not s:
            return []

        tokens = [t.strip().strip('"').strip("'") for t in re.split(r"[;\n\|]+", s) if t.strip()]
        if not tokens:
            tokens = [s]

        out = []
        seen = set()
        for t in tokens:
            p = str(Path(t))
            k = p.lower()
            if k in seen:
                continue
            seen.add(k)
            out.append(p)
        return out

    def read_required_dark_exposure(self, dark_path):
        """Read the dark exposure used for exposure-matched subtraction."""
        exp, _mon, _trans = self.parse_header(dark_path)
        try:
            value = float(exp)
        except (TypeError, ValueError) as exc:
            raise ValueError("dark exposure metadata is required for absolute reduction") from exc
        if not np.isfinite(value) or value <= 0:
            raise ValueError("dark exposure metadata must be finite and > 0")
        return value

    def build_integration_correction_kwargs(
        self,
        *,
        correct_solid_angle,
        error_model="none",
        mask=None,
        flat=None,
        polarization_factor=None,
    ):
        """Build the correction policy shared by K calibration and sample integration."""
        kwargs = {"correctSolidAngle": bool(correct_solid_angle)}
        error_name = str(error_model or "none").strip().lower()
        if error_name != "none":
            kwargs["error_model"] = error_name
        if mask is not None:
            kwargs["mask"] = mask
        if flat is not None:
            kwargs["flat"] = flat
        if polarization_factor is not None:
            factor = float(polarization_factor)
            if not np.isfinite(factor) or factor < -1.0 or factor > 1.0:
                raise ValueError("Polarization factor must be finite and in [-1, 1]")
            kwargs["polarization_factor"] = factor
        return kwargs

    def _optional_file_sha256(self, path):
        text = str(path or "").strip()
        if not text:
            return None
        if sha256_file is None:
            raise RuntimeError("CalibrationContext hashing support is unavailable")
        file_path = Path(text)
        if not file_path.is_file():
            raise FileNotFoundError(f"calibration context file not found: {file_path}")
        return sha256_file(file_path)

    def _current_mu_poni_snapshot(self):
        """Read the current PONI identity and photon energy for mu provenance."""

        snapshot = {
            "path": "",
            "sha256": None,
            "energy_kev": None,
            "error": None,
        }
        poni_var = getattr(self, "global_vars", {}).get("poni_path")
        path_text = str(
            poni_var.get() if poni_var is not None and hasattr(poni_var, "get") else ""
        ).strip()
        if not path_text:
            return snapshot
        path = Path(path_text).expanduser().resolve()
        snapshot["path"] = str(path)
        try:
            snapshot["sha256"] = self._optional_file_sha256(path)
            ai = pyFAI.load(path)
            wavelength_m = float(ai.wavelength)
            if not np.isfinite(wavelength_m) or wavelength_m <= 0:
                raise ValueError("PONI wavelength must be finite and > 0")
            snapshot["energy_kev"] = float(HC_KEV_A / (wavelength_m * 1e10))
        except Exception as exc:
            snapshot["error"] = f"{type(exc).__name__}: {exc}"
        return snapshot

    @staticmethod
    def _mu_payload_geometry_is_current(payload, snapshot):
        """Return True only when cached mu provenance still matches the PONI."""

        if not isinstance(payload, dict) or snapshot.get("error"):
            return False
        expected_path = str(payload.get("geometry_poni_path") or "")
        current_path = str(snapshot.get("path") or "")
        if expected_path != current_path:
            return False
        if payload.get("geometry_poni_sha256") != snapshot.get("sha256"):
            return False
        expected_energy = payload.get("geometry_energy_kev")
        current_energy = snapshot.get("energy_kev")
        if expected_energy is None or current_energy is None:
            return expected_energy is None and current_energy is None
        try:
            return bool(
                np.isclose(
                    float(expected_energy),
                    float(current_energy),
                    rtol=0.0,
                    atol=1.0e-12,
                )
            )
        except (TypeError, ValueError):
            return False

    def _refresh_and_verify_active_calibration_record(self, *, k_factor):
        """Re-read the active record and bind its K/context to the current cache."""
        if _core_read_calibration_record is None:
            raise RuntimeError("calibration record support is unavailable")
        record_path = getattr(self, "calibration_record_path", None)
        if not str(record_path or "").strip():
            self.calibration_record_provenance_complete = False
            self.calibration_record_source_files_verified = False
            raise ValueError(
                "正式输出要求已加载的 CalibrationRecord；请在 Tab1 重新标定或加载完整记录。"
            )
        try:
            loaded = _core_read_calibration_record(record_path)
        except Exception as exc:
            self.calibration_record_provenance_complete = False
            self.calibration_record_source_files_verified = False
            raise ValueError(
                f"正式输出前重新验证 CalibrationRecord 失败: {exc}"
            ) from exc

        cached_context = getattr(self, "calibration_context", None)
        if not isinstance(cached_context, CalibrationContext):
            self.calibration_record_provenance_complete = False
            self.calibration_record_source_files_verified = False
            raise ValueError("当前缓存缺少有效 CalibrationContext。")
        if not loaded.provenance_complete or loaded.provenance_missing:
            self.calibration_record_provenance_complete = False
            self.calibration_record_source_files_verified = False
            detail = ", ".join(loaded.provenance_missing) or "unknown provenance gap"
            raise ValueError("CalibrationRecord provenance 不完整: " + detail)
        if loaded.calibration_context.fingerprint() != cached_context.fingerprint():
            self.calibration_record_provenance_complete = False
            self.calibration_record_source_files_verified = False
            raise ValueError(
                "CalibrationRecord 的 CalibrationContext fingerprint 与当前缓存不一致；"
                "请重新加载记录。"
            )

        cached_k = getattr(self, "calibration_k_value", None)
        try:
            same_record_cache_k = np.isclose(
                float(loaded.k_factor), float(cached_k), rtol=1e-12, atol=0.0
            )
            same_record_requested_k = np.isclose(
                float(loaded.k_factor), float(k_factor), rtol=1e-12, atol=0.0
            )
        except (TypeError, ValueError):
            same_record_cache_k = False
            same_record_requested_k = False
        if not (same_record_cache_k and same_record_requested_k):
            self.calibration_record_provenance_complete = False
            self.calibration_record_source_files_verified = False
            raise ValueError(
                "CalibrationRecord K、当前缓存 K 与本次运行 K 不一致；请重新加载记录。"
            )

        self.calibration_record_provenance_complete = True
        self.calibration_record_source_files_verified = True
        return loaded
    def require_calibration_context_for_batch(
        self,
        *,
        k_factor,
        monitor_mode,
        poni_path,
        mask_path,
        flat_path,
        correct_solid_angle,
        polarization_factor,
    ):
        """Fail closed unless the active batch operator matches the calibrated K."""
        if CalibrationContext is None:
            raise RuntimeError("CalibrationContext support is unavailable")
        calibrated = getattr(self, "calibration_context", None)
        if not isinstance(calibrated, CalibrationContext):
            raise ValueError(
                "当前 K 没有 CalibrationContext；手工输入或旧版 K 禁止用于正式输出，请先在 Tab1 重新标定。"
            )
        provenance_missing = calibrated.provenance_missing_fields()
        if provenance_missing:
            raise ValueError(
                "Tab2 正式输出禁止使用来源不完整的 CalibrationContext；缺少: "
                + ", ".join(provenance_missing)
            )
        self._refresh_and_verify_active_calibration_record(k_factor=k_factor)
        calibrated_k = getattr(self, "calibration_k_value", None)
        try:
            same_k = np.isclose(float(k_factor), float(calibrated_k), rtol=1e-12, atol=0.0)
        except (TypeError, ValueError):
            same_k = False
        if not same_k:
            raise ValueError("当前 K 已在标定后被修改；请恢复标定 K 或重新运行 Tab1。")

        poni_text = str(poni_path or "").strip()
        if not poni_text:
            raise ValueError("PONI path is required for CalibrationContext validation")
        current = CalibrationContext(
            formula_version=WORKBENCH_FORMULA_VERSION,
            monitor_mode=str(monitor_mode).strip().lower(),
            poni_sha256=self._optional_file_sha256(poni_text),
            mask_sha256=self._optional_file_sha256(mask_path),
            flat_sha256=self._optional_file_sha256(flat_path),
            correct_solid_angle=bool(correct_solid_angle),
            polarization_factor=polarization_factor,
            standard_key=calibrated.standard_key,
            standard_thickness_cm=calibrated.standard_thickness_cm,
        )
        calibrated.assert_operator_compatible(current)
        return calibrated

    def require_trusted_k_for_external(
        self, k_factor, *, pipeline_mode=None, monitor_mode=None
    ):
        """Require Tab3 absolute scaling to use the active, provenance-backed K."""
        calibrated = getattr(self, "calibration_context", None)
        if CalibrationContext is None or not isinstance(calibrated, CalibrationContext):
            raise ValueError(
                "Tab3 正式绝对强度输出要求有效 CalibrationContext；"
                "默认、手工或旧版无来源 K 禁止使用，请先在 Tab1 标定或加载完整标定记录。"
            )
        provenance_missing = calibrated.provenance_missing_fields()
        if provenance_missing:
            raise ValueError(
                "Tab3 禁止使用来源不完整的 K；标定记录缺少: "
                + ", ".join(provenance_missing)
            )
        self._refresh_and_verify_active_calibration_record(k_factor=k_factor)
        calibrated_k = getattr(self, "calibration_k_value", None)
        try:
            trusted = (
                np.isfinite(float(k_factor))
                and np.isfinite(float(calibrated_k))
                and np.isclose(float(k_factor), float(calibrated_k), rtol=1e-12, atol=0.0)
            )
        except (TypeError, ValueError):
            trusted = False
        if not trusted:
            raise ValueError("Tab3 当前 K 与标定记录不匹配或已被修改；请恢复标定 K。")
        normalized_pipeline = str(pipeline_mode or "").strip().lower()
        if normalized_pipeline == "raw":
            raise ValueError(
                "Tab3 legacy raw 1D pipeline is disabled for formal absolute output: "
                "its dark-exposure and NIST blank normalization contract is not yet shared "
                "with the validated 2D workflow. Use relative input with explicit intensity "
                "state, or reintegrate the strict calibrated-2D package."
            )
        return calibrated

    def validate_standard_thickness_mm(self, standard_key, thickness_mm):
        """Enforce the certificate coupon thickness for NIST SRM 3600."""
        try:
            value = float(thickness_mm)
        except (TypeError, ValueError) as exc:
            raise ValueError("标准样厚度必须是有限数值。") from exc
        if not np.isfinite(value) or value <= 0:
            raise ValueError("标准样厚度必须 > 0 mm。")
        if normalize_standard_key is None:
            raise RuntimeError("calibration context support is unavailable")
        canonical_key = normalize_standard_key(standard_key)
        if canonical_key == "SRM3600" and not np.isclose(
            value, DEFAULT_STANDARD_THICKNESS_MM, rtol=0.0, atol=1e-12
        ):
            raise ValueError(
                f"NIST SRM 3600 必须使用证书厚度 {DEFAULT_STANDARD_THICKNESS_MM:.3f} mm，禁止覆盖。"
            )
        return value

    def build_calibration_uncertainty_payload(
        self,
        k_statistical_standard_uncertainty,
        k_standard_uncertainty,
        k_expanded_uncertainty,
        coverage_factor,
    ):
        """Delegate uncertainty normalization to the reusable scientific core."""
        if _core_build_calibration_uncertainty_payload is None:
            raise RuntimeError("calibration record support is unavailable")
        return _core_build_calibration_uncertainty_payload(
            k_statistical_standard_uncertainty,
            k_standard_uncertainty,
            k_expanded_uncertainty,
            coverage_factor,
        )

    def resolve_sample_thickness_config(self, *, mode, mu_value, fixed_thickness_mm):
        """Return the core thickness policy as a legacy mapping for GUI callers."""
        if _core_resolve_sample_thickness_config is None:
            raise RuntimeError("calibration record support is unavailable")
        return _core_resolve_sample_thickness_config(
            mode=mode,
            mu_value=mu_value,
            fixed_thickness_mm=fixed_thickness_mm,
        ).to_dict()

    def save_calibration_record(
        self,
        path,
        *,
        k_factor,
        calibration_context,
        calibration_uncertainty,
        poni_path,
        mask_path,
        flat_path,
        standard_data_path=None,
        background_data_paths=None,
        dark_data_paths=None,
        reference_curve_path=None,
        reference_q=None,
        reference_i=None,
    ):
        """Persist a complete K plus CalibrationContext record through the core API."""
        if _core_write_calibration_record is None:
            raise RuntimeError("calibration record support is unavailable")
        return _core_write_calibration_record(
            path,
            k_factor=k_factor,
            calibration_context=calibration_context,
            calibration_uncertainty=calibration_uncertainty,
            poni_path=poni_path,
            mask_path=mask_path,
            flat_path=flat_path,
            standard_data_path=standard_data_path,
            background_data_paths=background_data_paths,
            dark_data_paths=dark_data_paths,
            reference_curve_path=reference_curve_path,
            reference_q=reference_q,
            reference_i=reference_i,
        )

    def load_calibration_record(self, path):
        """Validate and apply a complete calibration record; mutate only after all checks pass."""
        if _core_read_calibration_record is None:
            raise RuntimeError("calibration record support is unavailable")
        loaded = _core_read_calibration_record(path)
        context = loaded.calibration_context
        self.validate_standard_thickness_mm(
            context.standard_key, context.standard_thickness_cm * 10.0
        )
        k_value = loaded.k_factor
        uncertainty = loaded.calibration_uncertainty
        poni_path = str(loaded.poni_path)
        mask_path = str(loaded.mask_path) if loaded.mask_path is not None else ""
        flat_path = str(loaded.flat_path) if loaded.flat_path is not None else ""

        self.global_vars["k_factor"].set(k_value)
        self.global_vars["monitor_mode"].set(context.monitor_mode)
        self.global_vars["poni_path"].set(poni_path)
        self.global_vars["mask_path"].set(mask_path)
        self.global_vars["flat_path"].set(flat_path)
        self.global_vars["apply_solid_angle"].set(context.correct_solid_angle)
        self.global_vars["k_solid_angle"].set(
            "on" if context.correct_solid_angle else "off"
        )
        self.global_vars["polarization_enabled"].set(context.polarization_factor is not None)
        self.global_vars["polarization_factor"].set(context.polarization_factor or 0.0)
        if hasattr(self, "_sync_polarization_entries"):
            self._sync_polarization_entries()
        if hasattr(self, "t1_std_type"):
            self.t1_std_type.set(context.standard_key)
        if hasattr(self, "t1_std_combo") and hasattr(self, "_t1_std_option_map"):
            label = next(
                (
                    option
                    for option, key in self._t1_std_option_map.items()
                    if key == context.standard_key
                ),
                None,
            )
            if label is not None:
                self.t1_std_combo.set(label)
        if hasattr(self, "_sync_t1_standard_rows"):
            self._sync_t1_standard_rows(context.standard_key)
        if context.water_temperature_C is not None and hasattr(self, "t1_water_temp"):
            self.t1_water_temp.set(float(context.water_temperature_C))
        if hasattr(self, "t1_params") and "std_thk" in self.t1_params:
            self.t1_params["std_thk"].set(context.standard_thickness_cm * 10.0)
        entry = getattr(self, "t1_std_thk_entry", None)
        if entry is not None:
            entry.configure(
                state="disabled" if context.standard_key == "SRM3600" else "normal"
            )
        self.calibration_context = context
        self.calibration_record_provenance_complete = bool(loaded.provenance_complete)
        self.calibration_record_source_files_verified = bool(loaded.provenance_complete)
        self.calibration_k_value = k_value
        self.calibration_uncertainty = uncertainty
        self.calibration_record_path = loaded.record_path
        if hasattr(self, "_update_calibration_kpis"):
            k_u = (
                uncertainty.get("k_statistical_standard_uncertainty")
                if isinstance(uncertainty, dict)
                else None
            )
            self._update_calibration_kpis(k_val=k_value, k_std=k_u)
        if hasattr(self, "_refresh_status_telemetry"):
            self._refresh_status_telemetry()
        return context

    def build_composite_bg_net(
        self,
        bg_paths,
        d_dark,
        monitor_mode,
        fallback_triplet,
        *,
        dark_exposure_s,
        ref_shape=None,
        return_metadata=False,
    ):
        if normalize_detector_frame is None or validate_blank_transmission is None:
            raise RuntimeError("shared detector reduction support is unavailable")
        nets = []
        norms = []
        used_paths = []
        records = []
        dark = np.asarray(d_dark, dtype=np.float64)

        for bg_path in bg_paths:
            loaded = _workbench_load_detector_image(bg_path)
            d_bg = np.asarray(loaded.data, dtype=np.float64)
            self._assert_same_shape(d_bg, dark, "bg", "dark")
            if ref_shape is not None and tuple(d_bg.shape) != tuple(ref_shape):
                raise ValueError(f"BG 尺寸不匹配: {d_bg.shape} vs {ref_shape}")

            exp, mon, trans = self.parse_header(bg_path, header_dict=loaded.header)
            exp_use = exp if exp is not None else fallback_triplet[0]
            mon_use = mon if mon is not None else fallback_triplet[1]
            trans_use = trans if trans is not None else fallback_triplet[2]
            validate_blank_transmission(trans_use)
            normalized = normalize_detector_frame(
                d_bg,
                dark,
                image_exposure_s=exp_use,
                dark_exposure_s=dark_exposure_s,
                monitor=mon_use,
                transmission=1.0,
                monitor_mode=monitor_mode,
            )
            nets.append(normalized.image)
            norms.append(normalized.normalization_factor)
            used_paths.append(str(bg_path))
            if return_metadata:
                records.append(
                    {
                        "path": str(bg_path),
                        "sha256": self._optional_file_sha256(bg_path),
                        "exposure_s": float(exp_use),
                        "monitor": float(mon_use),
                        "transmission": float(trans_use),
                        "normalization_factor": float(normalized.normalization_factor),
                    }
                )

        if not nets:
            raise ValueError("未提供可用背景图像。")

        bg_net = np.nanmean(np.stack(nets, axis=0), axis=0)
        if return_metadata:
            return bg_net, norms, used_paths, records
        return bg_net, norms, used_paths

    def _localize_runtime_text(self, msg):
        if self.language != "en":
            return msg
        text = str(msg)
        repl = {
            # --- Report / log prefixes ---
            "开始标定（稳健模式）": "Start calibration (robust mode)",
            "标定成功（稳健估计）": "Calibration succeeded (robust estimate)",
            "批处理错误": "Batch processing error",
            "外部1D绝对强度校正完成": "External 1D absolute calibration completed",
            "批处理完成": "Batch processing completed",
            # --- Status values ---
            "成功": "Success",
            "失败": "Failed",
            "已跳过": "Skipped",
            "部分成功": "Partially successful",
            "正常": "OK",
            "无匹配": "No match",
            "匹配失败": "Match failed",
            # --- Queue / output ---
            "输出目录将自动创建": "Output directories will be created",
            "输出目录将写入": "Output directories under",
            "队列文件": "Queue files",
            "去重后": "deduplicated",
            # --- Log prefixes ---
            "配置": "Config",
            "提示": "Hint",
            "警告": "Warning",
            "错误": "Error",
            "跳过": "Skip",
            # --- Log messages ---
            "所有输出已存在": "all outputs already exist",
            "所有模式输出已存在": "all mode outputs already exist",
            "无输出": "no output",
            "净信号全部为无效值，无法输出": "Net signal all invalid; cannot output",
            # --- Exception / validation messages ---
            "文件不完整：请先选择标准样、背景、暗场和 poni": "Incomplete files: select standard, BG, dark, and poni first",
            "标准样厚度必须 > 0 mm": "Standard thickness must be > 0 mm",
            "队列为空：请先添加外部1D文件": "Queue is empty: add external 1D files first",
            "K 因子无效（必须 > 0）": "K factor invalid (must be > 0)",
            "未知流程模式": "Unknown pipeline mode",
            "未知校正模式": "Unknown correction mode",
            "K/d 模式下固定厚度必须 > 0 mm": "K/d mode: fixed thickness must be > 0 mm",
            "raw流程必须提供 BG 1D 文件": "Raw pipeline: BG 1D file required",
            "raw流程下 BG 归一化因子无效，请检查 BG exp/i0/T": "Raw pipeline: BG norm factor invalid; check BG exp/i0/T",
            "样品归一化因子无效（exp/i0/T）": "Sample norm factor invalid (exp/i0/T)",
            "厚度无效（固定厚度或metadata thk_mm）": "Thickness invalid (fixed or metadata thk_mm)",
            "BG 尺寸不匹配": "BG shape mismatch",
            "背景归一化因子无效": "Background norm factor invalid",
            "未提供可用背景图像": "No usable background images provided",
            "未提供背景图像": "No background images provided",
            "归一化因子 <= 0": "Normalisation factor <= 0",
            "扣背景后信号过弱": "Signal too weak after BG subtraction",
            # --- I0 / normalisation ---
            "I0 归一化模式仅支持": "I0 normalisation mode only supports",
            "未知 I0 归一化模式": "Unknown I0 normalisation mode",
            # --- Parser messages ---
            "角度非法": "Invalid angle",
            "扇区角度范围无效": "Invalid sector angle range",
            "扇区解析后为空": "Sector parsing result is empty",
            "无法解析文件": "Cannot parse file",
            "无法识别有效数值列": "Cannot identify valid numeric columns",
            "文件无法读取": "File unreadable",
            # --- Metadata ---
            "metadata CSV 缺少文件列": "metadata CSV missing file column",
            "未从报告中提取到可用 metadata 行": "No usable metadata rows extracted from report",
            # --- Instrument check ---
            "无法读取文件头": "Cannot read file header",
            "图像尺寸不一致": "Image dimensions inconsistent",
            "探测器型号不一致": "Detector model inconsistent",
            "无法读取 poni 做一致性检查": "Cannot read poni for consistency check",
            # --- Batch / load_data ---
            "缺少输出目录映射": "Missing output directory mapping",
            "扇区结果不完整，无法合并": "Sector results incomplete; cannot merge",
            "不支持的积分模式": "Unsupported integration mode",
            "文件头缺少关键字段": "File header missing key fields",
            "自动匹配失败": "Auto-match failed",
            "并行线程数必须为正整数": "Worker count must be a positive integer",
            # --- Preview ---
            "请先在 Tab1/Tab2 设置 poni 文件": "Please set poni file in Tab1/Tab2 first",
            "I-chi q 环带为空": "I-chi q-ring band is empty",
            "I-Q 预览区域为空，请检查扇区范围或 mask": "I-Q preview area empty; check sector range or mask",
            "I-chi 预览 q 范围无效：qmin 必须 < qmax": "I-chi preview q range invalid: qmin must be < qmax",
            # --- Misc ---
            "计算得到的 K <= 0": "Computed K <= 0",
            "输出已存在": "output already exists",
            "缺少文件头字段": "Missing header fields",
            "匹配到的 BG 头参数不完整": "Matched BG header params incomplete",
            "pyFAI 不支持 radial_unit，q 区间已按 A^-1->nm^-1 转换": "pyFAI unsupported radial_unit; q range converted A^-1->nm^-1",
            "模式失败": "Mode failed",
        }
        for k, v in repl.items():
            text = text.replace(k, v)
        return text

    def show_info(self, title_key, message):
        messagebox.showinfo(self.tr(title_key), message)

    def show_error(self, title_key, message):
        messagebox.showerror(self.tr(title_key), message)

    def show_warning(self, title_key, message):
        messagebox.showwarning(self.tr(title_key), message)

    def confirm_action(self, message_key):
        return messagebox.askyesno(self.tr("confirm_clear_title"), self.tr(message_key))


    def set_style(self, *, initialize_theme=False):
        if initialize_theme:
            apply_ios_theme(self.root)
        style = ttk.Style(self.root)
        current = style.theme_use()
        themed = "sun-valley" in current or "sv" in current
        if not themed:
            style.theme_use("clam")
        dark = "dark" in style.theme_use()
        self._is_dark_theme = dark
        self._ui_colors = (
            {
                "background": "#1c1c1c",
                "surface": "#232529",
                "well": "#1e2024",
                "header": "#181a1e",
                "dock": "#181a1e",
                "text": "#eef2f8",
                "muted": "#9aa6b8",
                "border": "#363b45",
                "card_title": "#74bcff",
                "accent": "#57b3ff",
                "accent_hover": "#7ac4ff",
                "selection": "#244d7e",
                "success": "#5ee1a8",
                "warning": "#f5c16c",
                "error": "#ff8f99",
                "badge_neutral_bg": "#2a2e36",
                "badge_neutral_fg": "#c2ccd9",
                "badge_neutral_bd": "#3e4552",
                "badge_accent_bg": "#18314d",
                "badge_accent_fg": "#82c6ff",
                "badge_accent_bd": "#2b598a",
                "badge_success_bg": "#133328",
                "badge_success_fg": "#6ee7b7",
                "badge_success_bd": "#22634b",
                "badge_warning_bg": "#382914",
                "badge_warning_fg": "#fbbf24",
                "badge_warning_bd": "#6e501f",
                "badge_error_bg": "#3b1b22",
                "badge_error_fg": "#fca5a5",
                "badge_error_bd": "#732e3b",
            }
            if dark
            else {
                "background": "#f3f5f8",
                "surface": "#ffffff",
                "well": "#f7f9fc",
                "header": "#ffffff",
                "dock": "#f6f8fb",
                "text": "#142133",
                "muted": "#566880",
                "border": "#d6e0ec",
                "card_title": "#0f4c81",
                "accent": "#0f5bb5",
                "accent_hover": "#156ad1",
                "selection": "#0f5bb5",
                "success": "#146c43",
                "warning": "#8a5300",
                "error": "#b42332",
                "badge_neutral_bg": "#e9eef5",
                "badge_neutral_fg": "#475569",
                "badge_neutral_bd": "#cbd5e1",
                "badge_accent_bg": "#e4f0fd",
                "badge_accent_fg": "#0f4c81",
                "badge_accent_bd": "#9ec5f0",
                "badge_success_bg": "#e2f5eb",
                "badge_success_fg": "#146c43",
                "badge_success_bd": "#9ad6b7",
                "badge_warning_bg": "#fef3dc",
                "badge_warning_fg": "#8a5300",
                "badge_warning_bd": "#efc36c",
                "badge_error_bg": "#fde8ea",
                "badge_error_fg": "#a61b29",
                "badge_error_bd": "#ef9fa8",
            }
        )
        colors = self._ui_colors
        family = self._get_ui_font()[0]
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
            tkfont.nametofont(name, root=self.root).configure(family=family, size=9)
        self.root.configure(background=colors["background"])
        style.configure("TFrame", background=colors["background"])
        style.configure("TLabel", background=colors["background"], foreground=colors["text"])
        style.configure("TNotebook", background=colors["background"], tabmargins=(0, 6, 0, 0))
        style.configure("TNotebook.Tab", font=(family, 10), padding=(16, 8))
        style.configure("TEntry", padding=(6, 4))
        style.configure("TCombobox", padding=(6, 4))
        style.configure("TButton", font=(family, 9), padding=(10, 5))

        # Elevated shell & surface styles
        style.configure("Header.TFrame", background=colors["header"])
        style.configure(
            "HeaderTitle.TLabel",
            font=(family, 15, "bold"),
            background=colors["header"],
            foreground=colors["text"],
        )
        style.configure(
            "HeaderSub.TLabel",
            font=(family, 9),
            background=colors["header"],
            foreground=colors["muted"],
        )
        style.configure("Dock.TFrame", background=colors["dock"])
        style.configure("StatusBar.TFrame", background=colors["header"])
        style.configure(
            "Status.TLabel",
            font=(family, 9),
            background=colors["header"],
            foreground=colors["muted"],
            padding=(2, 2),
        )
        style.configure(
            "StatusMeta.TLabel",
            font=(family, 8),
            background=colors["header"],
            foreground=colors["muted"],
            padding=(4, 2),
        )
        style.configure(
            "Workflow.TLabel",
            font=(family, 9),
            background=colors["dock"],
            foreground=colors["muted"],
        )

        # Surface styles (borderless inner containers inside elevated cards;
        # avoid sv_ttk's built-in Card.TFrame which adds nested rounded borders!)
        style.configure("Surface.TFrame", background=colors["surface"])
        style.configure(
            "Surface.TLabel",
            background=colors["surface"],
            foreground=colors["text"],
            font=(family, 9),
        )
        style.configure(
            "SurfaceBold.TLabel",
            background=colors["surface"],
            foreground=colors["text"],
            font=(family, 9, "bold"),
        )
        style.configure(
            "SurfaceHint.TLabel",
            background=colors["surface"],
            foreground=colors["muted"],
            font=(family, 9),
        )
        style.configure(
            "SurfaceAccent.TLabel",
            background=colors["surface"],
            foreground=colors["accent"],
            font=(family, 11, "bold"),
        )
        style.configure(
            "Surface.TCheckbutton",
            background=colors["surface"],
            foreground=colors["text"],
        )
        style.map("Surface.TCheckbutton", foreground=[("disabled", colors["muted"])])
        style.configure(
            "Surface.TRadiobutton",
            background=colors["surface"],
            foreground=colors["text"],
        )
        style.map("Surface.TRadiobutton", foreground=[("disabled", colors["muted"])])

        # KPI & Stepper tiles
        style.configure("Well.TFrame", background=colors["well"])
        style.configure(
            "Well.TLabel",
            background=colors["well"],
            foreground=colors["text"],
            font=(family, 9),
        )
        style.configure(
            "KpiLabel.TLabel",
            background=colors["surface"],
            foreground=colors["muted"],
            font=(family, 8, "bold"),
        )
        style.configure(
            "KpiValue.TLabel",
            background=colors["surface"],
            foreground=colors["text"],
            font=(family, 11, "bold"),
        )
        style.configure(
            "KpiAccent.TLabel",
            background=colors["surface"],
            foreground=colors["accent"],
            font=(family, 12, "bold"),
        )

        style.configure("Title.TLabel", font=(family, 15, "bold"), background=colors["background"])
        style.configure("Bold.TLabel", font=(family, 9, "bold"), background=colors["background"])
        style.configure(
            "Hint.TLabel",
            font=(family, 9),
            foreground=colors["muted"],
            background=colors["background"],
        )
        style.configure(
            "Important.TLabel",
            font=(family, 13, "bold"),
            foreground=colors["accent"],
            background=colors["background"],
        )
        style.configure(
            "Group.TLabelframe",
            padding=(12, 10),
            background=colors["surface"],
            bordercolor=colors["border"],
            borderwidth=1,
            relief="solid",
        )
        style.configure(
            "Group.TLabelframe.Label",
            font=(family, 10, "bold"),
            background=colors["background"],
            foreground=colors["card_title"],
            padding=(4, 0),
        )

        style.configure("Secondary.TButton", font=(family, 9), padding=(10, 5))
        style.configure("Compact.TButton", font=(family, 8), padding=(7, 3))
        style.configure("Danger.TButton", foreground=colors["error"], padding=(10, 5))
        if themed:
            # Copy Accent.TButton layout AND its accessible foreground for both light & dark themes.
            accent_fg = style.lookup("Accent.TButton", "foreground") or (
                "#000000" if dark else "#ffffff"
            )
            style.layout("PrimaryAction.TButton", style.layout("Accent.TButton"))
            style.configure(
                "PrimaryAction.TButton",
                foreground=accent_fg,
                anchor="center",
            )
            for option in ("background", "foreground"):
                mapping = style.map("Accent.TButton", option)
                if mapping:
                    style.map("PrimaryAction.TButton", **{option: mapping})
        else:
            for button_style in ("Accent.TButton", "PrimaryAction.TButton"):
                style.configure(button_style, background=colors["accent"], foreground="#ffffff")
                style.map(
                    button_style,
                    background=[
                        ("disabled", colors["border"]),
                        ("pressed", "#0b448a"),
                        ("active", colors["accent_hover"]),
                    ],
                    foreground=[("disabled", colors["muted"])],
                )
        style.configure("Accent.TButton", font=(family, 9, "bold"))
        style.configure("PrimaryAction.TButton", font=(family, 10, "bold"), padding=(14, 7))
        if not hasattr(self, "_native_widgets"):
            self._native_widgets = []
        if not hasattr(self, "_scroll_canvases"):
            self._scroll_canvases = []
        self.root._app_ref = self

    def _badge_palette(self, variant):
        colors = self._ui_colors
        key = variant if f"badge_{variant}_bg" in colors else "neutral"
        return (
            colors[f"badge_{key}_bg"],
            colors[f"badge_{key}_fg"],
            colors[f"badge_{key}_bd"],
        )

    def _make_badge(self, parent, *, text="", textvariable=None, variant="neutral", font_size=8):
        bg, fg, bd = self._badge_palette(variant)
        kwargs = {
            "background": bg,
            "foreground": fg,
            "font": self._get_ui_font(font_size, "bold"),
            "padx": 9,
            "pady": 2,
            "relief": "flat",
            "borderwidth": 0,
            "highlightthickness": 1,
            "highlightbackground": bd,
            "highlightcolor": bd,
        }
        if textvariable is not None:
            kwargs["textvariable"] = textvariable
        else:
            kwargs["text"] = text
        badge = tk.Label(parent, **kwargs)
        badge._saxs_badge_variant = variant
        if not hasattr(self, "_themed_badges"):
            self._themed_badges = []
        self._themed_badges.append(badge)
        return badge

    def _set_badge_variant(self, badge, variant):
        if badge is None or not badge.winfo_exists():
            return
        badge._saxs_badge_variant = variant
        bg, fg, bd = self._badge_palette(variant)
        badge.configure(
            background=bg,
            foreground=fg,
            highlightbackground=bd,
            highlightcolor=bd,
        )

    def _style_card_tree(self, widget):
        """Harmonize child ttk frames/labels/toggles inside an elevated card surface."""
        for child in widget.winfo_children():
            cls = child.winfo_class()
            current_style = ""
            try:
                current_style = str(child.cget("style") or "")
            except Exception:
                current_style = ""
            if cls == "TFrame" and current_style in {"", "TFrame"}:
                child.configure(style="Surface.TFrame")
            elif cls == "TLabel":
                if current_style in {"", "TLabel"}:
                    child.configure(style="Surface.TLabel")
                elif current_style == "Hint.TLabel":
                    child.configure(style="SurfaceHint.TLabel")
                elif current_style == "Bold.TLabel":
                    child.configure(style="SurfaceBold.TLabel")
            elif cls == "TCheckbutton" and current_style in {"", "TCheckbutton"}:
                child.configure(style="Surface.TCheckbutton")
            elif cls == "TRadiobutton" and current_style in {"", "TRadiobutton"}:
                child.configure(style="Surface.TRadiobutton")
            if cls not in {"Text", "Listbox", "Canvas"}:
                self._style_card_tree(child)

    def _report_theme_unavailable(self):
        message = "Theme control unavailable: sv_ttk is not installed."
        if hasattr(self, "_status_var"):
            self._status_var.set(message)
        if hasattr(self, "btn_theme"):
            try:
                self.btn_theme.configure(
                    state="disabled",
                    text=f"{self.tr('theme_toggle')} ({self.tr('theme_unavailable')})",
                )
            except Exception:
                pass

    @staticmethod
    def _widget_alive(widget):
        if widget is None:
            return False
        try:
            return bool(widget.winfo_exists())
        except Exception:
            return False

    def _prune_dead_widgets(self):
        """Drop destroyed Tk widgets/figures from long-lived registries."""
        if hasattr(self, "_native_widgets"):
            self._native_widgets = [
                w for w in self._native_widgets if self._widget_alive(w)
            ]
        if hasattr(self, "_scroll_canvases"):
            self._scroll_canvases = [
                c for c in self._scroll_canvases if self._widget_alive(c)
            ]
        if hasattr(self, "_scroll_frames"):
            self._scroll_frames = [
                (c, inner)
                for c, inner in self._scroll_frames
                if self._widget_alive(c) and self._widget_alive(inner)
            ]
        if hasattr(self, "_tooltips"):
            self._tooltips = [
                tt
                for tt in self._tooltips
                if self._widget_alive(getattr(tt, "widget", None))
            ]
        if hasattr(self, "_i18n_tooltips"):
            self._i18n_tooltips = [
                (tt, key)
                for tt, key in self._i18n_tooltips
                if self._widget_alive(getattr(tt, "widget", None))
            ]
        if hasattr(self, "_i18n_widgets"):
            self._i18n_widgets = [
                (w, key) for w, key in self._i18n_widgets if self._widget_alive(w)
            ]
        if hasattr(self, "_i18n_hints"):
            self._i18n_hints = [
                (lbl, key) for lbl, key in self._i18n_hints if self._widget_alive(lbl)
            ]
        if hasattr(self, "_output_format_combos"):
            self._output_format_combos = [
                item
                for item in self._output_format_combos
                if self._widget_alive(item[0])
            ]
        if hasattr(self, "_disclosure_widgets"):
            self._disclosure_widgets = [
                item
                for item in self._disclosure_widgets
                if self._widget_alive(item[0])
            ]
        if hasattr(self, "_pol_entries"):
            self._pol_entries = [
                e for e in self._pol_entries if self._widget_alive(e)
            ]
        if hasattr(self, "_auxiliary_figures"):
            self._auxiliary_figures = [
                (owner, fig)
                for owner, fig in self._auxiliary_figures
                if self._widget_alive(owner)
            ]

    def _track_auxiliary_figure(self, owner, fig):
        """Apply current live theme to a dialog figure and re-theme until closed."""
        if not hasattr(self, "_auxiliary_figures"):
            self._auxiliary_figures = []
        self._auxiliary_figures.append((owner, fig))
        if hasattr(saxs_mpl_style, "style_canvas_for_theme"):
            saxs_mpl_style.style_canvas_for_theme(
                fig,
                self._ui_colors,
                is_dark=bool(getattr(self, "_is_dark_theme", False)),
            )
        if hasattr(owner, "bind"):
            owner.bind(
                "<Destroy>",
                lambda event, target=owner: (
                    self._prune_dead_widgets() if event.widget is target else None
                ),
                add="+",
            )

    def _sync_polarization_entries(self, *_args):
        """Keep Tab 1 and Tab 2 polarization factor entries synchronized with the shared flag."""
        enabled_var = getattr(self, "global_vars", {}).get("polarization_enabled")
        enabled = bool(enabled_var.get()) if enabled_var is not None else False
        state = "normal" if enabled else "disabled"
        alive = []
        for entry in getattr(self, "_pol_entries", []):
            if self._widget_alive(entry):
                try:
                    entry.configure(state=state)
                except Exception:
                    pass
                alive.append(entry)
        self._pol_entries = alive

    def _register_native_widget(self, widget):
        """Track a tk.Text or tk.Listbox so its colours follow the theme."""
        self._native_widgets.append(widget)
        self._apply_native_colors(widget)
        if hasattr(widget, "bind"):
            widget.bind(
                "<Destroy>",
                lambda event, target=widget: (
                    self._prune_dead_widgets() if event.widget is target else None
                ),
                add="+",
            )


    def _apply_native_colors(self, widget):
        colors = self._ui_colors
        widget.configure(bg=colors["surface"], fg=colors["text"],
                         selectbackground=colors["selection"], selectforeground="#ffffff",
                         borderwidth=0, highlightthickness=1,
                         highlightbackground=colors["border"],
                         highlightcolor=colors["accent"])
        if isinstance(widget, tk.Text):
            widget.configure(insertbackground=colors["text"])
        if isinstance(widget, tk.Listbox):
            widget.configure(font=self._get_ui_font(), activestyle="none", exportselection=False)


    def _get_ui_font(self, size=9, weight="normal", prefer_chinese=False):
        # Tk silently substitutes unknown families; creating a Font is not an availability test.
        available = set(tkfont.families(root=self.root))
        candidates = (
            ["Microsoft YaHei UI", "Microsoft YaHei", "Noto Sans CJK SC", "Segoe UI",
             "Noto Sans", "DejaVu Sans", "Helvetica"]
            if prefer_chinese or sys.platform == "win32" else
            ["Noto Sans CJK SC", "Noto Sans", "DejaVu Sans", "Helvetica", "Arial"]
        )
        family = next((name for name in candidates if name in available),
                      tkfont.nametofont("TkDefaultFont", root=self.root).actual("family"))
        return family, size, weight


    def _sync_native_widget_colors(self):
        self.set_style()
        colors = self._ui_colors
        is_dark = bool(getattr(self, "_is_dark_theme", False))
        for option, color in (("background", colors["background"]),
                              ("foreground", colors["text"]),
                              ("activeBackground", colors["selection"]),
                              ("activeForeground", "#ffffff"),
                              ("selectColor", colors["background"])):
            self.root.option_add(f"*{option}", color)
        # Re-theme decorative hairlines, brand bars, and pill badges.
        self._themed_hairlines = [
            w for w in getattr(self, "_themed_hairlines", []) if w.winfo_exists()
        ]
        for line in self._themed_hairlines:
            line.configure(background=colors["border"])
        self._themed_brand_bars = [
            w for w in getattr(self, "_themed_brand_bars", []) if w.winfo_exists()
        ]
        for bar in self._themed_brand_bars:
            bar.configure(background=colors["accent"])
        self._themed_badges = [
            w for w in getattr(self, "_themed_badges", []) if w.winfo_exists()
        ]
        for badge in self._themed_badges:
            self._set_badge_variant(badge, getattr(badge, "_saxs_badge_variant", "neutral"))

        # Re-theme K-factor accent entry if present
        for entry_attr in ("t2_k_entry", "t3_k_entry"):
            entry = getattr(self, entry_attr, None)
            if entry is not None and entry.winfo_exists():
                try:
                    entry.configure(foreground=colors["accent"])
                except Exception:
                    pass

        # Matplotlib's Tk toolbar uses native buttons and raster icons rather than ttk.
        pending = [self.root]
        while pending:
            widget = pending.pop()
            pending.extend(widget.winfo_children())
            if not isinstance(widget, NavigationToolbar2Tk):
                continue
            widget.configure(background=colors["surface"])
            for child in widget.winfo_children():
                options = child.keys()
                config = {key: value for key, value in (
                    ("background", colors["surface"]), ("foreground", colors["text"]),
                    ("activebackground", colors["selection"]), ("activeforeground", "#ffffff"),
                    ("disabledforeground", colors["muted"]), ("selectcolor", colors["surface"]),
                ) if key in options}
                child.configure(**config)
                if getattr(child, "_image_file", None) and hasattr(widget, "_set_image_for_button"):
                    widget._set_image_for_button(child)
        self._prune_dead_widgets()
        for widget in self._native_widgets:
            self._apply_native_colors(widget)
            if isinstance(widget, tk.Text):
                for tag, key in (("error", "error"), ("success", "success"),
                                 ("warning", "warning"), ("kfactor", "accent"),
                                 ("preflight_READY", "success"),
                                 ("preflight_CAUTION", "warning"),
                                 ("preflight_BLOCKED", "error"),
                                 ("help_h1", "card_title"),
                                 ("help_h2", "accent"),
                                 ("help_muted", "muted")):
                    widget.tag_configure(tag, foreground=colors[key])
        for canvas in self._scroll_canvases:
            canvas.configure(bg=colors["background"])
        # Existing plot artists need their own colors changed; rcParams affect only new artists.
        matplotlib.rcParams.update({"figure.facecolor": colors["surface"],
                                    "axes.facecolor": colors["surface"],
                                    "text.color": colors["text"],
                                    "axes.labelcolor": colors["text"],
                                    "xtick.color": colors["muted"],
                                    "ytick.color": colors["muted"]})
        figures_to_theme = []
        for attr in ("fig1", "fig", "fig_preview"):
            figure = getattr(self, attr, None)
            if figure is not None:
                figures_to_theme.append(figure)
        for _owner, figure in getattr(self, "_auxiliary_figures", []):
            if figure is not None and figure not in figures_to_theme:
                figures_to_theme.append(figure)
        for figure in figures_to_theme:
            if hasattr(saxs_mpl_style, "style_canvas_for_theme"):
                saxs_mpl_style.style_canvas_for_theme(figure, colors, is_dark=is_dark)
            else:
                figure.set_facecolor(colors["surface"])
                for axes in figure.get_axes():
                    axes.set_facecolor(colors["surface"])
                    axes.tick_params(colors=colors["muted"])
                    for spine in axes.spines.values():
                        spine.set_color(colors["border"])
                    for text in [axes.title, axes.xaxis.label, axes.yaxis.label, *axes.texts]:
                        text.set_color(colors["text"])
            if getattr(figure, "canvas", None) is not None:
                try:
                    figure.canvas.draw_idle()
                except Exception:
                    pass
        for tab, state in getattr(self, "_workflow_display_states", {}).copy().items():
            self._update_workflow_display(tab, state)
        self._refresh_step_indicators()

    def _make_scrollable_frame(self, parent):
        """Wrap *parent* with a vertical-scrollable Canvas; return inner Frame."""
        canvas = tk.Canvas(parent, highlightthickness=0, borderwidth=0,
                           bg=self._ui_colors["background"], yscrollincrement=24)
        vsb = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas)
        inner.bind(
            "<Configure>",
            lambda _: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        win_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.bind(
            "<Configure>",
            lambda e: canvas.itemconfig(win_id, width=e.width),
        )
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        # Route wheel/focus events by ancestry; avoid replacing application-wide bindings
        # every time the pointer crosses a child control.
        self._scroll_canvases.append(canvas)
        self._scroll_frames.append((canvas, inner))
        canvas.bind(
            "<Destroy>",
            lambda event, target=canvas: (
                self._prune_dead_widgets() if event.widget is target else None
            ),
            add="+",
        )
        return inner

    def _scroll_owner(self, widget):
        while widget is not None:
            for canvas, inner in self._scroll_frames:
                if (widget is inner or widget is canvas) and self._widget_alive(canvas):
                    return canvas, inner
            widget = getattr(widget, "master", None)
        return None

    def _on_workbench_mousewheel(self, event):
        # Native scrollable fields and comboboxes retain their own wheel behavior.
        # Tcl-created combobox popdowns arrive as path strings rather than tk.Misc objects.
        if not isinstance(event.widget, tk.Misc):
            return None
        if event.widget.winfo_class() in {"Text", "Listbox", "TCombobox", "Treeview"}:
            return None
        owner = self._scroll_owner(event.widget)
        if owner is None:
            return None
        canvas, inner = owner
        if not canvas.winfo_ismapped() or inner.winfo_height() <= canvas.winfo_height():
            return None
        delta = getattr(event, "delta", 0)
        number = getattr(event, "num", None)
        units = -1 if number == 4 else 1 if number == 5 else 0
        if delta:
            units = -max(1, abs(int(delta / 120))) if delta > 0 else max(1, abs(int(delta / 120)))
        if units:
            canvas.yview_scroll(units, "units")
            return "break"
        return None

    def _on_workbench_focus(self, event):
        owner = self._scroll_owner(event.widget)
        if owner is None:
            return
        canvas, inner = owner
        if not canvas.winfo_ismapped():
            return
        top = event.widget.winfo_rooty() - canvas.winfo_rooty()
        bottom = top + event.widget.winfo_height()
        offset = min(top - 12, 0) if top < 0 else max(bottom - canvas.winfo_height() + 12, 0)
        if offset and inner.winfo_height() > canvas.winfo_height():
            canvas.yview_moveto(canvas.yview()[0] + offset / inner.winfo_height())

    def _wrap_label(self, label):
        last_wrap = [None]

        def _on_configure(event):
            target = max(80, int(event.width) - 8)
            if last_wrap[0] is not None and abs(target - last_wrap[0]) <= 2:
                return
            last_wrap[0] = target
            label.configure(wraplength=target)

        label.bind("<Configure>", _on_configure, add="+")

    def _responsive_cards(self, container, placements):
        """Preserve card order while switching paired settings to one column."""
        last = [None]

        def reflow(event):
            narrow = event.width < 1060
            if narrow == last[0]:
                return
            last[0] = narrow
            container.columnconfigure(0, weight=1, uniform="cards" if not narrow else "")
            container.columnconfigure(1, weight=0 if narrow else 1,
                                      uniform="" if narrow else "cards")
            for index, (card, row, column, span) in enumerate(placements):
                card.grid_configure(row=index if narrow else row,
                                    column=0 if narrow else column,
                                    columnspan=1 if narrow else span)

        container.bind("<Configure>", reflow, add="+")

    def _create_workflow_dock(self, parent, tab, check_command, run_command):
        dock_shell = ttk.Frame(parent, style="Dock.TFrame")
        dock_shell.pack(side="bottom", fill="x")
        top_line = tk.Frame(
            dock_shell, height=1, background=self._ui_colors["border"], highlightthickness=0
        )
        top_line.pack(fill="x")
        self._themed_hairlines.append(top_line)

        dock = ttk.Frame(dock_shell, style="Dock.TFrame", padding=(14, 9))
        dock.pack(fill="x")
        dock.columnconfigure(0, weight=1)

        status_holder = ttk.Frame(dock, style="Dock.TFrame")
        status_holder.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        status_holder.columnconfigure(1, weight=1)

        badge_var = tk.StringVar(value=self.tr("badge_unchecked"))
        badge = self._make_badge(status_holder, textvariable=badge_var, variant="neutral")
        badge.grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.add_tooltip(badge, "tip_workflow_badge")
        self._workflow_badges[tab] = (badge, badge_var)

        status = tk.StringVar(value=self.tr("workflow_unchecked"))
        label = ttk.Label(status_holder, textvariable=status, style="Workflow.TLabel", justify="left")
        label.grid(row=0, column=1, sticky="ew")
        self._wrap_label(label)
        self._workflow_status_vars[tab] = status
        self._workflow_status_labels[tab] = label
        self._workflow_display_states[tab] = "unchecked"

        report = ttk.Button(
            dock,
            text=self.tr("view_report"),
            command=self._show_activity_report,
            style="Secondary.TButton",
        )
        report.grid(row=0, column=1, padx=(0, 6))
        self._register_i18n_widget(report, "view_report")

        check = ttk.Button(
            dock,
            text=self.tr(f"{tab}_check_btn"),
            command=check_command,
            style="Secondary.TButton",
        )
        check.grid(row=0, column=2, padx=(0, 6))
        self._register_i18n_widget(check, f"{tab}_check_btn")
        self.add_tooltip(check, f"tip_{tab}_check")

        run = ttk.Button(
            dock,
            text=self.tr(f"{tab}_run_btn"),
            command=run_command,
            style="PrimaryAction.TButton",
            state="disabled",
        )
        run.grid(row=0, column=3)
        self._register_i18n_widget(run, f"{tab}_run_btn")
        self.add_tooltip(run, f"tip_{tab}_run")
        setattr(self, f"{tab}_run_button", run)

        progress = ttk.Progressbar(dock, mode="determinate")
        progress.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(7, 0))
        setattr(self, "prog_bar" if tab == "t2" else "t3_prog_bar", progress)

    def _make_queue_listbox(self, parent, height):
        frame = ttk.Frame(parent, style="Surface.TFrame")
        frame.pack(fill="both", expand=True, padx=4, pady=(4, 2))
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        vertical = ttk.Scrollbar(frame, orient="vertical")
        horizontal = ttk.Scrollbar(frame, orient="horizontal")
        queue = tk.Listbox(frame, height=height, xscrollcommand=horizontal.set,
                           yscrollcommand=vertical.set)
        queue.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        vertical.configure(command=queue.yview)
        horizontal.configure(command=queue.xview)
        self._register_native_widget(queue)
        return queue

    def _update_workflow_display(self, tab, state):
        variable = getattr(self, "_workflow_status_vars", {}).get(tab)
        if variable is None:
            return
        self._workflow_display_states[tab] = state
        variable.set(self.tr(f"workflow_{state}"))
        color = {
            "READY": "success",
            "CAUTION": "warning",
            "BLOCKED": "error",
            "completed": "success",
            "failed": "error",
            "running": "accent",
        }.get(state, "muted")
        self._workflow_status_labels[tab].configure(foreground=self._ui_colors[color])
        badge_entry = getattr(self, "_workflow_badges", {}).get(tab)
        if badge_entry is not None:
            badge, badge_var = badge_entry
            badge_var.set(self.tr(f"badge_{state}"))
            variant = {
                "READY": "success",
                "CAUTION": "warning",
                "BLOCKED": "error",
                "completed": "success",
                "failed": "error",
                "running": "accent",
            }.get(state, "neutral")
            self._set_badge_variant(badge, variant)
        self._refresh_step_indicators()

    def _collapse_section(self, section, *, closed=True):
        """Keep an optional or unavailable section discoverable without showing every field."""
        children = [(child, child.pack_info()) for child in section.winfo_children()
                    if child.winfo_manager() == "pack"]
        button = ttk.Button(section, style="Secondary.TButton")
        button.pack(anchor="w", before=children[0][0] if children else None)
        shown = [True]

        def toggle():
            shown[0] = not shown[0]
            for child, options in children:
                if shown[0]:
                    child.pack(**options)
                else:
                    child.pack_forget()
            button.configure(text=self.tr("hide_details" if shown[0] else "show_details"))

        button.configure(command=toggle, text=self.tr("hide_details"))
        if closed:
            toggle()
        if not hasattr(self, "_disclosure_widgets"):
            self._disclosure_widgets = []
        self._disclosure_widgets.append((button, shown))
        return button

    def add_tooltip(self, widget, text_or_key):
        if widget is None or not text_or_key:
            return
        # If text_or_key is a known i18n key, resolve it; otherwise use raw text
        lang_pack = I18N.get("en", {})
        is_key = text_or_key in lang_pack
        resolved = self.tr(text_or_key) if is_key else text_or_key
        tt = ToolTip(widget, resolved)
        self._tooltips.append(tt)
        if is_key:
            if not hasattr(self, "_i18n_tooltips"):
                self._i18n_tooltips = []
            self._i18n_tooltips.append((tt, text_or_key))

    def add_hint(self, parent, text_or_key, wraplength=420):
        lang_pack = I18N.get("en", {})
        is_key = text_or_key in lang_pack
        resolved = self.tr(text_or_key) if is_key else text_or_key
        lbl = ttk.Label(parent, text=f"{self.tr('hint_prefix')}: {resolved}", style="Hint.TLabel", justify="left", wraplength=wraplength)
        lbl.pack(fill="x", padx=4, pady=(2, 5))
        self._wrap_label(lbl)
        if is_key:
            if not hasattr(self, "_i18n_hints"):
                self._i18n_hints = []
            self._i18n_hints.append((lbl, text_or_key))
        return lbl

    def _plot_preset_options(self):
        return [(key, label) for key, label in saxs_mpl_style.preset_choices()]

    def _plot_preset_labels(self):
        return [label for _, label in self._plot_preset_options()]

    def _plot_preset_key_from_label(self, label):
        for key, preset_label in self._plot_preset_options():
            if preset_label == label:
                return key
        return "publication"

    def _new_figure(self, preset="raw_inspection", **kwargs):
        return saxs_mpl_style.create_figure(preset=preset, **kwargs)

    def _style_axis_for_publication(self, ax, preset="publication", xlabel=None, ylabel=None, *, grid=False):
        saxs_mpl_style.style_axes(ax, preset=preset, xlabel=xlabel, ylabel=ylabel, grid=grid)
        saxs_mpl_style.style_legend(ax, preset=preset)
        return ax

    def _add_figure_export_bar(self, parent, fig_getter, default_name):
        bar = ttk.Frame(parent, style="Surface.TFrame", padding=(0, 2, 0, 6))
        bar.pack(fill="x")

        preset_var = tk.StringVar(value=saxs_mpl_style.PRESET_LABELS["publication"])
        fmt_var = tk.StringVar(value="png")

        lbl_preset = ttk.Label(bar, text=self.tr("plot_preset_label"), style="SurfaceHint.TLabel")
        self._register_i18n_widget(lbl_preset, "plot_preset_label")

        preset_combo = ttk.Combobox(
            bar,
            textvariable=preset_var,
            values=self._plot_preset_labels(),
            state="readonly",
            width=18,
        )

        lbl_fmt = ttk.Label(bar, text=self.tr("plot_format_label"), style="SurfaceHint.TLabel")
        self._register_i18n_widget(lbl_fmt, "plot_format_label")

        fmt_combo = ttk.Combobox(
            bar,
            textvariable=fmt_var,
            values=("png", "tif", "tiff", "pdf", "svg", "eps"),
            state="readonly",
            width=6,
        )

        def do_export():
            fig = fig_getter()
            preset_key = self._plot_preset_key_from_label(preset_var.get())
            fmt = fmt_var.get().lower().strip() or "png"
            self._export_figure_dialog(fig, preset_key, fmt, default_name)

        btn_export = ttk.Button(
            bar,
            text=self.tr("plot_export_btn"),
            command=do_export,
            style="Accent.TButton",
        )
        self._register_i18n_widget(btn_export, "plot_export_btn")

        layout_mode = [None]

        def _reflow_export_bar(event=None):
            width = event.width if event is not None else bar.winfo_width()
            compact = width > 1 and width < 520
            if compact == layout_mode[0]:
                return
            layout_mode[0] = compact
            for col in range(5):
                bar.columnconfigure(col, weight=0)
            if compact:
                bar.columnconfigure(0, weight=1)
                lbl_preset.grid(row=0, column=0, sticky="w", pady=(0, 3))
                lbl_fmt.grid(row=0, column=1, sticky="w", pady=(0, 3))
                preset_combo.configure(width=15)
                preset_combo.grid(row=1, column=0, sticky="ew", padx=(0, 6))
                fmt_combo.grid(row=1, column=1, sticky="w", padx=(0, 6))
                btn_export.grid(row=1, column=2, sticky="e")
            else:
                bar.columnconfigure(1, weight=1)
                lbl_preset.grid(row=0, column=0, sticky="w", padx=(0, 6), pady=0)
                preset_combo.configure(width=20)
                preset_combo.grid(row=0, column=1, sticky="w", padx=(0, 12), pady=0)
                lbl_fmt.grid(row=0, column=2, sticky="w", padx=(0, 6), pady=0)
                fmt_combo.grid(row=0, column=3, sticky="w", padx=(0, 10), pady=0)
                btn_export.grid(row=0, column=4, sticky="e", pady=0)

        _reflow_export_bar()
        bar.bind("<Configure>", _reflow_export_bar, add="+")

        self.add_tooltip(preset_combo, "tip_plot_preset")
        self.add_tooltip(fmt_combo, "tip_plot_format")
        self.add_tooltip(btn_export, "tip_plot_export")
        return {"bar": bar, "preset": preset_var, "format": fmt_var, "button": btn_export}

    def _export_figure_dialog(self, fig, preset_key, fmt, default_name):
        if fig is None:
            self.show_warning("plot_export_title", "No figure is available for export.")
            return
        fmt = fmt.lower().lstrip(".")
        filetypes = [
            ("PNG image", "*.png"),
            ("TIFF image", "*.tif *.tiff"),
            ("PDF vector", "*.pdf"),
            ("SVG vector", "*.svg"),
            ("EPS vector", "*.eps"),
        ]
        path = filedialog.asksaveasfilename(
            title=self.tr("plot_export_title"),
            defaultextension=f".{fmt}",
            initialfile=f"{default_name}.{fmt}",
            filetypes=filetypes,
        )
        if not path:
            return
        try:
            out = saxs_mpl_style.save_figure(fig, path, preset=preset_key)
            canvas = getattr(fig, "canvas", None)
            if canvas is not None:
                try:
                    canvas.draw_idle()
                except Exception:
                    pass
            msg = self.tr("plot_export_success").format(path=out)
            self.report(msg)
            self.show_info("plot_export_title", msg)
        except Exception as exc:
            self.show_error("plot_export_title", self.tr("plot_export_error").format(err=exc))

    # =========================================================================
    # 核心解析器
    # =========================================================================
    def _norm_key(self, key):
        return str(key).strip().lower().replace("_", "").replace(" ", "")

    def _extract_float(self, value):
        if value is None:
            return None
        if isinstance(value, (int, float, np.number)):
            return float(value)

        s = str(value).strip()
        if not s:
            return None

        # 支持欧洲小数逗号，避免 "0,85" 无法解析
        if "," in s and "." not in s:
            s = s.replace(",", ".")
        else:
            s = s.replace(",", "")

        m = FLOAT_PATTERN.search(s)
        if not m:
            return None
        try:
            return float(m.group(0))
        except Exception:
            return None

    def _normalize_transmission(self, trans, raw=None, key=None):
        if trans is None:
            return None
        try:
            t = float(trans)
        except Exception:
            return None
        if not np.isfinite(t):
            return None
        raw_s = str(raw).strip().lower() if raw is not None else ""
        key_s = self._norm_key(key) if key is not None else ""

        # 透过率归一化策略：
        # 1) 明确百分号/percent/pct -> 按百分数处理
        # 2) Unhinted 1<T<2 is ambiguous and is rejected below.
        # 3) 2<=T<=100 is treated as a percent literal (e.g. 85 -> 0.85).
        has_pct_hint = (
            "%" in raw_s
            or "percent" in raw_s
            or "pct" in raw_s
            or "percent" in key_s
            or "pct" in key_s
        )
        if has_pct_hint:
            t /= 100.0
        elif 1.0 < t <= 2.0:
            # 移除激进截断，保留物理真实性
            pass
        elif 2.0 < t <= 100.0:
            t /= 100.0
        if not np.isfinite(t) or t <= 0:
            return None
        if t > 1.0:
            logger.warning(
                "Transmission T=%.4f > 1.0 (physically impossible); "
                "header value will be ignored.",
                t,
            )
            return None
        return t

    def _assert_same_shape(self, a, b, a_name, b_name):
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch: {a_name}{a.shape} vs {b_name}{b.shape}")

    def get_monitor_mode(self):
        mode = str(self.global_vars["monitor_mode"].get()).strip().lower()
        if mode not in MONITOR_NORM_MODES:
            raise ValueError(f"I0 归一化模式仅支持: {', '.join(MONITOR_NORM_MODES)}")
        return mode

    def monitor_norm_formula(self, mode):
        if mode == "rate":
            return "exp * I0 * T"
        if mode == "integrated":
            return "I0 * T"
        raise ValueError(f"未知 I0 归一化模式: {mode}")

    def compute_norm_factor(self, exp, mon, trans, mode):
        """Compute normalization factor. Prefers the core implementation when available."""
        if _core_compute_norm_factor is not None:
            try:
                # Core version returns nan on bad input and raises only on bad mode
                val = _core_compute_norm_factor(exp, mon, trans, mode)
                # Re-emit the T>1 warning that the GUI historically logged
                if not np.isfinite(val) and trans is not None:
                    try:
                        tv = float(trans)
                        if tv > 1.0:
                            logger.warning(
                                "Transmission T=%.4f > 1.0 (physically impossible); "
                                "normalization factor set to NaN. Check header parsing.",
                                tv,
                            )
                    except Exception:
                        pass
                return val
            except Exception:
                # fall through to legacy implementation
                pass

        # --- legacy implementation (kept for robustness during transition) ---
        if mon is None or trans is None:
            return np.nan
        try:
            mon_v = float(mon)
            trans_v = float(trans)
        except Exception:
            return np.nan

        if not (np.isfinite(mon_v) and np.isfinite(trans_v)):
            return np.nan
        if mon_v <= 0 or trans_v <= 0:
            return np.nan
        if trans_v > 1.0:
            logger.warning(
                "Transmission T=%.4f > 1.0 (physically impossible); "
                "normalization factor set to NaN. Check header parsing.",
                trans_v,
            )
            return np.nan

        if mode == "rate":
            if exp is None:
                return np.nan
            try:
                exp_v = float(exp)
            except Exception:
                return np.nan
            if not np.isfinite(exp_v) or exp_v <= 0:
                return np.nan
            return exp_v * mon_v * trans_v

        if mode == "integrated":
            return mon_v * trans_v

        raise ValueError(f"未知 I0 归一化模式: {mode}")

    def parse_header(self, filepath, header_dict=None, *, return_timestamp=False):
        meta = {}

        def add_meta(k, v):
            if k is None or v is None:
                return
            nk = self._norm_key(k)
            if nk:
                meta[nk] = str(v).strip()

        exp_keys = ["exposuretime", "counttime", "acqtime", "exposure", "time"]
        mon_keys = ["monitor", "beammonitor", "ionchamber", "mon", "i0", "flux"]
        trans_keys = ["sampletransmission", "transmission", "trans", "abs"]
        exp_exact_only = {"time"}
        mon_exact_only = {"mon", "i0"}
        trans_exact_only = {"abs"}

        def get_val(keys, exact_only=None):
            exact_only = set(exact_only or [])
            # 1) exact
            for k in keys:
                if k in meta:
                    return meta[k], k

            # 2) prefix/suffix（避免通配 contains 误命中）
            for mk, mv in meta.items():
                for k in keys:
                    if k in exact_only:
                        continue
                    if mk.startswith(k) or mk.endswith(k):
                        return mv, mk

            # 3) contains 仅用于较长关键字
            for mk, mv in meta.items():
                for k in keys:
                    if k in exact_only or len(k) < 6:
                        continue
                    if k in mk:
                        return mv, mk
            return None, None

        def has_keys():
            exp_raw, _ = get_val(exp_keys, exact_only=exp_exact_only)
            mon_raw, _ = get_val(mon_keys, exact_only=mon_exact_only)
            trans_raw, _ = get_val(trans_keys, exact_only=trans_exact_only)
            return (exp_raw is not None) and (mon_raw is not None) and (trans_raw is not None)

        # 优先读取 FabIO header（对 tiff/edf 更稳健）
        need_text_fallback = True
        if header_dict is not None:
            for k, v in header_dict.items():
                add_meta(k, v)
            need_text_fallback = not has_keys()
        else:
            try:
                header = _workbench_load_detector_header(filepath)
                for k, v in header.items():
                    add_meta(k, v)
                need_text_fallback = not has_keys()
            except Exception:
                need_text_fallback = True

        # 回退：从文件文本头提取
        if need_text_fallback:
            try:
                with open(filepath, "rb") as f:
                    head_bytes = f.read(65536)
                # 某些 TIFF 头字段由 NUL 分隔，先替换可降低键值粘连风险
                head_str = head_bytes.decode("utf-8", errors="ignore").replace("\x00", "\n")
                for line in head_str.splitlines():
                    line = line.strip().lstrip("#").strip()
                    if not line:
                        continue
                    parts = []
                    if "=" in line:
                        parts = line.split("=", 1)
                    elif ":" in line:
                        parts = line.split(":", 1)
                    else:
                        parts = line.split(None, 1)
                    if len(parts) == 2:
                        k = str(parts[0]).strip()
                        # 限制 key 形态，降低从二进制噪声中误解析的概率
                        if not re.match(r"^[A-Za-z_][A-Za-z0-9_\- ]{0,64}$", k):
                            continue
                        add_meta(k, parts[1])
            except Exception:
                pass

        # --- Prefer the core parser (deduplicates key-matching logic + better T handling) ---
        parsed_ts = None
        if return_timestamp:
            try:
                from saxsabs.io.parsers import extract_acquisition_timestamp as _ext_ts
                parsed_ts = _ext_ts(meta)
            except Exception:
                parsed_ts = None
        if _core_parse_header_values is not None:
            try:
                c_exp, c_mon, c_trans = _core_parse_header_values(meta)
                if return_timestamp:
                    return c_exp, c_mon, c_trans, parsed_ts
                return c_exp, c_mon, c_trans
            except Exception:
                pass

        exp_raw, exp_key = get_val(exp_keys, exact_only=exp_exact_only)
        mon_raw, _ = get_val(mon_keys, exact_only=mon_exact_only)
        trans_raw, trans_key = get_val(trans_keys, exact_only=trans_exact_only)

        exp = self._extract_float(exp_raw)
        mon = self._extract_float(mon_raw)
        trans = self._extract_float(trans_raw)

        # 时间单位兼容：ms/us 自动转为秒
        if exp is not None:
            exp_tag = f"{exp_key or ''} {exp_raw or ''}".lower()
            if "ms" in exp_tag:
                exp /= 1000.0
            elif "us" in exp_tag:
                exp /= 1_000_000.0

        trans = self._normalize_transmission(trans, raw=trans_raw, key=trans_key)
        if return_timestamp:
            return exp, mon, trans, parsed_ts
        return exp, mon, trans

    def normalize_header_dict(self, header_dict):
        meta = {}
        if not header_dict:
            return meta
        for k, v in header_dict.items():
            nk = self._norm_key(k)
            if nk:
                meta[nk] = str(v).strip()
        return meta

    def meta_get_raw(self, meta, keys):
        for k in keys:
            if k in meta:
                return meta[k], k
        for mk, mv in meta.items():
            for k in keys:
                if k in mk:
                    return mv, mk
        return None, None

    def value_with_unit_to_si(self, raw, target):
        val = self._extract_float(raw)
        if val is None:
            return None
        s = str(raw).lower() if raw is not None else ""

        if target == "distance_m":
            if "mm" in s:
                return val / 1000.0
            if "cm" in s:
                return val / 100.0
            if "um" in s or "micron" in s:
                return val / 1_000_000.0
            if "nm" in s:
                return val / 1_000_000_000.0
            if " m" in f" {s}" or s.endswith("m"):
                return val
            if val > 20:
                return val / 1000.0
            return val

        if target == "pixel_m":
            if "um" in s or "micron" in s:
                return val / 1_000_000.0
            if "mm" in s:
                return val / 1000.0
            if "nm" in s:
                return val / 1_000_000_000.0
            if " m" in f" {s}" or s.endswith("m"):
                return val
            if val > 10:
                return val / 1_000_000.0
            if val > 0.01:
                return val / 1000.0
            return val

        if target == "wavelength_a":
            if "nm" in s:
                return val * 10.0
            if "pm" in s:
                return val / 100.0
            if "m" in s and "mm" not in s and "um" not in s and "nm" not in s:
                return val * 1e10
            return val

        if target == "energy_kev":
            if "mev" in s:
                return val * 1000.0
            if "ev" in s and "kev" not in s:
                return val / 1000.0
            return val

        return val

    def extract_instrument_signature(self, filepath, header_dict=None, shape=None):
        meta = self.normalize_header_dict(header_dict)
        if not meta or shape is None:
            try:
                loaded = _workbench_load_detector_image(filepath, dtype=None)
                if not meta:
                    meta = self.normalize_header_dict(loaded.header)
                if shape is None:
                    shape = tuple(loaded.data.shape)
            except Exception:
                pass

        wl_raw, _ = self.meta_get_raw(meta, ["wavelength", "lambda", "wave"])
        en_raw, _ = self.meta_get_raw(meta, ["energykev", "energy", "xrayenergy", "beamenergy"])
        dist_raw, _ = self.meta_get_raw(meta, ["detdistance", "distance", "sampledetdist", "camlength"])
        px1_raw, _ = self.meta_get_raw(meta, ["pixel1", "pixelsizey", "pixely", "ypixelsize"])
        px2_raw, _ = self.meta_get_raw(meta, ["pixel2", "pixelsizex", "pixelx", "xpixelsize"])
        det_raw, _ = self.meta_get_raw(meta, ["detector", "detectorname", "detector_model"])

        wl_a = self.value_with_unit_to_si(wl_raw, "wavelength_a")
        en_kev = self.value_with_unit_to_si(en_raw, "energy_kev")
        dist_m = self.value_with_unit_to_si(dist_raw, "distance_m")
        px1_m = self.value_with_unit_to_si(px1_raw, "pixel_m")
        px2_m = self.value_with_unit_to_si(px2_raw, "pixel_m")

        if wl_a is None and en_kev and en_kev > 0:
            wl_a = HC_KEV_A / en_kev
        if en_kev is None and wl_a and wl_a > 0:
            en_kev = HC_KEV_A / wl_a

        detector = None
        if det_raw is not None:
            detector_text = str(det_raw).strip()
            detector = detector_text or None
        image_shape = None
        if shape is not None:
            try:
                image_shape = tuple(int(value) for value in shape)
            except (TypeError, ValueError):
                image_shape = tuple(shape) if isinstance(shape, (tuple, list)) else None

        return {
            "distance_m": dist_m,
            "pixel1_m": px1_m,
            "pixel2_m": px2_m,
            "wavelength_a": wl_a,
            "energy_kev": en_kev,
            "detector": detector,
            "shape": image_shape,
            "path": str(filepath),
            "observed_fields": {
                "wavelength_a": wl_a is not None and np.isfinite(wl_a) and wl_raw is not None,
                "energy_kev": en_kev is not None and np.isfinite(en_kev) and en_raw is not None,
            },
        }

    def relative_diff(self, a, b):
        if a is None or b is None:
            return None
        if not (np.isfinite(a) and np.isfinite(b)):
            return None
        den = max(abs(a), 1e-12)
        return abs(a - b) / den

    def normalize_azimuth_deg(self, angle_deg):
        a = float(angle_deg)
        if not np.isfinite(a):
            raise ValueError(f"角度非法: {angle_deg}")
        return ((a + 180.0) % 360.0) - 180.0

    def resolve_sector_range(self, sec_min, sec_max):
        s1 = self.normalize_azimuth_deg(sec_min)
        s2 = self.normalize_azimuth_deg(sec_max)
        span = (s2 - s1 + 360.0) % 360.0
        if np.isclose(span, 0.0, atol=1e-9):
            raise ValueError("扇区角度范围无效：sec_min 与 sec_max 不能相同（模360）。")

        wrap = s1 > s2
        if wrap:
            segments = [(s1, 180.0), (-180.0, s2)]
        else:
            segments = [(s1, s2)]
        return s1, s2, wrap, segments

    def build_sector_mask(self, chi_deg, sec_min, sec_max):
        s1, s2, wrap, _ = self.resolve_sector_range(sec_min, sec_max)
        chi = np.asarray(chi_deg, dtype=np.float64)
        if wrap:
            mask = (chi >= s1) | (chi <= s2)
        else:
            mask = (chi >= s1) & (chi <= s2)
        return mask, s1, s2, wrap

    def _sector_value_token(self, value):
        s = f"{float(value):.3f}".rstrip("0").rstrip(".")
        if s in {"", "-0"}:
            s = "0"
        s = s.replace("-", "m").replace("+", "p").replace(".", "p")
        return s

    def sector_folder_name(self, idx, sec_min, sec_max):
        return f"sector_{int(idx):02d}_{self._sector_value_token(sec_min)}_to_{self._sector_value_token(sec_max)}"

    def parse_sector_specs(self, text, fallback_pair=None):
        raw = str(text).strip() if text is not None else ""
        pairs = []

        if raw:
            norm = (
                raw.replace("，", ",")
                .replace("；", ";")
                .replace("：", ":")
                .replace("～", "~")
                .replace("→", "->")
                .replace("至", "to")
            )
            pat = re.compile(
                r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*(?:~|,|:|->|to)\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
                re.IGNORECASE,
            )
            for m in pat.finditer(norm):
                pairs.append((float(m.group(1)), float(m.group(2))))

            if not pairs:
                nums = [float(x) for x in FLOAT_PATTERN.findall(norm)]
                if len(nums) >= 2 and len(nums) % 2 == 0:
                    pairs = list(zip(nums[::2], nums[1::2]))

        if not pairs:
            if raw:
                raise ValueError(
                    "未解析到扇区范围。可用示例：-25~25;45~65 或 -25,25 45,65。"
                )
            if fallback_pair is not None:
                a, b = fallback_pair
                pairs = [(float(a), float(b))]
            else:
                raise ValueError("未提供扇区范围。")

        specs = []
        seen = set()
        for a, b in pairs:
            s1, s2, wrap, segments = self.resolve_sector_range(a, b)
            sig = (round(float(s1), 6), round(float(s2), 6))
            if sig in seen:
                continue
            seen.add(sig)
            idx = len(specs) + 1
            specs.append({
                "index": idx,
                "input_min": float(a),
                "input_max": float(b),
                "sec_min": float(s1),
                "sec_max": float(s2),
                "wrap": bool(wrap),
                "segments": list(segments),
                "label": f"[{s1:.2f},{s2:.2f}]",
                "key": self.sector_folder_name(idx, s1, s2),
            })

        if not specs:
            raise ValueError("扇区解析后为空，请检查输入。")
        return specs

    def get_t2_sector_specs(self):
        txt = self.t2_sector_ranges_text.get().strip() if hasattr(self, "t2_sector_ranges_text") else ""
        fallback = (float(self.t2_sec_min.get()), float(self.t2_sec_max.get()))
        return self.parse_sector_specs(txt, fallback_pair=fallback)

    def merge_integrate1d_results(self, results):
        if not results:
            raise ValueError("无可合并积分结果。")

        r0 = np.asarray(results[0].radial, dtype=np.float64)
        if r0.size < 2:
            raise ValueError("积分结果点数不足。")

        sum_w = np.zeros_like(r0, dtype=np.float64)
        sum_iw = np.zeros_like(r0, dtype=np.float64)
        sum_sw2 = np.zeros_like(r0, dtype=np.float64)
        sigma_unknown = np.zeros_like(r0, dtype=bool)

        for res in results:
            rr = np.asarray(res.radial, dtype=np.float64)
            if rr.shape != r0.shape or not np.allclose(rr, r0, rtol=1e-7, atol=1e-12, equal_nan=False):
                raise ValueError("分段扇区积分的 q 网格不一致，无法合并。")

            i = np.asarray(res.intensity, dtype=np.float64)
            if i.shape != r0.shape:
                raise ValueError("分段扇区积分的强度数组形状不一致，无法合并。")
            w = getattr(res, "count", None)
            if w is None:
                w = np.ones_like(i, dtype=np.float64)
            else:
                w = np.asarray(w, dtype=np.float64)
                if w.shape != r0.shape:
                    w = np.ones_like(i, dtype=np.float64)
            valid = np.isfinite(i) & np.isfinite(w) & (w > 0.0)
            w_eff = np.where(valid, w, 0.0)

            sum_iw += np.where(valid, i, 0.0) * w_eff
            sum_w += w_eff

            sigma = getattr(res, "sigma", None)
            if sigma is None:
                sigma_unknown |= valid
            else:
                s = np.asarray(sigma, dtype=np.float64)
                if s.shape != r0.shape:
                    sigma_unknown |= valid
                else:
                    sigma_valid = np.isfinite(s) & (s >= 0.0)
                    sigma_unknown |= valid & ~sigma_valid
                    term = np.where(valid & sigma_valid, s * w_eff, 0.0)
                    sum_sw2 += term * term

        i_merge = np.divide(sum_iw, sum_w, out=np.full_like(sum_iw, np.nan), where=sum_w > 0)
        sigma_merge = np.full_like(sum_w, np.nan)
        sigma_valid = (sum_w > 0) & ~sigma_unknown
        sigma_merge[sigma_valid] = np.sqrt(sum_sw2[sigma_valid]) / sum_w[sigma_valid]

        return SimpleNamespace(
            radial=r0,
            intensity=i_merge,
            sigma=sigma_merge,
            count=sum_w,
        )

    def integrate1d_sector(self, ai, img, npt, sec_min, sec_max, **kwargs):
        s1, s2, wrap, segments = self.resolve_sector_range(sec_min, sec_max)

        if len(segments) == 1:
            res = ai.integrate1d(
                img,
                npt,
                unit="q_A^-1",
                azimuth_range=segments[0],
                **kwargs,
            )
            return res, s1, s2, wrap

        parts = []
        for seg in segments:
            parts.append(
                ai.integrate1d(
                    img,
                    npt,
                    unit="q_A^-1",
                    azimuth_range=seg,
                    **kwargs,
                )
            )
        res = self.merge_integrate1d_results(parts)
        return res, s1, s2, wrap

    def check_instrument_consistency(self, file_paths, poni_path=None, tol_pct=0.5):
        try:
            tolerance_pct = float(tol_pct)
        except (TypeError, ValueError):
            return ["仪器一致性阈值必须是有限正数（单位：%）"]
        if not np.isfinite(tolerance_pct) or tolerance_pct <= 0:
            return ["仪器一致性阈值必须是有限正数（单位：%）"]
        if not file_paths:
            return []
        tol = max(tolerance_pct, 0.01) / 100.0
        sigs = []
        for fp in file_paths:
            try:
                loaded = _workbench_load_detector_image(fp, dtype=None)
                d = loaded.data
                sig = self.extract_instrument_signature(
                    fp, header_dict=loaded.header, shape=d.shape
                )
                sigs.append(sig)
            except Exception as e:
                sigs.append({"path": str(fp), "shape": None, "error": str(e)})

        ref = sigs[0]
        fallback = self.session_geometry_fallback if isinstance(self.session_geometry_fallback, dict) else {}
        if fallback:
            for signature in sigs:
                for key in ("wavelength_a", "distance_m", "pixel1_m", "pixel2_m", "energy_kev"):
                    if signature.get(key) is None and fallback.get(key) is not None:
                        signature[key] = fallback.get(key)

        issues = []
        for signature in sigs:
            if "error" in signature:
                path_name = Path(signature.get("path", "")).name
                issues.append(
                    f"{path_name}: 无法读取文件头 ({signature['error']})"
                )
        if "error" in ref:
            return issues

        for signature in sigs:
            observed = signature.get("observed_fields", {})
            if not (
                observed.get("wavelength_a") and observed.get("energy_kev")
            ):
                continue
            wavelength_a = signature.get("wavelength_a")
            energy_kev = signature.get("energy_kev")
            if wavelength_a is None or energy_kev is None:
                continue
            product = float(wavelength_a) * float(energy_kev)
            relative_error = abs(product - HC_KEV_A) / HC_KEV_A
            if relative_error > tol:
                p = Path(signature.get("path", "")).name
                issues.append(
                    f"{p}: 波长与能量内部不一致，E·λ={product:.6g} keV·A "
                    f"(期望 {HC_KEV_A:.6g})"
                )

        for s in sigs[1:]:
            p = Path(s.get("path", "")).name
            if "error" in s:
                continue

            ref_shape = ref.get("shape")
            sample_shape = s.get("shape")
            if ref_shape != sample_shape and (ref_shape is not None or sample_shape is not None):
                issues.append(f"{p}: 图像尺寸不一致 {sample_shape} != {ref_shape}")

            ref_detector = ref.get("detector")
            sample_detector = s.get("detector")
            if ref_detector != sample_detector and (
                ref_detector is not None or sample_detector is not None
            ):
                issues.append(f"{p}: 探测器型号不一致 {sample_detector} != {ref_detector}")

            for key, label in [
                ("energy_kev", "能量(keV)"),
                ("wavelength_a", "波长(A)"),
                ("distance_m", "样探距(m)"),
                ("pixel1_m", "pixel1(m)"),
                ("pixel2_m", "pixel2(m)"),
            ]:
                sample_value = s.get(key)
                ref_value = ref.get(key)
                if sample_value is None or ref_value is None:
                    if sample_value != ref_value:
                        issues.append(f"{p}: {label} 信息缺失或不一致")
                    continue
                rd = self.relative_diff(sample_value, ref_value)
                if rd is not None and rd > tol:
                    issues.append(
                        f"{p}: {label} 偏差 {rd*100:.3f}% 超过阈值 {tol*100:.3f}%"
                    )

        if poni_path:
            try:
                ai = pyFAI.load(poni_path)
                def finite_positive(value):
                    try:
                        number = float(value)
                    except (TypeError, ValueError):
                        return None
                    return number if np.isfinite(number) and number > 0 else None

                poni_values = {
                    "wavelength_a": (
                        finite_positive(getattr(ai, "wavelength", None)) * 1e10
                        if finite_positive(getattr(ai, "wavelength", None)) is not None
                        else None
                    ),
                    "distance_m": finite_positive(getattr(ai, "dist", None)),
                }
                detector = getattr(ai, "detector", None)
                poni_values["pixel1_m"] = finite_positive(
                    getattr(detector, "pixel1", None)
                )
                poni_values["pixel2_m"] = finite_positive(
                    getattr(detector, "pixel2", None)
                )
                for key, label, unit in (
                    ("wavelength_a", "波长", "A"),
                    ("distance_m", "样探距", "m"),
                    ("pixel1_m", "pixel1", "m"),
                    ("pixel2_m", "pixel2", "m"),
                ):
                    poni_value = poni_values[key]
                    header_value = ref.get(key)
                    rd = self.relative_diff(poni_value, header_value)
                    if rd is not None and rd > tol:
                        issues.append(
                            f"poni {label}与样品头信息不一致: "
                            f"{poni_value:.6g} {unit} vs {header_value:.6g} {unit}"
                        )
            except Exception as e:
                issues.append(f"无法读取 poni 做一致性检查: {e}")

        return issues

    def build_output_stem_map(self, files):
        name_count = {}
        for fp in files:
            stem = Path(fp).stem
            name_count[stem] = name_count.get(stem, 0) + 1

        def bounded_stem(candidate, source_path):
            if len(candidate) <= MAX_OUTPUT_STEM_LENGTH:
                return candidate
            try:
                source_key = str(Path(source_path).resolve())
            except OSError:
                source_key = str(source_path)
            digest = hashlib.sha256(
                source_key.casefold().encode("utf-8", errors="replace")
            ).hexdigest()[:12]
            suffix = f"_{digest}"
            prefix = candidate[: MAX_OUTPUT_STEM_LENGTH - len(suffix)].rstrip(
                " ._-"
            )
            return f"{prefix or 'sample'}{suffix}"

        used = set()
        out = {}
        for fp in files:
            p = Path(fp)
            stem = p.stem
            if name_count[stem] == 1:
                raw_candidate = stem
            else:
                raw_candidate = f"{p.parent.name}_{stem}"
            base = bounded_stem(raw_candidate, fp)
            candidate = base
            index = 2
            while candidate.casefold() in used:
                suffix = f"_{index}"
                candidate = f"{base[: MAX_OUTPUT_STEM_LENGTH - len(suffix)]}{suffix}"
                index += 1

            used.add(candidate.casefold())
            out[fp] = candidate
        return out

    def mode_output_path(self, save_dirs, mode, out_stem):
        ext = ".chi" if mode == "radial_chi" else ".dat"
        return save_dirs[mode] / f"{out_stem}{ext}"

    @staticmethod
    def validate_output_format_for_axis(output_format, x_label):
        """Fail early when a structured format cannot represent the profile axis."""
        fmt = str(output_format or "tsv").strip().lower()
        if fmt not in OUTPUT_FORMAT_TOKENS:
            raise ValueError(f"Unsupported output format: {output_format}")
        if fmt == "nxcansas_h5":
            if write_nxcansas_h5 is None:
                raise ValueError(
                    "NXcanSAS HDF5 output is unavailable; install it with: "
                    "pip install saxsabs[hdf5]"
                )
            try:
                import h5py  # noqa: F401
            except ImportError as exc:
                raise ValueError(
                    "NXcanSAS HDF5 output requires h5py; install it with: "
                    "pip install saxsabs[hdf5]"
                ) from exc
        if fmt in {"cansas_xml", "nxcansas_h5"} and str(x_label) != "Q_A^-1":
            raise ValueError(
                f"输出格式 {fmt} 要求 Q_A^-1 轴数据，当前为 {x_label}；"
                "请改用 TSV/CSV 或选择 Q 轴输入。"
            )
        return fmt

    def resolve_profile_output_path(self, out_path, output_format="tsv"):
        out_path = Path(out_path)
        fmt = str(output_format or "tsv").strip().lower()
        if fmt == "csv":
            return out_path.with_suffix(".csv")
        if fmt == "cansas_xml":
            return out_path.with_suffix(".xml")
        if fmt == "nxcansas_h5":
            return out_path.with_suffix(".h5")
        return out_path

    def build_sample_output_targets(self, context, out_stem):
        targets = []
        output_format = context.get("output_format", "tsv")
        for mode in context["selected_modes"]:
            if mode != "1d_sector":
                targets.append((
                    mode,
                    self.resolve_profile_output_path(
                        self.mode_output_path(context["save_dirs"], mode, out_stem),
                        output_format,
                    ),
                ))
                continue

            if context.get("sector_save_each", True):
                for spec in context.get("sector_specs", []):
                    d = context.get("sector_save_dirs", {}).get(spec["key"])
                    if d is None:
                        continue
                    targets.append((
                        f"1d_sector{spec['label']}",
                        self.resolve_profile_output_path(d / f"{out_stem}.dat", output_format),
                    ))

            if context.get("sector_save_combined", False):
                d = context.get("sector_combined_dir", None)
                if d is not None:
                    targets.append((
                        "1d_sector_sum",
                        self.resolve_profile_output_path(d / f"{out_stem}.dat", output_format),
                    ))
        return targets

    def profile_operator_metadata(
        self,
        calibration_context=None,
        *,
        corrections_applied=None,
        extra_corrections=None,
        k_factor=None,
        thickness_cm=None,
        thickness_source=None,
    ):
        """Return portable operator provenance for a project-owned 1-D export.

        ``corrections_applied`` is mandatory for paths such as Tab3 where the
        active K calibration context is not the same thing as the corrections
        performed on the imported profile.  Tab2 may omit it because its
        detector reduction is derived directly from the validated context.
        """
        active = (
            getattr(self, "calibration_context", None)
            if calibration_context is None
            else calibration_context
        )
        if active is None:
            return {}
        if CalibrationContext is None or not isinstance(active, CalibrationContext):
            raise ValueError("1-D export provenance requires a valid CalibrationContext")
        if serialize_correction_ledger is None:
            raise RuntimeError("intensity-state ledger support is unavailable")
        if corrections_applied is None:
            corrections = ["monitor", "transmission", "thickness", "k"]
            if active.dark_data_sha256:
                corrections.append("dark")
            if active.background_data_sha256:
                corrections.append("background")
            if active.correct_solid_angle:
                corrections.append("solid_angle")
            if active.polarization_factor is not None:
                corrections.append("polarization")
            if active.flat_sha256 is not None:
                corrections.append("flat_field")
        else:
            corrections = list(corrections_applied)
        if extra_corrections:
            corrections = list(corrections) + list(extra_corrections)
        serialized_corrections = serialize_correction_ledger(corrections)
        if k_factor is None:
            k_var = getattr(self, "global_vars", {}).get("k_factor")
            if k_var is not None and hasattr(k_var, "get"):
                k_factor = k_var.get()
        metadata = {
            "calibration_context_fingerprint": active.fingerprint(),
            "intensity_state": "absolute_cm^-1",
            "intensity_unit": "1/cm",
            "corrections_applied": serialized_corrections,
            "do_not_repeat": serialized_corrections,
        }
        if k_factor is not None and str(k_factor).strip():
            k_value = float(k_factor)
            if not np.isfinite(k_value) or k_value <= 0:
                raise ValueError("1-D export provenance requires finite positive K")
            metadata["k_factor"] = format(k_value, ".17g")
        if thickness_cm is not None:
            thickness_value = float(thickness_cm)
            if not np.isfinite(thickness_value) or thickness_value <= 0:
                raise ValueError("1-D export provenance requires finite positive thickness_cm")
            metadata["thickness_cm"] = format(thickness_value, ".17g")
            source = str(thickness_source or "").strip()
            if not source:
                raise ValueError("1-D export provenance requires thickness_source")
            metadata["thickness_source"] = source
        return metadata

    def save_profile_table(
        self,
        out_path,
        x,
        i_abs,
        i_err,
        x_label,
        output_format="tsv",
        run_policy=None,
        calibration_context=None,
        corrections_applied=None,
        extra_corrections=None,
        combined_uncertainty=None,
        uncertainty_metadata=None,
        thickness_cm=None,
        thickness_source=None,
        k_factor=None,
    ):
        # Origin-friendly text table: first row is column names, tab-separated.
        out_path = Path(out_path)
        output_format = self.validate_output_format_for_axis(output_format, x_label)
        final_path = self.resolve_profile_output_path(out_path, output_format)
        if run_policy is not None:
            if resolve_output_path_for_write is not None:
                final_path = resolve_output_path_for_write(final_path, run_policy)
            elif final_path.exists() and getattr(run_policy, "overwrite_existing", False) is False:
                raise FileExistsError(f"existing output is not safe to overwrite: {final_path}")
        x_arr = np.asarray(x, dtype=np.float64)
        i_arr = np.asarray(i_abs, dtype=np.float64)
        e_arr = np.asarray(i_err, dtype=np.float64)
        combined_arr = (
            None
            if combined_uncertainty is None
            else np.asarray(combined_uncertainty, dtype=np.float64)
        )
        if combined_arr is not None and combined_arr.shape != e_arr.shape:
            raise ValueError("combined uncertainty must match statistical uncertainty shape")
        profile_metadata = self.profile_operator_metadata(
            calibration_context,
            corrections_applied=corrections_applied,
            extra_corrections=extra_corrections,
            k_factor=k_factor,
            thickness_cm=thickness_cm,
            thickness_source=thickness_source,
        )
        if uncertainty_metadata:
            profile_metadata.update(dict(uncertainty_metadata))
        compatibility_error = e_arr if combined_arr is None else combined_arr

        if output_format == "cansas_xml":
            if write_cansas1d_xml is None:
                raise RuntimeError("canSAS XML writer is unavailable.")
            write_cansas1d_xml(
                final_path,
                x_arr,
                i_arr,
                compatibility_error,
                metadata=profile_metadata,
            )
            return final_path
        if output_format == "nxcansas_h5":
            if write_nxcansas_h5 is None:
                raise RuntimeError("NXcanSAS HDF5 writer is unavailable.")
            write_nxcansas_h5(
                final_path,
                x_arr,
                i_arr,
                compatibility_error,
                metadata=profile_metadata,
            )
            return final_path

        # Keep statistical and combined-standard uncertainty distinct.  The
        # legacy Error column aliases the best available combined result.
        df = pd.DataFrame({
            x_label: x_arr,
            "I_abs_cm^-1": i_arr,
            "Error_cm^-1": compatibility_error,
            "Error_Statistical_cm^-1": e_arr,
            "Error_CombinedStandard_cm^-1": (
                np.full_like(e_arr, np.nan)
                if combined_arr is None
                else combined_arr
            ),
        })
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        sep = "," if output_format == "csv" else "\t"
        final_path.parent.mkdir(parents=True, exist_ok=True)
        with final_path.open("w", encoding="utf-8-sig", newline="") as stream:
            for key in (
                "calibration_context_fingerprint",
                "k_factor",
                "intensity_state",
                "intensity_unit",
                "corrections_applied",
                "do_not_repeat",
                "thickness_cm",
                "thickness_source",
                "buffer_source_name",
                "buffer_source_sha256",
                "buffer_alpha",
                "buffer_alpha_uncertainty",
                "fluorescence_method",
                "fluorescence_f0",
                "fluorescence_f0_uncertainty",
                "fluorescence_beta",
                "fluorescence_beta_uncertainty",
                "fluorescence_high_q_window",
                "fluorescence_source_name",
                "fluorescence_source_sha256",
                "uncertainty_model",
                "uncertainty_type",
            ):
                value = profile_metadata.get(key)
                if value is not None and str(value).strip():
                    stream.write(f"# {key}: {value}\n")
            df.to_csv(
                stream,
                sep=sep,
                index=False,
                na_rep="NaN",
                float_format="%.10g",
                lineterminator="\n",
            )
        return final_path

    def load_optional_array(self, path, name):
        if not path:
            return None
        p = Path(path)
        if p.suffix.lower() == ".npy":
            arr = np.load(path, allow_pickle=False)
        else:
            arr = _workbench_load_detector_pixels(path, dtype=None)
        if arr is None:
            raise ValueError(f"{name} 文件无法读取: {path}")
        return np.asarray(arr)

    def profile_health_issue(self, i_abs):
        arr = np.asarray(i_abs, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size < 50:
            return None
        non_pos_frac = float(np.mean(arr <= 0))
        if non_pos_frac >= 0.98:
            return (
                f"积分结果异常：非正值比例 {non_pos_frac*100:.1f}% "
                "(疑似过扣背景或归一化设置错误)"
            )
        return None

    def build_reference_library(self, paths, *, return_rejections=False):
        if _core_build_reference_library is not None:
            try:
                # Pass our (still working) parse_header as the header reader
                return _core_build_reference_library(
                    paths,
                    parse_header_fn=self.parse_header,
                    return_rejections=return_rejections,
                )
            except Exception:
                pass

        # legacy fallback
        refs = []
        rejected = []
        for p in list(dict.fromkeys(paths or [])):
            try:
                loaded = _workbench_load_detector_image(p, dtype=None)
                data = np.asarray(loaded.data)
                exp, mon, trans = self.parse_header(p, header_dict=loaded.header)
                refs.append({
                    "path": str(p),
                    "shape": tuple(data.shape),
                    "exp": exp,
                    "mon": mon,
                    "trans": trans,
                    "mtime": Path(p).stat().st_mtime if Path(p).exists() else None,
                })
            except Exception:
                rejected.append({"path": str(p), "reason": "unreadable_reference"})
                continue
        return (refs, rejected) if return_rejections else refs

    def reference_score(self, sample_meta, ref_meta, kind="bg"):
        if _core_reference_score is not None:
            try:
                return _core_reference_score(sample_meta, ref_meta, kind=kind)
            except Exception:
                pass

        # legacy fallback
        score = 0.0
        used = 0.0

        se, re = sample_meta.get("exp"), ref_meta.get("exp")
        sm, rm = sample_meta.get("mon"), ref_meta.get("mon")
        st, rt = sample_meta.get("trans"), ref_meta.get("trans")
        stime, rtime = sample_meta.get("mtime"), ref_meta.get("mtime")

        if se and re and se > 0 and re > 0:
            score += self.relative_diff(se, re) * 1.0
            used += 1.0
        if sm and rm and sm > 0 and rm > 0:
            score += self.relative_diff(sm, rm) * 0.8
            used += 0.8
        if kind == "bg" and st and rt and st > 0 and rt > 0:
            score += abs(st - rt) * 1.5
            used += 1.5
        if stime and rtime:
            dt_h = abs(stime - rtime) / 3600.0
            score += min(dt_h / 24.0, 3.0) * 0.5
            used += 0.5

        if used == 0:
            return 1e9
        return score / used

    def select_best_reference(self, sample_meta, refs, kind="bg", **kwargs):
        if _core_select_best_reference is not None:
            try:
                return _core_select_best_reference(sample_meta, refs, kind=kind, **kwargs)
            except Exception:
                pass

        return_rejections = bool(kwargs.get("return_rejections", False))
        max_score_threshold = kwargs.get("max_score_threshold", 0.5)
        require_same_shape = bool(kwargs.get("require_same_shape", True))
        min_matched_fields = int(kwargs.get("min_matched_fields", 2))
        if not refs:
            return (None, None, []) if return_rejections else (None, None)
        scored = []
        rejected = []
        fields = ["exp", "mon"] + (["trans"] if kind == "bg" else [])
        for r in refs:
            score = self.reference_score(sample_meta, r, kind=kind)
            reasons = []
            if (
                require_same_shape
                and sample_meta.get("shape") is not None
                and r.get("shape") != sample_meta.get("shape")
            ):
                reasons.append("shape_mismatch")
            matched = []
            for field in fields:
                try:
                    sv = float(sample_meta.get(field))
                    rv = float(r.get(field))
                    if np.isfinite(sv) and np.isfinite(rv) and sv > 0 and rv > 0:
                        matched.append(field)
                except Exception:
                    pass
            if len(matched) < min_matched_fields:
                reasons.append("insufficient_matched_fields")
            if (not np.isfinite(score)) or score >= 1e9:
                reasons.append("no_usable_score")
            elif max_score_threshold is not None and score > float(max_score_threshold):
                reasons.append("score_above_threshold")
            if reasons:
                rejected.append({
                    "path": str(r.get("path", "")),
                    "score": score,
                    "matched_fields": matched,
                    "matched_field_count": len(matched),
                    "reasons": reasons,
                })
                continue
            scored.append((score, r))
        if not scored:
            return (None, None, rejected) if return_rejections else (None, None)
        scored.sort(key=lambda x: x[0])
        if return_rejections:
            return scored[0][1], scored[0][0], rejected
        return scored[0][1], scored[0][0]

    def summarize_reference_rejections(self, rejected, limit=3):
        if not rejected:
            return ""
        parts = []
        for item in list(rejected)[:limit]:
            path = str(item.get("path", ""))
            name = Path(path).name if path else "<unknown>"
            reasons = item.get("reasons") or [item.get("reason", "rejected")]
            reason_text = ",".join(str(r) for r in reasons)
            score = item.get("score")
            score_text = ""
            try:
                if score is not None and np.isfinite(float(score)):
                    score_text = f" score={float(score):.3g}"
            except Exception:
                pass
            matched = item.get("matched_field_count")
            matched_text = f" matched={matched}" if matched is not None else ""
            parts.append(f"{name}: {reason_text}{score_text}{matched_text}")
        if len(rejected) > limit:
            parts.append(f"... {len(rejected) - limit} more")
        return " | ".join(parts)

    def resolve_t2_polarization(self):
        enabled_var = getattr(self, "t2_polarization_enabled", None)
        enabled = bool(enabled_var.get()) if enabled_var is not None else False
        if not enabled:
            return False, None

        try:
            pol = float(self.t2_polarization.get())
        except (tk.TclError, TypeError, ValueError) as exc:
            raise ValueError("Polarization factor must be in [-1, 1].") from exc
        if not np.isfinite(pol) or pol < -1.0 or pol > 1.0:
            raise ValueError("Polarization factor must be in [-1, 1].")
        return True, pol

    # =========================================================================
    # TAB 1: K-Factor Calibration
    # =========================================================================
    def init_tab1_k_calc(self):
        p = self.tab1
        self._calibration_split = ttk.Panedwindow(p, orient="horizontal")
        self._calibration_split.pack(fill="both", expand=True, padx=8, pady=6)
        left_panel_holder = ttk.Frame(self._calibration_split, width=448)
        self._calibration_split.add(left_panel_holder, weight=0)
        left_panel = self._make_scrollable_frame(left_panel_holder)
        right_panel = ttk.Frame(self._calibration_split)
        self._calibration_split.add(right_panel, weight=1)
        self.result_nb = ttk.Notebook(right_panel)
        self.result_nb.pack(fill="both", expand=True, padx=(8, 0))
        self.plot_panel = ttk.Frame(self.result_nb, style="Surface.TFrame", padding=(12, 10))
        self.report_panel = ttk.Frame(self.result_nb, style="Surface.TFrame", padding=(12, 10))
        self.result_nb.add(self.plot_panel, text=self.tr("result_plot"))
        self.result_nb.add(self.report_panel, text=self.tr("result_report"))

        # Compact live 3-step readiness strip
        f_guide = ttk.LabelFrame(left_panel, text=self.tr("t1_guide_title"), style="Group.TLabelframe")
        self._register_i18n_widget(f_guide, "t1_guide_title")
        f_guide.pack(fill="x", padx=(0, 6), pady=(2, 6))
        step_row = ttk.Frame(f_guide, style="Surface.TFrame")
        step_row.pack(fill="x", pady=(0, 4))
        b_step_files = self._make_badge(
            step_row, text=self.tr("t1_step_files").format(n=0), variant="neutral"
        )
        b_step_files.pack(side="left", padx=(0, 5))
        b_step_params = self._make_badge(
            step_row, text=self.tr("t1_step_params"), variant="neutral"
        )
        b_step_params.pack(side="left", padx=(0, 5))
        b_step_cal = self._make_badge(
            step_row, text=self.tr("t1_step_calibrate"), variant="neutral"
        )
        b_step_cal.pack(side="left")
        self._step_badges["t1"] = (b_step_files, b_step_params, b_step_cal)

        guide_text = self.tr("t1_guide_text")
        lbl_guide = ttk.Label(f_guide, text=guide_text, justify="left", style="SurfaceHint.TLabel")
        self._register_i18n_widget(lbl_guide, "t1_guide_text")
        lbl_guide.pack(fill="x", padx=2, pady=(1, 0))
        self._wrap_label(lbl_guide)
        self.add_tooltip(lbl_guide, "tip_t1_guide")
        self._style_card_tree(f_guide)

        # 1. 文件区
        f_files = ttk.LabelFrame(left_panel, text=self.tr("t1_files_title"), style="Group.TLabelframe")
        self._register_i18n_widget(f_files, "t1_files_title")
        f_files.pack(fill="x", padx=(0, 6), pady=(0, 6))
        self.add_hint(f_files, "hint_t1_files", wraplength=380)

        self.t1_files = {
            "std": tk.StringVar(), "bg": self.global_vars["bg_path"],
            "dark": self.global_vars["dark_path"], "poni": self.global_vars["poni_path"]
        }
        for file_var in self.t1_files.values():
            file_var.trace_add("write", self._refresh_step_indicators)

        # --- Standard type selector & Smart Auto-detect row ---
        self.t1_std_type = tk.StringVar(value="SRM3600")
        self.t1_water_temp = tk.DoubleVar(value=20.0)
        self.t1_std_ref_path = tk.StringVar()

        row_std_type = ttk.Frame(f_files)
        row_std_type.pack(fill="x", pady=(2, 3))
        lbl_std_type = ttk.Label(row_std_type, text=self.tr("lbl_t1_std_type"), anchor="w", width=16)
        lbl_std_type.pack(side="left", padx=(0, 4))
        self._register_i18n_widget(lbl_std_type, "lbl_t1_std_type")
        std_options = [
            self.tr("opt_std_srm3600"),
            self.tr("opt_std_water"),
            self.tr("opt_std_lupolen"),
            self.tr("opt_std_custom"),
        ]
        self._t1_std_option_map = {
            self.tr("opt_std_srm3600"): "SRM3600",
            self.tr("opt_std_water"): "Water_20C",
            self.tr("opt_std_lupolen"): "Lupolen",
            self.tr("opt_std_custom"): "Custom",
        }
        self.t1_std_combo = ttk.Combobox(row_std_type, values=std_options, width=18, state="readonly")
        self.t1_std_combo.current(0)
        self.t1_std_combo.pack(side="left", fill="x", expand=True)
        self.t1_std_combo.bind("<<ComboboxSelected>>", self._on_std_type_changed)

        row_autofill = ttk.Frame(f_files)
        row_autofill.pack(fill="x", pady=(0, 4))
        self.btn_t1_autofill = ttk.Button(
            row_autofill,
            text=self.tr("t1_autofill_btn"),
            command=self.autofill_calibration_folder,
            style="Compact.TButton",
        )
        self.btn_t1_autofill.pack(side="right")
        self._register_i18n_widget(self.btn_t1_autofill, "t1_autofill_btn")
        self.add_tooltip(self.btn_t1_autofill, "tip_t1_autofill")

        # Water temperature row (hidden by default)
        self.t1_water_row = ttk.Frame(f_files)
        lbl_wt = ttk.Label(self.t1_water_row, text=self.tr("lbl_t1_water_temp"), anchor="w", width=16)
        lbl_wt.pack(side="left", padx=(0, 4))
        self._register_i18n_widget(lbl_wt, "lbl_t1_water_temp")
        ttk.Entry(self.t1_water_row, textvariable=self.t1_water_temp, width=10).pack(side="left")
        # Not packed initially — shown when Water is selected

        # Reference curve file row (hidden by default)
        self.t1_ref_row = self.add_file_row(
            f_files, "lbl_t1_std_ref_file", self.t1_std_ref_path, "*.dat *.txt *.csv *.xml", compact=True
        )
        self.t1_ref_row["frame"].pack_forget()  # hidden by default

        row_std = self.add_file_row(
            f_files,
            "lbl_t1_std_file",
            self.t1_files["std"],
            "*.tif *.tiff *.edf *.cbf",
            self.on_load_std_t1,
            compact=True,
        )
        self.t1_std_row = row_std
        self.add_tooltip(row_std["entry"], "tip_t1_std_entry")

        row_bg = self.add_file_row(
            f_files,
            "lbl_t1_bg_file",
            self.t1_files["bg"],
            "*.tif *.tiff *.edf *.cbf",
            self.on_load_bg_t1,
            compact=True,
        )
        self.add_tooltip(row_bg["entry"], "tip_t1_bg_entry")
        btn_bg_multi = ttk.Button(row_bg["input_row"], text="+", width=3, command=self.select_multi_bg_t1)
        btn_bg_multi.pack(side="left", padx=(3, 0))
        self.add_tooltip(btn_bg_multi, "tip_t1_bg_multi")

        row_dark = self.add_file_row(
            f_files, "lbl_t1_dark_file", self.t1_files["dark"], "*.tif *.tiff *.edf *.cbf", compact=True
        )
        self.add_tooltip(row_dark["entry"], "tip_t1_dark_entry")

        row_poni = self.add_file_row(
            f_files, "lbl_t1_poni_file", self.t1_files["poni"], "*.poni", compact=True
        )
        self.add_tooltip(row_poni["entry"], "tip_t1_poni_entry")

        row_mask_t1 = self.add_file_row(
            f_files,
            "lbl_t2_mask",
            self.global_vars["mask_path"],
            "*.tif *.tiff *.edf *.npy",
            compact=True,
        )
        row_flat_t1 = self.add_file_row(
            f_files,
            "lbl_t2_flat",
            self.global_vars["flat_path"],
            "*.tif *.tiff *.edf *.npy",
            compact=True,
        )
        self.add_tooltip(row_mask_t1["entry"], "tip_t2_mask")
        self.add_tooltip(row_flat_t1["entry"], "tip_t2_flat")
        self._style_card_tree(f_files)

        # 2. 物理参数
        f_phys = ttk.LabelFrame(left_panel, text=self.tr("t1_phys_title"), style="Group.TLabelframe")
        self._register_i18n_widget(f_phys, "t1_phys_title")
        f_phys.pack(fill="x", padx=(0, 6), pady=(0, 6))
        self.add_hint(f_phys, "hint_t1_phys", wraplength=380)
        f_phys_grid = ttk.Frame(f_phys)
        f_phys_grid.pack(fill="x", pady=(2, 2))
        for col in range(1, 5):
            f_phys_grid.columnconfigure(col, weight=1)

        self.t1_params = {
            "std_exp": tk.DoubleVar(value=1.0), "std_i0": tk.DoubleVar(value=1.0),
            "std_t": tk.DoubleVar(value=1.0),
            "std_thk": tk.DoubleVar(value=DEFAULT_STANDARD_THICKNESS_MM),
            "bg_exp": self.global_vars["bg_exp"], "bg_i0": self.global_vars["bg_i0"], "bg_t": self.global_vars["bg_t"]
        }

        headers = ["Time (s)", "I0 (Mon)", "Trans (T)", "Thk (mm)"]
        for i, h in enumerate(headers):
            ttk.Label(f_phys_grid, text=h, style="Hint.TLabel").grid(row=0, column=i + 1, pady=(0, 2))

        ttk.Label(f_phys_grid, text="Std:", style="Bold.TLabel").grid(row=1, column=0, sticky="e", padx=(0, 4), pady=2)
        e_std_exp = self.add_grid_entry(f_phys_grid, self.t1_params["std_exp"], 1, 1)
        e_std_i0 = self.add_grid_entry(f_phys_grid, self.t1_params["std_i0"], 1, 2)
        e_std_t = self.add_grid_entry(f_phys_grid, self.t1_params["std_t"], 1, 3)
        e_std_thk = self.add_grid_entry(f_phys_grid, self.t1_params["std_thk"], 1, 4)
        self.t1_std_thk_entry = e_std_thk
        e_std_thk.configure(state="disabled")

        ttk.Label(f_phys_grid, text="BG:", style="Bold.TLabel").grid(row=2, column=0, sticky="e", padx=(0, 4), pady=2)
        e_bg_exp = self.add_grid_entry(f_phys_grid, self.t1_params["bg_exp"], 2, 1)
        e_bg_i0 = self.add_grid_entry(f_phys_grid, self.t1_params["bg_i0"], 2, 2)
        e_bg_t = self.add_grid_entry(f_phys_grid, self.t1_params["bg_t"], 2, 3)
        ttk.Label(f_phys_grid, text="—", style="Hint.TLabel").grid(row=2, column=4)

        norm_row = ttk.Frame(f_phys)
        norm_row.pack(fill="x", pady=(6, 0))
        lbl_i0_t1 = ttk.Label(norm_row, text=self.tr("lbl_i0_semantic"))
        lbl_i0_t1.pack(side="left")
        self._register_i18n_widget(lbl_i0_t1, "lbl_i0_semantic")
        cb_norm_t1 = ttk.Combobox(
            norm_row,
            textvariable=self.global_vars["monitor_mode"],
            width=11,
            state="readonly",
            values=MONITOR_NORM_MODES,
        )
        cb_norm_t1.pack(side="left", padx=(6, 8))
        lbl_norm_hint_t1 = ttk.Label(
            norm_row,
            text="rate: exp·I0·T | integrated: I0·T",
            style="Hint.TLabel",
        )
        lbl_norm_hint_t1.pack(side="left")

        correction_row = ttk.Frame(f_phys)
        correction_row.pack(fill="x", pady=(5, 0))
        cb_solid_t1 = ttk.Checkbutton(
            correction_row,
            text=self.tr("cb_solid_angle"),
            variable=self.global_vars["apply_solid_angle"],
        )
        cb_solid_t1.pack(side="left")
        self._register_i18n_widget(cb_solid_t1, "cb_solid_angle")
        cb_pol_t1 = ttk.Checkbutton(
            correction_row,
            text="Polarization",
            variable=self.global_vars["polarization_enabled"],
        )
        cb_pol_t1.pack(side="left", padx=(10, 4))
        e_pol_t1 = ttk.Entry(
            correction_row,
            textvariable=self.global_vars["polarization_factor"],
            width=6,
        )
        e_pol_t1.pack(side="left")

        self._pol_entries.append(e_pol_t1)
        cb_pol_t1.configure(command=self._sync_polarization_entries)
        self._sync_polarization_entries()

        self.add_tooltip(e_std_exp, "tip_t1_std_exp")
        self.add_tooltip(e_std_i0, "tip_t1_std_i0")
        self.add_tooltip(e_std_t, "tip_t1_std_t")
        self.add_tooltip(e_std_thk, "tip_t1_std_thk")
        self.add_tooltip(e_bg_exp, "tip_t1_bg_exp")
        self.add_tooltip(e_bg_i0, "tip_t1_bg_i0")
        self.add_tooltip(e_bg_t, "tip_t1_bg_t")
        self.add_tooltip(cb_norm_t1, "tip_t1_norm_mode")
        self.add_tooltip(lbl_norm_hint_t1, "tip_t1_norm_hint")
        self.add_tooltip(cb_solid_t1, "tip_t1_solid_angle")
        self.add_tooltip(cb_pol_t1, "tip_t2_polarization")
        self.add_tooltip(e_pol_t1, "tip_t2_polarization")
        self._style_card_tree(f_phys)

        # 3. 底部固定操作条
        btn_shell = ttk.Frame(left_panel_holder, style="Dock.TFrame")
        btn_shell.pack(side="bottom", fill="x", before=left_panel_holder.winfo_children()[0])
        t1_dock_line = tk.Frame(
            btn_shell, height=1, background=self._ui_colors["border"], highlightthickness=0
        )
        t1_dock_line.pack(fill="x")
        self._themed_hairlines.append(t1_dock_line)
        btn_row = ttk.Frame(btn_shell, style="Dock.TFrame", padding=(4, 8))
        btn_row.pack(fill="x")
        btn_cal = ttk.Button(
            btn_row,
            text=self.tr("t1_run_btn"),
            command=self.run_calibration,
            style="PrimaryAction.TButton",
        )
        self._register_i18n_widget(btn_cal, "t1_run_btn")
        btn_cal.pack(side="left", fill="x", expand=True)
        btn_hist = ttk.Button(
            btn_row,
            text=self.tr("t1_hist_btn"),
            command=self.open_k_history,
            style="Secondary.TButton",
        )
        self._register_i18n_widget(btn_hist, "t1_hist_btn")
        btn_hist.pack(side="left", padx=(8, 0))
        self.add_tooltip(btn_cal, "tip_t1_calibrate")
        self.add_tooltip(btn_hist, "tip_t1_history")

        # 4. 报告面板
        rep_bar = ttk.Frame(self.report_panel, style="Surface.TFrame")
        rep_bar.pack(fill="x", pady=(0, 6))
        lbl_rep_head = ttk.Label(
            rep_bar, text=self.tr("t1_report_title"), style="SurfaceBold.TLabel"
        )
        lbl_rep_head.pack(side="left")
        self._register_i18n_widget(lbl_rep_head, "t1_report_title")
        btn_copy_rep = ttk.Button(
            rep_bar,
            text=self.tr("report_copy_btn"),
            command=self._copy_activity_report,
            style="Compact.TButton",
        )
        btn_copy_rep.pack(side="right")
        self._register_i18n_widget(btn_copy_rep, "report_copy_btn")
        self.add_tooltip(btn_copy_rep, "tip_report_copy")

        f_rep = ttk.Frame(self.report_panel, style="Surface.TFrame")
        f_rep.pack(fill="both", expand=True)
        report_font = self._get_ui_font(9)
        report_scroll = ttk.Scrollbar(f_rep, orient="vertical")
        report_scroll.pack(side="right", fill="y")
        self.txt_report = tk.Text(
            f_rep,
            font=report_font,
            height=15,
            width=30,
            wrap="word",
            padx=12,
            pady=10,
            spacing1=2,
            spacing3=2,
            yscrollcommand=report_scroll.set,
            state="disabled",
        )
        self.txt_report.pack(side="left", fill="both", expand=True)
        report_scroll.configure(command=self.txt_report.yview)
        # Configure semantic highlight tags for report text
        self.txt_report.tag_configure("error", foreground="#dc2626")
        self.txt_report.tag_configure("success", foreground="#16a34a", font=("Consolas", 9, "bold"))
        self.txt_report.tag_configure("warning", foreground="#d97706")
        self.txt_report.tag_configure("kfactor", foreground="#0f5bb5", font=("Consolas", 10, "bold"))
        self.txt_report.tag_configure("preflight_READY", foreground="#16a34a", font=("Consolas", 9, "bold"))
        self.txt_report.tag_configure("preflight_CAUTION", foreground="#d97706", font=("Consolas", 9, "bold"))
        self.txt_report.tag_configure("preflight_BLOCKED", foreground="#dc2626", font=("Consolas", 9, "bold"))
        self._register_native_widget(self.txt_report)
        self.add_tooltip(self.txt_report, "tip_t1_report")

        # --- 右侧图形与 KPI 概览 ---
        right_panel = self.plot_panel
        kpi_bar = ttk.Frame(right_panel, style="Surface.TFrame")
        kpi_bar.pack(fill="x", pady=(0, 8))
        for col in range(4):
            kpi_bar.columnconfigure(col, weight=1, uniform="kpi")

        self._kpi_vars = {
            "k": tk.StringVar(value="—"),
            "spread": tk.StringVar(value="—"),
            "qrange": tk.StringVar(value="—"),
            "points": tk.StringVar(value="—"),
        }
        kpi_specs = (
            ("k", "kpi_k_label", "KpiAccent.TLabel"),
            ("spread", "kpi_spread_label", "KpiValue.TLabel"),
            ("qrange", "kpi_qrange_label", "KpiValue.TLabel"),
            ("points", "kpi_points_label", "KpiValue.TLabel"),
        )
        for idx, (metric_key, label_key, value_style) in enumerate(kpi_specs):
            tile_outer = tk.Frame(
                kpi_bar,
                background=self._ui_colors["border"],
                highlightthickness=0,
                borderwidth=0,
            )
            tile_outer.grid(
                row=0,
                column=idx,
                sticky="nsew",
                padx=(0 if idx == 0 else 4, 0 if idx == 3 else 4),
            )
            self._themed_hairlines.append(tile_outer)
            tile = ttk.Frame(tile_outer, style="Surface.TFrame", padding=(7, 5))
            tile.pack(fill="both", expand=True, padx=1, pady=1)
            lbl_m = ttk.Label(tile, text=self.tr(label_key), style="KpiLabel.TLabel")
            lbl_m.pack(anchor="w")
            self._register_i18n_widget(lbl_m, label_key)
            ttk.Label(
                tile, textvariable=self._kpi_vars[metric_key], style=value_style
            ).pack(anchor="w", pady=(2, 0))

        lbl_plot_tip = ttk.Label(
            right_panel,
            text=self.tr("t1_plot_tip"),
            style="SurfaceHint.TLabel",
        )
        self._register_i18n_widget(lbl_plot_tip, "t1_plot_tip")
        lbl_plot_tip.pack(fill="x", pady=(0, 6))
        self._wrap_label(lbl_plot_tip)

        self.fig1 = self._new_figure("raw_inspection")
        self.ax1 = self.fig1.add_subplot(111)
        from matplotlib import font_manager
        plot_families = {font.name for font in font_manager.fontManager.ttflist}
        self._plot_font_family = next(
            (name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in plot_families),
            "DejaVu Sans",
        )
        self._draw_empty_calibration_plot()

        export_controls = self._add_figure_export_bar(
            right_panel, lambda: self.fig1, "saxsabs_calibration"
        )
        self.calibration_export_button = export_controls["button"]
        self.calibration_export_button.configure(state="disabled")
        self.canvas1 = FigureCanvasTkAgg(self.fig1, master=right_panel)
        self.toolbar1 = NavigationToolbar2Tk(self.canvas1, right_panel, pack_toolbar=False)
        self.toolbar1.pack(side="bottom", fill="x", pady=(4, 0))
        self.canvas1.get_tk_widget().pack(fill="both", expand=True)
        self.toolbar1.update()
        self.add_tooltip(lbl_plot_tip, "tip_t1_plot")

    def _draw_empty_calibration_plot(self):
        font_family = getattr(self, "_plot_font_family", "DejaVu Sans")
        if hasattr(saxs_mpl_style, "render_empty_calibration_placeholder"):
            self._empty_plot_title, self._empty_plot_body = (
                saxs_mpl_style.render_empty_calibration_placeholder(
                    self.ax1,
                    self.tr("plot_empty_title"),
                    self.tr("plot_empty_text"),
                    self._ui_colors,
                    font_family=font_family,
                )
            )
        else:
            self.ax1.clear()
            self._empty_plot_title = self.ax1.text(
                0.5, 0.72, self.tr("plot_empty_title"), transform=self.ax1.transAxes,
                ha="center", va="center", fontsize=11, fontweight="bold", fontfamily=font_family,
            )
            self._empty_plot_body = self.ax1.text(
                0.5, 0.35, self.tr("plot_empty_text"), transform=self.ax1.transAxes,
                ha="center", va="center", fontsize=9, linespacing=1.6, fontfamily=font_family,
            )
            self.ax1.set_axis_off()

    def _refresh_empty_plot_text(self):
        if hasattr(self, "_empty_plot_title") and self._empty_plot_title in self.ax1.texts:
            self._empty_plot_title.set_text(self.tr("plot_empty_title"))
            self._empty_plot_body.set_text(self.tr("plot_empty_text"))
            self.canvas1.draw_idle()

    def _update_calibration_kpis(self, *, k_val=None, k_std=None, q_min=None, q_max=None, points_used=None, points_total=None):
        if not hasattr(self, "_kpi_vars") or not self._kpi_vars:
            return
        if k_val is not None and math.isfinite(float(k_val)) and float(k_val) > 0:
            self._kpi_vars["k"].set(f"{float(k_val):.6g}")
        else:
            self._kpi_vars["k"].set("—")
        if k_std is not None and k_val and math.isfinite(float(k_std)):
            rel = float(k_std) / float(k_val) * 100.0
            self._kpi_vars["spread"].set(f"{float(k_std):.4g} ({rel:.1f}%)")
        else:
            self._kpi_vars["spread"].set("—")
        if q_min is not None and q_max is not None and math.isfinite(float(q_min)) and math.isfinite(float(q_max)):
            self._kpi_vars["qrange"].set(f"{float(q_min):.3g} – {float(q_max):.3g}")
        else:
            self._kpi_vars["qrange"].set("—")
        if points_used is not None:
            pts_txt = f"{int(points_used)}/{int(points_total)}" if points_total else f"{int(points_used)}"
            self._kpi_vars["points"].set(pts_txt)
        else:
            self._kpi_vars["points"].set("—")

    # =========================================================================
    # TAB 2: Batch Processing
    # =========================================================================
    def init_tab2_batch(self):
        self._create_workflow_dock(self.tab2, "t2", self.dry_run, self.run_batch)
        p = self._make_scrollable_frame(self.tab2)
        
        self.t2_files = []
        self.t2_groups = []  # list of AcquisitionGroup (or simple dicts for UI)
        self.t2_mu = tk.StringVar(
            value="" if DEFAULT_SAMPLE_MU_CM_INV is None else str(DEFAULT_SAMPLE_MU_CM_INV)
        )
        self.t2_mu_provenance = None
        self.t2_calc_mode = tk.StringVar(value=DEFAULT_SAMPLE_THICKNESS_MODE)
        # No implicit scientific thickness: dry-check requires an explicit
        # positive value or a future group-derived thickness plan.
        self.t2_fixed_thk = tk.DoubleVar(value=0.0)
        self.t2_ref_mode = tk.StringVar(value="fixed")
        self.t2_error_model = tk.StringVar(value="azimuthal")
        self.t2_apply_solid_angle = self.global_vars["apply_solid_angle"]
        self.t2_polarization_enabled = self.global_vars["polarization_enabled"]
        self.t2_polarization = self.global_vars["polarization_factor"]
        self.t2_output_root = tk.StringVar(value="")
        self.t2_mask_path = self.global_vars["mask_path"]
        self.t2_flat_path = self.global_vars["flat_path"]
        self.t2_resume_enabled = tk.BooleanVar(value=DEFAULT_LEGACY_RESUME_ENABLED)
        self.t2_overwrite = tk.BooleanVar(value=False)
        self.t2_workers = tk.IntVar(value=1)
        self.t2_strict_instrument = tk.BooleanVar(value=True)
        self.t2_instr_tol_pct = tk.DoubleVar(value=0.5)
        self.t2_alpha = tk.DoubleVar(value=1.0)
        self.t2_alpha_enabled = tk.BooleanVar(value=False)
        self.t2_fluo_enabled = tk.BooleanVar(value=False)
        self.t2_fluo_method = tk.StringVar(value="constant")
        self.t2_fluo_f0 = tk.StringVar(value="")
        self.t2_fluo_f0_uncertainty = tk.StringVar(value="")
        self.t2_fluo_beta = tk.DoubleVar(value=1.0)
        self.t2_fluo_beta_uncertainty = tk.StringVar(value="")
        self.t2_fluo_qmin = tk.StringVar(value="")
        self.t2_fluo_qmax = tk.StringVar(value="")
        self.t2_fluo_path = tk.StringVar()
        self.t2_fluo_status = tk.StringVar(value=self.tr("lbl_t3_fluo_status"))
        self.t2_output_format = tk.StringVar(value="tsv")
        self.t2_export_cal2d = tk.BooleanVar(value=False)
        self.t2_cal2d_dtype = tk.StringVar(value="float32")
        self.t2_cal2d_apply_flat = tk.BooleanVar(value=True)
        self.t2_bg_candidates = []
        self.t2_dark_candidates = []
        self.t2_bg_lib_info = tk.StringVar(value=self.tr("var_bg_lib").format(n=0))
        self.t2_dark_lib_info = tk.StringVar(value=self.tr("var_dark_lib").format(n=0))
        
        self.t2_mode_full = tk.BooleanVar(value=True)
        self.t2_mode_sector = tk.BooleanVar(value=False)
        self.t2_mode_chi = tk.BooleanVar(value=False)
        self.t2_sec_min = tk.DoubleVar(value=-20)
        self.t2_sec_max = tk.DoubleVar(value=20)
        self.t2_sector_ranges_text = tk.StringVar(value="")
        self.t2_sector_save_each = tk.BooleanVar(value=True)
        self.t2_sector_save_combined = tk.BooleanVar(value=False)
        self.t2_rad_qmin = tk.DoubleVar(value=0.5)
        self.t2_rad_qmax = tk.DoubleVar(value=2.5)

        # Guided 4-step live stepper
        f_guide = ttk.LabelFrame(p, text=self.tr("t2_guide_title"), style="Group.TLabelframe")
        self._register_i18n_widget(f_guide, "t2_guide_title")
        f_guide.pack(fill="x", padx=10, pady=(8, 4))
        t2_step_row = ttk.Frame(f_guide, style="Surface.TFrame")
        t2_step_row.pack(fill="x", pady=(0, 4))
        t2_badges = []
        for idx, step_key in enumerate(("t2_step1", "t2_step2", "t2_step3", "t2_step4")):
            if idx > 0:
                ttk.Label(t2_step_row, text="→", style="SurfaceHint.TLabel").pack(side="left", padx=4)
            badge = self._make_badge(t2_step_row, text=self.tr(step_key), variant="neutral")
            badge.pack(side="left")
            t2_badges.append(badge)
        self._step_badges["t2"] = tuple(t2_badges)
        guide = self.tr("t2_guide_text")
        lbl_guide = ttk.Label(f_guide, text=guide, justify="left", style="SurfaceHint.TLabel")
        self._register_i18n_widget(lbl_guide, "t2_guide_text")
        lbl_guide.pack(fill="x", padx=2, pady=(1, 0))
        self._wrap_label(lbl_guide)
        self.add_tooltip(lbl_guide, "tip_t2_guide")
        self._style_card_tree(f_guide)

        # --- Settings ---
        top_frame = ttk.Frame(p)
        top_frame.pack(fill="x", padx=10, pady=4)
        top_frame.columnconfigure(0, weight=1, uniform="t2_top")
        top_frame.columnconfigure(1, weight=1, uniform="t2_top")

        # 1. Global
        c1 = ttk.LabelFrame(top_frame, text=self.tr("lf_t2_global"), style="Group.TLabelframe")
        c1.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self._register_i18n_widget(c1, "lf_t2_global")
        self.add_hint(c1, "hint_t2_global", wraplength=300)
        c1_grid = ttk.Frame(c1)
        c1_grid.pack(fill="x", pady=(2, 0))
        c1_grid.columnconfigure(2, weight=1)

        # === Premium K-Factor Treatment ===
        lbl_k = ttk.Label(c1_grid, text=self.tr("lbl_t2_k_factor"), style="Bold.TLabel")
        lbl_k.grid(row=0, column=0, sticky="e", pady=3, padx=(0, 6))
        self._register_i18n_widget(lbl_k, "lbl_t2_k_factor")

        e_k = ttk.Entry(
            c1_grid,
            textvariable=self.global_vars["k_factor"],
            width=12,
            font=(self._get_ui_font()[0], 12, "bold"),
            state="readonly",
        )
        e_k.grid(row=0, column=1, padx=(0, 6), pady=3, sticky="w")
        self.t2_k_entry = e_k
        try:
            e_k.configure(foreground=self._ui_colors["accent"])
        except Exception:
            pass

        lbl_k_source = ttk.Label(
            c1_grid,
            text=self.tr("lbl_k_record_readonly"),
            style="Hint.TLabel",
            wraplength=220,
            justify="left",
        )
        lbl_k_source.grid(row=0, column=2, sticky="ew")
        self._register_i18n_widget(lbl_k_source, "lbl_k_record_readonly")

        lbl_bgf = ttk.Label(c1_grid, text=self.tr("lbl_t2_bg_file"))
        lbl_bgf.grid(row=1, column=0, sticky="e", pady=3, padx=(0, 6))
        self._register_i18n_widget(lbl_bgf, "lbl_t2_bg_file")
        self._t2_bg_display_var = tk.StringVar(value=self.tr("bg_not_selected"))
        lbl_bg = ttk.Label(
            c1_grid,
            textvariable=self._t2_bg_display_var,
            style="Hint.TLabel",
            wraplength=260,
            justify="left",
        )
        lbl_bg.grid(row=1, column=1, columnspan=2, pady=3, sticky="w")
        lbl_i0 = ttk.Label(c1_grid, text=self.tr("lbl_t2_i0_semantic"))
        lbl_i0.grid(row=2, column=0, sticky="e", pady=3, padx=(0, 6))
        self._register_i18n_widget(lbl_i0, "lbl_t2_i0_semantic")
        cb_norm_t2 = ttk.Combobox(
            c1_grid,
            textvariable=self.global_vars["monitor_mode"],
            width=11,
            state="readonly",
            values=MONITOR_NORM_MODES,
        )
        cb_norm_t2.grid(row=2, column=1, pady=3, sticky="w")
        lbl_norm_hint_t2 = ttk.Label(c1_grid, text="rate: exp·I0·T | integrated: I0·T", style="Hint.TLabel")
        lbl_norm_hint_t2.grid(row=2, column=2, sticky="w", padx=(6, 0))
        self.add_tooltip(e_k, "tip_t2_k_factor")
        self.add_tooltip(lbl_bg, "tip_t2_bg_label")
        self.add_tooltip(cb_norm_t2, "tip_t2_norm_mode")
        self.add_tooltip(lbl_norm_hint_t2, "tip_t2_norm_hint")
        self._style_card_tree(c1)

        # 2. Thickness
        c2 = ttk.LabelFrame(top_frame, text=self.tr("lf_t2_thickness"), style="Group.TLabelframe")
        c2.grid(row=0, column=1, sticky="nsew", padx=4, pady=4)
        self._register_i18n_widget(c2, "lf_t2_thickness")
        self.add_hint(c2, "hint_t2_thickness", wraplength=320)

        # Formal fixed thickness placed cleanly at top for primary clarity
        r2 = ttk.Frame(c2)
        r2.pack(fill="x", pady=(4, 6))
        rb_fix = ttk.Radiobutton(r2, text=self.tr("rb_t2_fix_thk"), variable=self.t2_calc_mode, value="fixed")
        rb_fix.pack(side="left")
        self._register_i18n_widget(rb_fix, "rb_t2_fix_thk")
        e_fix = ttk.Entry(r2, textvariable=self.t2_fixed_thk, width=8)
        e_fix.pack(side="left", padx=(6, 0))

        thk_sep = tk.Frame(c2, height=1, background=self._ui_colors["border"], highlightthickness=0)
        thk_sep.pack(fill="x", pady=(4, 6))
        self._themed_hairlines.append(thk_sep)

        r1 = ttk.Frame(c2)
        r1.pack(fill="x")
        rb_auto = ttk.Radiobutton(r1, text=self.tr("rb_t2_auto_thk"), variable=self.t2_calc_mode, value="auto")
        rb_auto.pack(anchor="w")
        rb_auto.configure(state="disabled")
        self._register_i18n_widget(rb_auto, "rb_t2_auto_thk")
        mu_row = ttk.Frame(r1)
        mu_row.pack(fill="x", pady=(4, 2))
        lbl_mu = ttk.Label(mu_row, text=self.tr("lbl_t2_mu"))
        lbl_mu.pack(side="left")
        self._register_i18n_widget(lbl_mu, "lbl_t2_mu")
        e_mu = ttk.Entry(mu_row, textvariable=self.t2_mu, width=14, state="readonly")
        e_mu.pack(side="left", padx=(4, 6))
        btn_est = ttk.Button(
            mu_row,
            text=self.tr("btn_t2_mu_est"),
            command=self.open_mu_tool,
            width=9,
            style="Secondary.TButton",
        )
        btn_est.pack(side="left")
        self._register_i18n_widget(btn_est, "btn_t2_mu_est")

        self.add_tooltip(rb_auto, "tip_t2_auto_thk")
        self.add_tooltip(e_mu, "tip_t2_mu")
        self.add_tooltip(btn_est, "tip_t2_mu_est")
        self.add_tooltip(rb_fix, "tip_t2_fix_thk")
        self.add_tooltip(e_fix, "tip_t2_fix_thk_val")
        self.add_tooltip(lbl_mu, "tip_t2_mu_label")
        self._style_card_tree(c2)
        
        # 3. Integration
        c3 = ttk.LabelFrame(top_frame, text=self.tr("lf_t2_integration"), style="Group.TLabelframe")
        c3.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=5, pady=4)
        self._register_i18n_widget(c3, "lf_t2_integration")
        self.add_hint(c3, "hint_t2_integration", wraplength=320)
        c3_grid = ttk.Frame(c3)
        c3_grid.pack(fill="x")

        cb_full = ttk.Checkbutton(c3_grid, text=self.tr("cb_t2_full_ring"), variable=self.t2_mode_full)
        cb_full.grid(row=0, column=0, sticky="w")
        self._register_i18n_widget(cb_full, "cb_t2_full_ring")
        f_sec = ttk.Frame(c3_grid)
        f_sec.grid(row=1, column=0, sticky="w")
        cb_sec = ttk.Checkbutton(f_sec, text=self.tr("cb_t2_sector"), variable=self.t2_mode_sector)
        cb_sec.pack(side="left")
        self._register_i18n_widget(cb_sec, "cb_t2_sector")
        ttk.Label(f_sec, text=" [").pack(side="left")
        e_sec_min = ttk.Entry(f_sec, textvariable=self.t2_sec_min, width=4)
        e_sec_min.pack(side="left")
        ttk.Label(f_sec, text=",").pack(side="left")
        e_sec_max = ttk.Entry(f_sec, textvariable=self.t2_sec_max, width=4)
        e_sec_max.pack(side="left")
        ttk.Label(f_sec, text="] deg").pack(side="left")
        btn_sec_preview = ttk.Button(f_sec, text=self.tr("btn_t2_iq_preview"), command=self.preview_iq_window_t2)
        btn_sec_preview.pack(side="left", padx=(4, 0))
        self._register_i18n_widget(btn_sec_preview, "btn_t2_iq_preview")

        f_sec_multi = ttk.Frame(c3_grid)
        f_sec_multi.grid(row=2, column=0, sticky="w")
        lbl_msec = ttk.Label(f_sec_multi, text=self.tr("lbl_t2_multi_sector"))
        lbl_msec.grid(row=0, column=0, sticky="w")
        self._register_i18n_widget(lbl_msec, "lbl_t2_multi_sector")
        e_sec_multi = ttk.Entry(f_sec_multi, textvariable=self.t2_sector_ranges_text, width=26)
        e_sec_multi.grid(row=0, column=1, sticky="w", padx=(2, 0))
        lbl_sec_ex = ttk.Label(f_sec_multi, text=self.tr("lbl_t2_sector_example"))
        lbl_sec_ex.grid(row=0, column=2, sticky="w", padx=(4, 0))
        self._register_i18n_widget(lbl_sec_ex, "lbl_t2_sector_example")
        cb_sec_each = ttk.Checkbutton(f_sec_multi, text=self.tr("cb_t2_sec_save_each"), variable=self.t2_sector_save_each)
        cb_sec_each.grid(row=1, column=1, sticky="w", pady=(2, 0))
        self._register_i18n_widget(cb_sec_each, "cb_t2_sec_save_each")
        cb_sec_sum = ttk.Checkbutton(f_sec_multi, text=self.tr("cb_t2_sec_save_sum"), variable=self.t2_sector_save_combined)
        cb_sec_sum.grid(row=1, column=2, sticky="w", padx=(4, 0), pady=(2, 0))
        self._register_i18n_widget(cb_sec_sum, "cb_t2_sec_save_sum")

        f_tex = ttk.Frame(c3_grid)
        f_tex.grid(row=3, column=0, sticky="w")
        cb_tex = ttk.Checkbutton(f_tex, text=self.tr("cb_t2_texture"), variable=self.t2_mode_chi)
        cb_tex.pack(side="left")
        self._register_i18n_widget(cb_tex, "cb_t2_texture")
        ttk.Label(f_tex, text=" Q[").pack(side="left")
        e_qmin = ttk.Entry(f_tex, textvariable=self.t2_rad_qmin, width=4)
        e_qmin.pack(side="left")
        ttk.Label(f_tex, text=",").pack(side="left")
        e_qmax = ttk.Entry(f_tex, textvariable=self.t2_rad_qmax, width=4)
        e_qmax.pack(side="left")
        ttk.Label(f_tex, text="] A⁻¹").pack(side="left")
        btn_chi_preview = ttk.Button(f_tex, text=self.tr("btn_t2_chi_preview"), command=self.preview_ichi_window_t2)
        btn_chi_preview.pack(side="left", padx=(4, 0))
        self._register_i18n_widget(btn_chi_preview, "btn_t2_chi_preview")

        self.add_tooltip(cb_full, "tip_t2_full")
        self.add_tooltip(cb_sec, "tip_t2_sector")
        self.add_tooltip(e_sec_min, "tip_t2_sec_min")
        self.add_tooltip(e_sec_max, "tip_t2_sec_max")
        self.add_tooltip(btn_sec_preview, "tip_t2_sec_preview")
        self.add_tooltip(e_sec_multi, "tip_t2_sec_multi")
        self.add_tooltip(cb_sec_each, "tip_t2_sec_each")
        self.add_tooltip(cb_sec_sum, "tip_t2_sec_sum")
        self.add_tooltip(cb_tex, "tip_t2_texture")
        self.add_tooltip(e_qmin, "tip_t2_qmin")
        self.add_tooltip(e_qmax, "tip_t2_qmax")
        self.add_tooltip(btn_chi_preview, "tip_t2_chi_preview")
        self._style_card_tree(c3)

        # 4. 修正与执行策略
        adv_frame = ttk.Frame(p)
        adv_frame.pack(fill="x", padx=10, pady=(2, 4))
        adv_frame.columnconfigure(0, weight=1)

        c4 = ttk.LabelFrame(adv_frame, text=self.tr("lf_t2_correction"), style="Group.TLabelframe")
        c4.grid(row=0, column=0, sticky="ew", padx=5, pady=4)
        self._register_i18n_widget(c4, "lf_t2_correction")
        self.add_hint(c4, "hint_t2_correction", wraplength=480)

        c4_row1 = ttk.Frame(c4)
        c4_row1.pack(fill="x", pady=2)
        cb_solid = ttk.Checkbutton(c4_row1, text=self.tr("cb_t2_solid_angle"), variable=self.t2_apply_solid_angle)
        cb_solid.pack(side="left")
        self._register_i18n_widget(cb_solid, "cb_t2_solid_angle")
        lbl_err = ttk.Label(c4_row1, text=self.tr("lbl_t2_error_model"))
        lbl_err.pack(side="left", padx=(8, 2))
        self._register_i18n_widget(lbl_err, "lbl_t2_error_model")
        cb_err = ttk.Combobox(c4_row1, textvariable=self.t2_error_model, width=10, state="readonly")
        cb_err["values"] = ("azimuthal", "poisson", "none")
        cb_err.pack(side="left")
        cb_pol = ttk.Checkbutton(c4_row1, text="Polarization", variable=self.t2_polarization_enabled)
        cb_pol.pack(side="left", padx=(8, 2))
        ttk.Label(c4_row1, text="factor:").pack(side="left", padx=(2, 2))
        e_pol = ttk.Entry(c4_row1, textvariable=self.t2_polarization, width=6)
        e_pol.pack(side="left")

        self._pol_entries.append(e_pol)
        cb_pol.configure(command=self._sync_polarization_entries)
        self._sync_polarization_entries()

        row_mask = self.add_file_row(c4, "lbl_t2_mask", self.t2_mask_path, "*.tif *.tiff *.edf *.npy")
        row_flat = self.add_file_row(c4, "lbl_t2_flat", self.t2_flat_path, "*.tif *.tiff *.edf *.npy")

        self.add_tooltip(cb_solid, "tip_t2_solid_angle")
        self.add_tooltip(cb_err, "tip_t2_error_model")
        self.add_tooltip(cb_pol, "tip_t2_polarization")
        self.add_tooltip(e_pol, "tip_t2_polarization")
        self.add_tooltip(row_mask["entry"], "tip_t2_mask")
        self.add_tooltip(row_flat["entry"], "tip_t2_flat")
        self._style_card_tree(c4)

        c5 = ttk.LabelFrame(adv_frame, text=self.tr("lf_t2_execution"), style="Group.TLabelframe")
        c5.grid(row=1, column=0, sticky="ew", padx=5, pady=4)
        self._register_i18n_widget(c5, "lf_t2_execution")
        self.add_hint(c5, "hint_t2_execution", wraplength=480)

        row_ref = ttk.Frame(c5)
        row_ref.pack(fill="x")
        rb_ref_fixed = ttk.Radiobutton(row_ref, text=self.tr("rb_t2_ref_fixed"), variable=self.t2_ref_mode, value="fixed")
        rb_ref_fixed.pack(side="left")
        self._register_i18n_widget(rb_ref_fixed, "rb_t2_ref_fixed")
        rb_ref_auto = ttk.Radiobutton(row_ref, text=self.tr("rb_t2_ref_auto"), variable=self.t2_ref_mode, value="auto")
        rb_ref_auto.pack(side="left", padx=(8, 0))
        self._register_i18n_widget(rb_ref_auto, "rb_t2_ref_auto")

        row_lib = ttk.Frame(c5)
        row_lib.pack(fill="x", pady=2)
        btn_bg_lib = ttk.Button(row_lib, text=self.tr("btn_t2_bg_lib"), command=self.add_bg_library_files)
        btn_bg_lib.pack(side="left")
        self._register_i18n_widget(btn_bg_lib, "btn_t2_bg_lib")
        btn_dark_lib = ttk.Button(row_lib, text=self.tr("btn_t2_dark_lib"), command=self.add_dark_library_files)
        btn_dark_lib.pack(side="left", padx=(5, 0))
        self._register_i18n_widget(btn_dark_lib, "btn_t2_dark_lib")
        btn_bg_lib_folder = ttk.Button(
            row_lib,
            text=self.tr("btn_t2_bg_lib_folder"),
            command=self.add_bg_library_folder_recursive,
        )
        btn_bg_lib_folder.pack(side="left", padx=(5, 0))
        self._register_i18n_widget(btn_bg_lib_folder, "btn_t2_bg_lib_folder")
        btn_dark_lib_folder = ttk.Button(
            row_lib,
            text=self.tr("btn_t2_dark_lib_folder"),
            command=self.add_dark_library_folder_recursive,
        )
        btn_dark_lib_folder.pack(side="left", padx=(5, 0))
        self._register_i18n_widget(btn_dark_lib_folder, "btn_t2_dark_lib_folder")
        btn_clear_lib = ttk.Button(
            row_lib,
            text=self.tr("btn_t2_clear_lib"),
            command=self.clear_reference_libraries,
            style="Danger.TButton",
        )
        btn_clear_lib.pack(side="left", padx=(5, 0))
        self._register_i18n_widget(btn_clear_lib, "btn_t2_clear_lib")

        row_lib_info = ttk.Frame(c5)
        row_lib_info.pack(fill="x")
        ttk.Label(row_lib_info, textvariable=self.t2_bg_lib_info, style="Hint.TLabel").pack(side="left")
        ttk.Label(row_lib_info, textvariable=self.t2_dark_lib_info, style="Hint.TLabel").pack(side="left", padx=(10, 0))

        row_exec = ttk.Frame(c5)
        row_exec.pack(fill="x", pady=2)
        lbl_wk = ttk.Label(row_exec, text=self.tr("lbl_t2_workers"))
        lbl_wk.pack(side="left")
        self._register_i18n_widget(lbl_wk, "lbl_t2_workers")
        e_workers = ttk.Entry(row_exec, textvariable=self.t2_workers, width=4)
        e_workers.pack(side="left")
        cb_resume = ttk.Checkbutton(row_exec, text=self.tr("cb_t2_resume"), variable=self.t2_resume_enabled)
        cb_resume.pack(side="left", padx=(8, 0))
        cb_resume.configure(state="disabled")
        self._register_i18n_widget(cb_resume, "cb_t2_resume")
        cb_overwrite = ttk.Checkbutton(row_exec, text=self.tr("cb_t2_overwrite"), variable=self.t2_overwrite)
        cb_overwrite.pack(side="left", padx=(8, 0))
        self._register_i18n_widget(cb_overwrite, "cb_t2_overwrite")

        row_strict = ttk.Frame(c5)
        row_strict.pack(fill="x")
        cb_strict = ttk.Checkbutton(row_strict, text=self.tr("cb_t2_strict"), variable=self.t2_strict_instrument)
        cb_strict.pack(side="left")
        self._register_i18n_widget(cb_strict, "cb_t2_strict")
        lbl_tol = ttk.Label(row_strict, text=self.tr("lbl_t2_tolerance"))
        lbl_tol.pack(side="left", padx=(8, 2))
        self._register_i18n_widget(lbl_tol, "lbl_t2_tolerance")
        e_tol = ttk.Entry(row_strict, textvariable=self.t2_instr_tol_pct, width=5)
        e_tol.pack(side="left")

        self.add_tooltip(rb_ref_fixed, "tip_t2_ref_fixed")
        self.add_tooltip(rb_ref_auto, "tip_t2_ref_auto")
        self.add_tooltip(btn_bg_lib, "tip_t2_bg_lib")
        self.add_tooltip(btn_dark_lib, "tip_t2_dark_lib")
        self.add_tooltip(btn_bg_lib_folder, "tip_t2_bg_lib_folder")
        self.add_tooltip(btn_dark_lib_folder, "tip_t2_dark_lib_folder")
        self.add_tooltip(btn_clear_lib, "tip_t2_clear_lib")
        self.add_tooltip(e_workers, "tip_t2_workers")
        self.add_tooltip(cb_resume, "tip_t2_resume")
        self.add_tooltip(cb_overwrite, "tip_t2_overwrite")
        self.add_tooltip(cb_strict, "tip_t2_strict")
        self.add_tooltip(e_tol, "tip_t2_tolerance")

        # --- α-scaling and output format row ---
        row_alpha_fmt = ttk.Frame(c5)
        row_alpha_fmt.pack(fill="x", pady=(4, 0))
        cb_alpha = ttk.Checkbutton(row_alpha_fmt, text=self.tr("cb_t2_buffer_enable"), variable=self.t2_alpha_enabled)
        cb_alpha.pack(side="left")
        self._register_i18n_widget(cb_alpha, "cb_t2_buffer_enable")
        lbl_a2 = ttk.Label(row_alpha_fmt, text=self.tr("lbl_t2_alpha"))
        lbl_a2.pack(side="left", padx=(8, 2))
        self._register_i18n_widget(lbl_a2, "lbl_t2_alpha")
        ttk.Entry(row_alpha_fmt, textvariable=self.t2_alpha, width=6).pack(side="left")

        fluo2 = ttk.LabelFrame(c5, text=self.tr("lf_t2_fluo"), style="Group.TLabelframe")
        fluo2.pack(fill="x", pady=(4, 0))
        self._register_i18n_widget(fluo2, "lf_t2_fluo")
        cb_fluo2 = ttk.Checkbutton(
            fluo2, text=self.tr("cb_t2_fluo_enable"), variable=self.t2_fluo_enabled
        )
        cb_fluo2.pack(anchor="w")
        self._register_i18n_widget(cb_fluo2, "cb_t2_fluo_enable")
        row_fluo2_m = ttk.Frame(fluo2)
        row_fluo2_m.pack(fill="x")
        lbl_fluo2_m = ttk.Label(row_fluo2_m, text=self.tr("lbl_t2_fluo_method"))
        lbl_fluo2_m.pack(side="left", padx=(3, 2))
        self._register_i18n_widget(lbl_fluo2_m, "lbl_t2_fluo_method")
        cb_fluo2_method = ttk.Combobox(
            row_fluo2_m,
            textvariable=self.t2_fluo_method,
            values=["constant", "high_q_mean", "high_q_median", "measured"],
            width=16,
            state="readonly",
        )
        cb_fluo2_method.pack(side="left", padx=(0, 6))
        lbl_fluo2_f0 = ttk.Label(row_fluo2_m, text=self.tr("lbl_t2_fluo_f0"))
        lbl_fluo2_f0.pack(side="left", padx=(2, 2))
        self._register_i18n_widget(lbl_fluo2_f0, "lbl_t2_fluo_f0")
        e_fluo2_f0 = ttk.Entry(row_fluo2_m, textvariable=self.t2_fluo_f0, width=8)
        e_fluo2_f0.pack(side="left", padx=(0, 5))
        lbl_fluo2_f0u = ttk.Label(
            row_fluo2_m, text=self.tr("lbl_t2_fluo_f0_uncertainty")
        )
        lbl_fluo2_f0u.pack(side="left", padx=(2, 2))
        self._register_i18n_widget(lbl_fluo2_f0u, "lbl_t2_fluo_f0_uncertainty")
        e_fluo2_f0u = ttk.Entry(
            row_fluo2_m, textvariable=self.t2_fluo_f0_uncertainty, width=8
        )
        e_fluo2_f0u.pack(side="left", padx=(0, 3))

        row_fluo2_b = ttk.Frame(fluo2)
        row_fluo2_b.pack(fill="x")
        lbl_fluo2_b = ttk.Label(row_fluo2_b, text=self.tr("lbl_t2_fluo_beta"))
        lbl_fluo2_b.pack(side="left", padx=(3, 2))
        self._register_i18n_widget(lbl_fluo2_b, "lbl_t2_fluo_beta")
        e_fluo2_b = ttk.Entry(row_fluo2_b, textvariable=self.t2_fluo_beta, width=8)
        e_fluo2_b.pack(side="left", padx=(0, 8))
        lbl_fluo2_bu = ttk.Label(
            row_fluo2_b, text=self.tr("lbl_t2_fluo_beta_uncertainty")
        )
        lbl_fluo2_bu.pack(side="left", padx=(2, 2))
        self._register_i18n_widget(lbl_fluo2_bu, "lbl_t2_fluo_beta_uncertainty")
        e_fluo2_bu = ttk.Entry(
            row_fluo2_b, textvariable=self.t2_fluo_beta_uncertainty, width=8
        )
        e_fluo2_bu.pack(side="left", padx=(0, 3))

        row_fluo2_w = ttk.Frame(fluo2)
        row_fluo2_w.pack(fill="x")
        lbl_fluo2_qmin = ttk.Label(row_fluo2_w, text=self.tr("lbl_t2_fluo_qmin"))
        lbl_fluo2_qmin.pack(side="left", padx=(3, 2))
        self._register_i18n_widget(lbl_fluo2_qmin, "lbl_t2_fluo_qmin")
        e_fluo2_qmin = ttk.Entry(row_fluo2_w, textvariable=self.t2_fluo_qmin, width=8)
        e_fluo2_qmin.pack(side="left", padx=(0, 8))
        lbl_fluo2_qmax = ttk.Label(row_fluo2_w, text=self.tr("lbl_t2_fluo_qmax"))
        lbl_fluo2_qmax.pack(side="left", padx=(2, 2))
        self._register_i18n_widget(lbl_fluo2_qmax, "lbl_t2_fluo_qmax")
        e_fluo2_qmax = ttk.Entry(row_fluo2_w, textvariable=self.t2_fluo_qmax, width=8)
        e_fluo2_qmax.pack(side="left", padx=(0, 3))
        self.add_tooltip(cb_fluo2_method, "tip_t2_fluo_method")
        self.add_tooltip(e_fluo2_f0, "tip_t2_fluo_f0")
        self.add_tooltip(e_fluo2_f0u, "tip_t2_fluo_f0_uncertainty")
        self.add_tooltip(e_fluo2_b, "tip_t2_fluo_beta")
        self.add_tooltip(e_fluo2_bu, "tip_t2_fluo_beta_uncertainty")
        self.add_tooltip(e_fluo2_qmin, "tip_t2_fluo_qmin")
        self.add_tooltip(e_fluo2_qmax, "tip_t2_fluo_qmax")
        row_fluo2_file = self.add_file_row(
            fluo2, "lbl_t2_fluo_file", self.t2_fluo_path, EXTERNAL_1D_FILE_PATTERN
        )
        self.add_tooltip(row_fluo2_file["entry"], "tip_t2_fluo_file")
        ttk.Label(fluo2, textvariable=self.t2_fluo_status, style="Hint.TLabel").pack(anchor="w")

        row_fmt2 = ttk.Frame(c5)
        row_fmt2.pack(fill="x", pady=(2, 0))
        lbl_ofmt2 = ttk.Label(row_fmt2, text=self.tr("lbl_output_format"))
        lbl_ofmt2.pack(side="left")
        self._register_i18n_widget(lbl_ofmt2, "lbl_output_format")
        self.t2_fmt_combo = ttk.Combobox(
            row_fmt2,
            width=18,
            state="readonly",
        )
        self.t2_fmt_combo.pack(side="left", padx=5)
        self._configure_output_format_combo(self.t2_fmt_combo, self.t2_output_format)
        self.add_tooltip(self.t2_fmt_combo, "tip_output_format")

        row_cal2d = ttk.Frame(c5)
        row_cal2d.pack(fill="x", pady=(2, 0))
        cb_cal2d = ttk.Checkbutton(
            row_cal2d,
            text=self.tr("cb_t2_export_cal2d"),
            variable=self.t2_export_cal2d,
        )
        cb_cal2d.pack(side="left")
        self._register_i18n_widget(cb_cal2d, "cb_t2_export_cal2d")
        lbl_cal2d_dtype = ttk.Label(row_cal2d, text=self.tr("lbl_t2_cal2d_dtype"))
        lbl_cal2d_dtype.pack(side="left", padx=(8, 2))
        self._register_i18n_widget(lbl_cal2d_dtype, "lbl_t2_cal2d_dtype")
        cb_cal2d_dtype = ttk.Combobox(
            row_cal2d,
            textvariable=self.t2_cal2d_dtype,
            values=["float32", "float64"],
            width=8,
            state="readonly",
        )
        cb_cal2d_dtype.current(0)
        cb_cal2d_dtype.pack(side="left")
        cb_cal2d_flat = ttk.Checkbutton(
            row_cal2d,
            text=self.tr("cb_t2_cal2d_flat"),
            variable=self.t2_cal2d_apply_flat,
        )
        cb_cal2d_flat.pack(side="left", padx=(8, 0))
        self._register_i18n_widget(cb_cal2d_flat, "cb_t2_cal2d_flat")
        self.add_tooltip(cb_cal2d, "tip_t2_export_cal2d")
        self.add_tooltip(lbl_cal2d_dtype, "tip_t2_cal2d_dtype")
        self.add_tooltip(cb_cal2d_dtype, "tip_t2_cal2d_dtype")
        self.add_tooltip(cb_cal2d_flat, "tip_t2_cal2d_flat")
        self._style_card_tree(c5)

        # --- List ---
        mid_frame = ttk.LabelFrame(p, text=self.tr("t2_mid_title"), style="Group.TLabelframe")
        self._register_i18n_widget(mid_frame, "t2_mid_title")
        mid_frame.pack(fill="both", expand=True, padx=10, pady=4)
        self.add_hint(mid_frame, "hint_t2_queue")

        tb = ttk.Frame(mid_frame)
        tb.pack(fill="x", pady=(2, 4))
        btn_add = ttk.Button(tb, text=self.tr("t2_add_btn"), command=self.add_batch_files, style="Secondary.TButton")
        self._register_i18n_widget(btn_add, "t2_add_btn")
        btn_add.pack(side="left")
        btn_add_folder = ttk.Button(tb, text=self.tr("t2_add_folder_btn"), command=self.add_batch_folder_recursive, style="Secondary.TButton")
        self._register_i18n_widget(btn_add_folder, "t2_add_folder_btn")
        btn_add_folder.pack(side="left", padx=(6, 0))
        btn_group = ttk.Button(tb, text=self.tr("t2_group_btn"), command=self.detect_batch_groups, style="Secondary.TButton")
        self._register_i18n_widget(btn_group, "t2_group_btn")
        btn_group.pack(side="left", padx=(6, 0))
        self.add_tooltip(btn_group, "tip_t2_group")
        btn_clear = ttk.Button(
            tb,
            text=self.tr("t2_clear_btn"),
            command=self.clear_batch_files,
            style="Danger.TButton",
        )
        self._register_i18n_widget(btn_clear, "t2_clear_btn")
        btn_clear.pack(side="left", padx=(6, 0))

        btn_check = ttk.Button(tb, text=self.tr("t2_check_btn"), command=self.dry_run, style="Accent.TButton")
        self._register_i18n_widget(btn_check, "t2_check_btn")
        btn_check.pack(side="right", padx=(6, 0))
        self.add_tooltip(btn_add, "tip_t2_add")
        self.add_tooltip(btn_add_folder, "tip_t2_add_folder")
        self.add_tooltip(btn_clear, "tip_t2_clear")
        self.add_tooltip(btn_check, "tip_t2_check")

        self.t2_queue_info = tk.StringVar(value=self._fmt_queue_info(0, 0))
        lbl_queue = ttk.Label(mid_frame, textvariable=self.t2_queue_info, style="SurfaceHint.TLabel")
        lbl_queue.pack(anchor="w", padx=4, pady=(2, 0))

        self.lb_batch = self._make_queue_listbox(mid_frame, height=4)
        self.add_tooltip(self.lb_batch, "tip_t2_listbox")
        self._style_card_tree(mid_frame)
        mid_frame.pack_configure(before=top_frame)

        # --- Action ---
        bot_frame = ttk.LabelFrame(p, text=self.tr("lbl_t2_outdir"), style="Group.TLabelframe")
        self._register_i18n_widget(bot_frame, "lbl_t2_outdir")
        bot_frame.pack(fill="x", padx=10, pady=(4, 10))
        btn_run = self.t2_run_button
        row_out_dir = self.add_dir_row(bot_frame, "lbl_t2_outdir", self.t2_output_root, compact=True)
        self.add_tooltip(btn_run, "tip_t2_run")
        self.add_tooltip(self.prog_bar, "tip_t2_progress")
        self.add_tooltip(row_out_dir["entry"], "tip_t2_outdir")

        self.t2_out_hint_var = tk.StringVar(value=f"{self.tr('out_auto_prefix')}: processed_robust_1d_full")
        lbl_out = ttk.Label(bot_frame, textvariable=self.t2_out_hint_var, style="SurfaceHint.TLabel")
        lbl_out.pack(anchor="w", padx=2, pady=(2, 0))
        self.add_tooltip(lbl_out, "tip_t2_out_label")
        self._style_card_tree(bot_frame)

        self.t2_fixed_thk.trace_add("write", self._refresh_step_indicators)

        self.t2_mode_full.trace_add("write", lambda *_: self.refresh_queue_status())
        self.t2_mode_sector.trace_add("write", lambda *_: self.refresh_queue_status())
        self.t2_mode_chi.trace_add("write", lambda *_: self.refresh_queue_status())
        self.t2_export_cal2d.trace_add("write", lambda *_: self.refresh_queue_status())
        self.t2_sector_ranges_text.trace_add("write", lambda *_: self.refresh_queue_status())
        self.t2_sector_save_each.trace_add("write", lambda *_: self.refresh_queue_status())
        self.t2_sector_save_combined.trace_add("write", lambda *_: self.refresh_queue_status())
        self.t2_output_root.trace_add("write", lambda *_: self.refresh_queue_status())
        self._responsive_cards(top_frame, [(c1, 0, 0, 1), (c2, 0, 1, 1), (c3, 1, 0, 2)])
        self._bind_preflight_invalidation(
            "t2",
            [
                *self.global_vars.values(),
                self.t2_calc_mode,
                self.t2_fixed_thk,
                self.t2_ref_mode,
                self.t2_error_model,
                self.t2_resume_enabled,
                self.t2_overwrite,
                self.t2_workers,
                self.t2_strict_instrument,
                self.t2_instr_tol_pct,
                self.t2_alpha,
                self.t2_alpha_enabled,
                self.t2_fluo_enabled,
                self.t2_fluo_method,
                self.t2_fluo_f0,
                self.t2_fluo_f0_uncertainty,
                self.t2_fluo_beta,
                self.t2_fluo_beta_uncertainty,
                self.t2_fluo_qmin,
                self.t2_fluo_qmax,
                self.t2_fluo_path,
                self.t2_output_format,
                self.t2_export_cal2d,
                self.t2_cal2d_dtype,
                self.t2_cal2d_apply_flat,
                self.t2_mode_full,
                self.t2_mode_sector,
                self.t2_mode_chi,
                self.t2_sec_min,
                self.t2_sec_max,
                self.t2_sector_ranges_text,
                self.t2_sector_save_each,
                self.t2_sector_save_combined,
                self.t2_rad_qmin,
                self.t2_rad_qmax,
            ],
        )
        self.refresh_queue_status()

    # =========================================================================
    # TAB 3: External 1D -> Absolute Intensity
    # =========================================================================
    def init_tab3_external_1d(self):
        self._create_workflow_dock(self.tab3, "t3", self.dry_run_external_1d,
                                   self.run_external_1d_batch)
        p = self._make_scrollable_frame(self.tab3)

        self.t3_files = []
        self.t3_pipeline_mode = tk.StringVar(value="scaled")
        self.t3_corr_mode = tk.StringVar(value="k_over_d")
        self.t3_fixed_thk = tk.DoubleVar(value=0.0)
        self.t3_x_mode = tk.StringVar(value="auto")
        self.t3_wavelength_a = tk.StringVar(value="")
        self.t3_meta_csv_path = tk.StringVar()
        self.t3_bg1d_path = tk.StringVar()
        self.t3_dark1d_path = tk.StringVar()
        self.t3_output_root = tk.StringVar(value="")
        self.t3_use_meta_thk = tk.BooleanVar(value=True)
        # Blank values are intentional: raw reduction parameters must come from
        # per-file metadata/header or an explicit operator entry.
        self.t3_sample_exp = tk.StringVar(value="")
        self.t3_sample_i0 = tk.StringVar(value="")
        self.t3_sample_t = tk.StringVar(value="")
        self.t3_bg_exp = tk.StringVar(value="")
        self.t3_bg_i0 = tk.StringVar(value="")
        self.t3_bg_t = tk.StringVar(value="")
        self.t3_sync_bg_from_global = tk.BooleanVar(value=False)
        self.t3_resume_enabled = tk.BooleanVar(value=DEFAULT_LEGACY_RESUME_ENABLED)
        self.t3_overwrite = tk.BooleanVar(value=False)
        self.t3_queue_info = tk.StringVar(value=self._fmt_queue_info(0, 0))
        self.t3_out_hint = tk.StringVar(value=f"{self.tr('out_auto_prefix')}: processed_external_1d_abs")
        self.t3_output_format = tk.StringVar(value="tsv")

        f_guide = ttk.LabelFrame(p, text=self.tr("t3_guide_title"), style="Group.TLabelframe")
        self._register_i18n_widget(f_guide, "t3_guide_title")
        f_guide.pack(fill="x", padx=10, pady=(8, 4))
        t3_step_row = ttk.Frame(f_guide, style="Surface.TFrame")
        t3_step_row.pack(fill="x", pady=(0, 4))
        t3_badges = []
        for idx, step_key in enumerate(("t3_step1", "t3_step2", "t3_step3", "t3_step4")):
            if idx > 0:
                ttk.Label(t3_step_row, text="→", style="SurfaceHint.TLabel").pack(side="left", padx=4)
            badge = self._make_badge(t3_step_row, text=self.tr(step_key), variant="neutral")
            badge.pack(side="left")
            t3_badges.append(badge)
        self._step_badges["t3"] = tuple(t3_badges)
        guide = self.tr("t3_guide_text")
        lbl_guide = ttk.Label(f_guide, text=guide, justify="left", style="SurfaceHint.TLabel")
        self._register_i18n_widget(lbl_guide, "t3_guide_text")
        lbl_guide.pack(fill="x", padx=2, pady=(1, 0))
        self._wrap_label(lbl_guide)
        self.add_tooltip(lbl_guide, "tip_t3_guide")
        self._style_card_tree(f_guide)

        top = ttk.Frame(p)
        top.pack(fill="x", padx=10, pady=4)
        top.columnconfigure(0, weight=1, uniform="t3_top")
        top.columnconfigure(1, weight=1, uniform="t3_top")

        c1 = ttk.LabelFrame(top, text=self.tr("lf_t3_global"), style="Group.TLabelframe")
        c1.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self._register_i18n_widget(c1, "lf_t3_global")
        self.add_hint(c1, "hint_t3_global", wraplength=380)

        c1_grid = ttk.Frame(c1)
        c1_grid.pack(fill="x", pady=(2, 0))
        lbl_k3 = ttk.Label(c1_grid, text=self.tr("lbl_t3_k_factor"), style="Bold.TLabel")
        lbl_k3.grid(row=0, column=0, sticky="e", padx=(0, 6), pady=3)
        self._register_i18n_widget(lbl_k3, "lbl_t3_k_factor")
        e_k = ttk.Entry(
            c1_grid,
            textvariable=self.global_vars["k_factor"],
            width=12,
            font=(self._get_ui_font()[0], 11, "bold"),
            state="readonly",
        )
        e_k.grid(row=0, column=1, padx=0, pady=3, sticky="w")
        self.t3_k_entry = e_k
        try:
            e_k.configure(foreground=self._ui_colors["accent"])
        except Exception:
            pass
        lbl_pl = ttk.Label(c1_grid, text=self.tr("lbl_t3_pipeline"))
        lbl_pl.grid(row=1, column=0, sticky="e", padx=(0, 6), pady=2)
        self._register_i18n_widget(lbl_pl, "lbl_t3_pipeline")
        rb_scaled = ttk.Radiobutton(
            c1_grid, text=self.tr("rb_t3_scaled"), variable=self.t3_pipeline_mode, value="scaled"
        )
        rb_scaled.grid(row=1, column=1, sticky="w")
        self._register_i18n_widget(rb_scaled, "rb_t3_scaled")
        rb_raw = ttk.Radiobutton(
            c1_grid, text=self.tr("rb_t3_raw"), variable=self.t3_pipeline_mode, value="raw"
        )
        rb_raw.grid(row=2, column=1, sticky="w")
        self._register_i18n_widget(rb_raw, "rb_t3_raw")
        rb_raw.configure(state="disabled")

        rb_kd = ttk.Radiobutton(
            c1_grid,
            text=self.tr("rb_t3_kd_formula"),
            variable=self.t3_corr_mode,
            value="k_over_d",
        )
        rb_kd.grid(row=3, column=0, columnspan=2, sticky="w", pady=(5, 2))
        self._register_i18n_widget(rb_kd, "rb_t3_kd_formula")
        lbl_thk = ttk.Label(c1_grid, text=self.tr("lbl_t3_thk"))
        lbl_thk.grid(row=4, column=0, sticky="e", padx=(0, 6), pady=2)
        self._register_i18n_widget(lbl_thk, "lbl_t3_thk")
        e_thk = ttk.Entry(c1_grid, textvariable=self.t3_fixed_thk, width=9)
        e_thk.grid(row=4, column=1, pady=2, sticky="w")

        rb_k = ttk.Radiobutton(
            c1_grid,
            text=self.tr("rb_t3_k_formula"),
            variable=self.t3_corr_mode,
            value="k_only",
        )
        rb_k.grid(row=5, column=0, columnspan=2, sticky="w", pady=(5, 2))
        self._register_i18n_widget(rb_k, "rb_t3_k_formula")

        lbl_xt = ttk.Label(c1_grid, text=self.tr("lbl_t3_x_type"))
        lbl_xt.grid(row=6, column=0, sticky="e", padx=(0, 6), pady=2)
        self._register_i18n_widget(lbl_xt, "lbl_t3_x_type")
        cb_x = ttk.Combobox(c1_grid, textvariable=self.t3_x_mode, width=13, state="readonly")
        cb_x["values"] = ("auto", "q_A^-1", "two_theta_deg", "chi_deg")
        cb_x.grid(row=6, column=1, pady=2, sticky="w")
        ttk.Label(c1_grid, text="2θ wavelength (Å):").grid(row=7, column=0, sticky="e", padx=(0, 6), pady=2)
        ttk.Entry(c1_grid, textvariable=self.t3_wavelength_a, width=13).grid(
            row=7, column=1, pady=2, sticky="w"
        )
        lbl_i0_3 = ttk.Label(c1_grid, text=self.tr("lbl_t3_i0_semantic"), style="Hint.TLabel")
        lbl_i0_3.grid(row=8, column=0, sticky="e", padx=(0, 6), pady=2)
        self._register_i18n_widget(lbl_i0_3, "lbl_t3_i0_semantic")
        lbl_i0_3_val = ttk.Label(
            c1_grid, textvariable=self.global_vars["monitor_mode"], style="Hint.TLabel"
        )
        lbl_i0_3_val.grid(row=8, column=1, sticky="w")
        self.add_tooltip(lbl_i0_3_val, "tip_t3_i0_semantic")

        self.add_tooltip(e_k, "tip_t3_k")
        self.add_tooltip(rb_scaled, "tip_t3_scaled")
        self.add_tooltip(rb_raw, "tip_t3_raw")
        self.add_tooltip(rb_kd, "tip_t3_kd")
        self.add_tooltip(e_thk, "tip_t3_thk")
        self.add_tooltip(rb_k, "tip_t3_k_only")
        self.add_tooltip(cb_x, "tip_t3_x_mode")
        self._style_card_tree(c1)

        c2 = ttk.LabelFrame(top, text=self.tr("lf_t3_execution"), style="Group.TLabelframe")
        c2.grid(row=0, column=1, sticky="nsew", padx=4, pady=4)
        self._register_i18n_widget(c2, "lf_t3_execution")
        self.add_hint(c2, "hint_t3_execution", wraplength=320)
        row_exec = ttk.Frame(c2)
        row_exec.pack(fill="x")
        cb_resume = ttk.Checkbutton(c2, text=self.tr("cb_t3_resume"), variable=self.t3_resume_enabled)
        cb_resume.pack(anchor="w", pady=(2, 1))
        cb_resume.configure(state="disabled")
        self._register_i18n_widget(cb_resume, "cb_t3_resume")
        cb_overwrite = ttk.Checkbutton(c2, text=self.tr("cb_t3_overwrite"), variable=self.t3_overwrite)
        cb_overwrite.pack(anchor="w", pady=(1, 4))
        self._register_i18n_widget(cb_overwrite, "cb_t3_overwrite")
        lbl_fmt = ttk.Label(
            row_exec,
            text=self.tr("lbl_t3_formats"),
            style="Hint.TLabel",
            wraplength=440,
            justify="left",
        )
        lbl_fmt.pack(fill="x", anchor="w", pady=(0, 2))
        self._wrap_label(lbl_fmt)
        self._register_i18n_widget(lbl_fmt, "lbl_t3_formats")
        fmt_row = ttk.Frame(c2)
        fmt_row.pack(fill="x", pady=(6, 2))
        lbl_ofmt = ttk.Label(fmt_row, text=self.tr("lbl_output_format"), anchor="e")
        lbl_ofmt.pack(side="left")
        self._register_i18n_widget(lbl_ofmt, "lbl_output_format")
        self.t3_fmt_combo = ttk.Combobox(fmt_row, width=18, state="readonly")
        self.t3_fmt_combo.pack(side="left", padx=6)
        self._configure_output_format_combo(self.t3_fmt_combo, self.t3_output_format)
        self.add_tooltip(self.t3_fmt_combo, "tip_output_format")
        self.add_tooltip(cb_resume, "tip_t3_resume")
        self.add_tooltip(cb_overwrite, "tip_t3_overwrite")
        self._style_card_tree(c2)

        c3 = ttk.LabelFrame(top, text=self.tr("lf_t3_raw_params"), style="Group.TLabelframe")
        c3.grid(row=1, column=0, sticky="nsew", padx=5, pady=4)
        self._register_i18n_widget(c3, "lf_t3_raw_params")
        self.add_hint(c3, "hint_t3_raw", wraplength=420)

        row_meta = self.add_file_row(c3, "lbl_t3_meta_csv", self.t3_meta_csv_path, "*.csv")
        row_bg = self.add_file_row(c3, "lbl_t3_bg1d_file", self.t3_bg1d_path, EXTERNAL_1D_FILE_PATTERN)
        row_dark = self.add_file_row(c3, "lbl_t3_dark1d_file", self.t3_dark1d_path, EXTERNAL_1D_FILE_PATTERN)

        row_meta_ops = ttk.Frame(c3)
        row_meta_ops.pack(fill="x", pady=(1, 1))
        btn_meta_from_batch = ttk.Button(
            row_meta_ops,
            text=self.tr("btn_t3_meta_from_batch"),
            command=self.t3_make_meta_from_batch_report,
        )
        btn_meta_from_batch.pack(side="left", padx=(3, 0))
        self._register_i18n_widget(btn_meta_from_batch, "btn_t3_meta_from_batch")

        self.add_tooltip(row_meta["entry"], "tip_t3_meta")
        self.add_tooltip(row_bg["entry"], "tip_t3_bg1d")
        self.add_tooltip(row_dark["entry"], "tip_t3_dark1d")
        self.add_tooltip(btn_meta_from_batch, "tip_t3_meta_from_batch")

        cb_meta_thk = ttk.Checkbutton(c3, text=self.tr("cb_t3_meta_thk"), variable=self.t3_use_meta_thk)
        cb_meta_thk.pack(anchor="w", padx=3, pady=(2, 1))
        self._register_i18n_widget(cb_meta_thk, "cb_t3_meta_thk")
        self.add_tooltip(cb_meta_thk, "tip_t3_meta_thk")
        cb_sync_bg = ttk.Checkbutton(
            c3,
            text=self.tr("cb_t3_sync_bg"),
            variable=self.t3_sync_bg_from_global,
            command=self.on_t3_sync_bg_toggle,
        )
        cb_sync_bg.pack(anchor="w", padx=3, pady=(0, 1))
        self._register_i18n_widget(cb_sync_bg, "cb_t3_sync_bg")
        self.add_tooltip(cb_sync_bg, "tip_t3_sync_bg")

        f_sample = ttk.Frame(c3)
        f_sample.pack(fill="x", pady=(2, 1))
        lbl_sp = ttk.Label(f_sample, text=self.tr("lbl_t3_sample_params"), style="Hint.TLabel")
        lbl_sp.grid(row=0, column=0, columnspan=6, sticky="w")
        self._register_i18n_widget(lbl_sp, "lbl_t3_sample_params")
        ttk.Label(f_sample, text="exp").grid(row=1, column=0, sticky="e")
        ttk.Entry(f_sample, textvariable=self.t3_sample_exp, width=7).grid(row=1, column=1, padx=2)
        ttk.Label(f_sample, text="i0").grid(row=1, column=2, sticky="e")
        ttk.Entry(f_sample, textvariable=self.t3_sample_i0, width=7).grid(row=1, column=3, padx=2)
        ttk.Label(f_sample, text="T").grid(row=1, column=4, sticky="e")
        ttk.Entry(f_sample, textvariable=self.t3_sample_t, width=7).grid(row=1, column=5, padx=2)

        f_bg = ttk.Frame(c3)
        f_bg.pack(fill="x", pady=(2, 1))
        lbl_bp = ttk.Label(f_bg, text=self.tr("lbl_t3_bg_params"), style="Hint.TLabel")
        lbl_bp.grid(row=0, column=0, columnspan=6, sticky="w")
        self._register_i18n_widget(lbl_bp, "lbl_t3_bg_params")
        ttk.Label(f_bg, text="exp").grid(row=1, column=0, sticky="e")
        self.t3_bg_entry_exp = ttk.Entry(f_bg, textvariable=self.t3_bg_exp, width=7)
        self.t3_bg_entry_exp.grid(row=1, column=1, padx=2)
        ttk.Label(f_bg, text="i0").grid(row=1, column=2, sticky="e")
        self.t3_bg_entry_i0 = ttk.Entry(f_bg, textvariable=self.t3_bg_i0, width=7)
        self.t3_bg_entry_i0.grid(row=1, column=3, padx=2)
        ttk.Label(f_bg, text="T").grid(row=1, column=4, sticky="e")
        self.t3_bg_entry_t = ttk.Entry(f_bg, textvariable=self.t3_bg_t, width=7)
        self.t3_bg_entry_t.grid(row=1, column=5, padx=2)

        # ---- Buffer/Solvent subtraction panel ----
        self.t3_buffer_enabled = tk.BooleanVar(value=False)
        self.t3_buffer_path = tk.StringVar()
        self.t3_alpha = tk.DoubleVar(value=1.0)
        self.t3_alpha_uncertainty = tk.StringVar(value="")
        self.t3_buffer_status = tk.StringVar(value=self.tr("lbl_t3_buffer_status"))

        buf_frame = ttk.LabelFrame(top, text=self.tr("lf_t3_buffer"), style="Group.TLabelframe")
        buf_frame.grid(row=1, column=1, sticky="nsew", padx=5, pady=4)
        self._register_i18n_widget(buf_frame, "lf_t3_buffer")
        cb_buf = ttk.Checkbutton(buf_frame, text=self.tr("cb_t3_buffer_enable"), variable=self.t3_buffer_enabled)
        cb_buf.pack(anchor="w", padx=3, pady=2)
        self._register_i18n_widget(cb_buf, "cb_t3_buffer_enable")
        self.add_file_row(buf_frame, "lbl_t3_buffer_file", self.t3_buffer_path, EXTERNAL_1D_FILE_PATTERN)
        row_alpha = ttk.Frame(buf_frame)
        row_alpha.pack(fill="x", pady=1)
        lbl_alpha = ttk.Label(row_alpha, text=self.tr("lbl_t3_alpha"), anchor="e")
        lbl_alpha.pack(side="left")
        self._register_i18n_widget(lbl_alpha, "lbl_t3_alpha")
        ttk.Entry(row_alpha, textvariable=self.t3_alpha, width=8).pack(side="left", padx=5)
        lbl_alpha_unc = ttk.Label(
            row_alpha,
            text=self.tr("lbl_t3_alpha_uncertainty"),
            anchor="e",
        )
        lbl_alpha_unc.pack(side="left", padx=(8, 0))
        self._register_i18n_widget(lbl_alpha_unc, "lbl_t3_alpha_uncertainty")
        ttk.Entry(
            row_alpha,
            textvariable=self.t3_alpha_uncertainty,
            width=8,
        ).pack(side="left", padx=5)
        self.add_hint(buf_frame, "hint_t3_alpha_uncertainty", wraplength=360)
        ttk.Label(buf_frame, textvariable=self.t3_buffer_status, style="Hint.TLabel").pack(anchor="w", padx=3)

        self.t3_fluo_enabled = tk.BooleanVar(value=False)
        self.t3_fluo_method = tk.StringVar(value="constant")
        self.t3_fluo_f0 = tk.StringVar(value="")
        self.t3_fluo_f0_uncertainty = tk.StringVar(value="")
        self.t3_fluo_beta = tk.DoubleVar(value=1.0)
        self.t3_fluo_beta_uncertainty = tk.StringVar(value="")
        self.t3_fluo_qmin = tk.StringVar(value="")
        self.t3_fluo_qmax = tk.StringVar(value="")
        self.t3_fluo_path = tk.StringVar()
        self.t3_fluo_status = tk.StringVar(value=self.tr("lbl_t3_fluo_status"))

        fluo_frame = ttk.LabelFrame(top, text=self.tr("lf_t3_fluo"), style="Group.TLabelframe")
        fluo_frame.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=5, pady=4)
        self._register_i18n_widget(fluo_frame, "lf_t3_fluo")
        cb_fluo = ttk.Checkbutton(
            fluo_frame, text=self.tr("cb_t3_fluo_enable"), variable=self.t3_fluo_enabled
        )
        cb_fluo.pack(anchor="w", padx=3, pady=2)
        self._register_i18n_widget(cb_fluo, "cb_t3_fluo_enable")
        row_fluo_m = ttk.Frame(fluo_frame)
        row_fluo_m.pack(fill="x", pady=1)
        lbl_fluo_m = ttk.Label(row_fluo_m, text=self.tr("lbl_t3_fluo_method"))
        lbl_fluo_m.pack(side="left")
        self._register_i18n_widget(lbl_fluo_m, "lbl_t3_fluo_method")
        self.t3_fluo_method_combo = ttk.Combobox(
            row_fluo_m,
            textvariable=self.t3_fluo_method,
            values=["constant", "high_q_mean", "high_q_median", "measured"],
            width=16,
            state="readonly",
        )
        self.t3_fluo_method_combo.pack(side="left", padx=5)
        self.add_tooltip(self.t3_fluo_method_combo, "tip_t2_fluo_method")
        lbl_fluo_f0 = ttk.Label(row_fluo_m, text=self.tr("lbl_t3_fluo_f0"))
        lbl_fluo_f0.pack(side="left", padx=(8, 0))
        self._register_i18n_widget(lbl_fluo_f0, "lbl_t3_fluo_f0")
        e_fluo_f0 = ttk.Entry(row_fluo_m, textvariable=self.t3_fluo_f0, width=8)
        e_fluo_f0.pack(side="left", padx=5)
        self.add_tooltip(e_fluo_f0, "tip_t2_fluo_f0")
        lbl_fluo_f0u = ttk.Label(row_fluo_m, text=self.tr("lbl_t3_fluo_f0_uncertainty"))
        lbl_fluo_f0u.pack(side="left")
        self._register_i18n_widget(lbl_fluo_f0u, "lbl_t3_fluo_f0_uncertainty")
        e_fluo_f0u = ttk.Entry(
            row_fluo_m, textvariable=self.t3_fluo_f0_uncertainty, width=8
        )
        e_fluo_f0u.pack(side="left", padx=5)
        self.add_tooltip(e_fluo_f0u, "tip_t2_fluo_f0_uncertainty")
        row_fluo_b = ttk.Frame(fluo_frame)
        row_fluo_b.pack(fill="x", pady=1)
        lbl_fluo_b = ttk.Label(row_fluo_b, text=self.tr("lbl_t3_fluo_beta"))
        lbl_fluo_b.pack(side="left")
        self._register_i18n_widget(lbl_fluo_b, "lbl_t3_fluo_beta")
        e_fluo_b = ttk.Entry(row_fluo_b, textvariable=self.t3_fluo_beta, width=8)
        e_fluo_b.pack(side="left", padx=5)
        self.add_tooltip(e_fluo_b, "tip_t2_fluo_beta")
        lbl_fluo_bu = ttk.Label(
            row_fluo_b, text=self.tr("lbl_t3_fluo_beta_uncertainty")
        )
        lbl_fluo_bu.pack(side="left", padx=(4, 0))
        self._register_i18n_widget(lbl_fluo_bu, "lbl_t3_fluo_beta_uncertainty")
        e_fluo_bu = ttk.Entry(
            row_fluo_b, textvariable=self.t3_fluo_beta_uncertainty, width=8
        )
        e_fluo_bu.pack(side="left", padx=5)
        self.add_tooltip(e_fluo_bu, "tip_t3_fluo_beta_uncertainty")

        row_fluo_w = ttk.Frame(fluo_frame)
        row_fluo_w.pack(fill="x", pady=1)
        lbl_fluo_w = ttk.Label(row_fluo_w, text=self.tr("lbl_t3_fluo_window"))
        lbl_fluo_w.pack(side="left")
        self._register_i18n_widget(lbl_fluo_w, "lbl_t3_fluo_window")
        lbl_fluo_qmin = ttk.Label(row_fluo_w, text=self.tr("lbl_t3_fluo_qmin"))
        lbl_fluo_qmin.pack(side="left", padx=(4, 2))
        self._register_i18n_widget(lbl_fluo_qmin, "lbl_t3_fluo_qmin")
        e_fluo_qmin = ttk.Entry(row_fluo_w, textvariable=self.t3_fluo_qmin, width=8)
        e_fluo_qmin.pack(side="left", padx=(0, 6))
        self.add_tooltip(e_fluo_qmin, "tip_t3_fluo_qmin")
        lbl_fluo_qmax = ttk.Label(row_fluo_w, text=self.tr("lbl_t3_fluo_qmax"))
        lbl_fluo_qmax.pack(side="left", padx=(2, 2))
        self._register_i18n_widget(lbl_fluo_qmax, "lbl_t3_fluo_qmax")
        e_fluo_qmax = ttk.Entry(row_fluo_w, textvariable=self.t3_fluo_qmax, width=8)
        e_fluo_qmax.pack(side="left")
        self.add_tooltip(e_fluo_qmax, "tip_t3_fluo_qmax")
        row_fluo_file = self.add_file_row(
            fluo_frame, "lbl_t3_fluo_file", self.t3_fluo_path, EXTERNAL_1D_FILE_PATTERN
        )
        self.add_tooltip(row_fluo_file["entry"], "tip_t2_fluo_file")
        self.add_hint(fluo_frame, "hint_t3_fluo", wraplength=720)
        ttk.Label(fluo_frame, textvariable=self.t3_fluo_status, style="Hint.TLabel").pack(
            anchor="w", padx=3
        )

        self._style_card_tree(c3)
        self._style_card_tree(buf_frame)
        self._style_card_tree(fluo_frame)

        mid = ttk.LabelFrame(p, text=self.tr("t3_mid_title"), style="Group.TLabelframe")
        self._register_i18n_widget(mid, "t3_mid_title")
        mid.pack(fill="both", expand=True, padx=10, pady=4)
        self.add_hint(mid, "hint_t3_queue")

        tb = ttk.Frame(mid)
        tb.pack(fill="x", pady=(2, 4))
        btn_add = ttk.Button(tb, text=self.tr("t3_add_btn"), command=self.add_external_1d_files, style="Secondary.TButton")
        self._register_i18n_widget(btn_add, "t3_add_btn")
        btn_add.pack(side="left")
        btn_clear = ttk.Button(
            tb,
            text=self.tr("t3_clear_btn"),
            command=self.clear_external_1d_files,
            style="Danger.TButton",
        )
        self._register_i18n_widget(btn_clear, "t3_clear_btn")
        btn_clear.pack(side="left", padx=(6, 0))
        btn_check = ttk.Button(
            tb,
            text=self.tr("t3_check_btn"),
            command=self.dry_run_external_1d,
            style="Accent.TButton",
        )
        self._register_i18n_widget(btn_check, "t3_check_btn")
        btn_check.pack(side="right")
        self.add_tooltip(btn_add, "tip_t3_add")
        self.add_tooltip(btn_clear, "tip_t3_clear")
        self.add_tooltip(btn_check, "tip_t3_check")

        ttk.Label(mid, textvariable=self.t3_queue_info, style="SurfaceHint.TLabel").pack(anchor="w", padx=4, pady=(2, 0))
        self.lb_ext1d = self._make_queue_listbox(mid, height=4)
        self.add_tooltip(self.lb_ext1d, "tip_t3_listbox")
        self._style_card_tree(mid)
        mid.pack_configure(before=top)

        bot = ttk.LabelFrame(p, text=self.tr("lbl_t3_outdir"), style="Group.TLabelframe")
        self._register_i18n_widget(bot, "lbl_t3_outdir")
        bot.pack(fill="x", padx=10, pady=(4, 10))
        btn_run = self.t3_run_button
        row_out_dir = self.add_dir_row(bot, "lbl_t3_outdir", self.t3_output_root, compact=True)
        ttk.Label(bot, textvariable=self.t3_out_hint, style="SurfaceHint.TLabel").pack(anchor="w", padx=2, pady=(2, 0))
        self.add_tooltip(btn_run, "tip_t3_run")
        self.add_tooltip(self.t3_prog_bar, "tip_t3_progress")
        self.add_tooltip(row_out_dir["entry"], "tip_t3_outdir")
        self._style_card_tree(bot)

        self.t3_fixed_thk.trace_add("write", self._refresh_step_indicators)
        self.t3_corr_mode.trace_add("write", self._refresh_step_indicators)

        self.global_vars["bg_exp"].trace_add("write", self.on_global_bg_changed_for_t3)
        self.global_vars["bg_i0"].trace_add("write", self.on_global_bg_changed_for_t3)
        self.global_vars["bg_t"].trace_add("write", self.on_global_bg_changed_for_t3)
        self.t3_output_root.trace_add("write", lambda *_: self.refresh_external_1d_status())
        self._bind_preflight_invalidation(
            "t3",
            [
                *self.global_vars.values(),
                self.t3_pipeline_mode,
                self.t3_corr_mode,
                self.t3_fixed_thk,
                self.t3_x_mode,
                self.t3_wavelength_a,
                self.t3_meta_csv_path,
                self.t3_bg1d_path,
                self.t3_dark1d_path,
                self.t3_use_meta_thk,
                self.t3_sample_exp,
                self.t3_sample_i0,
                self.t3_sample_t,
                self.t3_bg_exp,
                self.t3_bg_i0,
                self.t3_bg_t,
                self.t3_sync_bg_from_global,
                self.t3_resume_enabled,
                self.t3_overwrite,
                self.t3_buffer_enabled,
                self.t3_buffer_path,
                self.t3_alpha,
                self.t3_alpha_uncertainty,
                self.t3_fluo_enabled,
                self.t3_fluo_method,
                self.t3_fluo_f0,
                self.t3_fluo_f0_uncertainty,
                self.t3_fluo_beta,
                self.t3_fluo_beta_uncertainty,
                self.t3_fluo_qmin,
                self.t3_fluo_qmax,
                self.t3_fluo_path,
                self.t3_output_format,
            ],
        )
        self.on_t3_sync_bg_toggle()
        raw_control_classes = {
            "TButton",
            "TCheckbutton",
            "TCombobox",
            "TEntry",
            "TRadiobutton",
        }

        def disable_raw_controls(parent):
            for child in parent.winfo_children():
                if child.winfo_class() in raw_control_classes:
                    try:
                        child.configure(state="disabled")
                    except tk.TclError:
                        pass
                disable_raw_controls(child)

        disable_raw_controls(c3)
        self._collapse_section(c3)
        self._responsive_cards(
            top,
            [
                (c1, 0, 0, 1),
                (c2, 0, 1, 1),
                (c3, 1, 0, 1),
                (buf_frame, 1, 1, 1),
                (fluo_frame, 2, 0, 2),
            ],
        )
        self.refresh_external_1d_status()

    def add_external_1d_files(self):
        fs = filedialog.askopenfilenames(
            filetypes=[("1D Files", EXTERNAL_1D_FILE_PATTERN), ("All Files", "*.*")]
        )
        for f in fs:
            if f not in self.t3_files:
                self.t3_files.append(f)
                self.lb_ext1d.insert(tk.END, Path(f).name)
        self.refresh_external_1d_status()

    def clear_external_1d_files(self):
        if self.t3_files and not self.confirm_action("confirm_clear_t3_queue"):
            return
        self.t3_files = []
        self.lb_ext1d.delete(0, tk.END)
        self.refresh_external_1d_status()

    def refresh_external_1d_status(self, invalidate=True):
        if invalidate:
            self._invalidate_workbench_preflight("t3")
        if hasattr(self, "t3_queue_info"):
            total = len(getattr(self, "t3_files", []))
            uniq = len(dict.fromkeys(getattr(self, "t3_files", [])))
            self.t3_queue_info.set(self._fmt_queue_info(total, uniq))

        if hasattr(self, "t3_out_hint"):
            custom_root = self.t3_output_root.get().strip() if hasattr(self, "t3_output_root") else ""
            if custom_root:
                root_path = Path(custom_root)
                abs_dir = root_path / "processed_external_1d_abs"
                rep_dir = root_path / "processed_external_1d_reports"
                rep_label = "Reports" if self.language == "en" else "报告"
                self.t3_out_hint.set(
                    f"{self.tr('out_write_prefix')}: {abs_dir} ({rep_label}: {rep_dir})"
                )
            else:
                self.t3_out_hint.set(f"{self.tr('out_auto_prefix')}: processed_external_1d_abs")
        if hasattr(self, "_refresh_step_indicators"):
            self._refresh_step_indicators()

    def sync_t3_bg_params_from_global(self):
        if not hasattr(self, "global_vars"):
            return
        try:
            self.t3_bg_exp.set(float(self.global_vars["bg_exp"].get()))
            self.t3_bg_i0.set(float(self.global_vars["bg_i0"].get()))
            self.t3_bg_t.set(float(self.global_vars["bg_t"].get()))
        except Exception:
            pass

    def on_global_bg_changed_for_t3(self, *_):
        if hasattr(self, "t3_sync_bg_from_global") and bool(self.t3_sync_bg_from_global.get()):
            self.sync_t3_bg_params_from_global()

    def on_t3_sync_bg_toggle(self):
        follow = bool(self.t3_sync_bg_from_global.get()) if hasattr(self, "t3_sync_bg_from_global") else False
        if follow:
            self.sync_t3_bg_params_from_global()
        state = "disabled" if follow else "normal"
        for w in [
            getattr(self, "t3_bg_entry_exp", None),
            getattr(self, "t3_bg_entry_i0", None),
            getattr(self, "t3_bg_entry_t", None),
        ]:
            if w is not None:
                try:
                    w.configure(state=state)
                except Exception:
                    pass

    def parse_external_operator_provenance(self, path):
        """Read operator provenance carried in comment key/value headers."""
        aliases = {
            "calibrationcontextfingerprint": "calibration_context_fingerprint",
            "contextfingerprint": "calibration_context_fingerprint",
            "formulaversion": "formula_version",
            "monitormode": "monitor_mode",
            "correctsolidangle": "correct_solid_angle",
            "polarizationfactor": "polarization_factor",
            "ponisha256": "poni_sha256",
            "geometrysha256": "poni_sha256",
            "masksha256": "mask_sha256",
            "flatsha256": "flat_sha256",
            "intensitystate": "intensity_state",
            "correctionsapplied": "corrections_applied",
            "donotrepeat": "do_not_repeat",
            "intensityunit": "intensity_unit",
            "thicknesscm": "thickness_cm",
            "inheritedthicknesscm": "thickness_cm",
            "thicknesssource": "thickness_source",
            "inheritedthicknesssource": "thickness_source",
            "kfactor": "k_factor",
            "calibrationk": "k_factor",
        }
        try:
            lines = Path(path).read_text(encoding="utf-8-sig", errors="strict").splitlines()
        except (OSError, UnicodeError):
            return {}
        provenance = {}
        for line in lines:
            stripped = line.strip()
            if not stripped.startswith("#"):
                continue
            candidate = stripped.lstrip("#").strip()
            match = re.match(r"^([^:=]+)\s*[:=]\s*(.*?)\s*$", candidate)
            if match is None:
                continue
            normalized_key = re.sub(r"[^a-z0-9]+", "", match.group(1).lower())
            target = aliases.get(normalized_key)
            if target is not None:
                provenance[target] = match.group(2).strip()
        return provenance

    def require_relative_external_profile_for_scaling(
        self,
        profile,
        profile_name,
        *,
        correction_mode=None,
        apply_buffer=False,
        apply_fluorescence=False,
    ):
        """Validate the exact Tab3 operators before changing an external profile."""
        if require_relative_input_for_absolute_scaling is None:
            raise RuntimeError("intensity-state ledger support is unavailable")
        mode = str(
            correction_mode
            or getattr(getattr(self, "t3_corr_mode", None), "get", lambda: "k_over_d")()
        ).strip().lower()
        if mode == "k_only":
            corrections_to_apply = ["k"]
            required_existing = ["thickness"]
        elif mode == "k_over_d":
            corrections_to_apply = ["k", "thickness"]
            required_existing = []
        else:
            raise ValueError(f"{profile_name}: unknown correction mode: {mode}")
        if apply_buffer:
            corrections_to_apply.append("buffer")
        if apply_fluorescence:
            corrections_to_apply.append("fluorescence")
        assessment = require_relative_input_for_absolute_scaling(
            profile,
            profile_name=profile_name,
            corrections_to_apply=corrections_to_apply,
            required_existing_corrections=required_existing,
        )
        if mode == "k_only":
            provenance = profile.get("operator_provenance")
            provenance = provenance if isinstance(provenance, dict) else {}
            raw_thickness = provenance.get("thickness_cm", profile.get("thickness_cm"))
            try:
                inherited_thickness_cm = float(raw_thickness)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{profile_name}: K-only scaling requires positive thickness_cm provenance"
                ) from exc
            if not np.isfinite(inherited_thickness_cm) or inherited_thickness_cm <= 0:
                raise ValueError(
                    f"{profile_name}: K-only scaling requires positive thickness_cm provenance"
                )
            thickness_source = str(
                provenance.get("thickness_source", profile.get("thickness_source", "")) or ""
            ).strip()
            if not thickness_source or thickness_source.lower() in {
                "none",
                "null",
                "unknown",
                "n/a",
            }:
                raise ValueError(
                    f"{profile_name}: K-only scaling requires thickness_source provenance"
                )
        return assessment

    def require_external_profile_operator_provenance(
        self,
        profile,
        calibration_context,
        profile_name,
        *,
        require_full_context_fingerprint=False,
        required_k_factor=None,
    ):
        """Require a profile operator fingerprint or a complete matching operator payload."""
        provenance = profile.get("operator_provenance")
        if not isinstance(provenance, dict) or not provenance:
            raise ValueError(
                f"{profile_name}: 正式外部1D输出缺少 operator provenance/CalibrationContext fingerprint。"
            )
        expected_fingerprint = calibration_context.fingerprint()
        supplied_fingerprint = str(
            provenance.get("calibration_context_fingerprint", "") or ""
        ).strip().lower()
        if supplied_fingerprint:
            if supplied_fingerprint != expected_fingerprint.lower():
                raise ValueError(
                    f"{profile_name}: CalibrationContext fingerprint 不匹配。"
                )
            if required_k_factor is not None:
                self._require_matching_profile_k_factor(
                    provenance,
                    required_k_factor,
                    profile_name,
                )
            return expected_fingerprint

        if require_full_context_fingerprint:
            raise ValueError(
                f"{profile_name}: absolute-scale input requires an explicit full "
                "CalibrationContext fingerprint; operator payload alone is insufficient"
            )
        expected = calibration_context.operator_payload()
        missing = [key for key in expected if key not in provenance]
        if missing:
            raise ValueError(
                f"{profile_name}: operator provenance 缺少: {', '.join(missing)}"
            )

        def optional(value):
            if value is None:
                return None
            text = str(value).strip()
            if text.lower() in {"", "none", "null", "na", "n/a"}:
                return None
            return text

        actual = {
            "formula_version": str(provenance["formula_version"]).strip(),
            "monitor_mode": str(provenance["monitor_mode"]).strip().lower(),
            "poni_sha256": str(provenance["poni_sha256"]).strip().lower(),
            "mask_sha256": optional(provenance["mask_sha256"]),
            "flat_sha256": optional(provenance["flat_sha256"]),
        }
        for key in ("mask_sha256", "flat_sha256"):
            if actual[key] is not None:
                actual[key] = str(actual[key]).lower()
        solid_raw = provenance["correct_solid_angle"]
        if isinstance(solid_raw, bool):
            actual["correct_solid_angle"] = solid_raw
        else:
            solid_text = str(solid_raw).strip().lower()
            if solid_text not in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
                raise ValueError(f"{profile_name}: correct_solid_angle 无法解析。")
            actual["correct_solid_angle"] = solid_text in {"true", "1", "yes", "on"}
        polarization_raw = optional(provenance["polarization_factor"])
        actual["polarization_factor"] = (
            None if polarization_raw is None else float(polarization_raw)
        )

        issues = []
        for key, expected_value in expected.items():
            actual_value = actual.get(key)
            if key == "polarization_factor" and expected_value is not None and actual_value is not None:
                same = np.isclose(float(actual_value), float(expected_value), rtol=1e-12, atol=0.0)
            else:
                same = actual_value == expected_value
            if not same:
                issues.append(key)
        if issues:
            raise ValueError(
                f"{profile_name}: operator provenance 与 K 不匹配: {', '.join(issues)}"
            )
        if required_k_factor is not None:
            self._require_matching_profile_k_factor(
                provenance,
                required_k_factor,
                profile_name,
            )
        return expected_fingerprint

    @staticmethod
    def _require_matching_profile_k_factor(provenance, expected_k, profile_name):
        raw_k = provenance.get("k_factor")
        if raw_k is None or not str(raw_k).strip():
            raise ValueError(
                f"{profile_name}: absolute-scale input is missing k_factor provenance"
            )
        try:
            actual_k = float(raw_k)
            expected = float(expected_k)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{profile_name}: k_factor provenance is not numeric"
            ) from exc
        if (
            not np.isfinite(actual_k)
            or not np.isfinite(expected)
            or expected <= 0
            or not np.isclose(actual_k, expected, rtol=1.0e-12, atol=0.0)
        ):
            raise ValueError(
                f"{profile_name}: buffer k_factor ({actual_k:.12g}) does not match "
                f"the active K ({expected:.12g})"
            )
        return actual_k

    def read_external_1d_profile(self, path):
        if _core_read_external_1d_profile is not None:
            profile = dict(_core_read_external_1d_profile(path))
            provenance = {}
            core_provenance = profile.get("operator_provenance")
            if isinstance(core_provenance, dict):
                provenance.update(core_provenance)
            provenance.update(self.parse_external_operator_provenance(path))
            profile["operator_provenance"] = provenance
            return profile

        dfs = []
        errs = []
        try:
            lines = Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception:
            lines = []

        header_tokens = None
        data_lines = []
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                candidate = stripped.lstrip("#").strip()
                if not candidate:
                    continue
                tokens = [token for token in re.split(r"[,\s;]+", candidate) if token]
                if (
                    ":" not in candidate
                    and "=" not in candidate
                    and len(tokens) >= 2
                    and any(FLOAT_PATTERN.fullmatch(token) is None for token in tokens)
                ):
                    header_tokens = tokens
                    data_lines = lines[idx + 1 :]
                    break
                continue
            break
        if header_tokens is not None and data_lines:
            try:
                df = pd.read_csv(
                    StringIO("\n".join(data_lines).strip()),
                    sep=r"[,\s;]+",
                    engine="python",
                    comment="#",
                    header=None,
                    names=header_tokens,
                )
                if df is not None and not df.empty and df.shape[1] >= 2:
                    dfs.append(df)
            except Exception:
                pass

        read_trials = [
            {"sep": None, "engine": "python", "comment": "#"},
            {"sep": r"[,\s;]+", "engine": "python", "comment": "#"},
            {"sep": r"[,\s;]+", "engine": "python", "comment": "#", "header": None},
        ]

        for kw in read_trials:
            try:
                df = pd.read_csv(path, **kw)
                if df is not None and not df.empty and df.shape[1] >= 2:
                    dfs.append(df)
            except Exception as e:
                errs.append(str(e))

        if not dfs:
            raise ValueError(f"无法解析文件: {Path(path).name} ({'; '.join(errs[:2])})")

        best = None
        best_pts = -1

        for df in dfs:
            numeric_cols = {}
            for col in df.columns:
                s = pd.to_numeric(df[col], errors="coerce")
                arr = s.to_numpy(dtype=np.float64, na_value=np.nan)
                cnt = int(np.isfinite(arr).sum())
                if cnt >= 3:
                    numeric_cols[col] = s

            if len(numeric_cols) < 2:
                continue

            cols = list(numeric_cols.keys())

            def clean_name(value):
                return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())

            def match_score(name, exact, prefixes=(), suffixes=()):
                if name in exact:
                    return 300
                if any(name.startswith(prefix) and len(name) > len(prefix) for prefix in prefixes):
                    return 200
                if any(name.endswith(suffix) and len(name) > len(suffix) for suffix in suffixes):
                    return 150
                return 0

            def pick_named(
                used,
                *,
                exact,
                prefixes=(),
                suffixes=(),
                candidates=None,
            ):
                best = None
                best_score = 0
                for c in cols if candidates is None else candidates:
                    if c in used:
                        continue
                    score = match_score(clean_name(c), exact, prefixes, suffixes)
                    if score > best_score:
                        best = c
                        best_score = score
                return best, best_score > 0

            x_col, x_named = pick_named(
                set(),
                exact={"q", "chi", "radial", "2theta", "twotheta", "s", "x"},
                prefixes=("q", "chi", "radial", "twotheta"),
                suffixes=("q",),
            )
            if x_col is None:
                x_col = cols[0]

            i_col, i_named = pick_named(
                {x_col},
                exact={"i", "intensity", "irel", "iabs", "signal", "count", "counts", "y"},
                prefixes=("intensity", "signal", "count", "irel", "iabs"),
                suffixes=("intensity",),
            )
            if i_col is None:
                i_col = next((c for c in cols if c != x_col), None)
            if i_col is None:
                continue

            err_col, err_named = pick_named(
                {x_col, i_col},
                exact={"err", "error", "errors", "sigma", "std", "stdev", "unc", "uncertainty", "idev"},
                prefixes=("err", "error", "sigma", "std", "unc", "idev"),
                suffixes=("error", "sigma", "uncertainty"),
                # Preserve an explicit all-NaN combined uncertainty rather than
                # silently falling through to a finite statistical-only column.
                candidates=sorted(
                    df.columns,
                    key=lambda value: (
                        0
                        if clean_name(value)
                        in {"error", "errorcm1", "error1cm", "err", "errcm1", "idev"}
                        else 1
                        if "combined" in clean_name(value)
                        else 3
                        if "statistical" in clean_name(value)
                        else 2
                    ),
                ),
            )

            x = pd.to_numeric(df[x_col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            i_rel = pd.to_numeric(df[i_col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            mask = np.isfinite(x) & np.isfinite(i_rel)
            if int(mask.sum()) < 3:
                continue

            x = x[mask]
            i_rel = i_rel[mask]
            if err_named and err_col is not None:
                err = pd.to_numeric(df[err_col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)[mask]
                err = np.where(np.isfinite(err), err, np.nan)
            else:
                err = np.full_like(i_rel, np.nan, dtype=np.float64)

            order = np.argsort(x)
            x = x[order]
            i_rel = i_rel[order]
            err = err[order]

            pts = int(x.size)
            semantic_score = int(x_named) * 2 + int(i_named) * 3 + int(err_named)
            if (pts, semantic_score) > (best_pts, best.get("_semantic_score", -1) if best else -1):
                best_pts = pts
                best = {
                    "x": x,
                    "i_rel": i_rel,
                    "err_rel": err,
                    "x_col": str(x_col),
                    "i_col": str(i_col),
                    "err_col": str(err_col) if err_named and err_col is not None else "",
                    "_semantic_score": semantic_score,
                }

        if best is None:
            raise ValueError(f"无法从 {Path(path).name} 识别有效数值列（至少需要 X 和 I 两列）")
        best.pop("_semantic_score", None)
        best["operator_provenance"] = self.parse_external_operator_provenance(path)
        return best

    @staticmethod
    def external_buffer_audit_payload(buffer_info):
        """Return the serializable buffer provenance shared by report and metadata."""
        return {
            "enabled": bool(buffer_info.get("enabled", False)),
            "path": str(buffer_info.get("path") or ""),
            "sha256": buffer_info.get("sha256"),
            "alpha": buffer_info.get("alpha"),
            "alpha_uncertainty": buffer_info.get("alpha_uncertainty"),
            "k_factor": buffer_info.get("k_factor"),
            "calibration_context_fingerprint": buffer_info.get(
                "calibration_context_fingerprint"
            ),
            "intensity_state": buffer_info.get("intensity_state"),
            "intensity_unit": buffer_info.get("intensity_unit"),
            "corrections_applied": list(
                buffer_info.get("corrections_applied") or ()
            ),
        }

    @staticmethod
    def parse_optional_alpha_uncertainty(value):
        """Parse optional standard uncertainty of buffer scale alpha."""

        text = str(value if value is not None else "").strip()
        if not text:
            return None
        try:
            uncertainty = float(text)
        except (TypeError, ValueError) as exc:
            raise ValueError("Buffer alpha uncertainty must be numeric") from exc
        if not np.isfinite(uncertainty) or uncertainty < 0:
            raise ValueError("Buffer alpha uncertainty must be finite and >= 0")
        return uncertainty

    def prepare_external_buffer(self, *, pipeline_mode, calibration_context, k_factor=None):
        """Load and validate the optional absolute-scale buffer exactly once per run."""
        status_var = getattr(self, "t3_buffer_status", None)

        def set_status(value):
            if status_var is not None:
                try:
                    status_var.set(value)
                except Exception:
                    pass

        enabled_var = getattr(self, "t3_buffer_enabled", None)
        enabled = bool(enabled_var.get()) if enabled_var is not None else False
        if not enabled:
            set_status("Buffer: disabled")
            return {
                "enabled": False,
                "path": "",
                "sha256": None,
                "alpha": None,
                "alpha_uncertainty": None,
                "k_factor": None,
                "calibration_context_fingerprint": None,
                "intensity_state": None,
                "intensity_unit": None,
                "corrections_applied": [],
                "profile": None,
            }

        try:
            if str(pipeline_mode or "").strip().lower() != "scaled":
                raise ValueError(
                    "raw 流程下禁止 buffer 扣除；buffer 必须与样品处于同一绝对强度标度。"
                )
            if calibration_context is None:
                raise ValueError("Buffer 扣除要求有效 CalibrationContext。")
            active_k = float(k_factor)
            if not np.isfinite(active_k) or active_k <= 0:
                raise ValueError("Buffer subtraction requires finite positive active K")
            path_text = str(self.t3_buffer_path.get()).strip()
            if not path_text:
                raise ValueError("已启用 Buffer 扣除，但未选择 Buffer 曲线。")
            try:
                alpha = float(self.t3_alpha.get())
            except (tk.TclError, TypeError, ValueError) as exc:
                raise ValueError("Buffer scaling factor alpha must be finite and > 0") from exc
            if not np.isfinite(alpha) or alpha <= 0:
                raise ValueError("Buffer scaling factor alpha must be finite and > 0")
            alpha_uncertainty_var = getattr(self, "t3_alpha_uncertainty", None)
            alpha_uncertainty_text = str(
                alpha_uncertainty_var.get()
                if alpha_uncertainty_var is not None
                and hasattr(alpha_uncertainty_var, "get")
                else ""
            ).strip()
            alpha_uncertainty = self.parse_optional_alpha_uncertainty(
                alpha_uncertainty_text
            )

            buffer_path = Path(path_text).expanduser().resolve()
            profile = self.prepare_external_profile_axis(
                buffer_path, self.read_external_1d_profile(buffer_path)
            )
            if require_absolute_input_for_buffer_subtraction is None:
                raise RuntimeError("absolute buffer-state validation is unavailable")
            buffer_state = require_absolute_input_for_buffer_subtraction(
                profile,
                profile_name="Buffer",
            )
            fingerprint = self.require_external_profile_operator_provenance(
                profile,
                calibration_context,
                "Buffer",
                require_full_context_fingerprint=True,
                required_k_factor=active_k,
            )
            digest = self._optional_file_sha256(buffer_path)
            set_status(f"Buffer loaded: {buffer_path.name} ({len(profile['x'])} points)")
            return {
                "enabled": True,
                "path": str(buffer_path),
                "sha256": digest,
                "alpha": alpha,
                "alpha_uncertainty": alpha_uncertainty,
                "k_factor": active_k,
                "calibration_context_fingerprint": fingerprint,
                "intensity_state": buffer_state.state.value,
                "intensity_unit": profile.get(
                    "intensity_unit",
                    profile["operator_provenance"].get("intensity_unit"),
                ),
                "corrections_applied": list(buffer_state.corrections_applied),
                "profile": profile,
            }
        except Exception as exc:
            set_status(f"Buffer error: {exc}")
            raise

    @staticmethod
    def subtract_external_absolute_buffer(
        sample_q,
        sample_i,
        sample_err,
        buffer_profile,
        alpha,
        alpha_uncertainty=None,
    ):
        """Apply the single audited buffer kernel; never use a weaker fallback."""

        if subtract_buffer is None:
            raise RuntimeError("formal buffer subtraction kernel is unavailable")
        sample_profile = {
            "intensity_state": "absolute_cm^-1",
            "intensity_unit": "1/cm",
            "i_col": "I_abs_cm^-1",
            "operator_provenance": {
                "intensity_state": "absolute_cm^-1",
                "corrections_applied": '["k","thickness"]',
            },
        }
        args = (
            np.asarray(sample_q, dtype=np.float64),
            np.asarray(sample_i, dtype=np.float64),
            np.asarray(sample_err, dtype=np.float64),
            np.asarray(buffer_profile["x"], dtype=np.float64),
            _profile_intensity(buffer_profile),
            _profile_uncertainty(buffer_profile),
        )
        result = subtract_buffer(
            *args,
            alpha=alpha,
            alpha_uncertainty=alpha_uncertainty,
            sample_profile=sample_profile,
            buffer_profile=buffer_profile,
        )
        if result.err_statistical is None:
            raise RuntimeError("buffer kernel did not return statistical uncertainty")
        return (
            result.i_subtracted,
            result.err_statistical,
            result.err_subtracted,
        )

    @staticmethod
    def disabled_fluorescence_payload():
        return {
            "enabled": False,
            "method": None,
            "path": "",
            "sha256": None,
            "f0": None,
            "f0_uncertainty": None,
            "beta": None,
            "beta_uncertainty": None,
            "high_q_window": None,
            "profile": None,
        }

    @staticmethod
    def external_fluorescence_audit_payload(fluo_info):
        return {
            "enabled": bool(fluo_info.get("enabled", False)),
            "method": fluo_info.get("method"),
            "path": str(fluo_info.get("path") or ""),
            "sha256": fluo_info.get("sha256"),
            "f0": fluo_info.get("f0"),
            "f0_uncertainty": fluo_info.get("f0_uncertainty"),
            "beta": fluo_info.get("beta"),
            "beta_uncertainty": fluo_info.get("beta_uncertainty"),
            "high_q_window": fluo_info.get("high_q_window"),
        }

    @staticmethod
    def parse_optional_nonnegative_uncertainty(value, *, label):
        text = str(value if value is not None else "").strip()
        if not text:
            return None
        try:
            uncertainty = float(text)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} must be numeric") from exc
        if not np.isfinite(uncertainty) or uncertainty < 0:
            raise ValueError(f"{label} must be finite and >= 0")
        return uncertainty

    @staticmethod
    def parse_optional_window(qmin_value, qmax_value):
        qmin_text = str(qmin_value if qmin_value is not None else "").strip()
        qmax_text = str(qmax_value if qmax_value is not None else "").strip()
        if not qmin_text and not qmax_text:
            return None
        if not qmin_text or not qmax_text:
            raise ValueError("high-q window requires both qmin and qmax")
        qmin = float(qmin_text)
        qmax = float(qmax_text)
        if not np.isfinite(qmin) or not np.isfinite(qmax) or qmin >= qmax:
            raise ValueError("high-q window must contain two finite increasing values")
        return (qmin, qmax)

    def prepare_workbench_fluorescence(
        self,
        *,
        source="t3",
        pipeline_mode="scaled",
        calibration_context=None,
        k_factor=None,
        require_scaled_pipeline=True,
    ):
        """Load optional fluorescence settings; default is disabled."""
        status_var = getattr(self, f"{source}_fluo_status", None)

        def set_status(value):
            if status_var is not None:
                try:
                    status_var.set(value)
                except Exception:
                    pass

        enabled_var = getattr(self, f"{source}_fluo_enabled", None)
        enabled = bool(enabled_var.get()) if enabled_var is not None else False
        if not enabled:
            set_status("Fluorescence: disabled")
            return self.disabled_fluorescence_payload()

        try:
            if require_scaled_pipeline and str(pipeline_mode or "").strip().lower() != "scaled":
                raise ValueError(
                    "raw 流程下禁止荧光扣除；荧光必须作用在绝对强度标度上。"
                )
            method = str(getattr(self, f"{source}_fluo_method").get()).strip().lower()
            if parse_fluorescence_method is not None:
                parse_fluorescence_method(method)
            elif method not in {"constant", "high_q_mean", "high_q_median", "measured"}:
                raise ValueError(
                    "Fluorescence method must be constant, high_q_mean, high_q_median, or measured"
                )
            try:
                beta = float(getattr(self, f"{source}_fluo_beta").get())
            except (tk.TclError, TypeError, ValueError) as exc:
                raise ValueError("Fluorescence beta must be finite and > 0") from exc
            if not np.isfinite(beta) or beta <= 0:
                raise ValueError("Fluorescence beta must be finite and > 0")
            try:
                f0_text = str(getattr(self, f"{source}_fluo_f0").get()).strip()
                f0 = float(f0_text) if f0_text else None
            except (tk.TclError, TypeError, ValueError) as exc:
                raise ValueError("Fluorescence F0 must be numeric") from exc
            if method == "constant" and (
                f0 is None or not np.isfinite(f0) or f0 < 0
            ):
                raise ValueError("constant fluorescence method requires finite F0 >= 0")
            f0_uncertainty = self.parse_optional_nonnegative_uncertainty(
                getattr(self, f"{source}_fluo_f0_uncertainty").get(),
                label="Fluorescence F0 uncertainty",
            )
            beta_uncertainty = self.parse_optional_nonnegative_uncertainty(
                getattr(self, f"{source}_fluo_beta_uncertainty").get(),
                label="Fluorescence beta uncertainty",
            )
            high_q_window = self.parse_optional_window(
                getattr(self, f"{source}_fluo_qmin").get(),
                getattr(self, f"{source}_fluo_qmax").get(),
            )
            if method in {"high_q_mean", "high_q_median"}:
                if f0 is not None:
                    raise ValueError("high_q fluorescence methods estimate F0; leave F0 blank")
                if high_q_window is None:
                    raise ValueError("high_q fluorescence methods require qmin and qmax")
            elif method == "constant" and high_q_window is not None:
                raise ValueError("constant fluorescence method does not accept a high-q window")
            elif method == "measured" and (
                f0 is not None or f0_uncertainty is not None or high_q_window is not None
            ):
                raise ValueError(
                    "measured fluorescence uses the supplied absolute F(q); leave F0 and high-q fields blank"
                )
            path_text = str(getattr(self, f"{source}_fluo_path").get()).strip()
            profile = None
            digest = None
            resolved_path = ""
            if method == "measured":
                if calibration_context is None:
                    raise ValueError("Measured fluorescence requires a valid CalibrationContext.")
                active_k = float(k_factor)
                if not np.isfinite(active_k) or active_k <= 0:
                    raise ValueError("Measured fluorescence requires finite positive active K")
                if not path_text:
                    raise ValueError("已启用 measured 荧光扣除，但未选择荧光曲线。")
                if require_absolute_input_for_fluorescence_subtraction is None:
                    raise RuntimeError("fluorescence-state validation is unavailable")
                fluo_path = Path(path_text).expanduser().resolve()
                profile = self.prepare_external_profile_axis(
                    fluo_path,
                    self.read_external_1d_profile(fluo_path),
                    mode="auto" if source == "t2" else None,
                    wavelength_a="" if source == "t2" else None,
                )
                if profile.get("x_label") != "Q_A^-1":
                    raise ValueError(
                        "Measured fluorescence requires an explicit Q axis in A^-1; Chi is not allowed."
                    )
                require_absolute_input_for_fluorescence_subtraction(
                    profile, profile_name="Fluorescence"
                )
                self.require_external_profile_operator_provenance(
                    profile,
                    calibration_context,
                    "Fluorescence",
                    require_full_context_fingerprint=True,
                    required_k_factor=active_k,
                )
                digest = self._optional_file_sha256(fluo_path)
                resolved_path = str(fluo_path)
                set_status(f"Fluorescence loaded: {fluo_path.name} ({len(profile['x'])} points)")
            else:
                set_status(f"Fluorescence method: {method}")
            return {
                "enabled": True,
                "method": method,
                "path": resolved_path,
                "sha256": digest,
                "f0": f0,
                "f0_uncertainty": f0_uncertainty,
                "beta": beta,
                "beta_uncertainty": beta_uncertainty,
                "high_q_window": high_q_window,
                "profile": profile,
            }
        except Exception as exc:
            set_status(f"Fluorescence error: {exc}")
            raise

    @staticmethod
    def fluorescence_uncertainty_metadata(fluo_info, result):
        model = "u_combined^2=u_sample^2+beta^2*u_F^2+F^2*u_beta^2"
        unknown = (
            fluo_info.get("beta_uncertainty") is None
            or (
                str(fluo_info.get("method") or "") not in {"measured", "measured_profile"}
                and fluo_info.get("f0_uncertainty") is None
            )
        )
        payload = {
            "fluorescence_method": result.method,
            "fluorescence_f0": repr(float(result.f0)),
            "fluorescence_f0_uncertainty": (
                "unknown"
                if result.f0_uncertainty is None
                else repr(float(result.f0_uncertainty))
            ),
            "fluorescence_beta": repr(float(result.beta)),
            "fluorescence_beta_uncertainty": (
                "unknown"
                if result.beta_uncertainty is None
                else repr(float(result.beta_uncertainty))
            ),
            "uncertainty_model": model,
            "uncertainty_type": (
                "combined_standard_unknown_fluorescence"
                if unknown
                else "combined_standard"
            ),
        }
        if result.high_q_window is not None:
            payload["fluorescence_high_q_window"] = (
                f"{result.high_q_window[0]:.17g},{result.high_q_window[1]:.17g}"
            )
        if fluo_info.get("path"):
            payload["fluorescence_source_name"] = Path(fluo_info["path"]).name
            payload["fluorescence_source_sha256"] = fluo_info.get("sha256")
        return payload

    @staticmethod
    def merge_uncertainty_metadata(existing, extra):
        merged = dict(existing or {})
        extra = dict(extra or {})
        old_model = merged.get("uncertainty_model")
        new_model = extra.get("uncertainty_model")
        if old_model and new_model and old_model != new_model:
            extra["uncertainty_model"] = f"{old_model};{new_model}"
        previous_type = str(merged.get("uncertainty_type") or "")
        extra_type = str(extra.get("uncertainty_type") or "")
        merged.update(extra)
        if "unknown" in previous_type or "unknown" in extra_type:
            merged["uncertainty_type"] = "combined_standard_unknown"
        return merged

    @staticmethod
    def subtract_external_absolute_fluorescence(
        sample_q,
        sample_i,
        sample_err,
        fluo_info,
        sample_profile=None,
    ):
        """Apply the single audited fluorescence kernel; never use a weaker fallback."""

        if subtract_fluorescence is None:
            raise RuntimeError("formal fluorescence subtraction kernel is unavailable")
        if sample_profile is None:
            sample_profile = {
                "intensity_state": "absolute_cm^-1",
                "intensity_unit": "1/cm",
                "i_col": "I_abs_cm^-1",
                "operator_provenance": {
                    "intensity_state": "absolute_cm^-1",
                    "corrections_applied": '["k","thickness"]',
                },
            }
        fluo_profile = fluo_info.get("profile")
        q_f = i_f = e_f = None
        if fluo_profile is not None:
            q_f = np.asarray(fluo_profile["x"], dtype=np.float64)
            i_f = _profile_intensity(fluo_profile)
            e_f = _profile_uncertainty(fluo_profile)
        result = subtract_fluorescence(
            np.asarray(sample_q, dtype=np.float64),
            np.asarray(sample_i, dtype=np.float64),
            np.asarray(sample_err, dtype=np.float64),
            sample_profile=sample_profile,
            method=fluo_info["method"],
            f0=fluo_info.get("f0"),
            f0_uncertainty=fluo_info.get("f0_uncertainty"),
            beta=fluo_info.get("beta") if fluo_info.get("beta") is not None else 1.0,
            beta_uncertainty=fluo_info.get("beta_uncertainty"),
            high_q_window=fluo_info.get("high_q_window"),
            q_fluorescence=q_f,
            i_fluorescence=i_f,
            err_fluorescence=e_f,
            fluorescence_profile=fluo_profile,
        )
        if result.err_statistical is None:
            raise RuntimeError("fluorescence kernel did not return statistical uncertainty")
        return result

    def apply_workbench_fluorescence_to_profile(self, q, i_abs, i_err, fluo_info):
        """Apply optional fluorescence on an absolute 1-D profile."""

        if not fluo_info or not fluo_info.get("enabled"):
            return i_abs, i_err, None, None, ()
        result = self.subtract_external_absolute_fluorescence(
            q, i_abs, i_err, fluo_info
        )
        return (
            result.i_subtracted,
            result.err_statistical,
            result.err_subtracted,
            self.fluorescence_uncertainty_metadata(fluo_info, result),
            ("fluorescence",),
        )

    def _regularize_xy_triplet(self, x, y, e=None, min_points=3, name="profile"):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if e is None:
            e = np.full_like(y, np.nan, dtype=np.float64)
        else:
            e = np.asarray(e, dtype=np.float64)

        if x.shape != y.shape:
            raise ValueError(f"{name}: x/y 形状不一致。")
        if e.shape != x.shape:
            e = np.full_like(y, np.nan, dtype=np.float64)

        mask = np.isfinite(x) & np.isfinite(y)
        x = x[mask]
        y = y[mask]
        e = e[mask]
        if x.size < min_points:
            raise ValueError(f"{name}: 有效点数不足（<{min_points}）。")

        order = np.argsort(x)
        x = x[order]
        y = y[order]
        e = e[order]

        # Collapse duplicate x values by averaging to build a stable monotonic grid.
        ux, inv = np.unique(x, return_inverse=True)
        if ux.size != x.size:
            y_sum = np.zeros_like(ux, dtype=np.float64)
            cnt = np.zeros_like(ux, dtype=np.float64)
            e_sq_sum = np.zeros_like(ux, dtype=np.float64)
            e_cnt = np.zeros_like(ux, dtype=np.float64)
            for i, g in enumerate(inv):
                y_sum[g] += y[i]
                cnt[g] += 1.0
                if np.isfinite(e[i]):
                    e_sq_sum[g] += e[i] ** 2
                    e_cnt[g] += 1.0
            y = y_sum / np.clip(cnt, 1.0, None)
            # Proper error propagation for averaged duplicates:
            # sigma_avg = sqrt(sum(sigma_i^2)) / N
            e = np.where(
                e_cnt > 0,
                np.sqrt(e_sq_sum) / np.clip(e_cnt, 1.0, None),
                np.nan,
            )
            x = ux

        if x.size < min_points:
            raise ValueError(f"{name}: 去重后有效点数不足（<{min_points}）。")
        return x, y, e

    def resolve_external_x_axis(self, path, profile, *, mode=None, wavelength_a=None):
        """Resolve an external axis without silently relabelling unknown/2theta data as Q."""
        selected = (
            str(mode).strip().lower()
            if mode is not None
            else str(
                getattr(self, "t3_x_mode", None).get()
                if getattr(self, "t3_x_mode", None) is not None
                else "auto"
            ).strip().lower()
        )
        if selected not in {"auto", "q_a^-1", "two_theta_deg", "chi_deg"}:
            raise ValueError(f"未知外部 X轴模式: {selected}")

        x = np.asarray(profile.get("x"), dtype=np.float64)
        if x.ndim != 1 or x.size < 1 or not np.all(np.isfinite(x)):
            raise ValueError("外部 X轴必须是一维有限数值。")

        def canonical_q_unit(value):
            if _core_canonicalize_q_unit is not None:
                canonical = _core_canonicalize_q_unit(value)
                if canonical == "A^-1":
                    return "a^-1"
                if canonical == "nm^-1":
                    return "nm^-1"
                if canonical == "m^-1":
                    return "m^-1"
                return None

            text = unicodedata.normalize("NFKC", str(value or "").strip().lower())
            text = text.replace("å", "angstrom").replace("Å", "angstrom")
            text = re.sub(r"(?<=[a-z])(?:−|–|—)1", "^-1", text)
            text = (
                text
                .replace("⁰", "0")
                .replace("¹", "1")
                .replace("²", "2")
                .replace("³", "3")
                .replace("⁴", "4")
                .replace("⁵", "5")
                .replace("⁶", "6")
                .replace("⁷", "7")
                .replace("⁸", "8")
                .replace("⁹", "9")
                .replace("⁻", "-")
                .replace("−", "-")
                .replace("–", "-")
                .replace("—", "-")
            )
            matching = {"(": ")", "[": "]", "{": "}"}
            stack = []
            for char in text:
                if char in matching:
                    stack.append(matching[char])
                elif char in matching.values():
                    if not stack or stack.pop() != char:
                        return None
            if stack:
                return None
            if text.startswith("q") and (len(text) == 1 or not text[1].isalnum()):
                prefix = re.match(r"^q\s*(?:[_:\-]\s*)?", text)
                text = text[prefix.end() :] if prefix is not None else text[1:]
            if text and text[:1] in "([{":
                closer = matching[text[0]]
                if not text.endswith(closer):
                    return None
                text = text[1:-1].strip()
            unit = r"(?:a|angstrom|nm|m)"
            matched = re.fullmatch(rf"1\s*/\s*({unit})", text)
            if matched is None:
                matched = re.fullmatch(rf"({unit})\s*(?:\^\s*)?-\s*1", text)
            if matched is None:
                matched = re.fullmatch(rf"(?:inverse|inv)\s*({unit})", text)
            if matched is None:
                return None
            return (
                "nm^-1"
                if matched.group(1) == "nm"
                else "m^-1"
                if matched.group(1) == "m"
                else "a^-1"
            )

        raw_name = str(profile.get("x_col", "")).strip()
        normalized_name = unicodedata.normalize("NFKC", raw_name).lower()
        normalized_name = (
            normalized_name.replace("å", "angstrom")
            .replace("Å", "angstrom")
            .replace("−", "-")
            .replace("–", "-")
        )
        name = re.sub(r"[^a-z0-9]+", "", normalized_name)
        fname = Path(path).name.lower()
        named_axis = None
        q_unit = None
        axis_kind = (
            _core_q_axis_kind(raw_name)
            if _core_q_axis_kind is not None
            else (
                "two_theta"
                if "2theta" in name or "twotheta" in name
                else "chi"
                if "chi" in name
                else "q"
                if name.startswith("q")
                else "unknown"
            )
        )
        profile_unit = profile.get("x_unit")
        raw_unit_hint = profile.get("x_unit_raw")
        if profile_unit is not None and str(profile_unit).strip():
            q_unit = canonical_q_unit(profile_unit)
            if q_unit is None:
                raise ValueError(
                    f"外部 Q 轴单位不受支持: {profile_unit!r}；"
                    "仅支持明确的 A^-1、nm^-1 或 m^-1。"
                )
            # The parser's x_unit contract is stronger than a misleading column
            # name or filename suffix: it explicitly identifies a Q axis.
            named_axis = "q_a^-1"
        elif axis_kind == "q" or (
            axis_kind == "unknown"
            and raw_unit_hint is not None
            and str(raw_unit_hint).strip()
        ):
            # A parser hint is diagnostic only.  Revalidate the complete
            # source header so malformed delimiters cannot be trimmed into a
            # valid unit by the legacy workbench path.
            q_unit = canonical_q_unit(raw_name)
            if q_unit is None:
                raise ValueError(
                    f"Q轴单位未知或歧义: {raw_name!r}；"
                    "必须明确为 A^-1/nm^-1/m^-1 的倒数单位（^-1、1/unit 或 inverse/inv）。"
                )
            named_axis = "q_a^-1"
        elif axis_kind == "two_theta":
            named_axis = "two_theta_deg"
        elif axis_kind == "chi":
            named_axis = "chi_deg"

        # A semantic column header is stronger evidence than a file suffix.
        detected = named_axis
        if detected is None and fname.endswith(".chi"):
            detected = "chi_deg"

        if selected == "auto":
            if detected is None:
                raise ValueError(
                    "无法可靠识别外部 X轴；请选择 q_A^-1、two_theta_deg 或 chi_deg，禁止默认冒充 Q。"
                )
            selected = detected
        elif named_axis is not None and selected != named_axis:
            raise ValueError(
                "外部 X轴命名与显式模式冲突: "
                f"named={named_axis}, selected={selected}；禁止跨物理轴重标记。"
            )

        if selected == "chi_deg":
            return x, "Chi_deg", "none"
        if selected == "q_a^-1":
            if q_unit is None:
                raise ValueError("Q轴单位未知或歧义；必须明确为 A^-1、nm^-1 或 m^-1。")
            if q_unit == "nm^-1":
                return x / 10.0, "Q_A^-1", "q_nm^-1_to_q_a^-1"
            if q_unit == "m^-1":
                return x * 1.0e-10, "Q_A^-1", "q_m^-1_to_q_a^-1"
            return x, "Q_A^-1", "none"

        raw_wavelength = wavelength_a
        if raw_wavelength is None:
            var = getattr(self, "t3_wavelength_a", None)
            raw_wavelength = var.get() if var is not None else ""
        try:
            wl_a = float(str(raw_wavelength).strip())
        except (TypeError, ValueError) as exc:
            raise ValueError("2theta 转 Q 必须显式提供可靠波长 wavelength (Å)。") from exc
        if not np.isfinite(wl_a) or wl_a <= 0:
            raise ValueError("2theta 转 Q 必须显式提供 > 0 的可靠波长 wavelength (Å)。")
        if np.any(x < 0) or np.any(x >= 180):
            raise ValueError("2theta 必须位于 [0, 180) degree。")
        q = 4.0 * np.pi * np.sin(np.deg2rad(x / 2.0)) / wl_a
        return q, "Q_A^-1", "two_theta_deg_to_q_a^-1"

    def prepare_external_profile_axis(self, path, profile, *, mode=None, wavelength_a=None):
        converted = dict(profile)
        x, label, conversion = self.resolve_external_x_axis(
            path,
            converted,
            mode=mode,
            wavelength_a=wavelength_a,
        )
        converted["x"] = x
        converted["x_label"] = label
        converted["x_conversion"] = conversion
        return converted

    def assert_external_profile_axis_compatible(self, sample_profile, reference_profile, name):
        """Fail closed before aligning/subtracting profiles on different physical axes."""
        sample_label = str(sample_profile.get("x_label", "")).strip()
        reference_label = str(reference_profile.get("x_label", "")).strip()
        sample_conversion = str(sample_profile.get("x_conversion", "")).strip()
        reference_conversion = str(reference_profile.get("x_conversion", "")).strip()
        allowed = {
            "Q_A^-1": {
                "none",
                "two_theta_deg_to_q_a^-1",
                "q_nm^-1_to_q_a^-1",
                "q_m^-1_to_q_a^-1",
            },
            "Chi_deg": {"none"},
        }
        if sample_label not in allowed or sample_conversion not in allowed[sample_label]:
            raise ValueError(
                f"sample 外部物理轴/转换无效: {sample_label}/{sample_conversion or 'missing'}"
            )
        if reference_label not in allowed or reference_conversion not in allowed[reference_label]:
            raise ValueError(
                f"{name} 外部物理轴/转换无效: "
                f"{reference_label}/{reference_conversion or 'missing'}"
            )
        if sample_label != reference_label:
            raise ValueError(
                f"禁止跨物理轴相减: sample={sample_label}, {name}={reference_label}"
            )

    def infer_external_x_label(self, path, profile):
        """Compatibility wrapper; validation and conversion live in resolve_external_x_axis."""
        _x, label, _conversion = self.resolve_external_x_axis(path, profile)
        return label

    def parse_mode_outputs(self, outputs_raw):
        if outputs_raw is None:
            return []
        if isinstance(outputs_raw, (int, float, np.number)) and not np.isfinite(outputs_raw):
            return []

        s = str(outputs_raw).strip()
        if not s or s.lower() in {"nan", "none", "null"}:
            return []

        out = []
        for part in s.split("|"):
            item = str(part).strip()
            if not item:
                continue
            m = re.match(
                r"^(1d_full|1d_sector(?:\[[^\]]+\])?|1d_sector_sum|radial_chi)\s*:\s*(.+)$",
                item,
                flags=re.IGNORECASE,
            )
            if m:
                item = m.group(2).strip()
            item = re.sub(r"\(existing\)\s*$", "", item, flags=re.IGNORECASE).strip()
            if item:
                out.append(item)
        return out

    def collect_external_meta_rows(self, df):
        if df is None or df.empty:
            return [], {}

        col_map = {}
        for c in df.columns:
            col_map[self._norm_key(c)] = c

        def pick(names):
            for n in names:
                if n in col_map:
                    return col_map[n]
            return None

        file_col = pick(["file", "filename", "name", "path", "sample", "samplename"])
        outputs_col = pick(["outputs", "output", "result", "results"])
        if file_col is None and outputs_col is None:
            raise ValueError("metadata CSV 缺少文件列（file/filename/name/path）或输出列（outputs）。")

        exp_col = pick(["exp", "exposure", "exposuretime", "exposures", "counttime", "time", "exposures"])
        mon_col = pick(["i0", "mon", "monitor", "beammonitor", "flux"])
        trans_col = pick(["trans", "transmission", "sampletransmission", "abs"])
        thk_mm_col = pick(["thkmm", "thicknessmm", "thickness", "dmm", "calcthkmm", "fixedthicknessmm"])
        thk_cm_col = pick(["thkcm", "thicknesscm", "dcm"])

        out_map = {}
        rows = []
        for _, row in df.iterrows():
            names = []

            if file_col is not None:
                raw_file = str(row.get(file_col, "")).strip()
                if raw_file:
                    names.append(raw_file)
            if outputs_col is not None:
                names.extend(self.parse_mode_outputs(row.get(outputs_col)))

            uniq_names = []
            seen = set()
            for nm in names:
                nm_s = str(nm).strip()
                if not nm_s:
                    continue
                nk = nm_s.lower()
                if nk in seen:
                    continue
                seen.add(nk)
                uniq_names.append(nm_s)

            if not uniq_names:
                continue

            raw_exp = row.get(exp_col) if exp_col is not None else None
            raw_mon = row.get(mon_col) if mon_col is not None else None
            raw_trans = row.get(trans_col) if trans_col is not None else None
            raw_thk_mm = row.get(thk_mm_col) if thk_mm_col is not None else None
            raw_thk_cm = row.get(thk_cm_col) if thk_cm_col is not None else None

            exp = self._extract_float(raw_exp)
            mon = self._extract_float(raw_mon)
            trans = self._extract_float(raw_trans)
            if trans is not None:
                trans = self._normalize_transmission(trans, raw=raw_trans, key=trans_col)

            thk_mm = self._extract_float(raw_thk_mm)
            if thk_mm is None:
                thk_cm = self._extract_float(raw_thk_cm)
                if thk_cm is not None:
                    thk_mm = thk_cm * 10.0

            meta = {"exp": exp, "mon": mon, "trans": trans, "thk_mm": thk_mm}
            for nm in uniq_names:
                p = Path(nm)
                aliases = {str(nm).lower(), p.name.lower(), p.stem.lower()}
                for a in aliases:
                    if a:
                        out_map[a] = meta
                rows.append({
                    "file": str(nm).strip(),
                    "exp": exp if exp is not None else np.nan,
                    "i0": mon if mon is not None else np.nan,
                    "trans": trans if trans is not None else np.nan,
                    "thk_mm": thk_mm if thk_mm is not None else np.nan,
                })

        if rows:
            df_rows = pd.DataFrame(rows)
            if "file" in df_rows.columns:
                df_rows["file"] = df_rows["file"].astype(str).str.strip()
                df_rows = df_rows[df_rows["file"] != ""]
                df_rows["_k"] = df_rows["file"].str.lower()
                df_rows = df_rows.drop_duplicates(subset=["_k"], keep="last").drop(columns=["_k"])
            rows = df_rows.to_dict("records")

        return rows, out_map

    def export_tab3_metadata_from_report(self, report_csv_path, stamp=None):
        report_path = Path(report_csv_path)
        if not report_path.exists():
            raise FileNotFoundError(f"未找到报告文件: {report_path}")

        try:
            df = pd.read_csv(report_path, sep=None, engine="python")
        except Exception:
            df = pd.read_csv(report_path)

        rows, _ = self.collect_external_meta_rows(df)
        if not rows:
            raise ValueError("未从报告中提取到可用 metadata 行。")

        out_df = pd.DataFrame(rows)
        for c in ["file", "exp", "i0", "trans", "thk_mm"]:
            if c not in out_df.columns:
                out_df[c] = np.nan
        out_df = out_df[["file", "exp", "i0", "trans", "thk_mm"]]

        out_df["file"] = out_df["file"].astype(str).str.strip()
        out_df = out_df[out_df["file"] != ""]
        if out_df.empty:
            raise ValueError("metadata 行为空：未识别到文件名。")

        out_df["_k"] = out_df["file"].str.lower()
        out_df = out_df.drop_duplicates(subset=["_k"], keep="last").drop(columns=["_k"])
        out_df = out_df.sort_values("file").reset_index(drop=True)

        if not stamp:
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        out_dir = report_path.parent
        out_stamp = out_dir / f"metadata_for_tab3_{stamp}.csv"
        out_latest = out_dir / "metadata.csv"
        out_df.to_csv(out_stamp, index=False, encoding="utf-8-sig")
        out_df.to_csv(out_latest, index=False, encoding="utf-8-sig")
        return out_stamp, out_latest, int(len(out_df))

    def t3_make_meta_from_batch_report(self):
        try:
            report_path = filedialog.askopenfilename(
                filetypes=[("Batch Report", "batch_report_*.csv"), ("CSV", "*.csv"), ("All Files", "*.*")]
            )
            if not report_path:
                return
            out_stamp, out_latest, n_rows = self.export_tab3_metadata_from_report(report_path)
            self.t3_meta_csv_path.set(str(out_latest))
            messagebox.showinfo(
                "metadata 已生成",
                (
                    f"已从报告生成 metadata。\n"
                    f"行数: {n_rows}\n"
                    f"时间戳文件: {out_stamp.name}\n"
                    f"默认文件: {out_latest.name}\n"
                    f"Tab3 将使用: {out_latest}"
                ),
            )
        except Exception as e:
            self.show_error("msg_input_error_title", f"{e}\n{traceback.format_exc()}")

    def load_external_meta_map(self, csv_path):
        if not csv_path:
            return {}

        try:
            df = pd.read_csv(csv_path, sep=None, engine="python")
        except Exception:
            df = pd.read_csv(csv_path)

        if df is None or df.empty:
            return {}
        _, out_map = self.collect_external_meta_rows(df)
        return out_map

    def get_external_meta_for_file(self, meta_map, file_path):
        if not meta_map:
            return None
        p = Path(file_path)

        def norm_path(s):
            return str(s).strip().replace("\\", "/").lower()

        full_key = norm_path(file_path)
        if full_key in meta_map:
            return meta_map[full_key]

        # 兼容 metadata 使用相对路径（例如 sector_01/sample.dat），而实际文件是绝对路径。
        suffix_hits = []
        for k in meta_map.keys():
            ks = norm_path(k)
            if "/" not in ks:
                continue
            if full_key.endswith("/" + ks) or full_key.endswith(ks):
                suffix_hits.append((len(ks), k))
        if suffix_hits:
            suffix_hits.sort(reverse=True)
            return meta_map[suffix_hits[0][1]]

        candidates = [p.name.lower(), p.stem.lower()]
        for c in candidates:
            if c in meta_map:
                return meta_map[c]
        return None

    def parse_external_1d_header_meta(self, file_path):
        meta = {}
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                for _ in range(200):
                    line = f.readline()
                    if not line:
                        break
                    s = line.strip()
                    if not s:
                        continue
                    if not s.startswith(("#", ";", "//")):
                        break
                    s = s.lstrip("#;/ ").strip()
                    if not s:
                        continue
                    if "=" in s:
                        k, v = s.split("=", 1)
                    elif ":" in s:
                        k, v = s.split(":", 1)
                    else:
                        parts = s.split(None, 1)
                        if len(parts) != 2:
                            continue
                        k, v = parts
                    nk = self._norm_key(k)
                    if nk:
                        meta[nk] = v.strip()
        except Exception:
            return {"exp": None, "mon": None, "trans": None, "thk_mm": None}

        exp_raw, exp_key = self.meta_get_raw(meta, ["exposuretime", "counttime", "acqtime", "exposure", "time", "exp"])
        mon_raw, _ = self.meta_get_raw(meta, ["monitor", "beammonitor", "ionchamber", "mon", "i0", "flux"])
        trans_raw, trans_key = self.meta_get_raw(meta, ["sampletransmission", "transmission", "trans", "abs"])
        thk_raw, _ = self.meta_get_raw(meta, ["thkmm", "thicknessmm", "thickness", "dmm"])

        exp = self._extract_float(exp_raw)
        if exp is not None:
            tag = f"{exp_key or ''} {exp_raw or ''}".lower()
            if "ms" in tag:
                exp /= 1000.0
            elif "us" in tag:
                exp /= 1_000_000.0
        mon = self._extract_float(mon_raw)
        trans = self._extract_float(trans_raw)
        if trans is not None:
            trans = self._normalize_transmission(trans, raw=trans_raw, key=trans_key)
        thk_mm = self._extract_float(thk_raw)

        return {"exp": exp, "mon": mon, "trans": trans, "thk_mm": thk_mm}

    def align_profile_to_x(self, x_target, ref_profile, name):
        x = np.asarray(x_target, dtype=np.float64)
        if not np.all(np.isfinite(x)):
            raise ValueError(f"{name} 目标 x 网格包含非有限值。")

        xr, yr, er = self._regularize_xy_triplet(
            ref_profile["x"],
            _profile_intensity(ref_profile),
            ref_profile.get(
                "uncertainty",
                ref_profile.get("err_abs", ref_profile.get("err_rel")),
            ),
            min_points=2,
            name=name,
        )

        if xr.size == x.size and np.allclose(xr, x, rtol=1e-7, atol=1e-9, equal_nan=False):
            y = yr
            e = er
        else:
            y = np.interp(x, xr, yr, left=np.nan, right=np.nan)
            finite_err = np.isfinite(er)
            if np.sum(finite_err) >= 2:
                e = np.interp(x, xr[finite_err], er[finite_err], left=np.nan, right=np.nan)
            else:
                e = np.full_like(y, np.nan)

        outside = int(np.sum(~np.isfinite(y)))
        return y, e, outside

    def _explicit_raw_fallback_value(self, value, name, *, transmission=False):
        raw = str(value).strip() if value is not None else ""
        if not raw:
            raise ValueError(f"raw流程缺少 {name}；必须由 metadata/header 提供或显式输入 explicit fallback。")
        try:
            parsed = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"raw流程 {name} 显式参数不是有效数值。") from exc
        if not np.isfinite(parsed) or parsed <= 0:
            raise ValueError(f"raw流程 {name} 显式参数必须 > 0。")
        if transmission and parsed > 1:
            raise ValueError("raw流程 T 显式参数必须位于 (0, 1]。")
        return parsed

    def resolve_external_sample_params(self, file_path, meta_map, monitor_mode):
        meta = self.get_external_meta_for_file(meta_map, file_path)
        hmeta = self.parse_external_1d_header_meta(file_path)

        exp = None
        mon = None
        trans = None
        thk_mm_meta = None
        source = "fixed"

        if meta is not None:
            if meta.get("exp") is not None:
                exp = meta["exp"]
            if meta.get("mon") is not None:
                mon = meta["mon"]
            if meta.get("trans") is not None:
                trans = meta["trans"]
            thk_mm_meta = meta.get("thk_mm")
            source = "meta"

        if hmeta is not None:
            if exp is None and hmeta.get("exp") is not None:
                exp = hmeta["exp"]
                if source != "meta":
                    source = "header"
            if mon is None and hmeta.get("mon") is not None:
                mon = hmeta["mon"]
                if source != "meta":
                    source = "header"
            if trans is None and hmeta.get("trans") is not None:
                trans = hmeta["trans"]
                if source != "meta":
                    source = "header"
            if thk_mm_meta is None and hmeta.get("thk_mm") is not None:
                thk_mm_meta = hmeta["thk_mm"]
                if source == "fixed":
                    source = "header"

        used_explicit = False
        if exp is None:
            exp = self._explicit_raw_fallback_value(self.t3_sample_exp.get(), "sample exp")
            used_explicit = True
        if mon is None:
            mon = self._explicit_raw_fallback_value(self.t3_sample_i0.get(), "sample I0")
            used_explicit = True
        if trans is None:
            trans = self._explicit_raw_fallback_value(
                self.t3_sample_t.get(), "sample T", transmission=True
            )
            used_explicit = True
        if used_explicit:
            source = "fixed_explicit" if source == "fixed" else f"{source}+fixed_explicit"

        norm = self.compute_norm_factor(exp, mon, trans, monitor_mode)
        return {
            "exp": exp,
            "mon": mon,
            "trans": trans,
            "norm": norm,
            "thk_mm_meta": thk_mm_meta,
            "source": source,
        }

    def resolve_external_bg_norm(self, bg_path, monitor_mode):
        """Resolve raw BG normalization from its header or explicit GUI fallbacks."""
        header = self.parse_external_1d_header_meta(bg_path) if bg_path else {}
        header = header or {}
        exp = header.get("exp")
        mon = header.get("mon")
        trans = header.get("trans")
        used_explicit = False
        if exp is None:
            exp = self._explicit_raw_fallback_value(self.t3_bg_exp.get(), "BG exp")
            used_explicit = True
        if mon is None:
            mon = self._explicit_raw_fallback_value(self.t3_bg_i0.get(), "BG I0")
            used_explicit = True
        if trans is None:
            trans = self._explicit_raw_fallback_value(
                self.t3_bg_t.get(), "BG T", transmission=True
            )
            used_explicit = True
        norm = self.compute_norm_factor(exp, mon, trans, monitor_mode)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("raw流程下 BG 归一化因子无效，请检查 BG exp/i0/T。")
        return norm, ("header+explicit" if used_explicit else "header")

    def _read_k_for_preflight(self):
        """Return a finite positive K or a user-facing fail-closed reason."""
        try:
            value = float(self.global_vars["k_factor"].get())
        except (TypeError, ValueError, tk.TclError):
            return np.nan, self.tr("warn_k_missing_invalid")
        if not np.isfinite(value):
            return np.nan, self.tr("warn_k_missing_invalid")
        if value <= 0:
            return value, self.tr("warn_k_le_zero")
        return value, None

    def dry_run_external_1d(self):
        if not self.t3_files:
            self.show_info("msg_preview_title", self.tr("msg_t3_queue_empty"))
            return

        rows = []
        files, _queue_changed = self.normalize_t3_queue()
        failed_files = 0
        risky_files = 0
        pipeline_mode = self.t3_pipeline_mode.get().strip().lower()
        mode = self.t3_corr_mode.get()
        output_format = str(
            getattr(self, "t3_output_format", None).get()
            if getattr(self, "t3_output_format", None) is not None
            else "tsv"
        ).strip().lower()
        k, k_parse_error = self._read_k_for_preflight()
        try:
            thk_mm = float(self.t3_fixed_thk.get())
        except (TypeError, ValueError, tk.TclError):
            thk_mm = np.nan
        monitor_mode = self.get_monitor_mode()
        warnings = []
        k_trust_error = None
        thickness_gate_error = None
        buffer_gate_error = None
        fluorescence_gate_error = None
        resume_gate_error = None
        active_calibration_context = None

        if k_parse_error is not None:
            k_trust_error = k_parse_error
            warnings.append(k_parse_error)
        else:
            try:
                active_calibration_context = self.require_trusted_k_for_external(
                    k, pipeline_mode=pipeline_mode, monitor_mode=monitor_mode
                )
            except ValueError as exc:
                k_trust_error = str(exc)
                warnings.append(k_trust_error)
        if mode not in {"k_over_d", "k_only"}:
            thickness_gate_error = f"Unknown correction mode: {mode}"
            warnings.append(thickness_gate_error)
        elif mode == "k_over_d" and (not np.isfinite(thk_mm) or thk_mm <= 0):
            thickness_gate_error = self.tr("warn_kd_thk_le_zero")
            warnings.append(thickness_gate_error)

        resume_var = getattr(self, "t3_resume_enabled", None)
        if resume_var is not None and bool(resume_var.get()):
            resume_gate_error = (
                "Legacy exists-only resume is disabled for formal Tab3 output; "
                "use overwrite after auditing the destination."
            )
            warnings.append(resume_gate_error)

        buffer_var = getattr(self, "t3_buffer_enabled", None)
        buffer_enabled = bool(buffer_var.get()) if buffer_var is not None else False
        fluo_var = getattr(self, "t3_fluo_enabled", None)
        fluorescence_enabled = bool(fluo_var.get()) if fluo_var is not None else False
        buffer_info = {"enabled": False, "profile": None}
        try:
            buffer_info = self.prepare_external_buffer(
                pipeline_mode=pipeline_mode,
                calibration_context=active_calibration_context,
                k_factor=k,
            )
        except (OSError, RuntimeError, TypeError, ValueError, tk.TclError) as exc:
            buffer_gate_error = str(exc)
            warnings.append(buffer_gate_error)

        try:
            self.prepare_workbench_fluorescence(
                source="t3",
                pipeline_mode=pipeline_mode,
                calibration_context=active_calibration_context,
                k_factor=k,
            )
        except (OSError, RuntimeError, TypeError, ValueError, tk.TclError) as exc:
            fluorescence_gate_error = str(exc)
            warnings.append(fluorescence_gate_error)

        meta_map = {}
        bg_prof = None
        dark_prof = None
        bg_norm = np.nan
        if pipeline_mode == "raw":
            meta_path = self.t3_meta_csv_path.get().strip()
            if meta_path:
                try:
                    meta_map = self.load_external_meta_map(meta_path)
                except Exception as e:
                    warnings.append(self.tr("warn_meta_read_fail").format(e=e))
            else:
                warnings.append(self.tr("warn_raw_no_meta"))

            bg_path = self.t3_bg1d_path.get().strip()
            if not bg_path:
                warnings.append(self.tr("warn_raw_no_bg1d"))
            else:
                try:
                    bg_prof = self.prepare_external_profile_axis(
                        bg_path, self.read_external_1d_profile(bg_path)
                    )
                    if active_calibration_context is not None:
                        self.require_external_profile_operator_provenance(
                            bg_prof, active_calibration_context, "BG"
                        )
                except Exception as e:
                    warnings.append(self.tr("warn_bg1d_read_fail").format(e=e))

            dark_path = self.t3_dark1d_path.get().strip()
            if dark_path:
                try:
                    dark_prof = self.prepare_external_profile_axis(
                        dark_path, self.read_external_1d_profile(dark_path)
                    )
                    if active_calibration_context is not None:
                        self.require_external_profile_operator_provenance(
                            dark_prof, active_calibration_context, "Dark"
                        )
                except Exception as e:
                    warnings.append(self.tr("warn_dark1d_read_fail").format(e=e))

            if bg_path:
                try:
                    bg_norm, _bg_norm_source = self.resolve_external_bg_norm(
                        bg_path, monitor_mode
                    )
                except Exception as exc:
                    warnings.append(str(exc))

        for fp in files:
            try:
                prof = self.prepare_external_profile_axis(
                    fp, self.read_external_1d_profile(fp)
                )
                self.require_relative_external_profile_for_scaling(
                    prof,
                    Path(fp).name,
                    correction_mode=mode,
                    apply_buffer=buffer_enabled,
                    apply_fluorescence=fluorescence_enabled,
                )
                x_label = prof["x_label"]
                x_conversion = prof["x_conversion"]
                self.validate_output_format_for_axis(output_format, x_label)
                if active_calibration_context is not None:
                    self.require_external_profile_operator_provenance(
                        prof, active_calibration_context, Path(fp).name
                    )
                status = self.tr("status_ok")
                reason = ""
                norm_s = np.nan
                thk_used = np.nan
                meta_src = "-"
                outside_bg = 0
                outside_dark = 0
                outside_buffer = 0

                if buffer_info["enabled"]:
                    buffer_profile = buffer_info["profile"]
                    self.assert_external_profile_axis_compatible(
                        prof, buffer_profile, "Buffer"
                    )
                    _, _, outside_buffer = self.align_profile_to_x(
                        prof["x"], buffer_profile, "Buffer"
                    )
                    if outside_buffer > 0:
                        raise ValueError(
                            f"sample grid has {outside_buffer} point(s) outside Buffer range"
                        )

                if pipeline_mode == "raw":
                    sp = self.resolve_external_sample_params(fp, meta_map, monitor_mode)
                    norm_s = sp["norm"]
                    meta_src = sp["source"]
                    if not np.isfinite(norm_s) or norm_s <= 0:
                        status = self.tr("status_fail")
                        reason = self.tr("reason_norm_invalid")
                    else:
                        if mode == "k_over_d":
                            thk_use_mm = thk_mm
                            if self.t3_use_meta_thk.get() and sp["thk_mm_meta"] is not None:
                                thk_use_mm = float(sp["thk_mm_meta"])
                            thk_used = thk_use_mm / 10.0 if np.isfinite(thk_use_mm) else np.nan
                            if not np.isfinite(thk_used) or thk_used <= 0:
                                status = self.tr("status_fail")
                                reason = self.tr("reason_thk_invalid")
                        else:
                            thk_used = np.nan

                        if status == self.tr("status_ok") and bg_prof is not None:
                            self.assert_external_profile_axis_compatible(prof, bg_prof, "BG")
                            _, _, outside_bg = self.align_profile_to_x(prof["x"], bg_prof, "BG")
                            if outside_bg > 0:
                                risky_files += 1
                        if status == self.tr("status_ok") and dark_prof is not None:
                            self.assert_external_profile_axis_compatible(prof, dark_prof, "Dark")
                            _, _, outside_dark = self.align_profile_to_x(prof["x"], dark_prof, "Dark")
                            if outside_dark > 0:
                                risky_files += 1

                if status != self.tr("status_ok"):
                    failed_files += 1

                rows.append({
                    "File": Path(fp).name,
                    "Points": len(prof["x"]),
                    "XCol": prof.get("x_col", ""),
                    "ICol": prof.get("i_col", ""),
                    "ErrCol": prof.get("err_col", ""),
                    "XLabel": x_label,
                    "XConversion": x_conversion,
                    "Norm_s": norm_s,
                    "Thk_cm": thk_used,
                    "MetaSrc": meta_src,
                    "BG_OutsidePts": outside_bg,
                    "Dark_OutsidePts": outside_dark,
                    "Buffer_OutsidePts": outside_buffer,
                    "Status": status,
                    "Reason": reason,
                })
            except Exception as e:
                failed_files += 1
                rows.append({
                    "File": Path(fp).name,
                    "Points": 0,
                    "XCol": "",
                    "ICol": "",
                    "ErrCol": "",
                    "XLabel": "",
                    "Norm_s": np.nan,
                    "Thk_cm": np.nan,
                    "MetaSrc": "-",
                    "BG_OutsidePts": 0,
                    "Dark_OutsidePts": 0,
                    "Buffer_OutsidePts": 0,
                    "Status": self.tr("status_fail"),
                    "Reason": str(e),
                })

        if any(
            error is not None
            for error in (
                k_trust_error,
                thickness_gate_error,
                buffer_gate_error,
                fluorescence_gate_error,
                resume_gate_error,
            )
        ):
            failed_files = max(failed_files, len(files))


        gate = self._evaluate_preflight_gate(
            total_files=len(files),
            failed_files=failed_files,
            warnings_count=len(warnings),
            risky_files=risky_files,
        )
        self._record_workbench_preflight("t3", gate)

        top = tk.Toplevel(self.root)
        top.title(self.tr("title_t3_dryrun"))
        txt = tk.Text(top, font=self._get_ui_font(9))
        txt.pack(fill="both", expand=True)
        self._register_native_widget(txt)
        preflight_text = self._preflight_label_text(gate)
        start = txt.index(tk.END)
        txt.insert(tk.END, preflight_text + "\n")
        level_tag = f"preflight_{gate.level}"
        if level_tag in ("preflight_READY", "preflight_CAUTION", "preflight_BLOCKED"):
            txt.tag_add(level_tag, start, txt.index(tk.END))
        txt.insert(tk.END, f"{self.tr('pre_k_factor')} {k}\n")
        txt.insert(tk.END, f"{self.tr('pre_pipeline')} {pipeline_mode}\n")
        txt.insert(tk.END, f"{self.tr('pre_corr_mode')} {mode}\n")
        txt.insert(tk.END, f"{self.tr('pre_fixed_thk')} {thk_mm}\n")
        txt.insert(tk.END, f"{self.tr('pre_x_mode')} {self.t3_x_mode.get()}\n")
        if pipeline_mode == "raw":
            txt.insert(tk.END, f"{self.tr('pre_i0_semantic')} {monitor_mode} (norm={self.monitor_norm_formula(monitor_mode)})\n")
            txt.insert(tk.END, f"BG_Norm: {bg_norm if np.isfinite(bg_norm) else 'NaN'}\n")
        txt.insert(tk.END, "-" * 80 + "\n")
        if warnings:
            txt.insert(tk.END, f"{self.tr('pre_warning_header')}\n")
            for w in warnings:
                txt.insert(tk.END, f"- {w}\n")
            txt.insert(tk.END, "-" * 80 + "\n")
        else:
            txt.insert(tk.END, f"{self.tr('pre_pass_t3')}\n")
            txt.insert(tk.END, "-" * 80 + "\n")
        txt.insert(tk.END, pd.DataFrame(rows).to_string(index=False))

    def run_external_1d_batch(self):
        self._reset_workbench_job_state("t3")
        try:
            self._set_workbench_job_state("t3", "running")
            files, _queue_changed = self.normalize_t3_queue()
            if bool(self.t3_resume_enabled.get()):
                raise ValueError(
                    "Tab3 formal output does not permit legacy exists-only resume."
                )
            if not files:
                raise ValueError("队列为空：请先添加外部1D文件。")
            # Approval must bind the final normalized queue.  Duplicate removal
            # invalidates any approval that was made for the old queue.
            self._require_current_workbench_preflight("t3")

            k = float(self.global_vars["k_factor"].get())
            if not np.isfinite(k) or k <= 0:
                raise ValueError("K 因子无效（必须 > 0）。")

            pipeline_mode = self.t3_pipeline_mode.get().strip().lower()
            if pipeline_mode not in ("scaled", "raw"):
                raise ValueError(f"未知流程模式: {pipeline_mode}")

            corr_mode = self.t3_corr_mode.get().strip().lower()
            if corr_mode not in ("k_over_d", "k_only"):
                raise ValueError(f"未知校正模式: {corr_mode}")

            fixed_thk_mm = float(self.t3_fixed_thk.get())
            if corr_mode == "k_over_d" and fixed_thk_mm <= 0:
                raise ValueError("K/d 模式下固定厚度必须 > 0 mm。")

            fixed_thk_cm = fixed_thk_mm / 10.0 if corr_mode == "k_over_d" else np.nan
            scale_factor_global = (k / fixed_thk_cm) if corr_mode == "k_over_d" else k
            monitor_mode = self.get_monitor_mode()
            active_calibration_context = self.require_trusted_k_for_external(
                k, pipeline_mode=pipeline_mode, monitor_mode=monitor_mode
            )
            buffer_info = self.prepare_external_buffer(
                pipeline_mode=pipeline_mode,
                calibration_context=active_calibration_context,
                k_factor=k,
            )
            buffer_audit = self.external_buffer_audit_payload(buffer_info)
            fluorescence_info = self.prepare_workbench_fluorescence(
                source="t3",
                pipeline_mode=pipeline_mode,
                calibration_context=active_calibration_context,
                k_factor=k,
            )
            fluorescence_audit = self.external_fluorescence_audit_payload(
                fluorescence_info
            )

            meta_map = {}
            bg_prof = None
            dark_prof = None
            bg_norm = np.nan
            if pipeline_mode == "raw":
                meta_path = self.t3_meta_csv_path.get().strip()
                if meta_path:
                    meta_map = self.load_external_meta_map(meta_path)

                bg_path = self.t3_bg1d_path.get().strip()
                if not bg_path:
                    raise ValueError("raw流程必须提供 BG 1D 文件。")
                bg_prof = self.prepare_external_profile_axis(
                    bg_path, self.read_external_1d_profile(bg_path)
                )
                self.require_external_profile_operator_provenance(
                    bg_prof, active_calibration_context, "BG"
                )

                dark_path = self.t3_dark1d_path.get().strip()
                if dark_path:
                    dark_prof = self.prepare_external_profile_axis(
                        dark_path, self.read_external_1d_profile(dark_path)
                    )
                    self.require_external_profile_operator_provenance(
                        dark_prof, active_calibration_context, "Dark"
                    )

                bg_norm, _bg_norm_source = self.resolve_external_bg_norm(
                    bg_path, monitor_mode
                )

            custom_out_root = self.t3_output_root.get().strip() if hasattr(self, "t3_output_root") else ""
            if custom_out_root:
                out_root = Path(custom_out_root).expanduser()
                out_root.mkdir(parents=True, exist_ok=True)
            else:
                out_root = Path(files[0]).parent
            out_dir = out_root / "processed_external_1d_abs"
            report_dir = out_root / "processed_external_1d_reports"
            out_dir.mkdir(parents=True, exist_ok=True)
            report_dir.mkdir(parents=True, exist_ok=True)

            resume = bool(self.t3_resume_enabled.get())
            overwrite = bool(self.t3_overwrite.get())
            if parse_run_policy is not None:
                run_policy = parse_run_policy(resume_enabled=resume, overwrite_existing=overwrite)
            else:
                run_policy = SimpleNamespace(
                    resume_enabled=resume,
                    overwrite_existing=overwrite,
                    mode=("overwrite" if overwrite else ("resume-skip" if resume else "always-run")),
                    should_skip_existing=lambda exists: bool(exists) and resume and (not overwrite),
                )
            self.log(f"[配置] Tab3 Existing-output 策略: {run_policy.mode} (resume={resume}, overwrite={overwrite})")
            stem_map = self.build_output_stem_map(files)

            self.t3_prog_bar["maximum"] = len(files)
            self.t3_prog_bar["value"] = 0

            rows = []
            ok = 0
            skip = 0
            fail = 0
            processed = 0

            for idx, fp in enumerate(files):
                fname = Path(fp).name
                reason = ""
                outputs = ""
                points = 0
                x_label = ""
                x_conversion = ""
                operator_fingerprint = ""
                buffer_applied = False
                fluorescence_applied = False
                fluorescence_f0_applied = None
                scale_factor = scale_factor_global if pipeline_mode == "scaled" else np.nan
                thk_cm_used = fixed_thk_cm if pipeline_mode == "scaled" else np.nan
                norm_s = np.nan
                meta_source = "-"
                outside_bg = 0
                outside_dark = 0
                corrections_applied_serialized = ""
                combined_uncertainty = None
                uncertainty_metadata = None
                try:
                    prof = self.prepare_external_profile_axis(
                        fp, self.read_external_1d_profile(fp)
                    )
                    input_state = self.require_relative_external_profile_for_scaling(
                        prof,
                        Path(fp).name,
                        correction_mode=corr_mode,
                        apply_buffer=bool(buffer_info["enabled"]),
                        apply_fluorescence=bool(fluorescence_info["enabled"]),
                    )
                    points = len(prof["x"])
                    x_label = prof["x_label"]
                    x_conversion = prof["x_conversion"]
                    operator_fingerprint = (
                        self.require_external_profile_operator_provenance(
                            prof, active_calibration_context, Path(fp).name
                        )
                    )
                    ext = ".chi" if x_label == "Chi_deg" else ".dat"
                    output_format = (
                        self.t3_output_format.get()
                        if hasattr(self, "t3_output_format")
                        else "tsv"
                    )
                    output_format = self.validate_output_format_for_axis(
                        output_format, x_label
                    )
                    out_path = self.resolve_profile_output_path(
                        out_dir / f"{stem_map[fp]}{ext}",
                        output_format,
                    )

                    if run_policy.should_skip_existing(out_path.exists()):
                        status = "已跳过"
                        reason = "输出已存在"
                        outputs = out_path.name
                        skip += 1
                    else:
                        if pipeline_mode == "scaled":
                            scale_factor = scale_factor_global
                            if corr_mode == "k_only":
                                provenance = prof.get("operator_provenance") or {}
                                thk_cm_used = float(provenance["thickness_cm"])
                                thickness_source = str(provenance["thickness_source"])
                            else:
                                thk_cm_used = fixed_thk_cm
                                thickness_source = "tab3_fixed_thickness_input"
                            i_abs = _profile_intensity(prof) * scale_factor
                            err_abs = _profile_uncertainty(prof) * abs(scale_factor)
                        else:
                            sp = self.resolve_external_sample_params(fp, meta_map, monitor_mode)
                            norm_s = sp["norm"]
                            meta_source = sp["source"]
                            if not np.isfinite(norm_s) or norm_s <= 0:
                                raise ValueError("样品归一化因子无效（exp/i0/T）")

                            if corr_mode == "k_over_d":
                                thk_use_mm = fixed_thk_mm
                                if self.t3_use_meta_thk.get() and sp["thk_mm_meta"] is not None:
                                    thk_use_mm = float(sp["thk_mm_meta"])
                                thk_cm_used = float(thk_use_mm) / 10.0
                                if not np.isfinite(thk_cm_used) or thk_cm_used <= 0:
                                    raise ValueError("厚度无效（固定厚度或metadata thk_mm）")
                                thickness_source = (
                                    "external_metadata_thk_mm"
                                    if self.t3_use_meta_thk.get()
                                    and sp["thk_mm_meta"] is not None
                                    else "tab3_fixed_thickness_input"
                                )
                                scale_factor = k / thk_cm_used
                            else:
                                provenance = prof.get("operator_provenance") or {}
                                thk_cm_used = float(provenance["thickness_cm"])
                                thickness_source = str(provenance["thickness_source"])
                                scale_factor = k

                            s_i = _profile_intensity(prof)
                            s_e = _profile_uncertainty(prof)
                            x = np.asarray(prof["x"], dtype=np.float64)

                            self.assert_external_profile_axis_compatible(prof, bg_prof, "BG")
                            bg_i, bg_e, outside_bg = self.align_profile_to_x(x, bg_prof, "BG")
                            if dark_prof is not None:
                                self.assert_external_profile_axis_compatible(
                                    prof, dark_prof, "Dark"
                                )
                                d_i, d_e, outside_dark = self.align_profile_to_x(x, dark_prof, "Dark")
                            else:
                                d_i = np.zeros_like(s_i)
                                d_e = np.full_like(s_i, np.nan)

                            net = (s_i - d_i) / norm_s - (bg_i - d_i) / bg_norm

                            if np.all(~np.isfinite(net)):
                                raise ValueError("净信号全部为无效值，无法输出。")

                            if np.any(np.isfinite(s_e)) or np.any(np.isfinite(bg_e)) or np.any(np.isfinite(d_e)):
                                s_term = (np.nan_to_num(s_e, nan=0.0) / norm_s) ** 2
                                bg_term = (np.nan_to_num(bg_e, nan=0.0) / bg_norm) ** 2
                                d_term = (np.nan_to_num(d_e, nan=0.0) * (1.0 / bg_norm - 1.0 / norm_s)) ** 2
                                net_err = np.sqrt(s_term + bg_term + d_term)
                                net_err[~np.isfinite(net)] = np.nan
                            else:
                                net_err = np.full_like(net, np.nan)

                            i_abs = net * scale_factor
                            err_abs = net_err * abs(scale_factor)

                            issue = self.profile_health_issue(i_abs)
                            if issue:
                                raise ValueError(issue)

                        # --- Buffer / solvent subtraction (post-calibration) ---
                        if buffer_info["enabled"]:
                            buf_prof = buffer_info["profile"]
                            self.assert_external_profile_axis_compatible(
                                prof, buf_prof, "Buffer"
                            )
                            buf_alpha = buffer_info["alpha"]
                            (
                                i_abs,
                                err_abs,
                                combined_uncertainty,
                            ) = self.subtract_external_absolute_buffer(
                                prof["x"],
                                i_abs,
                                err_abs,
                                buf_prof,
                                buf_alpha,
                                buffer_info["alpha_uncertainty"],
                            )
                            uncertainty_metadata = {
                                "buffer_source_name": Path(
                                    buffer_info["path"]
                                ).name,
                                "buffer_source_sha256": buffer_info["sha256"],
                                "buffer_alpha": repr(float(buf_alpha)),
                                "buffer_alpha_uncertainty": (
                                    "unknown"
                                    if buffer_info["alpha_uncertainty"] is None
                                    else repr(
                                        float(buffer_info["alpha_uncertainty"])
                                    )
                                ),
                                "uncertainty_model": (
                                    "u_combined^2=u_sample^2+alpha^2*u_buffer^2+"
                                    "I_buffer^2*u_alpha^2"
                                ),
                                "uncertainty_type": (
                                    "combined_standard_unknown_alpha"
                                    if buffer_info["alpha_uncertainty"] is None
                                    else "combined_standard"
                                ),
                            }

                        if fluorescence_info["enabled"]:
                            fluo_ledger = list(input_state.corrections_applied) + ["k"]
                            if corr_mode == "k_over_d":
                                fluo_ledger.append("thickness")
                            if buffer_info["enabled"]:
                                fluo_ledger.append("buffer")
                            fluo_sample_profile = {
                                "intensity_state": "absolute_cm^-1",
                                "intensity_unit": "1/cm",
                                "i_col": "I_abs_cm^-1",
                                "operator_provenance": {
                                    "intensity_state": "absolute_cm^-1",
                                    "corrections_applied": serialize_correction_ledger(
                                        fluo_ledger
                                    ),
                                },
                            }
                            previous_statistical = err_abs
                            previous_combined = combined_uncertainty
                            result = self.subtract_external_absolute_fluorescence(
                                prof["x"],
                                i_abs,
                                previous_statistical,
                                fluorescence_info,
                                sample_profile=fluo_sample_profile,
                            )
                            i_abs = result.i_subtracted
                            if combine_sequential_standard_uncertainties is None:
                                raise RuntimeError(
                                    "fluorescence uncertainty composition helper is unavailable"
                                )
                            err_abs, combined_uncertainty = (
                                combine_sequential_standard_uncertainties(
                                    previous_statistical,
                                    previous_combined,
                                    result.err_statistical,
                                    result.err_subtracted,
                                )
                            )
                            fluorescence_f0_applied = result.f0
                            uncertainty_metadata = self.merge_uncertainty_metadata(
                                uncertainty_metadata,
                                self.fluorescence_uncertainty_metadata(
                                    fluorescence_info, result
                                ),
                            )

                        output_corrections = list(input_state.corrections_applied)
                        output_corrections.append("k")
                        if corr_mode == "k_over_d":
                            output_corrections.append("thickness")
                        if pipeline_mode == "raw":
                            output_corrections.extend(
                                ["dark", "background", "monitor", "transmission"]
                            )
                        if buffer_info["enabled"]:
                            output_corrections.append("buffer")
                        if fluorescence_info["enabled"]:
                            output_corrections.append("fluorescence")
                        corrections_applied_serialized = serialize_correction_ledger(
                            output_corrections
                        )
                        written_path = self.save_profile_table(
                            out_path,
                            prof["x"],
                            i_abs,
                            err_abs,
                            x_label,
                            output_format=output_format,
                            run_policy=run_policy,
                            calibration_context=active_calibration_context,
                            corrections_applied=output_corrections,
                            combined_uncertainty=combined_uncertainty,
                            uncertainty_metadata=uncertainty_metadata,
                            thickness_cm=thk_cm_used,
                            thickness_source=thickness_source,
                        )
                        if buffer_info["enabled"]:
                            buffer_applied = True
                        if fluorescence_info["enabled"]:
                            fluorescence_applied = True
                        status = "成功"
                        outputs = written_path.name
                        ok += 1

                except Exception as e:
                    status = "失败"
                    reason = str(e)
                    fail += 1

                rows.append({
                    "Index": idx,
                    "File": fname,
                    "Status": status,
                    "Reason": reason,
                    "Points": points,
                    "XLabel": x_label,
                    "XConversion": x_conversion,
                    "CalibrationContextFingerprint": operator_fingerprint,
                    "CorrectionsApplied": corrections_applied_serialized,
                    "BufferEnabled": buffer_audit["enabled"],
                    "BufferApplied": buffer_applied,
                    "BufferPath": buffer_audit["path"],
                    "BufferSHA256": buffer_audit["sha256"] or "",
                    "BufferAlpha": (
                        buffer_audit["alpha"]
                        if buffer_audit["alpha"] is not None
                        else np.nan
                    ),
                    "BufferKFactor": (
                        buffer_audit["k_factor"]
                        if buffer_audit["k_factor"] is not None
                        else np.nan
                    ),
                    "BufferAlphaUncertainty": (
                        buffer_audit["alpha_uncertainty"]
                        if buffer_audit["alpha_uncertainty"] is not None
                        else np.nan
                    ),
                    "BufferContextFingerprint": (
                        buffer_audit["calibration_context_fingerprint"] or ""
                    ),
                    "BufferIntensityState": buffer_audit["intensity_state"] or "",
                    "BufferIntensityUnit": buffer_audit["intensity_unit"] or "",
                    "BufferCorrectionsApplied": serialize_correction_ledger(
                        buffer_audit["corrections_applied"]
                    ),
                    "FluorescenceEnabled": fluorescence_audit["enabled"],
                    "FluorescenceApplied": fluorescence_applied,
                    "FluorescenceMethod": fluorescence_audit["method"] or "",
                    "FluorescenceF0": (
                        fluorescence_f0_applied
                        if fluorescence_f0_applied is not None
                        else (
                            fluorescence_audit["f0"]
                            if fluorescence_audit["f0"] is not None
                            else np.nan
                        )
                    ),
                    "FluorescenceBeta": (
                        fluorescence_audit["beta"]
                        if fluorescence_audit["beta"] is not None
                        else np.nan
                    ),
                    "PipelineMode": pipeline_mode,
                    "CorrMode": corr_mode,
                    "K": k,
                    "Thickness_cm": thk_cm_used if np.isfinite(thk_cm_used) else np.nan,
                    "Norm_s": norm_s if np.isfinite(norm_s) else np.nan,
                    "BG_Norm": bg_norm if np.isfinite(bg_norm) else np.nan,
                    "MetaSource": meta_source,
                    "BG_OutsidePts": outside_bg,
                    "Dark_OutsidePts": outside_dark,
                    "ScaleFactor": scale_factor,
                    "Output": outputs,
                })

                processed += 1
                self.t3_prog_bar["value"] = processed
                self.root.update_idletasks()

            rows.sort(key=lambda x: x.get("Index", 0))
            for r in rows:
                r.pop("Index", None)

            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            report_path = report_dir / f"external1d_report_{stamp}.csv"
            pd.DataFrame(rows).to_csv(report_path, index=False, encoding="utf-8-sig")

            meta = {
                "timestamp": stamp,
                "files_total": len(files),
                "k_factor": k,
                "calibration_context_fingerprint": active_calibration_context.fingerprint(),
                "calibration_record_path": str(
                    getattr(self, "calibration_record_path", None) or ""
                ),
                "pipeline_mode": pipeline_mode,
                "corr_mode": corr_mode,
                "scale_factor_global": scale_factor_global,
                "fixed_thickness_mm": fixed_thk_mm if corr_mode == "k_over_d" else None,
                "x_mode": self.t3_x_mode.get(),
                "two_theta_wavelength_a": str(self.t3_wavelength_a.get()).strip() or None,
                "monitor_mode": monitor_mode,
                "monitor_norm_formula": self.monitor_norm_formula(monitor_mode),
                "meta_csv": self.t3_meta_csv_path.get().strip(),
                "bg_1d_path": self.t3_bg1d_path.get().strip(),
                "dark_1d_path": self.t3_dark1d_path.get().strip(),
                "bg_norm": float(bg_norm) if np.isfinite(bg_norm) else None,
                "resume_enabled": resume,
                "overwrite": overwrite,
                "existing_output_policy": run_policy.mode,
                "output_root": str(out_root),
                "output_root_custom": bool(custom_out_root),
                "output_dir": str(out_dir),
                "report_csv": str(report_path),
                "buffer": buffer_audit,
                "fluorescence": fluorescence_audit,
                "summary": {"success": ok, "skipped": skip, "failed": fail},
            }
            meta_path = report_dir / f"external1d_meta_{stamp}.json"
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)

            self.show_info(
                "msg_ext_done_title",
                self.tr("msg_ext_done_body").format(
                    ok=ok, skip=skip, fail=fail,
                    out_dir=out_dir, report=report_path.name, meta=meta_path.name,
                ),
            )
            self._set_workbench_job_state("t3", "completed")

        except Exception as e:
            self._mark_workbench_job_failed("t3")
            self.show_error("msg_ext_error_title", f"{e}\n{traceback.format_exc()}")

    def init_tab_help(self):
        p = self.tab_help

        head = ttk.LabelFrame(p, text=self.tr("help_panel_title"), style="Group.TLabelframe")
        self._register_i18n_widget(head, "help_panel_title")
        head.pack(fill="x", padx=10, pady=(8, 6))
        lbl_intro = ttk.Label(
            head,
            text=self.tr("help_panel_intro"),
            justify="left",
            style="SurfaceHint.TLabel",
        )
        self._register_i18n_widget(lbl_intro, "help_panel_intro")
        lbl_intro.pack(fill="x", padx=2, pady=(2, 6))
        self._wrap_label(lbl_intro)

        jump_bar = ttk.Frame(head, style="Surface.TFrame")
        jump_bar.pack(fill="x", pady=(0, 2))
        jump_specs = (
            ("help_jump_overview", ("[1]", "[一]")),
            ("help_jump_tab1", ("Step 1.", "1) Run Tab1")),
            ("help_jump_tab2", ("Step 2.", "4) Go to Tab2")),
            ("help_jump_tab3", ("Step 3.", "5) Use Tab3")),
            ("help_jump_faq", ("[五]", "[3] Critical")),
            ("help_jump_outputs", ("[六]", "[4] Outputs")),
        )
        for idx, (btn_key, markers) in enumerate(jump_specs):
            btn_jump = ttk.Button(
                jump_bar,
                text=self.tr(btn_key),
                command=lambda ms=markers: self._jump_help_section(ms),
                style="Compact.TButton",
            )
            btn_jump.pack(side="left", padx=(0 if idx == 0 else 4, 0))
            self._register_i18n_widget(btn_jump, btn_key)
            self.add_tooltip(btn_jump, "tip_help_jump")
        self._style_card_tree(head)

        bar = ttk.Frame(p)
        bar.pack(fill="x", padx=10, pady=(0, 4))
        lbl_scroll = ttk.Label(bar, text=self.tr("help_scroll_label"), style="Bold.TLabel")
        self._register_i18n_widget(lbl_scroll, "help_scroll_label")
        lbl_scroll.pack(side="left")

        text_wrap = ttk.Frame(p)
        text_wrap.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        y_scroll = ttk.Scrollbar(text_wrap, orient="vertical")
        y_scroll.pack(side="right", fill="y")
        # Use a font that supports both English and Chinese well
        help_font = self._get_ui_font(9, prefer_chinese=True)
        txt = tk.Text(
            text_wrap,
            font=help_font,
            wrap="word",
            yscrollcommand=y_scroll.set,
            padx=14,
            pady=12,
            spacing1=2,
            spacing2=2,
            spacing3=3,
        )
        txt.tag_configure("help_h1", font=self._get_ui_font(12, "bold", prefer_chinese=True), foreground=self._ui_colors["card_title"], spacing1=6, spacing3=4)
        txt.tag_configure("help_h2", font=self._get_ui_font(10, "bold", prefer_chinese=True), foreground=self._ui_colors["accent"], spacing1=8, spacing3=3)
        txt.tag_configure("help_muted", foreground=self._ui_colors["muted"])
        self._register_native_widget(txt)
        txt.pack(side="left", fill="both", expand=True)
        y_scroll.config(command=txt.yview)

        help_text = """
==============================
SAXSAbs Workbench 使用帮助
==============================

[一] 程序做什么
1. Tab1：用标准样（推荐 GC）做 K 因子标定。
2. Tab2：把 2D 图像批处理成绝对强度 1D 结果（含误差列）。
3. Tab3：把外部软件积分后的 1D 相对强度批量转换为绝对强度。
4. 输出包含报告文件，便于复现实验流程。

----------------------------------------
[二] 第一次使用的最短路径（建议按顺序）
----------------------------------------
Step 1. 先做 Tab1 标定（只需一组 Std/BG/Dark/poni）
1) 选择文件：标准样、背景、暗场、poni。
2) 检查 Time/I0/T 是否自动带入正确（必要时手工改）。
3) 选择 I0 语义：
   - rate：I0 是每秒计数率，归一化用 exp * I0 * T
   - integrated：I0 是积分计数，归一化用 I0 * T
4) 填标准样厚度(mm)，点击“运行 K 因子标定”。
5) 重点看报告中的：
   - Points Used（越多越稳）
   - Std Dev（越小越稳）
   - Q overlap（要有足够重叠区间）
6) 标定成功后，K 会自动写入全局并保存历史。

Step 2. 再做 Tab2 批处理
1) 确认 K 因子 > 0；BG/Dark/poni 路径正确。
2) 输入正式输出所需的固定厚度；逐帧 Beer-Lambert 厚度仅保留为诊断概念，不参与正式输出。
3) 选择积分模式（可多选）：
   - I-Q 全环
   - I-Q 扇区（支持多扇区：如 -25~25;45~65）
   - I-chi 织构（q 区间）
4) 选择修正项（推荐）：
   - 开启 Solid Angle
   - 误差模型选 azimuthal（常用）
   - 有掩膜就加载 Mask
   - 注意：Tab2 的 Solid Angle 必须与 Tab1 标定时一致，否则 K 因子不可直接使用
5) 参考模式：
   - 固定 BG/Dark（新手推荐，最稳定）
   - 自动匹配 BG/Dark（高级用法）
6) 先点“预检查”，确认没有关键警告。
7) 如需集中管理结果，可在底部“输出根目录”指定自定义路径。
8) 点击“开始稳健批处理”。

Step 3. 如果你已在外部软件完成积分（可选）
1) 进入 Tab3，导入外部 relative 1D 文件（.dat/.txt/.chi/.csv/.xml/.h5/.hdf5/.hdf/.nxs）。
2) Tab3 当前正式流程仅做已完成归一化的 relative 曲线比例缩放；raw 1D 完整校正入口保持禁用。
3) 选择公式：
   - K/d：外部 1D 还未除厚度
   - K：外部 1D 已除厚度
4) 先预检查，再批量运行。
5) 如需集中管理结果，可在底部“输出根目录”指定自定义路径。

----------------------------------------
[三] 核心参数解释（新手必看）
----------------------------------------
1) Time(s)
   曝光时间。若 I0 语义是 rate，Time 会参与归一化；若是 integrated，不参与。

2) I0(Mon)
   入射强度监测值。请确认是“计数率”还是“积分计数”，并与 I0 语义一致。

3) Trans(T)
   透过率，推荐范围 (0, 1]。
   带百分号或明显百分数字面量（2≤T≤100，例如 85）的值会按百分数换算；
   没有百分号且位于 1<T<2 的歧义值会被拒绝，不会被猜测或夹到 1.0。

4) mu（自动厚度模式）
   单位 cm^-1。当前仅作逐帧 Beer-Lambert 诊断，不进入 Tab2 正式固定厚度输出。

5) Polarization
   默认关闭（OFF）。仅当已知光束偏振因子（范围 [-1, 1]）时勾选启用，且 Tab1 标定与 Tab2 批处理必须一致。

6) 扇区角度（Tab2 azimuth_range）
   程序使用 pyFAI chi 定义：
   - 0° 向右
   - +90° 向下
   - -90° 向上
   - ±180° 向左
   支持跨 ±180° 扇区，例如 sec_min=170, sec_max=-170。
   多扇区可在“多扇区”中写为 `-25~25;45~65`（留空则使用单扇区输入框）。
   可点击“预览I-Q”在2D图上确认全环/多扇区积分区域。

----------------------------------------
[四] 程序内置的防错机制（你会看到的告警）
----------------------------------------
1) BG_Norm 与样品 Norm_s 量级异常
   若差异过大，固定 BG 模式会直接阻断，避免“过扣背景导致全负值”。

2) 积分结果健康检查
   若某条输出几乎全为非正值，模式会被判失败并提示检查归一化/BG。

3) 仪器一致性检查
   可检查能量、波长、距离、像素、尺寸是否一致。

----------------------------------------
[五] 常见问题与处理
----------------------------------------
Q1：整条曲线几乎全负？
A1：
  - 先看 batch_report 里的 Norm_s 和 BG_Norm 是否同量级。
  - 检查 BG 的 Time/I0/T 是否填写正确。
  - 检查 I0 语义（rate/integrated）是否选错。
  - 用“固定 BG/Dark + 预检查”先跑通。

Q2：为什么程序提示缺少 exp/mon/trans？
A2：
  - 头字段没读到或命名不标准。
  - 可手工在界面填入参数（尤其是 Tab1）。
  - 建议先用少量样品 dry_run 验证。

Q3：I-chi 结果看起来不对？
A3：
  - 检查 qmin/qmax 是否合理。
  - 程序已对 radial q 单位做兼容处理，但仍需确认 q 区间与物理预期一致。
  - 可点击“预览I-chi”在2D图上核对 q 环带范围。

Q4：Origin 导入不方便？
A4：
  - 当前输出是表头+制表符格式（TSV风格），列名包含坐标、I_abs、Error，直接按列导入。

Q5：pyFAI 等外部软件导出的 1D 文件可以直接在 Tab3 做原始计数校正吗？
A5：
  - 不可以。Tab3 正式流程仅接受已完成暗场、背景、曝光/I0 与透过率归一化的 relative 1D 曲线，
    且文件头须明确标明坐标单位、相对强度状态及标定来源信息。
  - 原始计数 1D 校正控件保持禁用；如需从原始探测器图像重做完整校正，请使用 Tab2 或重积分校正 2D 包。

Q6：Tab2 生成的 metadata CSV 和 Tab3 的关系是什么？
A6：
  - Tab2 输出目录 `processed_robust_reports` 中的 `batch_report_*.csv` 与 `metadata_for_tab3_*.csv`
    主要用于批处理审计与溯源归档；Tab3 的旧版 raw-1D metadata 面板当前保持禁用。

Q7：Tab2 扇区角度不确定怎么办？
A7：
  - 在 Tab2 扇区输入框旁点击“预览I-Q”。
  - 弹窗会叠加单扇区/多扇区掩膜与边界线，并显示角度定义（0°右、+90°下）。

----------------------------------------
[六] 输出文件说明
----------------------------------------
1) Tab1 输出
   - saxsabs_calibration_outputs/calibration_check_<run_id>.csv：标定后的参考曲线（含误差列）
   - saxsabs_calibration_outputs/k_factor_history.csv：K 历史与关键参数

2) Tab2 输出
   （根目录默认在样品目录，也可在 Tab2 底部自定义）
   - processed_robust_1d_full/*.dat
   - processed_robust_1d_sector/*.dat（单扇区）
   - processed_robust_1d_sector/sector_*/*.dat（多扇区分别保存）
   - processed_robust_1d_sector_combined/*.dat（扇区合并保存，若勾选）
   - processed_robust_radial_chi/*.chi
   每个文件均为：坐标列 + I_abs_cm^-1 + 兼容误差列 Error_cm^-1
   + Error_Statistical_cm^-1 + Error_CombinedStandard_cm^-1。
   Tab2 未输入完整系统不确定度时 combined 列为 NaN；Tab3 使用 buffer 时，statistical 列不含
   u(alpha) 项，combined 列包含该项，兼容 Error 列指向 combined。逐谱头同时记录 buffer
   安全文件名/SHA-256、alpha、u(alpha)、传播公式和 uncertainty type。
   - processed_robust_reports/batch_report_*.csv
   - processed_robust_reports/metadata_for_tab3_*.csv
   - processed_robust_reports/metadata.csv
   - processed_robust_reports/run_meta_*.json

3) Tab3 输出
   （根目录默认在首个输入文件目录，也可在 Tab3 底部自定义）
   - processed_external_1d_abs/*.dat 或 *.chi
   - processed_external_1d_reports/external1d_report_*.csv
   - processed_external_1d_reports/external1d_meta_*.json

----------------------------------------
[七] 新手执行检查清单（每次开跑前）
----------------------------------------
[ ] K 因子来自最近一次可信标定（Tab1）
[ ] I0 语义确认无误（rate 或 integrated）
[ ] BG/Dark/poni 来自同一实验条件
[ ] 先做预检查（dry_run）再正式批处理
[ ] 看 batch_report：成功/失败原因是否合理

----------------------------------------
[八] 推荐工作习惯（减少返工）
----------------------------------------
1) 先用 3~5 个样品试跑，确认流程正确再全量跑。
2) 正式输出不使用仅按文件存在性跳过的旧版断点续跑；中断后请重新预检查。
3) 每批次保留 run_meta 与 batch_report，方便追溯与审稿说明。
"""

        help_text_zh = help_text.strip() + "\n"
        self.help_text_widget = txt
        self.help_text_content_zh = help_text_zh
        self.help_text_content = self._help_text_en() if self.language == "en" else help_text_zh
        self._populate_styled_help_text(txt, self.help_text_content)

        def copy_help():
            self.root.clipboard_clear()
            self.root.clipboard_append(self.help_text_content)
            self.root.update()
            self.show_info("msg_help_title", self.tr("msg_help_copied"))

        btn_copy = ttk.Button(bar, text=self.tr("help_copy_btn"), command=copy_help, style="Secondary.TButton")
        self._register_i18n_widget(btn_copy, "help_copy_btn")
        btn_copy.pack(side="right")
        self.add_tooltip(btn_copy, "help_copy_tooltip")

    @staticmethod
    def _help_text_en():
        return """
==============================
SAXSAbs Workbench User Guide
==============================

[1] What this program does
1. Tab1: estimate K factor using a standard sample (GC recommended).
2. Tab2: batch-process 2D images into absolute-intensity 1D outputs with error columns.
3. Tab3: convert external 1D relative intensities into absolute intensities.
4. Export reports for reproducibility and audit.

[2] Minimal first-use workflow
1) Run Tab1 calibration with Std/BG/Dark/poni.
2) Verify Time/I0/T and monitor mode (rate or integrated).
3) Run robust K calibration and check Points Used, Std Dev, and Q overlap.
4) Go to Tab2, enter fixed thickness, and run dry-check before full output.
5) Use Tab3 only to scale an already reduced relative 1D profile.

[3] Critical checks before batch runs
- K factor is valid and recent.
- BG/Dark/poni are from compatible conditions.
- Transmission T must satisfy 0 < T <= 1.
- Dry-check reports no critical warnings.
- Monitor mode matches beamline data semantics.

[4] Outputs
- Tab1: saxsabs_calibration_outputs/calibration_check_<run_id>.csv and k_factor_history.csv
- Tab2: processed_robust_* and batch_report/metadata/run_meta
- Tab3: processed_external_1d_abs and external1d_report/meta

For advanced details, keep the Chinese help mode or refer to repository docs.
""".strip() + "\n"

    def _populate_styled_help_text(self, txt, content):
        txt.config(state="normal")
        txt.delete("1.0", tk.END)
        for line in content.splitlines(keepends=True):
            stripped = line.strip()
            if stripped.startswith("=====") or stripped.startswith("-----"):
                txt.insert(tk.END, line, "help_muted")
            elif stripped.startswith(("[", "Step ", "BL19B2", "SAXSAbs Workbench")):
                tag = "help_h1" if stripped.startswith(("BL19B2", "SAXSAbs Workbench")) else "help_h2"
                txt.insert(tk.END, line, tag)
            else:
                txt.insert(tk.END, line)
        txt.config(state="disabled")

    def _jump_help_section(self, markers):
        txt = getattr(self, "help_text_widget", None)
        if txt is None:
            return
        for marker in markers:
            pos = txt.search(marker, "1.0", stopindex=tk.END)
            if pos:
                txt.see(pos)
                line_num = int(pos.split(".")[0])
                txt.yview(max(0, line_num - 2))
                return

    def refresh_help_text(self):
        txt = getattr(self, "help_text_widget", None)
        if txt is None:
            return
        if self.language == "en":
            content = self._help_text_en()
        else:
            content = getattr(self, "help_text_content_zh", "")
        self._populate_styled_help_text(txt, content)
        self.help_text_content = content

    # =========================================================================
    # Logic: K-Calibration (ROBUST + Error)
    # =========================================================================
    def run_calibration(self):
        try:
            files = {k: v.get() for k, v in self.t1_files.items()}
            if not all(files.values()):
                raise ValueError("文件不完整：请先选择标准样、背景、暗场和 poni。")
            p = {k: v.get() for k, v in self.t1_params.items()}
            p["std_thk"] = self.validate_standard_thickness_mm(
                self.t1_std_type.get(), p["std_thk"]
            )
            monitor_mode = self.get_monitor_mode()
            apply_solid_angle = bool(self.global_vars["apply_solid_angle"].get())

            self.report(self.tr("rpt_start_calib"))
            self.report(self.tr("rpt_i0_norm_mode").format(mode=monitor_mode, formula=self.monitor_norm_formula(monitor_mode)))
            self.report(self.tr("rpt_solid_angle").format(state='ON' if apply_solid_angle else 'OFF'))
            
            ai = pyFAI.load(files["poni"])
            d_std = _workbench_load_detector_pixels(files["std"])
            d_dark = _workbench_load_detector_pixels(files["dark"])
            self._assert_same_shape(d_std, d_dark, "std", "dark")
            dark_exposure_s = self.read_required_dark_exposure(files["dark"])
            mask_path = self.global_vars["mask_path"].get().strip()
            flat_path = self.global_vars["flat_path"].get().strip()
            mask_arr = self.load_optional_array(mask_path, "Mask")
            if mask_arr is not None:
                mask_arr = np.asarray(mask_arr) != 0
                self._assert_same_shape(d_std, mask_arr, "std", "mask")
            flat_arr = self.load_optional_array(flat_path, "Flat")
            if flat_arr is not None:
                flat_arr = np.asarray(flat_arr, dtype=np.float64)
                self._assert_same_shape(d_std, flat_arr, "std", "flat")
            polarization_applied, polarization_factor = self.resolve_t2_polarization()

            bg_paths = self.split_path_list(files["bg"])
            if not bg_paths:
                raise ValueError("未提供背景图像。")

            # --- 2D Subtraction (Physics Correct) ---
            if normalize_detector_frame is None:
                raise RuntimeError("shared detector reduction support is unavailable")
            std_frame = normalize_detector_frame(
                d_std,
                d_dark,
                image_exposure_s=p["std_exp"],
                dark_exposure_s=dark_exposure_s,
                monitor=p["std_i0"],
                transmission=p["std_t"],
                monitor_mode=monitor_mode,
            )
            norm_std = std_frame.normalization_factor
            bg_net, bg_norms, bg_used_paths, bg_records = self.build_composite_bg_net(
                bg_paths=bg_paths,
                d_dark=d_dark,
                monitor_mode=monitor_mode,
                fallback_triplet=(p["bg_exp"], p["bg_i0"], p["bg_t"]),
                dark_exposure_s=dark_exposure_s,
                ref_shape=d_std.shape,
                return_metadata=True,
            )
            norm_bg = float(np.nanmedian(np.asarray(bg_norms, dtype=np.float64)))
            
            if norm_std <= 0 or norm_bg <= 0:
                raise ValueError("归一化因子 <= 0，请检查 Time/I0/T。")
            norm_ratio = norm_bg / max(norm_std, 1e-12)
            if norm_ratio < 0.01 or norm_ratio > 100.0:
                self.report(
                    f"[警告] 标定中 BG_Norm 与 Std_Norm 量级差异过大 "
                    f"(BG/Std={norm_ratio:.3g})，请复核 BG 的 Time/I0/T 与 I0 语义。"
                )
            
            # Net Signal 2D (Intensity/sec/unit_flux)
            img_net = std_frame.image - bg_net
            
            # Integrate (Enable Error Propagation via Azimuthal Variance)
            # error_model="azimuthal" computes the sigma (std dev) of pixels in bin
            calibration_integration_kwargs = self.build_integration_correction_kwargs(
                correct_solid_angle=apply_solid_angle,
                error_model="azimuthal",
                mask=mask_arr,
                flat=flat_arr,
                polarization_factor=polarization_factor if polarization_applied else None,
            )
            res = ai.integrate1d(
                img_net,
                1000,
                unit="q_A^-1",
                **calibration_integration_kwargs,
            )

            integration_method_used = str(
                getattr(res, "method_called", None)
                or getattr(res, "method", None)
                or "pyFAI.integrate1d:auto"
            )
            integration_engine_version = str(
                getattr(pyFAI, "version", None)
                or getattr(pyFAI, "__version__", None)
                or ""
            ).strip() or None

            q = np.asarray(res.radial, dtype=np.float64)
            i_1d = np.asarray(res.intensity, dtype=np.float64)
            if q.size < 3:
                raise ValueError("积分结果点数过少，无法完成标定。")

            thk_cm = p["std_thk"] / 10.0
            i_net_vol = i_1d / thk_cm

            # Extract Error (Azimuthal StdDev scaled by thickness)
            if getattr(res, "sigma", None) is None:
                sigma_net_vol = np.full_like(i_net_vol, np.nan)
            else:
                sigma_net_vol = np.asarray(res.sigma, dtype=np.float64) / thk_cm
            
            q_ref, i_ref = self._get_std_reference_data()
            std_key = self.t1_std_type.get()
            is_water = (std_key == "Water_20C")
            k_statistical_u = None
            k_standard_u = None
            k_expanded_u = None
            k_coverage_factor = None

            if is_water:
                # Water: flat signal — route through the shared robust estimator on the
                # measured q grid in [0.01, 0.2] so zero-MAD tolerance and outlier rejection
                # match all other calibration standards.
                q_lo_w, q_hi_w = 0.01, 0.2
                water_dsdw_val = float(i_ref[0])
                q_water_ref = np.unique(
                    q[np.isfinite(q) & (q >= q_lo_w) & (q <= q_hi_w) & (q > 0)]
                )
                if q_water_ref.size < 3:
                    raise ValueError("q 窗口内测量信号不足，无法用水标准标定。")
                i_water_ref = np.full_like(q_water_ref, water_dsdw_val, dtype=np.float64)
                if estimate_k_factor_robust is not None:
                    k_res = estimate_k_factor_robust(
                        q_meas=q,
                        i_meas_per_cm=i_net_vol,
                        q_ref=q_water_ref,
                        i_ref=i_water_ref,
                        q_window=(q_lo_w, q_hi_w),
                        positive_floor=1e-9,
                        min_points=3,
                        standard_thickness_cm=thk_cm,
                    )
                    k_val = float(k_res.k_factor)
                    k_std = float(k_res.k_std)
                    k_statistical_u = float(k_res.k_statistical_standard_uncertainty)
                    k_standard_u = k_res.k_standard_uncertainty
                    k_expanded_u = k_res.k_expanded_uncertainty
                    k_coverage_factor = k_res.coverage_factor
                    q_min = float(k_res.q_min_overlap)
                    q_max = float(k_res.q_max_overlap)
                    ratios_used = np.asarray(k_res.ratios_used, dtype=np.float64)
                    points_total = int(k_res.points_total)
                else:
                    win_mask = (
                        (q >= q_lo_w)
                        & (q <= q_hi_w)
                        & np.isfinite(i_net_vol)
                        & (i_net_vol > 1e-9)
                    )
                    if win_mask.sum() < 3:
                        raise ValueError("q 窗口内测量信号不足，无法用水标准标定。")
                    ratios = water_dsdw_val / np.asarray(i_net_vol[win_mask], dtype=np.float64)
                    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
                    if ratios.size < 3:
                        raise ValueError("水标准有效比值点数不足，无法稳健估计 K。")
                    r_med = float(np.nanmedian(ratios))
                    r_mad = float(np.nanmedian(np.abs(ratios - r_med)))
                    ratios_used = ratios
                    if np.isfinite(r_mad) and r_mad > 0:
                        robust_sigma = 1.4826 * r_mad
                        inlier = np.abs(ratios - r_med) <= 3.0 * robust_sigma
                        if int(np.sum(inlier)) >= 3:
                            ratios_used = ratios[inlier]
                    k_val = float(np.nanmedian(ratios_used))
                    k_std = float(np.nanstd(ratios_used))
                    k_statistical_u = float(
                        np.sqrt(np.pi / 2.0) * k_std / np.sqrt(ratios_used.size)
                    )
                    q_min = float(q[win_mask][0])
                    q_max = float(q[win_mask][-1])
                    points_total = int(win_mask.sum())
            else:
                # Normal q-I curve standard: restrict SRM3600 to its NIST certificate
                # recommended window [0.01, 0.2] Å⁻¹, while allowing Custom/Lupolen
                # curves to use their full measured overlap.
                if std_key == "SRM3600":
                    mask_w = (q_ref >= 0.01) & (q_ref <= 0.2)
                    q_ref_w = q_ref[mask_w] if mask_w.any() else q_ref
                    i_ref_w = i_ref[mask_w] if mask_w.any() else i_ref
                else:
                    q_ref_w = q_ref
                    i_ref_w = i_ref
                q_min = max(np.nanmin(q), np.nanmin(q_ref_w))
                q_max = min(np.nanmax(q), np.nanmax(q_ref_w))
                q_mask = (q_ref_w >= q_min) & (q_ref_w <= q_max)
                q_ref_used = q_ref_w[q_mask]
                i_ref_used = i_ref_w[q_mask]
                if q_ref_used.size < 3:
                    raise ValueError("与参考曲线的 q 重叠区间不足，无法可靠标定。")

                if estimate_k_factor_robust is not None:
                    estimate_kwargs = {
                        "q_meas": q,
                        "i_meas_per_cm": i_net_vol,
                        "q_window": (
                            float(np.nanmin(q_ref_used)),
                            float(np.nanmax(q_ref_used)),
                        ),
                        "positive_floor": 1e-9,
                        "min_points": 3,
                        "standard_thickness_cm": thk_cm,
                    }
                    if std_key != "SRM3600":
                        estimate_kwargs.update(q_ref=q_ref_used, i_ref=i_ref_used)
                    k_res = estimate_k_factor_robust(**estimate_kwargs)
                    k_val = float(k_res.k_factor)
                    k_std = float(k_res.k_std)
                    k_statistical_u = float(k_res.k_statistical_standard_uncertainty)
                    k_standard_u = k_res.k_standard_uncertainty
                    k_expanded_u = k_res.k_expanded_uncertainty
                    k_coverage_factor = k_res.coverage_factor
                    q_min = float(k_res.q_min_overlap)
                    q_max = float(k_res.q_max_overlap)
                    ratios_used = np.asarray(k_res.ratios_used, dtype=np.float64)
                    points_total = int(k_res.points_total)
                else:
                    i_meas_interp = np.interp(q_ref_used, q, i_net_vol)
                    valid_idx = np.isfinite(i_meas_interp) & (i_meas_interp > 1e-9)
                    if np.sum(valid_idx) < 3:
                        raise ValueError("扣背景后信号过弱或为负，无法标定。")
                    ratios = i_ref_used[valid_idx] / i_meas_interp[valid_idx]
                    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
                    if ratios.size < 3:
                        raise ValueError("有效比值点数不足，无法稳健估计 K。")
                    r_med = np.nanmedian(ratios)
                    r_mad = np.nanmedian(np.abs(ratios - r_med))
                    ratios_used = ratios
                    if np.isfinite(r_mad) and r_mad > 0:
                        robust_sigma = 1.4826 * r_mad
                        inlier = np.abs(ratios - r_med) <= 3.0 * robust_sigma
                        if np.sum(inlier) >= 3:
                            ratios_used = ratios[inlier]
                    k_val = np.nanmedian(ratios_used)
                    k_std = np.nanstd(ratios_used)
                    k_statistical_u = float(
                        np.sqrt(np.pi / 2.0) * k_std / np.sqrt(len(ratios_used))
                    )
                    points_total = len(q_ref_used)

            if k_val <= 0:
                raise ValueError(f"计算得到的 K <= 0 ({k_val})，请检查本底缩放和参数。")

            if CalibrationContext is None:
                raise RuntimeError("CalibrationContext support is unavailable")

            bg_hashes = [rec["sha256"] for rec in bg_records]
            bg_exposures = [float(rec["exposure_s"]) for rec in bg_records]
            bg_monitors = [float(rec["monitor"]) for rec in bg_records]
            bg_transmissions = [float(rec["transmission"]) for rec in bg_records]

            reference_curve_sha256 = None
            water_temperature_c = None
            if std_key == "Water_20C":
                water_temperature_c = float(self.t1_water_temp.get())
            elif std_key != "SRM3600":
                reference_curve_sha256 = self._optional_file_sha256(
                    self.t1_std_ref_path.get()
                )

            if std_key in {"SRM3600", "Water_20C"}:
                if builtin_reference_identity is None:
                    raise RuntimeError("built-in reference identity support is unavailable")
                reference_identity = builtin_reference_identity(
                    std_key,
                    water_temperature_C=water_temperature_c,
                )
                reference_model_id = reference_identity.model_id
                reference_model_version = reference_identity.model_version
                reference_canonical_sha256 = reference_identity.canonical_sha256
            else:
                if canonical_reference_sha256 is None:
                    raise RuntimeError("canonical reference hashing support is unavailable")
                reference_model_id = "EXTERNAL_REFERENCE_CURVE"
                reference_model_version = "canonical-float64-v1"
                reference_canonical_sha256 = canonical_reference_sha256(q_ref, i_ref)

            calibration_context = CalibrationContext(
                formula_version=WORKBENCH_FORMULA_VERSION,
                monitor_mode=monitor_mode,
                poni_sha256=self._optional_file_sha256(files["poni"]),
                mask_sha256=self._optional_file_sha256(mask_path),
                flat_sha256=self._optional_file_sha256(flat_path),
                correct_solid_angle=apply_solid_angle,
                polarization_factor=polarization_factor if polarization_applied else None,
                standard_key=std_key,
                standard_thickness_cm=float(thk_cm),
                standard_data_sha256=self._optional_file_sha256(files["std"]),
                background_data_sha256=tuple(bg_hashes),
                dark_data_sha256=(self._optional_file_sha256(files["dark"]),),
                standard_monitor=float(p["std_i0"]),
                standard_transmission=float(p["std_t"]),
                standard_exposure_s=float(p["std_exp"]),
                background_monitors=tuple(bg_monitors),
                background_transmissions=tuple(bg_transmissions),
                background_exposure_s=tuple(bg_exposures),
                dark_exposure_s=(float(dark_exposure_s),),
                water_temperature_C=water_temperature_c,
                reference_curve_sha256=reference_curve_sha256,
                q_window=(float(q_min), float(q_max)),
                reference_model_id=reference_model_id,
                reference_model_version=reference_model_version,
                reference_canonical_sha256=reference_canonical_sha256,
                background_scale_alpha=1.0,
                background_composition_rule="arithmetic_mean_of_normalized_backgrounds",
                integration_unit="q_A^-1",
                integration_method=integration_method_used,
                integration_npt=1000,
                integration_engine_version=integration_engine_version,
                robust_estimator="median_with_mad_rejection",
                robust_mad_multiplier=3.0,
                robust_positive_floor=1e-9,
                robust_min_points=3,
                robust_zero_mad_relative_tolerance=1e-12,
            )
            # Report
            self.report("-" * 30)
            self.report(self.tr("rpt_calib_ok"))
            self.report(f"K-Factor: {k_val:.4f}")
            self.report(f"Q overlap : {q_min:.4f} to {q_max:.4f} A^-1")
            self.report(f"Points Used: {len(ratios_used)}/{points_total}")
            self.report(f"BG files used: {len(bg_used_paths)}")
            rel_std = (k_std / k_val * 100) if k_val != 0 else np.nan
            self.report(f"Std Dev : {k_std:.4f} ({rel_std:.1f}%)")
            if k_standard_u is not None:
                self.report(f"K standard uncertainty: {k_standard_u:.6g}")
                if k_expanded_u is not None and k_coverage_factor is not None:
                    self.report(
                        f"K expanded uncertainty: {k_expanded_u:.6g} "
                        f"(coverage factor={k_coverage_factor:.4g})"
                    )
                else:
                    self.report("K expanded uncertainty: unknown (coverage factor unavailable)")
            else:
                self.report(
                    "[警告] 参考标准系统不确定度未知；当前仅报告 K 点间统计分量。"
                )
            self.report("-" * 30)
            
            # Plot
            self.ax1.clear()
            colors = saxs_mpl_style.SCIENCE_COLORS
            if math.isfinite(q_min) and math.isfinite(q_max) and q_min < q_max:
                self.ax1.axvspan(
                    q_min,
                    q_max,
                    color=colors.get("band", "#dbeafe"),
                    alpha=0.22 if not getattr(self, "_is_dark_theme", False) else 0.14,
                    zorder=0,
                    label=f"Fit window [{q_min:.3g}, {q_max:.3g}] Å⁻¹",
                )
            self.ax1.loglog(
                q,
                i_net_vol,
                linestyle="--",
                color=colors["gray"],
                linewidth=1.15,
                alpha=0.72,
                label="Measured net",
                zorder=2,
            )
            self.ax1.loglog(
                q,
                i_net_vol * k_val,
                color=colors["blue"],
                linewidth=1.8,
                label="K-corrected",
                zorder=3,
            )
            std_label = STANDARD_REGISTRY[std_key].name if (STANDARD_REGISTRY and std_key in STANDARD_REGISTRY) else std_key
            if not is_water:
                self.ax1.loglog(
                    q_ref,
                    i_ref,
                    linestyle="none",
                    marker="o",
                    markersize=5.0,
                    markeredgewidth=1.35,
                    mfc="none",
                    mec=colors["orange"],
                    color=colors["orange"],
                    label=std_label,
                    zorder=4,
                )
            else:
                self.ax1.axhline(
                    float(i_ref[0]),
                    color=colors["orange"],
                    ls="--",
                    linewidth=1.4,
                    alpha=0.85,
                    label=std_label,
                    zorder=4,
                )
            self._style_axis_for_publication(
                self.ax1,
                preset="raw_inspection",
                xlabel=r"$q$ ($\mathrm{\AA}^{-1}$)",
                ylabel=r"Absolute intensity ($\mathrm{cm}^{-1}$)",
                grid=True,
            )
            self.ax1.set_title(f"{std_label}  ·  K = {k_val:.4g} ± {k_std:.3g} ({rel_std:.1f}%)")
            if hasattr(saxs_mpl_style, "style_canvas_for_theme"):
                saxs_mpl_style.style_canvas_for_theme(
                    self.fig1,
                    self._ui_colors,
                    is_dark=bool(getattr(self, "_is_dark_theme", False)),
                )
            self.canvas1.draw()
            self._update_calibration_kpis(
                k_val=k_val,
                k_std=k_std,
                q_min=q_min,
                q_max=q_max,
                points_used=len(ratios_used),
                points_total=points_total,
            )
            export_button = getattr(self, "calibration_export_button", None)
            if export_button is not None:
                export_button.configure(state="normal")
            
            # Save check file with error bars using a run id to avoid overwriting
            # previous calibration evidence.
            run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            calibration_output_dir = self.get_calibration_output_dir(files["std"])
            save_path = calibration_output_dir / f"calibration_check_{run_id}.csv"
            # We save the full profile with error bars
            statistical_error = sigma_net_vol * k_val
            if k_standard_u is None:
                partial_error = np.full_like(statistical_error, np.nan)
            else:
                partial_error = np.sqrt(
                    np.square(statistical_error) + np.square(i_net_vol * k_standard_u)
                )
            calibration_uncertainty = self.build_calibration_uncertainty_payload(
                k_statistical_u,
                k_standard_u,
                k_expanded_u,
                k_coverage_factor,
            )
            df = pd.DataFrame({
                "Q": q,
                "I_Abs": i_net_vol * k_val,
                "Error_Statistical": statistical_error,
                "Error_Partial_K_Included": partial_error,
                "CalibrationContextFingerprint": calibration_context.fingerprint(),
            })
            df.to_csv(save_path, index=False)
            # Read back the scientific check artifact before it can become the
            # active calibration state.  A successful write call alone does not
            # prove that the expected columns and values reached disk.
            check_readback = pd.read_csv(save_path)
            required_check_columns = {
                "Q",
                "I_Abs",
                "Error_Statistical",
                "Error_Partial_K_Included",
                "CalibrationContextFingerprint",
            }
            if not required_check_columns.issubset(check_readback.columns):
                raise ValueError("calibration check readback is missing required columns")
            if check_readback.empty or not np.all(np.isfinite(check_readback["Q"].to_numpy())):
                raise ValueError("calibration check readback is empty or non-finite")
            if set(check_readback["CalibrationContextFingerprint"].astype(str)) != {
                calibration_context.fingerprint()
            }:
                raise ValueError("calibration check readback context fingerprint mismatch")
            context_path = calibration_output_dir / f"calibration_context_{run_id}.json"
            context_json = json.dumps(
                calibration_context.to_dict(), indent=2, ensure_ascii=False
            )
            context_path.write_text(context_json, encoding="utf-8")
            context_readback = json.loads(context_path.read_text(encoding="utf-8"))
            if not isinstance(context_readback, dict):
                raise ValueError("calibration context readback is not an object")
            if context_readback != json.loads(context_json):
                raise ValueError("calibration context readback mismatch")
            if (
                hasattr(CalibrationContext, "from_dict")
                and CalibrationContext.from_dict(context_readback) != calibration_context
            ):
                raise ValueError("calibration context readback mismatch")
            record_path = calibration_output_dir / f"calibration_record_{run_id}.json"
            self.save_calibration_record(
                record_path,
                k_factor=k_val,
                calibration_context=calibration_context,
                calibration_uncertainty=calibration_uncertainty,
                poni_path=files["poni"],
                mask_path=mask_path,
                flat_path=flat_path,
                standard_data_path=files["std"],
                background_data_paths=tuple(bg_used_paths),
                dark_data_paths=(files["dark"],),
                reference_curve_path=(
                    self.t1_std_ref_path.get()
                    if std_key not in {"SRM3600", "Water_20C"}
                    else None
                ),
                reference_q=(q_ref if std_key not in {"SRM3600", "Water_20C"} else None),
                reference_i=(i_ref if std_key not in {"SRM3600", "Water_20C"} else None),
            )
            validated_record = _core_read_calibration_record(record_path)
            self.report(f"Saved profile: {save_path.name}")
            self.report(f"Saved calibration context: {context_path.name}")
            provenance_missing = validated_record.provenance_missing
            if provenance_missing:
                self.report(
                    f"Saved partial calibration record: {record_path.name}; "
                    f"missing provenance: {', '.join(provenance_missing)}"
                )
            else:
                self.report(f"Saved complete calibration record: {record_path.name}")

            self.append_k_history(
                files=files,
                params=p,
                monitor_mode=monitor_mode,
                apply_solid_angle=apply_solid_angle,
                k_val=k_val,
                k_std=k_std,
                points_used=len(ratios_used),
                q_min=q_min,
                q_max=q_max,
                output_dir=calibration_output_dir,
                run_id=run_id,
                calibration_check_path=save_path,
                calibration_context=calibration_context,
                calibration_context_path=context_path,
                calibration_record_path=record_path,
                calibration_uncertainty=calibration_uncertainty,
                bg_norm=norm_bg,
            )
            # Commit the newly calibrated state only after every scientific
            # artifact has been written, read back, and the history transaction
            # has succeeded.  Any exception above therefore leaves the prior K
            # and CalibrationContext untouched.
            self.global_vars["k_factor"].set(k_val)
            self.global_vars["k_solid_angle"].set(
                "on" if apply_solid_angle else "off"
            )
            self.calibration_context = validated_record.calibration_context
            self.calibration_record_provenance_complete = bool(
                validated_record.provenance_complete
            )
            self.calibration_record_source_files_verified = bool(
                validated_record.provenance_complete
            )
            self.calibration_k_value = float(k_val)
            self.calibration_uncertainty = calibration_uncertainty
            self.calibration_record_path = validated_record.record_path
            self.report("K history updated.")
            
        except Exception as e:
            self.show_error("msg_calib_error_title", str(e))
            self.report(f"[ERROR] {str(e)}")

    def get_calibration_output_dir(self, standard_path=None):
        standard_text = str(standard_path or "").strip()
        if standard_text:
            base = Path(standard_text).expanduser().parent
        else:
            base = Path.cwd()
        out_dir = base / "saxsabs_calibration_outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def get_k_history_path(self, standard_path=None):
        current = getattr(self, "_last_k_history_path", None)
        if current:
            return Path(current)
        standard_text = str(standard_path or "").strip()
        if not standard_text and hasattr(self, "t1_files"):
            try:
                standard_text = self.t1_files["std"].get()
            except Exception:
                standard_text = ""
        if standard_text:
            return self.get_calibration_output_dir(standard_text) / "k_factor_history.csv"
        legacy = Path(__file__).resolve().parent / "k_factor_history.csv"
        if legacy.exists():
            return legacy
        return self.get_calibration_output_dir() / "k_factor_history.csv"

    @staticmethod
    def _history_relative_path(value, history_dir):
        text = str(value or "").strip()
        if not text:
            return ""
        if ";" in text:
            return ";".join(
                SAXSAbsWorkbenchApp._history_relative_path(item, history_dir)
                for item in text.split(";")
                if item.strip()
            )
        path = Path(text).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        try:
            relative = os.path.relpath(path, start=Path(history_dir).resolve())
        except ValueError:
            return str(path)
        return relative.replace(os.sep, "/")

    @staticmethod
    def _write_k_history_atomic(frame, history_path):
        history_path = Path(history_path)
        temporary = history_path.with_name(
            f".{history_path.name}.{uuid.uuid4().hex}.tmp"
        )
        try:
            frame.to_csv(temporary, index=False, encoding="utf-8-sig")
            with temporary.open("r+b") as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, history_path)
        finally:
            temporary.unlink(missing_ok=True)
    def append_k_history(
        self,
        files,
        params,
        monitor_mode,
        apply_solid_angle,
        k_val,
        k_std,
        points_used,
        q_min,
        q_max,
        output_dir=None,
        run_id=None,
        calibration_check_path=None,
        calibration_context=None,
        calibration_context_path=None,
        calibration_record_path=None,
        calibration_uncertainty=None,
        bg_norm=None,
    ):
        if output_dir is None:
            output_dir = self.get_calibration_output_dir(files.get("std", ""))
        else:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        hist_path = output_dir / "k_factor_history.csv"
        self._last_k_history_path = hist_path
        std_norm = self.compute_norm_factor(
            params.get("std_exp", np.nan),
            params.get("std_i0", np.nan),
            params.get("std_t", np.nan),
            monitor_mode,
        )
        if bg_norm is None:
            bg_norm = self.compute_norm_factor(
                params.get("bg_exp", np.nan),
                params.get("bg_i0", np.nan),
                1.0,
                monitor_mode,
            )
        else:
            bg_norm = float(bg_norm)
        uncertainty = calibration_uncertainty or {}

        def history_optional_number(key):
            value = uncertainty.get(key)
            if value is None:
                return np.nan
            try:
                number = float(value)
            except (TypeError, ValueError):
                return np.nan
            return number if np.isfinite(number) else np.nan

        row = {
            "Timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "Run_ID": run_id or datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
            "Norm_Mode": monitor_mode,
            "Norm_Formula": self.monitor_norm_formula(monitor_mode),
            "SolidAngle_On": bool(apply_solid_angle),
            "K_Factor": float(k_val),
            "K_Std": float(k_std),
            "RelStd_pct": float((k_std / k_val * 100) if k_val else np.nan),
            "PointsUsed": int(points_used),
            "Q_Min": float(q_min),
            "Q_Max": float(q_max),
            "Std_File": self._history_relative_path(files.get("std", ""), output_dir),
            "BG_File": self._history_relative_path(files.get("bg", ""), output_dir),
            "Dark_File": self._history_relative_path(files.get("dark", ""), output_dir),
            "Poni_File": self._history_relative_path(files.get("poni", ""), output_dir),
            "Std_Thk_mm": float(params.get("std_thk", np.nan)),
            "Std_Norm": float(std_norm) if np.isfinite(std_norm) else np.nan,
            "BG_Norm": float(bg_norm) if np.isfinite(bg_norm) else np.nan,
            "Calibration_Check": self._history_relative_path(calibration_check_path, output_dir),
            "CalibrationContextFingerprint": (
                calibration_context.fingerprint() if calibration_context is not None else ""
            ),
            "CalibrationContextFile": self._history_relative_path(calibration_context_path, output_dir),
            "CalibrationRecordSchema": (
                CALIBRATION_RECORD_SCHEMA if calibration_record_path else ""
            ),
            "CalibrationRecordFile": self._history_relative_path(calibration_record_path, output_dir),
            "K_StandardUncertaintyStatus": uncertainty.get(
                "standard_uncertainty_status", "unknown"
            ),
            "K_StatisticalStandardUncertainty": history_optional_number(
                "k_statistical_standard_uncertainty"
            ),
            "K_StandardUncertainty": history_optional_number("k_standard_uncertainty"),
            "K_ExpandedUncertainty": history_optional_number("k_expanded_uncertainty"),
            "K_CoverageFactor": history_optional_number("coverage_factor"),
        }
        df_row = pd.DataFrame([row])
        if hist_path.exists():
            try:
                old = pd.read_csv(hist_path)
            except Exception as exc:
                raise ValueError(
                    f"existing K history is unreadable; refusing to overwrite: {hist_path}"
                ) from exc
            if "K_Factor" not in old.columns:
                raise ValueError(
                    f"existing K history schema is invalid; refusing to overwrite: {hist_path}"
                )
            out = pd.concat([old, df_row], ignore_index=True)
        else:
            out = df_row
        self._write_k_history_atomic(out, hist_path)

    def open_k_history(self):
        hist_path = self.get_k_history_path()
        if not hist_path.exists():
            self.show_info("msg_k_history_title", self.tr("msg_k_history_empty"))
            return

        try:
            df = pd.read_csv(hist_path)
            if df.empty:
                self.show_info("msg_k_history_title", self.tr("msg_k_history_file_empty"))
                return
        except Exception as e:
            self.show_error("msg_k_history_title", self.tr("msg_k_history_read_error").format(e=e))
            return

        top = tk.Toplevel(self.root)
        top.title(self.tr("title_k_history"))
        top.geometry("980x640")
        top.configure(background=self._ui_colors["background"])

        upper = ttk.Frame(top, padding=(12, 10, 12, 6))
        upper.pack(fill="both", expand=True)
        lower = ttk.Frame(top, padding=(12, 0, 12, 12))
        lower.pack(fill="both", expand=True)

        fig = self._new_figure("raw_inspection", figsize=(7.2, 3.4))
        ax = fig.add_subplot(111)
        x = np.arange(len(df))
        y = pd.to_numeric(df["K_Factor"], errors="coerce").to_numpy(dtype=np.float64)
        e = pd.to_numeric(df.get("K_Std", np.nan), errors="coerce").to_numpy(dtype=np.float64)
        colors = saxs_mpl_style.SCIENCE_COLORS

        if np.any(np.isfinite(e)):
            ax.errorbar(
                x,
                y,
                yerr=e,
                fmt="o-",
                capsize=3,
                color=colors["blue"],
                ecolor=colors["gray"],
                label="K ± Std",
            )
        else:
            ax.plot(x, y, "o-", color=colors["blue"], label="K")
        self._style_axis_for_publication(
            ax,
            preset="raw_inspection",
            xlabel="Run index",
            ylabel="K factor",
            grid=True,
        )
        ax.set_title("K-Factor Drift Monitor")
        self._track_auxiliary_figure(top, fig)
        self._add_figure_export_bar(upper, lambda: fig, "saxsabs_k_history")

        canvas = FigureCanvasTkAgg(fig, master=upper)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()

        txt = tk.Text(lower, font=self._get_ui_font(9), padx=10, pady=8)
        txt.pack(fill="both", expand=True)
        self._register_native_widget(txt)
        show_cols = [c for c in ["Timestamp", "Norm_Mode", "SolidAngle_On", "K_Factor", "K_Std", "RelStd_pct", "PointsUsed", "Q_Min", "Q_Max"] if c in df.columns]
        txt.insert(tk.END, df[show_cols].to_string(index=False))
        txt.configure(state="disabled")

    def report(self, msg):
        line = self._localize_runtime_text(msg)
        if hasattr(self, "txt_report"):
            # Semantic tag highlighting in report text widget
            tag = None
            msg_lower = msg.lower()
            if any(kw in msg_lower for kw in ("error", "fail", "失败", "错误", "blocked")):
                tag = "error"
            elif any(kw in msg_lower for kw in ("warning", "caution", "注意", "警告")):
                tag = "warning"
            elif any(kw in msg_lower for kw in ("success", "done", "完成", "成功", "ready")):
                tag = "success"
            elif "k-factor" in msg_lower or "k factor" in msg_lower or "k 因子" in msg_lower:
                tag = "kfactor"  # special prominent tag for the most important number
            start_idx = self.txt_report.index("end-1c")
            self.txt_report.configure(state="normal")
            try:
                self.txt_report.insert(tk.END, line + "\n")
            finally:
                self.txt_report.configure(state="disabled")
            if tag:
                end_idx = self.txt_report.index(tk.END)
                self.txt_report.tag_add(tag, start_idx, end_idx)
            self.txt_report.see(tk.END)
        # Mirror last message to status bar with semantic colour
        if hasattr(self, "_status_bar"):
            short = line.strip()[:120]
            self._status_var.set(short)
            msg_lower = msg.lower()
            if any(kw in msg_lower for kw in ("error", "fail", "失败", "错误", "blocked")):
                self._status_bar.configure(foreground=self._ui_colors["error"])
            elif any(kw in msg_lower for kw in ("warning", "caution", "注意", "警告")):
                self._status_bar.configure(foreground=self._ui_colors["warning"])
            elif any(kw in msg_lower for kw in ("success", "done", "完成", "成功", "ready")):
                self._status_bar.configure(foreground=self._ui_colors["success"])
            else:
                self._status_bar.configure(foreground=self._ui_colors["muted"])

    def log(self, msg):
        print(msg)
        self.report(msg)

    def get_selected_modes(self):
        modes = []
        if hasattr(self, "t2_mode_full") and self.t2_mode_full.get():
            modes.append("1d_full")
        if hasattr(self, "t2_mode_sector") and self.t2_mode_sector.get():
            modes.append("1d_sector")
        if hasattr(self, "t2_mode_chi") and self.t2_mode_chi.get():
            modes.append("radial_chi")
        return modes

    def normalize_t2_queue(self):
        """Deduplicate the Tab2 queue before any approval or execution check."""
        original = list(getattr(self, "t2_files", []) or [])
        normalized = []
        seen = set()
        for value in original:
            text = str(value).strip()
            if not text:
                continue
            try:
                key = str(Path(text).expanduser().resolve()).casefold()
            except OSError:
                key = text.casefold()
            if key in seen:
                continue
            seen.add(key)
            normalized.append(text)
        changed = normalized != original
        if changed:
            self.t2_files = normalized
            listbox = getattr(self, "lb_batch", None)
            if listbox is not None:
                try:
                    listbox.delete(0, tk.END)
                    for value in normalized:
                        listbox.insert(tk.END, Path(value).name)
                except Exception:
                    pass
            self.refresh_queue_status()
            self._invalidate_workbench_preflight("t2")
        return normalized, changed

    def normalize_t3_queue(self):
        """Deduplicate the Tab3 queue before preflight approval or execution."""
        original = list(getattr(self, "t3_files", []) or [])
        normalized = []
        seen = set()
        for value in original:
            text = str(value).strip()
            if not text:
                continue
            try:
                key = str(Path(text).expanduser().resolve()).casefold()
            except OSError:
                key = text.casefold()
            if key in seen:
                continue
            seen.add(key)
            normalized.append(text)
        changed = normalized != original
        if changed:
            self.t3_files = normalized
            listbox = getattr(self, "lb_ext1d", None)
            if listbox is not None:
                try:
                    listbox.delete(0, tk.END)
                    for value in normalized:
                        listbox.insert(tk.END, Path(value).name)
                except Exception:
                    pass
            self.refresh_external_1d_status()
            self._invalidate_workbench_preflight("t3")
        return normalized, changed

    def validate_t2_mode_contract(self, selected_modes, fluorescence_enabled):
        """Reject fluorescence for radial-chi, whose output is not corrected."""
        if "radial_chi" in set(selected_modes or ()) and bool(fluorescence_enabled):
            raise ValueError(
                "radial_chi output does not apply fluorescence correction; disable "
                "fluorescence or select a corrected 1D Q output before continuing."
            )

    @staticmethod
    def validate_fixed_reference_shape(sample_path, reference_payload):
        """Use the execution loader to verify a fixed reference/sample shape pair."""
        loaded_sample = _workbench_load_detector_image(sample_path, dtype=None)
        sample_shape = tuple(np.asarray(loaded_sample.data).shape)
        reference_shape = tuple(
            np.asarray(reference_payload["fixed_dark_data"]).shape
        )
        if sample_shape != reference_shape:
            raise ValueError(
                f"sample/reference shape mismatch {sample_shape} vs {reference_shape}"
            )
        return sample_shape

    def add_bg_library_files(self):
        fs = filedialog.askopenfilenames(filetypes=[("Image", "*.tif *.tiff *.edf *.cbf")])
        initial_count = len(self.t2_bg_candidates)
        for f in fs:
            if f not in self.t2_bg_candidates:
                self.t2_bg_candidates.append(f)
        self.t2_bg_lib_info.set(self.tr("var_bg_lib").format(n=len(self.t2_bg_candidates)))
        if len(self.t2_bg_candidates) != initial_count:
            self._invalidate_workbench_preflight("t2")

    def add_dark_library_files(self):
        fs = filedialog.askopenfilenames(filetypes=[("Image", "*.tif *.tiff *.edf *.cbf")])
        initial_count = len(self.t2_dark_candidates)
        for f in fs:
            if f not in self.t2_dark_candidates:
                self.t2_dark_candidates.append(f)
        self.t2_dark_lib_info.set(self.tr("var_dark_lib").format(n=len(self.t2_dark_candidates)))
        if len(self.t2_dark_candidates) != initial_count:
            self._invalidate_workbench_preflight("t2")

    def _collect_image_files_recursive(self, root_dir):
        root = Path(root_dir)
        exts = {".tif", ".tiff", ".edf", ".cbf"}
        if not root.exists():
            return []
        files = [
            str(p)
            for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in exts
        ]
        return sorted(files, key=lambda x: x.lower())

    def add_bg_library_folder_recursive(self):
        directory = filedialog.askdirectory()
        if not directory:
            return
        added = 0
        for f in self._collect_image_files_recursive(directory):
            if f not in self.t2_bg_candidates:
                self.t2_bg_candidates.append(f)
                added += 1
        self.t2_bg_lib_info.set(self.tr("var_bg_lib").format(n=len(self.t2_bg_candidates)))
        self.log(f"[BG库] 递归添加 {added} 个背景候选文件。")

        if added:
            self._invalidate_workbench_preflight("t2")

    def add_dark_library_folder_recursive(self):
        directory = filedialog.askdirectory()
        if not directory:
            return
        added = 0
        for f in self._collect_image_files_recursive(directory):
            if f not in self.t2_dark_candidates:
                self.t2_dark_candidates.append(f)
                added += 1
        self.t2_dark_lib_info.set(self.tr("var_dark_lib").format(n=len(self.t2_dark_candidates)))
        self.log(f"[Dark库] 递归添加 {added} 个暗场候选文件。")

        if added:
            self._invalidate_workbench_preflight("t2")

    def clear_reference_libraries(self):
        if (self.t2_bg_candidates or self.t2_dark_candidates) and not self.confirm_action("confirm_clear_ref_lib"):
            return
        changed = bool(self.t2_bg_candidates or self.t2_dark_candidates)
        self.t2_bg_candidates = []
        self.t2_dark_candidates = []
        self.t2_bg_lib_info.set(self.tr("var_bg_lib").format(n=0))
        self.t2_dark_lib_info.set(self.tr("var_dark_lib").format(n=0))
        if changed:
            self._invalidate_workbench_preflight("t2")

    def process_sample_task(self, idx, fpath, out_stem, context):
        logs = []
        mode_stats = {m: {"ok": 0, "fail": 0, "skip": 0} for m in context["selected_modes"]}

        def log_line(msg):
            logs.append(msg)

        def load_data(path):
            if context["parallel"]:
                return _workbench_load_detector_pixels(path)
            with context["cache_lock"]:
                if path in context["image_cache"]:
                    return context["image_cache"][path]
            d = _workbench_load_detector_pixels(path)
            with context["cache_lock"]:
                context["image_cache"][path] = d
            return d

        fname = Path(fpath).name
        exp = np.nan
        mon = np.nan
        trans = np.nan
        thk_cm = np.nan
        norm_s = np.nan
        bg_norm_used = np.nan
        bg_path_used = ""
        dark_path_used = ""
        bg_score = np.nan
        dark_score = np.nan
        bg_reject_reason = ""
        dark_reject_reason = ""
        outputs = []
        mode_errors = []
        cal2d_status = "未启用"
        cal2d_reason = ""
        cal2d_sample_id = ""
        cal2d_image = ""
        cal2d_metadata = ""
        cal2d_poni = ""
        cal2d_mask = ""
        status = "失败"
        reason = ""
        fluo_audit = self.external_fluorescence_audit_payload(
            context.get("fluorescence") or self.disabled_fluorescence_payload()
        )
        fluorescence_applied = False
        fluorescence_f0_applied = None
        profile_error_semantics = "statistical_only"
        combined_uncertainty_status = "unknown"

        def _record_fluo_audit(fluo_meta):
            nonlocal fluorescence_applied, fluorescence_f0_applied
            nonlocal profile_error_semantics, combined_uncertainty_status
            if not fluo_meta:
                return
            fluorescence_applied = True
            if "fluorescence_f0" in fluo_meta:
                try:
                    fluorescence_f0_applied = float(fluo_meta["fluorescence_f0"])
                except (TypeError, ValueError):
                    pass
            if fluo_meta.get("uncertainty_type") == "combined_standard":
                profile_error_semantics = "combined_standard_fluorescence"
                combined_uncertainty_status = "combined_standard"
            else:
                profile_error_semantics = "statistical_only_unknown_fluorescence"
                combined_uncertainty_status = "unknown"

        try:
            fluorescence_payload = context.get("fluorescence") or {}
            self.validate_t2_mode_contract(
                context.get("selected_modes", ()),
                fluorescence_payload.get("enabled", False),
            )
            run_policy = context.get("run_policy")
            if run_policy is None:
                run_policy = SimpleNamespace(
                    resume_enabled=bool(context.get("resume", False)),
                    overwrite_existing=bool(context.get("overwrite", False)),
                    mode=(
                        "overwrite"
                        if bool(context.get("overwrite", False))
                        else ("resume-skip" if bool(context.get("resume", False)) else "always-run")
                    ),
                    should_skip_existing=lambda exists: bool(exists)
                    and bool(context.get("resume", False))
                    and (not bool(context.get("overwrite", False))),
                )

            expected_targets = self.build_sample_output_targets(context, out_stem)
            if (not context.get("export_cal2d")) and expected_targets and should_skip_all_existing(
                [p.exists() for _, p in expected_targets],
                run_policy,
            ):
                    for mode_tag, p in expected_targets:
                        mode_key = "1d_sector" if mode_tag.startswith("1d_sector") else mode_tag
                        mode_stats[mode_key]["skip"] += 1
                        outputs.append(f"{mode_tag}:{p.name}(existing)")
                    status = "已跳过"
                    reason = "所有模式输出已存在"
                    log_line(f"[跳过] {fname}: 所有输出已存在")
                    row = {
                        "Index": idx,
                        "File": fname,
                        "FullPath": str(fpath),
                        "FileMTime": datetime.datetime.fromtimestamp(Path(fpath).stat().st_mtime).isoformat(timespec="seconds") if Path(fpath).exists() else "",
                        "GroupID": "",
                        "Status": status,
                        "Reason": reason,
                        "K_Factor": context.get("k_factor", ""),
                        "CalibrationContextFingerprint": context.get(
                            "calibration_context_fingerprint", ""
                        ),
                        "SolidAngle": "ON" if context.get("apply_solid_angle") else "OFF",
                        "Polarization_Applied": bool(context.get("polarization_applied")),
                        "Polarization_Factor": context.get("polarization"),
                        "Norm_Mode": context["monitor_mode"],
                        "Exposure_s": exp,
                        "Monitor": mon,
                        "Trans": trans,
                        "Thk_cm": thk_cm,
                        "Thickness_Method": context.get("calc_mode", ""),
                        "Norm_s": norm_s,
                        "BG_Norm": bg_norm_used,
                        "BG_Used": bg_path_used,
                        "Dark_Used": dark_path_used,
                        "BG_Score": bg_score,
                        "Dark_Score": dark_score,
                        "BG_Reject_Reason": bg_reject_reason,
                        "Dark_Reject_Reason": dark_reject_reason,
                        "ModesSelected": ",".join(context["selected_modes"]),
                        "Outputs": " | ".join(outputs),
                        "OutputDir": "",
                        "Cal2D_Status": cal2d_status,
                        "Cal2D_Reason": cal2d_reason,
                        "Cal2D_SampleID": cal2d_sample_id,
                        "Cal2D_Image": cal2d_image,
                        "Cal2D_Metadata": cal2d_metadata,
                        "Cal2D_PONI": cal2d_poni,
                        "Cal2D_Mask": cal2d_mask,
                    }
                    return {"row": row, "logs": logs, "mode_stats": mode_stats}

            ai = context["ai_shared"] if not context["parallel"] else pyFAI.load(context["poni_path"])
            loaded_sample = _workbench_load_detector_image(fpath)
            d_s = np.asarray(loaded_sample.data, dtype=np.float64)
            sample_header = loaded_sample.header

            exp, mon, trans = self.parse_header(fpath, header_dict=sample_header)
            monitor_mode = context["monitor_mode"]
            missing = []
            if exp is None:
                missing.append("exp")
            if mon is None:
                missing.append("mon")
            if trans is None:
                missing.append("trans")
            if missing:
                raise ValueError(f"文件头缺少关键字段: {', '.join(missing)}")

            exp = float(exp) if exp is not None else np.nan
            mon = float(mon)
            trans = float(trans)
            if not (np.isfinite(exp) and np.isfinite(mon) and np.isfinite(trans)):
                raise ValueError("文件头参数存在非法值（非有限数）")
            if exp <= 0:
                raise ValueError(f"曝光时间非法: exp={exp}")
            if mon <= 0:
                raise ValueError(f"I0 非法: mon={mon}")
            if not (0 < trans <= 1):
                raise ValueError(f"透过率超范围 (0,1]: {trans}")

            sample_meta = {
                "exp": exp if np.isfinite(exp) else None,
                "mon": mon,
                "trans": trans,
                "mtime": Path(fpath).stat().st_mtime if Path(fpath).exists() else None,
                "shape": tuple(d_s.shape),
            }

            if context["ref_mode"] == "fixed":
                d_dark = context["fixed_dark_data"]
                dark_exposure_s = context.get("fixed_dark_exposure_s")
                if dark_exposure_s is None:
                    raise ValueError("dark exposure metadata is required for absolute reduction")
                bg_norm = context["fixed_bg_norm"]
                img_bg_net = context["fixed_bg_net"]
                bg_path_used = context["fixed_bg_path"]
                dark_path_used = context["fixed_dark_path"]
            else:
                bg_ref, bg_score, bg_rejected = self.select_best_reference(
                    sample_meta,
                    context["bg_library"],
                    kind="bg",
                    return_rejections=True,
                )
                dark_ref, dark_score, dark_rejected = self.select_best_reference(
                    sample_meta,
                    context["dark_library"],
                    kind="dark",
                    return_rejections=True,
                )
                bg_reject_reason = self.summarize_reference_rejections(bg_rejected)
                dark_reject_reason = self.summarize_reference_rejections(dark_rejected)
                if bg_ref is None or dark_ref is None:
                    raise ValueError("自动匹配失败：BG/Dark 库为空或不兼容")

                bg_path_used = bg_ref["path"]
                dark_path_used = dark_ref["path"]
                d_bg = load_data(bg_path_used)
                d_dark = load_data(dark_path_used)
                dark_exposure_s = dark_ref.get("exp")
                if dark_exposure_s is None:
                    raise ValueError("matched dark exposure metadata is required")
                if validate_blank_transmission is None or normalize_detector_frame is None:
                    raise RuntimeError("shared detector reduction support is unavailable")
                validate_blank_transmission(bg_ref.get("trans"))
                bg_frame = normalize_detector_frame(
                    d_bg,
                    d_dark,
                    image_exposure_s=bg_ref.get("exp"),
                    dark_exposure_s=dark_exposure_s,
                    monitor=bg_ref.get("mon"),
                    transmission=1.0,
                    monitor_mode=monitor_mode,
                )
                bg_norm = bg_frame.normalization_factor
                img_bg_net = bg_frame.image

            self._assert_same_shape(d_s, d_dark, "sample", "dark")
            self._assert_same_shape(d_s, img_bg_net, "sample", "bg_net")
            bg_norm_used = bg_norm

            mask_arr = context["mask_arr"]
            flat_arr = context["flat_arr"]
            if mask_arr is not None and tuple(mask_arr.shape) != tuple(d_s.shape):
                raise ValueError(f"Mask 尺寸不匹配: {mask_arr.shape} vs {d_s.shape}")
            if flat_arr is not None and tuple(flat_arr.shape) != tuple(d_s.shape):
                raise ValueError(f"Flat 尺寸不匹配: {flat_arr.shape} vs {d_s.shape}")

            # --- Thickness Logic ---
            if context["calc_mode"] == "auto":
                if trans >= 0.999 or trans <= 0.001:
                    raise ValueError(f"透过率不适合自动厚度计算: {trans}")
                thk_cm = -math.log(trans) / context["mu"]
            else:
                thk_cm = context["fixed_thk_cm"]
            if not np.isfinite(thk_cm) or thk_cm <= 0:
                raise ValueError(f"厚度计算结果非法: {thk_cm}")

            if normalize_detector_frame is None:
                raise RuntimeError("shared detector reduction support is unavailable")
            sample_frame = normalize_detector_frame(
                d_s,
                d_dark,
                image_exposure_s=exp,
                dark_exposure_s=dark_exposure_s,
                monitor=mon,
                transmission=trans,
                monitor_mode=monitor_mode,
            )
            norm_s = sample_frame.normalization_factor
            alpha = float(context.get("bg_alpha", 1.0))
            if not np.isfinite(alpha) or alpha <= 0:
                raise ValueError("background alpha must be finite and > 0")
            img_net = sample_frame.image - alpha * img_bg_net

            integ_kwargs_common = self.build_integration_correction_kwargs(
                correct_solid_angle=context["apply_solid_angle"],
                error_model=context["error_model"],
                mask=mask_arr,
                flat=flat_arr,
                polarization_factor=(
                    context["polarization"] if context.get("polarization_applied") else None
                ),
            )

            mode_success = 0
            mode_skip = 0
            scale_factor = context["k_factor"] / thk_cm
            thickness_source = (
                "tab2_fixed_thickness_input"
                if str(context.get("calc_mode", "")).strip().lower() == "fixed"
                else "tab2_beer_lambert_diagnostic"
            )
            calibration_context_obj = context.get("calibration_context_obj")
            k_factor_val = context.get("k_factor")
            cal2d_success = 0
            cal2d_skip = 0
            if context.get("export_cal2d"):
                if (
                    Calibrated2DExportConfig is None
                    or build_absolute_detector_image is None
                    or make_sample_id is None
                    or write_calibrated2d_package is None
                ):
                    raise RuntimeError("calibrated 2D 导出模块不可用。")
                try:
                    cal2d_sample_id = make_sample_id(out_stem, fpath)
                    cal2d_root = Path(context["cal2d_root"])
                    if run_policy.mode == "always-run":
                        cal2d_sample_id = _allocate_calibrated2d_rerun_id(
                            cal2d_root, cal2d_sample_id
                        )
                    cal2d_paths = _calibrated2d_package_paths(cal2d_root, cal2d_sample_id)
                    cal2d_target = cal2d_paths["image"]
                    flat_for_export = (
                        flat_arr if context.get("cal2d_apply_flat") else None
                    )
                    cal2d_img = build_absolute_detector_image(
                        img_net,
                        k_factor=context["k_factor"],
                        thickness_cm=thk_cm,
                        flat=flat_for_export,
                        apply_flat=(
                            bool(context.get("cal2d_apply_flat"))
                            and flat_arr is not None
                        ),
                    )
                    cal2d_meta = {
                        "calibration_context": context.get("calibration_context", {}),
                        "calibration_context_fingerprint": context.get(
                            "calibration_context_fingerprint", ""
                        ),
                        "calibration_record_path": context.get(
                            "calibration_record_path", ""
                        ),
                        "normalization": {
                            "mode": monitor_mode,
                            "formula": self.monitor_norm_formula(monitor_mode),
                            "sample_exp_s": exp if np.isfinite(exp) else None,
                            "sample_i0": mon,
                            "sample_transmission": trans,
                            "norm_sample": norm_s,
                            "k_factor": context["k_factor"],
                            "thickness_cm": thk_cm,
                        },
                        "background": {
                            "alpha": context.get("bg_alpha", 1.0),
                            "bg_file": bg_path_used,
                            "bg_norm": bg_norm_used,
                            "dark_file": dark_path_used,
                        },
                        "integration_policy": {
                            "correctSolidAngle": bool(context.get("apply_solid_angle")),
                            "polarization_applied": bool(
                                context.get("polarization_applied")
                            ),
                            "polarization_factor": context.get("polarization"),
                            "flat_applied_in_image": (
                                bool(context.get("cal2d_apply_flat"))
                                and flat_arr is not None
                            ),
                            "mask_convention": "pyFAI: 0=valid, 1=masked",
                        },
                        "flat_path": (
                            None
                            if (
                                bool(context.get("cal2d_apply_flat"))
                                and flat_arr is not None
                            )
                            else context.get("flat_path", "")
                        ),
                        "software": {
                            "program": APP_NAME,
                            "program_version": APP_VERSION,
                            "pyFAI_version": getattr(pyFAI, "__version__", "unknown"),
                            "fabio_version": getattr(fabio, "__version__", "unknown"),
                        },
                        "source": {
                            "file_mtime": (
                                datetime.datetime.fromtimestamp(
                                    Path(fpath).stat().st_mtime
                                ).isoformat(timespec="seconds")
                                if Path(fpath).exists()
                                else ""
                            ),
                            "output_stem": out_stem,
                            "cal2d_dtype": context.get("cal2d_dtype", "float32"),
                        },
                    }
                    cal2d_has_existing = any(path.exists() for path in cal2d_paths.values())
                    if run_policy.should_skip_existing(cal2d_has_existing):
                        cal2d_paths = _validate_existing_calibrated2d_package(
                            cal2d_root,
                            cal2d_sample_id,
                            expected_image=cal2d_img,
                            expected_mask=mask_arr,
                            expected_poni_path=context["poni_path"],
                            expected_metadata=cal2d_meta,
                        )
                        cal2d_status = "已跳过"
                        cal2d_reason = "完整输出包已存在"
                        cal2d_image = str(cal2d_paths["image"])
                        cal2d_metadata = str(cal2d_paths["metadata"])
                        cal2d_poni = str(cal2d_paths["poni"])
                        cal2d_mask = str(cal2d_paths["mask_npy"])
                        outputs.append(f"cal2d:{cal2d_target.name}(existing)")
                        cal2d_skip = 1
                    else:
                        result_cal2d = write_calibrated2d_package(
                            Calibrated2DExportConfig(
                                root_dir=cal2d_root,
                                sample_id=cal2d_sample_id,
                                raw_sample_path=fpath,
                                poni_path=context["poni_path"],
                                image=cal2d_img,
                                mask=mask_arr,
                                dtype=context.get("cal2d_dtype", "float32"),
                                overwrite=run_policy.overwrite_existing,
                                metadata=cal2d_meta,
                            )
                        )
                        cal2d_status = "成功"
                        cal2d_image = str(result_cal2d.image_path)
                        cal2d_metadata = str(result_cal2d.metadata_path)
                        cal2d_poni = str(result_cal2d.poni_path)
                        cal2d_mask = str(result_cal2d.mask_npy_path)
                        outputs.append(f"cal2d:{result_cal2d.image_path.name}")
                        cal2d_success = 1
                except Exception as cal2d_err:
                    cal2d_status = "失败"
                    cal2d_reason = str(cal2d_err)
                    mode_errors.append(f"cal2d: {cal2d_err}")

            expected_total = len(self.build_sample_output_targets(context, out_stem))
            expected_total += 1 if context.get("export_cal2d") else 0
            if expected_total <= 0:
                expected_total = len(context["selected_modes"])

            for mode in context["selected_modes"]:
                output_format = context.get("output_format", "tsv")
                out_path = self.resolve_profile_output_path(
                    self.mode_output_path(context["save_dirs"], mode, out_stem),
                    output_format,
                )
                try:
                    if mode != "1d_sector" and run_policy.should_skip_existing(out_path.exists()):
                        outputs.append(f"{mode}:{out_path.name}(existing)")
                        mode_stats[mode]["skip"] += 1
                        mode_skip += 1
                        continue

                    if mode == "1d_full":
                        res = ai.integrate1d(
                            img_net,
                            1000,
                            unit="q_A^-1",
                            **integ_kwargs_common,
                        )
                        i_abs = np.asarray(res.intensity, dtype=np.float64) * scale_factor
                        if getattr(res, "sigma", None) is None:
                            i_err = np.full_like(i_abs, np.nan)
                        else:
                            i_err = np.asarray(res.sigma, dtype=np.float64) * scale_factor
                        (
                            i_abs,
                            i_err,
                            combined_uncertainty,
                            fluo_meta,
                            extra_corrections,
                        ) = self.apply_workbench_fluorescence_to_profile(
                            res.radial, i_abs, i_err, context.get("fluorescence")
                        )
                        issue = self.profile_health_issue(i_abs)
                        if issue:
                            raise ValueError(issue)
                        written_path = self.save_profile_table(
                            out_path,
                            res.radial,
                            i_abs,
                            i_err,
                            "Q_A^-1",
                            output_format=output_format,
                            run_policy=run_policy,
                            calibration_context=calibration_context_obj,
                            extra_corrections=extra_corrections,
                            combined_uncertainty=combined_uncertainty,
                            uncertainty_metadata=fluo_meta,
                            thickness_cm=thk_cm,
                            thickness_source=thickness_source,
                            k_factor=k_factor_val,
                        )
                        _record_fluo_audit(fluo_meta)
                        outputs.append(f"{mode}:{written_path.name}")
                        mode_stats[mode]["ok"] += 1
                        mode_success += 1

                    elif mode == "1d_sector":
                        sector_specs = context["sector_specs"]
                        save_each = bool(context.get("sector_save_each", True))
                        save_sum = bool(context.get("sector_save_combined", False))
                        sector_results = {}
                        multi_sector = len(sector_specs) > 1

                        sum_out_path = None
                        sum_need_write = False
                        if save_sum:
                            sum_out_path = self.resolve_profile_output_path(
                                context["sector_combined_dir"] / f"{out_stem}.dat",
                                output_format,
                            )
                            if run_policy.should_skip_existing(sum_out_path.exists()):
                                outputs.append(f"1d_sector_sum:{sum_out_path.name}(existing)")
                                mode_stats[mode]["skip"] += 1
                                mode_skip += 1
                            else:
                                sum_need_write = True

                        for spec in sector_specs:
                            spec_tag = f"1d_sector{spec['label']}"
                            each_out_path = None
                            need_each_write = False
                            if save_each:
                                each_dir = context["sector_save_dirs"].get(spec["key"])
                                if each_dir is None:
                                    mode_stats[mode]["fail"] += 1
                                    mode_errors.append(f"{spec_tag}: 缺少输出目录映射")
                                    continue
                                each_out_path = self.resolve_profile_output_path(
                                    each_dir / f"{out_stem}.dat",
                                    output_format,
                                )
                                each_disp = (
                                    f"{each_out_path.parent.name}/{each_out_path.name}"
                                    if multi_sector else each_out_path.name
                                )
                                if run_policy.should_skip_existing(each_out_path.exists()):
                                    outputs.append(f"{spec_tag}:{each_disp}(existing)")
                                    mode_stats[mode]["skip"] += 1
                                    mode_skip += 1
                                else:
                                    need_each_write = True

                            need_result = need_each_write or sum_need_write
                            if not need_result:
                                continue

                            try:
                                res, sec_min_n, sec_max_n, sec_wrap = self.integrate1d_sector(
                                    ai,
                                    img_net,
                                    1000,
                                    spec["sec_min"],
                                    spec["sec_max"],
                                    **integ_kwargs_common,
                                )
                                sector_results[spec["key"]] = res

                                if need_each_write and each_out_path is not None:
                                    i_abs = np.asarray(res.intensity, dtype=np.float64) * scale_factor
                                    if getattr(res, "sigma", None) is None:
                                        i_err = np.full_like(i_abs, np.nan)
                                    else:
                                        i_err = np.asarray(res.sigma, dtype=np.float64) * scale_factor
                                    (
                                        i_abs,
                                        i_err,
                                        combined_uncertainty,
                                        fluo_meta,
                                        extra_corrections,
                                    ) = self.apply_workbench_fluorescence_to_profile(
                                        res.radial, i_abs, i_err, context.get("fluorescence")
                                    )
                                    issue = self.profile_health_issue(i_abs)
                                    if issue:
                                        raise ValueError(issue)
                                    written_path = self.save_profile_table(
                                        each_out_path,
                                        res.radial,
                                        i_abs,
                                        i_err,
                                        "Q_A^-1",
                                        output_format=output_format,
                                        run_policy=run_policy,
                                        calibration_context=calibration_context_obj,
                                        extra_corrections=extra_corrections,
                                        combined_uncertainty=combined_uncertainty,
                                        uncertainty_metadata=fluo_meta,
                                        thickness_cm=thk_cm,
                                        thickness_source=thickness_source,
                                        k_factor=k_factor_val,
                                    )
                                    _record_fluo_audit(fluo_meta)
                                    written_disp = (
                                        f"{written_path.parent.name}/{written_path.name}"
                                        if multi_sector
                                        else written_path.name
                                    )
                                    outputs.append(f"{spec_tag}:{written_disp}")
                                    mode_stats[mode]["ok"] += 1
                                    mode_success += 1

                                if sec_wrap:
                                    log_line(
                                        f"[提示] {fname} {spec['label']}: 跨±180°，按 [{sec_min_n:.2f},180] 与 [-180,{sec_max_n:.2f}] 合并积分"
                                    )
                            except Exception as sector_err:
                                mode_stats[mode]["fail"] += 1
                                mode_errors.append(f"{spec_tag}: {sector_err}")

                        if sum_need_write and sum_out_path is not None:
                            missing = [s for s in sector_specs if s["key"] not in sector_results]
                            if missing:
                                miss_lbl = ",".join([m["label"] for m in missing[:3]])
                                if len(missing) > 3:
                                    miss_lbl += ",..."
                                mode_stats[mode]["fail"] += 1
                                mode_errors.append(f"1d_sector_sum: 扇区结果不完整，无法合并 ({miss_lbl})")
                            else:
                                try:
                                    merge = self.merge_integrate1d_results(
                                        [sector_results[s["key"]] for s in sector_specs]
                                    )
                                    i_abs = np.asarray(merge.intensity, dtype=np.float64) * scale_factor
                                    if getattr(merge, "sigma", None) is None:
                                        i_err = np.full_like(i_abs, np.nan)
                                    else:
                                        i_err = np.asarray(merge.sigma, dtype=np.float64) * scale_factor
                                    (
                                        i_abs,
                                        i_err,
                                        combined_uncertainty,
                                        fluo_meta,
                                        extra_corrections,
                                    ) = self.apply_workbench_fluorescence_to_profile(
                                        merge.radial, i_abs, i_err, context.get("fluorescence")
                                    )
                                    issue = self.profile_health_issue(i_abs)
                                    if issue:
                                        raise ValueError(issue)
                                    written_path = self.save_profile_table(
                                        sum_out_path,
                                        merge.radial,
                                        i_abs,
                                        i_err,
                                        "Q_A^-1",
                                        output_format=output_format,
                                        run_policy=run_policy,
                                        calibration_context=calibration_context_obj,
                                        extra_corrections=extra_corrections,
                                        combined_uncertainty=combined_uncertainty,
                                        uncertainty_metadata=fluo_meta,
                                        thickness_cm=thk_cm,
                                        thickness_source=thickness_source,
                                        k_factor=k_factor_val,
                                    )
                                    _record_fluo_audit(fluo_meta)
                                    outputs.append(f"1d_sector_sum:{written_path.name}")
                                    mode_stats[mode]["ok"] += 1
                                    mode_success += 1
                                except Exception as sum_err:
                                    mode_stats[mode]["fail"] += 1
                                    mode_errors.append(f"1d_sector_sum: {sum_err}")

                    elif mode == "radial_chi":
                        qmin = context["qmin"]
                        qmax = context["qmax"]
                        try:
                            res = ai.integrate_radial(
                                img_net,
                                360,
                                unit="chi_deg",
                                radial_unit="q_A^-1",
                                radial_range=(qmin, qmax),
                                **integ_kwargs_common,
                            )
                        except TypeError as radial_err:
                            if "radial_unit" not in str(radial_err):
                                raise
                            # 兼容旧版 pyFAI: 默认 radial_range 单位是 q_nm^-1
                            res = ai.integrate_radial(
                                img_net,
                                360,
                                unit="chi_deg",
                                radial_range=(qmin * 10.0, qmax * 10.0),
                                **integ_kwargs_common,
                            )
                            log_line(f"[警告] {fname}: pyFAI 不支持 radial_unit，q 区间已按 A^-1->nm^-1 转换")
                        i_abs = np.asarray(res.intensity, dtype=np.float64) * scale_factor
                        if getattr(res, "sigma", None) is None:
                            i_err = np.full_like(i_abs, np.nan)
                        else:
                            i_err = np.asarray(res.sigma, dtype=np.float64) * scale_factor
                        issue = self.profile_health_issue(i_abs)
                        if issue:
                            raise ValueError(issue)
                        written_path = self.save_profile_table(
                            out_path,
                            res.radial,
                            i_abs,
                            i_err,
                            "Chi_deg",
                            output_format=output_format,
                            run_policy=run_policy,
                            calibration_context=calibration_context_obj,
                            thickness_cm=thk_cm,
                            thickness_source=thickness_source,
                            k_factor=k_factor_val,
                        )
                        outputs.append(f"{mode}:{written_path.name}")
                        mode_stats[mode]["ok"] += 1
                        mode_success += 1

                    else:
                        raise ValueError(f"不支持的积分模式: {mode}")

                except Exception as mode_err:
                    mode_stats[mode]["fail"] += 1
                    mode_errors.append(f"{mode}: {mode_err}")

            total_success = mode_success + cal2d_success
            total_skip = mode_skip + cal2d_skip
            if total_skip == expected_total and total_success == 0 and not mode_errors:
                status = "已跳过"
                reason = "所有输出已存在"
                log_line(f"[跳过] {fname}: 所有输出已存在")
            elif total_success > 0 and not mode_errors:
                status = "成功"
                log_line(f"[成功] {fname} -> {', '.join(outputs)}")
            elif total_success > 0:
                status = "部分成功"
                reason = " | ".join(mode_errors)
                log_line(f"[部分成功] {fname} -> {', '.join(outputs)}")
                log_line(f"[模式失败] {fname}: {reason}")
            else:
                status = "失败"
                reason = " | ".join(mode_errors) if mode_errors else "无输出"
                log_line(f"[失败] {fname}: {reason}")

        except Exception as file_err:
            status = "失败"
            reason = str(file_err)
            log_line(f"[失败] {fname}: {reason}")

        # --- Enhanced row for better traceability and comparison (Priority A) ---
        row = {
            "Index": idx,
            "File": fname,
            "FullPath": str(fpath),
            "FileMTime": datetime.datetime.fromtimestamp(Path(fpath).stat().st_mtime).isoformat(timespec="seconds") if Path(fpath).exists() else "",
            "GroupID": "",  # Will be filled later when 机时 grouping is deeper integrated
            "Status": status,
            "Reason": reason,
            "K_Factor": context.get("k_factor", ""),
            "CalibrationContextFingerprint": context.get(
                "calibration_context_fingerprint", ""
            ),
            "SolidAngle": "ON" if context.get("apply_solid_angle") else "OFF",
            "Polarization_Applied": bool(context.get("polarization_applied")),
            "Polarization_Factor": context.get("polarization"),
            "Norm_Mode": context["monitor_mode"],
            "Exposure_s": exp,
            "Monitor": mon,
            "Trans": trans,
            "Thk_cm": thk_cm,
            "Thickness_Method": context.get("calc_mode", ""),
            "Norm_s": norm_s,
            "BG_Norm": bg_norm_used,
            "BG_Alpha": float(context.get("bg_alpha", 1.0)),
            "BG_Used": bg_path_used,
            "Dark_Used": dark_path_used,
            "BG_Score": bg_score,
            "Dark_Score": dark_score,
            "BG_Reject_Reason": bg_reject_reason,
            "Dark_Reject_Reason": dark_reject_reason,
            "ModesSelected": ",".join(context["selected_modes"]),
            "FluorescenceEnabled": fluo_audit["enabled"],
            "FluorescenceApplied": fluorescence_applied,
            "FluorescenceMethod": fluo_audit["method"] or "",
            "FluorescenceF0": (
                fluorescence_f0_applied
                if fluorescence_f0_applied is not None
                else (
                    fluo_audit["f0"]
                    if fluo_audit["f0"] is not None
                    else np.nan
                )
            ),
            "FluorescenceBeta": (
                fluo_audit["beta"]
                if fluo_audit["beta"] is not None
                else np.nan
            ),
            "FluorescencePath": fluo_audit["path"],
            "FluorescenceSHA256": fluo_audit["sha256"] or "",
            "ProfileErrorSemantics": profile_error_semantics,
            "CombinedStandardUncertaintyStatus": combined_uncertainty_status,
            "Outputs": " | ".join(outputs),
            "OutputDir": str(context.get("save_dirs", {}).get("1d_full", "")) if "1d_full" in context.get("selected_modes", []) else "",
            "Cal2D_Status": cal2d_status,
            "Cal2D_Reason": cal2d_reason,
            "Cal2D_SampleID": cal2d_sample_id,
            "Cal2D_Image": cal2d_image,
            "Cal2D_Metadata": cal2d_metadata,
            "Cal2D_PONI": cal2d_poni,
            "Cal2D_Mask": cal2d_mask,
        }
        return {"row": row, "logs": logs, "mode_stats": mode_stats}

    # =========================================================================
    # Logic: Batch (2D Subtraction Kernel + Error)
    # =========================================================================
    @staticmethod
    def validate_batch_workers(value):
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("并行线程数必须为正整数。")
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("并行线程数必须为正整数。") from exc
        if not np.isfinite(numeric) or not numeric.is_integer():
            raise ValueError("并行线程数必须为正整数。")
        workers = int(numeric)
        if workers < 1 or workers > MAX_BATCH_WORKERS:
            raise ValueError(
                f"并行线程数必须在 1..{MAX_BATCH_WORKERS}；收到 {workers}。"
            )
        return workers

    def prepare_batch_references(self, *, ref_mode, bg_path, dark_path, monitor_mode):
        """Prepare only the reference source selected by the operator."""
        mode = str(ref_mode or "").strip().lower()
        if mode not in {"fixed", "auto"}:
            raise ValueError(f"未知参考模式: {ref_mode}")

        if mode == "auto":
            bg_library = self.build_reference_library(self.t2_bg_candidates)
            dark_library = self.build_reference_library(self.t2_dark_candidates)
            if not bg_library:
                raise ValueError("自动匹配模式下 BG 库为空。")
            if not dark_library:
                raise ValueError("自动匹配模式下 Dark 库为空。")
            return {
                "ref_mode": mode,
                "fixed_dark_data": None,
                "fixed_dark_exposure_s": None,
                "fixed_bg_net": None,
                "fixed_bg_norm": None,
                "fixed_bg_path": "",
                "fixed_dark_path": "",
                "bg_library": bg_library,
                "dark_library": dark_library,
            }

        bg_text = str(bg_path or "").strip()
        dark_text = str(dark_path or "").strip()
        if not bg_text or not dark_text:
            raise ValueError("固定参考模式缺少背景或暗场文件。")
        fixed_dark_data = _workbench_load_detector_pixels(dark_text)
        fixed_dark_exposure_s = self.read_required_dark_exposure(dark_text)
        bg_paths = self.split_path_list(bg_text)
        if not bg_paths:
            raise ValueError("缺少背景文件。")
        fixed_bg_net, bg_norm_list, bg_used_paths = self.build_composite_bg_net(
            bg_paths=bg_paths,
            d_dark=fixed_dark_data,
            monitor_mode=monitor_mode,
            fallback_triplet=(
                self.global_vars["bg_exp"].get(),
                self.global_vars["bg_i0"].get(),
                self.global_vars["bg_t"].get(),
            ),
            dark_exposure_s=fixed_dark_exposure_s,
            ref_shape=fixed_dark_data.shape,
        )
        fixed_bg_norm = float(np.nanmedian(np.asarray(bg_norm_list, dtype=np.float64)))
        if not np.isfinite(fixed_bg_norm) or fixed_bg_norm <= 0:
            raise ValueError("背景归一化因子 <= 0，请检查 BG 的 Time/I0/T。")
        return {
            "ref_mode": mode,
            "fixed_dark_data": fixed_dark_data,
            "fixed_dark_exposure_s": fixed_dark_exposure_s,
            "fixed_bg_net": fixed_bg_net,
            "fixed_bg_norm": fixed_bg_norm,
            "fixed_bg_path": ";".join(bg_used_paths),
            "fixed_dark_path": dark_text,
            "bg_library": [],
            "dark_library": [],
        }
    def run_batch(self):
        self._reset_workbench_job_state("t2")
        try:
            self._set_workbench_job_state("t2", "running")
            original_queue_count = len(getattr(self, "t2_files", []) or [])
            files, queue_changed = self.normalize_t2_queue()
            if queue_changed:
                self.log(
                    f"[提示] 队列去重：移除重复文件 {original_queue_count - len(files)} 个"
                )
            if str(self.t2_calc_mode.get()).strip().lower() != "fixed":
                raise ValueError(
                    "Tab2 formal output requires fixed thickness; legacy per-frame "
                    "Beer-Lambert thickness is diagnostic-only."
                )
            if bool(self.t2_resume_enabled.get()):
                raise ValueError(
                    "Tab2 formal output does not permit legacy exists-only resume."
                )
            if not files:
                raise ValueError("队列为空：请先添加样品文件。")
            # Approval must cover the normalized queue and every setting used
            # below; a stale approval is rejected after duplicate removal.
            self._require_current_workbench_preflight("t2")
            k = float(self.global_vars["k_factor"].get())
            bg_p = self.global_vars["bg_path"].get()
            dk_p = self.global_vars["dark_path"].get()
            poni = self.global_vars["poni_path"].get()
            
            if k <= 0:
                raise ValueError("K 因子无效（必须 > 0）。")
            if not str(poni or "").strip():
                raise ValueError("缺少 poni 文件。")
            ref_mode = str(self.t2_ref_mode.get()).strip().lower()
            if ref_mode not in {"fixed", "auto"}:
                raise ValueError(f"未知参考模式: {ref_mode}")
            monitor_mode = self.get_monitor_mode()
            self.log(f"[配置] I0 归一化模式: {monitor_mode} (norm={self.monitor_norm_formula(monitor_mode)})")
            self.log(f"[配置] SolidAngle 修正: {'ON' if bool(self.t2_apply_solid_angle.get()) else 'OFF'}")

            selected_modes = self.get_selected_modes()
            fluorescence_enabled = bool(
                getattr(getattr(self, "t2_fluo_enabled", None), "get", lambda: False)()
            )
            self.validate_t2_mode_contract(selected_modes, fluorescence_enabled)
            output_format = str(
                getattr(self, "t2_output_format", None).get()
                if getattr(self, "t2_output_format", None) is not None
                else "tsv"
            ).strip().lower()
            self.validate_output_format_for_axis(
                output_format,
                "Chi_deg" if "radial_chi" in selected_modes else "Q_A^-1",
            )
            export_cal2d = bool(self.t2_export_cal2d.get()) if hasattr(self, "t2_export_cal2d") else False
            if not selected_modes and not export_cal2d:
                raise ValueError("未选择输出：请至少勾选一种积分模式，或启用校正后2D数据包导出。")
            if export_cal2d and write_calibrated2d_package is None:
                raise ValueError("calibrated 2D 导出模块不可用。")

            apply_solid_angle = bool(self.t2_apply_solid_angle.get())
            k_solid_state = str(self.global_vars["k_solid_angle"].get()).strip().lower()
            if k_solid_state in ("on", "off"):
                k_solid_bool = (k_solid_state == "on")
                if apply_solid_angle != k_solid_bool:
                    raise ValueError(
                        "SolidAngle 设置与 K 因子标定状态不一致："
                        f"K 使用 {'ON' if k_solid_bool else 'OFF'}，当前批处理为 {'ON' if apply_solid_angle else 'OFF'}。"
                        "请切换为一致设置，或重新运行 Tab1 标定。"
                    )
            else:
                self.log("[警告] 当前 K 因子缺少 SolidAngle 状态信息，无法自动校验一致性。建议重新标定 K。")

            ai = pyFAI.load(poni)
            if "radial_chi" in selected_modes and not hasattr(ai, "integrate_radial"):
                raise RuntimeError("当前 pyFAI 不支持 integrate_radial，请取消织构模式或升级 pyFAI。")
            sector_specs = []
            sector_save_each = bool(self.t2_sector_save_each.get())
            sector_save_combined = bool(self.t2_sector_save_combined.get())
            if "1d_sector" in selected_modes:
                sector_specs = self.get_t2_sector_specs()
                if not sector_save_each and not sector_save_combined:
                    raise ValueError("已启用扇区模式，但未选择任何扇区输出（请勾选“分扇区分别保存”或“扇区合并保存”）。")
                sec_brief = "; ".join([f"{s['index']}:{s['label']}" for s in sector_specs[:6]])
                if len(sector_specs) > 6:
                    sec_brief += "; ..."
                self.log(f"[配置] 扇区列表({len(sector_specs)}): {sec_brief}")
            radial_qmin = None
            radial_qmax = None
            if "radial_chi" in selected_modes:
                try:
                    radial_qmin = float(self.t2_rad_qmin.get())
                    radial_qmax = float(self.t2_rad_qmax.get())
                except (tk.TclError, TypeError, ValueError) as exc:
                    raise ValueError("织构 q 范围无效：qmin 必须 < qmax。") from exc
                if not (
                    np.isfinite(radial_qmin)
                    and np.isfinite(radial_qmax)
                    and radial_qmin < radial_qmax
                ):
                    raise ValueError("织构 q 范围无效：qmin 必须 < qmax。")

            references = self.prepare_batch_references(
                ref_mode=ref_mode,
                bg_path=bg_p,
                dark_path=dk_p,
                monitor_mode=monitor_mode,
            )
            fixed_dark_data = references["fixed_dark_data"]
            fixed_dark_exposure_s = references["fixed_dark_exposure_s"]
            fixed_bg_net = references["fixed_bg_net"]
            fixed_bg_norm = references["fixed_bg_norm"]
            bg_used_paths = (
                references["fixed_bg_path"].split(";")
                if references["fixed_bg_path"]
                else []
            )
            bg_library = references["bg_library"]
            dark_library = references["dark_library"]

            # A fixed reference has one known normalization that can be compared
            # with the batch. Auto references are checked after per-sample matching.
            if ref_mode == "fixed":
                probe_norms = []
                for fp in files[: min(20, len(files))]:
                    try:
                        e, m, t = self.parse_header(fp)
                        n = self.compute_norm_factor(e, m, t, monitor_mode)
                        if np.isfinite(n) and n > 0:
                            probe_norms.append(float(n))
                    except Exception:
                        continue
                if probe_norms:
                    med_sample_norm = float(
                        np.nanmedian(np.asarray(probe_norms, dtype=np.float64))
                    )
                    if np.isfinite(med_sample_norm) and med_sample_norm > 0:
                        bg_ratio = fixed_bg_norm / med_sample_norm
                        if bg_ratio < 0.01 or bg_ratio > 100.0:
                            raise ValueError(
                                "BG_Norm 与样品 Norm_s 量级差异过大 "
                                f"(BG/样品中位={bg_ratio:.3g}, "
                                f"BG_Norm={fixed_bg_norm:.6g}, "
                                f"SampleMed={med_sample_norm:.6g})，请检查 BG 的 "
                                "Time/I0/T、I0 语义或头字段映射。"
                            )
            strict_instrument = bool(self.t2_strict_instrument.get())
            if strict_instrument:
                try:
                    tol_pct = float(self.t2_instr_tol_pct.get())
                except (tk.TclError, TypeError, ValueError) as exc:
                    raise ValueError("仪器一致性容差必须为非负有限数。") from exc
                if not np.isfinite(tol_pct) or tol_pct < 0:
                    raise ValueError("仪器一致性容差必须为非负有限数。")
                issues = self.check_instrument_consistency(files, poni_path=poni, tol_pct=tol_pct)
                if issues:
                    preview = "\n".join(issues[:10])
                    tail = "\n..." if len(issues) > 10 else ""
                    raise ValueError(f"仪器一致性检查失败（前10项）:\n{preview}{tail}")
            else:
                try:
                    tol_pct = float(self.t2_instr_tol_pct.get())
                    if not np.isfinite(tol_pct):
                        tol_pct = None
                except (tk.TclError, TypeError, ValueError):
                    tol_pct = None

            mask_arr = self.load_optional_array(self.t2_mask_path.get().strip(), "Mask")
            if mask_arr is not None:
                mask_arr = np.asarray(mask_arr) != 0
            flat_arr = self.load_optional_array(self.t2_flat_path.get().strip(), "Flat")
            if flat_arr is not None:
                flat_arr = np.asarray(flat_arr, dtype=np.float64)

            polarization_applied, pol = self.resolve_t2_polarization()
            pol_for_validation = 0.0 if pol is None else pol
            if (
                not np.isfinite(pol_for_validation)
                or pol_for_validation < -1.0
                or pol_for_validation > 1.0
            ):
                raise ValueError("Polarization 因子必须在 [-1, 1]。")
            error_model = self.t2_error_model.get().strip().lower()
            if error_model not in ("azimuthal", "poisson", "none"):
                raise ValueError("误差模型仅支持 azimuthal / poisson / none。")
            cal2d_dtype = self.t2_cal2d_dtype.get().strip().lower() if hasattr(self, "t2_cal2d_dtype") else "float32"
            if export_cal2d and cal2d_dtype not in ("float32", "float64"):
                raise ValueError("Cal2D dtype 仅支持 float32 / float64。")
            active_calibration_context = self.require_calibration_context_for_batch(
                k_factor=k,
                monitor_mode=monitor_mode,
                poni_path=poni,
                mask_path=self.t2_mask_path.get().strip(),
                flat_path=self.t2_flat_path.get().strip(),
                correct_solid_angle=apply_solid_angle,
                polarization_factor=pol if polarization_applied else None,
            )
            thickness_config = self.resolve_sample_thickness_config(
                mode=self.t2_calc_mode.get(),
                mu_value=self.t2_mu.get(),
                fixed_thickness_mm=self.t2_fixed_thk.get(),
            )
            mu = thickness_config["mu_cm_inv"]
            fixed_thk_cm = thickness_config["fixed_thickness_cm"]

            custom_out_root = self.t2_output_root.get().strip() if hasattr(self, "t2_output_root") else ""
            if custom_out_root:
                out_root = Path(custom_out_root).expanduser()
                out_root.mkdir(parents=True, exist_ok=True)
                self.log(f"[配置] 输出根目录(自定义): {out_root}")
            else:
                out_root = Path(files[0]).parent
                self.log(f"[配置] 输出根目录(默认样品目录): {out_root}")
            save_dirs = {}
            sector_save_dirs = {}
            sector_combined_dir = None
            for mode in selected_modes:
                if mode == "1d_sector":
                    base = out_root / "processed_robust_1d_sector"
                    base.mkdir(exist_ok=True)
                    save_dirs[mode] = base
                    if sector_save_each:
                        multi = len(sector_specs) > 1
                        for spec in sector_specs:
                            d = base / spec["key"] if multi else base
                            d.mkdir(exist_ok=True)
                            sector_save_dirs[spec["key"]] = d
                    if sector_save_combined:
                        sector_combined_dir = out_root / "processed_robust_1d_sector_combined"
                        sector_combined_dir.mkdir(exist_ok=True)
                else:
                    d = out_root / f"processed_robust_{mode}"
                    d.mkdir(exist_ok=True)
                    save_dirs[mode] = d
            cal2d_root = out_root / "processed_calibrated_2d"
            if export_cal2d:
                cal2d_root.mkdir(exist_ok=True)
            report_dir = out_root / "processed_robust_reports"
            report_dir.mkdir(exist_ok=True)
            stem_map = self.build_output_stem_map(files)

            self.prog_bar["maximum"] = len(files)
            self.prog_bar["value"] = 0

            workers = self.validate_batch_workers(self.t2_workers.get())

            overwrite = bool(self.t2_overwrite.get())
            resume = bool(self.t2_resume_enabled.get())
            if parse_run_policy is not None:
                run_policy = parse_run_policy(resume_enabled=resume, overwrite_existing=overwrite)
            else:
                run_policy = SimpleNamespace(
                    resume_enabled=resume,
                    overwrite_existing=overwrite,
                    mode=("overwrite" if overwrite else ("resume-skip" if resume else "always-run")),
                    should_skip_existing=lambda exists: bool(exists) and resume and (not overwrite),
                )
            self.log(f"[配置] Existing-output 策略: {run_policy.mode} (resume={resume}, overwrite={overwrite})")

            bg_alpha_enabled = bool(
                getattr(self, "t2_alpha_enabled", None).get()
                if getattr(self, "t2_alpha_enabled", None) is not None
                else False
            )
            if bg_alpha_enabled:
                try:
                    bg_alpha = float(self.t2_alpha.get())
                except (tk.TclError, TypeError, ValueError) as exc:
                    raise ValueError("Background scaling factor alpha must be finite and > 0.") from exc
                if not np.isfinite(bg_alpha) or bg_alpha <= 0:
                    raise ValueError("Background scaling factor alpha must be finite and > 0.")
            else:
                bg_alpha = 1.0
            fluorescence_info = self.prepare_workbench_fluorescence(
                source="t2",
                pipeline_mode="scaled",
                calibration_context=active_calibration_context,
                k_factor=k,
                require_scaled_pipeline=False,
            )
            fluorescence_audit = self.external_fluorescence_audit_payload(fluorescence_info)

            context = {
                "selected_modes": selected_modes,
                "save_dirs": save_dirs,
                "poni_path": poni,
                "ai_shared": ai,
                "parallel": workers > 1,
                "cache_lock": threading.Lock(),
                "image_cache": {},
                "k_factor": k,
                "monitor_mode": monitor_mode,
                "calc_mode": self.t2_calc_mode.get(),
                "mu": mu,
                "fixed_thk_cm": fixed_thk_cm,
                "fixed_bg_net": fixed_bg_net,
                "fixed_dark_data": fixed_dark_data,
                "fixed_dark_exposure_s": fixed_dark_exposure_s,
                "fixed_bg_norm": fixed_bg_norm,
                "fixed_bg_path": ";".join(bg_used_paths),
                "fixed_dark_path": references["fixed_dark_path"],
                "ref_mode": ref_mode,
                "bg_library": bg_library,
                "dark_library": dark_library,
                "mask_arr": mask_arr,
                "flat_arr": flat_arr,
                "error_model": error_model,
                "apply_solid_angle": bool(self.t2_apply_solid_angle.get()),
                "polarization_applied": polarization_applied,
                "polarization": pol,
                "sector_specs": sector_specs,
                "sector_save_each": sector_save_each,
                "sector_save_combined": sector_save_combined,
                "sector_save_dirs": sector_save_dirs,
                "sector_combined_dir": sector_combined_dir,
                "qmin": radial_qmin,
                "qmax": radial_qmax,
                "overwrite": overwrite,
                "resume": resume,
                "run_policy": run_policy,
                "bg_alpha": bg_alpha,
                "fluorescence": fluorescence_info,
                "output_format": output_format,
                "export_cal2d": export_cal2d,
                "cal2d_root": cal2d_root,
                "cal2d_dtype": cal2d_dtype,
                "cal2d_apply_flat": bool(self.t2_cal2d_apply_flat.get()) if hasattr(self, "t2_cal2d_apply_flat") else True,
                "flat_path": self.t2_flat_path.get().strip(),
                "calibration_context_obj": active_calibration_context,
                "calibration_context": active_calibration_context.to_dict(),
                "calibration_context_fingerprint": active_calibration_context.fingerprint(),
                "calibration_record_path": str(
                    getattr(self, "calibration_record_path", None) or ""
                ),
            }

            rows = []
            sample_success = 0
            sample_partial = 0
            sample_fail = 0
            sample_skip = 0
            mode_ok_count = {m: 0 for m in selected_modes}
            mode_fail_count = {m: 0 for m in selected_modes}
            mode_skip_count = {m: 0 for m in selected_modes}

            tasks = [(idx, fpath, stem_map[fpath]) for idx, fpath in enumerate(files)]
            processed = 0

            if workers == 1:
                for idx, fpath, out_stem in tasks:
                    result = self.process_sample_task(idx, fpath, out_stem, context)
                    rows.append(result["row"])
                    for line in result["logs"]:
                        self.log(line)

                    for m in selected_modes:
                        mode_ok_count[m] += result["mode_stats"][m]["ok"]
                        mode_fail_count[m] += result["mode_stats"][m]["fail"]
                        mode_skip_count[m] += result["mode_stats"][m]["skip"]

                    st = result["row"]["Status"]
                    if st == "成功":
                        sample_success += 1
                    elif st == "部分成功":
                        sample_partial += 1
                    elif st == "已跳过":
                        sample_skip += 1
                    else:
                        sample_fail += 1

                    processed += 1
                    self.prog_bar["value"] = processed
                    self.root.update_idletasks()
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                    futures = {
                        ex.submit(self.process_sample_task, idx, fpath, out_stem, context): (idx, fpath)
                        for idx, fpath, out_stem in tasks
                    }
                    for fut in concurrent.futures.as_completed(futures):
                        result = fut.result()
                        rows.append(result["row"])
                        for line in result["logs"]:
                            self.log(line)

                        for m in selected_modes:
                            mode_ok_count[m] += result["mode_stats"][m]["ok"]
                            mode_fail_count[m] += result["mode_stats"][m]["fail"]
                            mode_skip_count[m] += result["mode_stats"][m]["skip"]

                        st = result["row"]["Status"]
                        if st == "成功":
                            sample_success += 1
                        elif st == "部分成功":
                            sample_partial += 1
                        elif st == "已跳过":
                            sample_skip += 1
                        else:
                            sample_fail += 1

                        processed += 1
                        self.prog_bar["value"] = processed
                        self.root.update_idletasks()

            rows.sort(key=lambda x: x.get("Index", 0))
            for r in rows:
                r.pop("Index", None)

            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            report_path = report_dir / f"batch_report_{stamp}.csv"
            pd.DataFrame(rows).to_csv(report_path, index=False, encoding="utf-8-sig")
            cal2d_manifest_path = None
            if export_cal2d:
                cal2d_manifest_rows = []
                for r in rows:
                    if r.get("Cal2D_Status") in ("成功", "已跳过") or r.get("Cal2D_Image"):
                        cal2d_manifest_rows.append({
                            "sample_id": r.get("Cal2D_SampleID", ""),
                            "status": r.get("Cal2D_Status", ""),
                            "reason": r.get("Cal2D_Reason", ""),
                            "raw_sample": r.get("FullPath", ""),
                            "calibrated_image": r.get("Cal2D_Image", ""),
                            "poni": r.get("Cal2D_PONI", ""),
                            "mask_npy": r.get("Cal2D_Mask", ""),
                            "metadata": r.get("Cal2D_Metadata", ""),
                            "k_factor": r.get("K_Factor", ""),
                            "thickness_cm": r.get("Thk_cm", ""),
                            "norm_s": r.get("Norm_s", ""),
                        })
                cal2d_manifest_path = cal2d_root / f"manifest_cal2d_{stamp}.csv"
                pd.DataFrame(cal2d_manifest_rows).to_csv(
                    cal2d_manifest_path,
                    index=False,
                    encoding="utf-8-sig",
                )
                self.log(f"[完成] 已生成 Cal2D manifest: {cal2d_manifest_path.name}")

            # --- Generate batch_manifest.json for full job traceability (Priority A) ---
            try:
                manifest = {
                    "run_id": stamp,
                    "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                    "software": {
                        "name": "SAXSAbs Workbench",
                        "version": APP_VERSION,
                    },
                    "input": {
                        "files": [str(f) for f in files],
                        "count": len(files),
                    },
                    "global_settings": {
                        "k_factor": k,
                        "calibration_context": active_calibration_context.to_dict(),
                        "calibration_context_fingerprint": active_calibration_context.fingerprint(),
                        "calibration_record_path": str(
                            getattr(self, "calibration_record_path", None) or ""
                        ),
                        "solid_angle": "ON" if apply_solid_angle else "OFF",
                        "polarization_applied": polarization_applied,
                        "polarization_factor": pol,
                        "monitor_mode": monitor_mode,
                        "ref_mode": ref_mode,
                        "calc_mode": self.t2_calc_mode.get(),
                        "mu": mu if self.t2_calc_mode.get() == "auto" else None,
                        "mu_used_in_thickness_model": self.t2_calc_mode.get() == "auto",
                        "mu_provenance": (
                            getattr(self, "t2_mu_provenance", None)
                            if self.t2_calc_mode.get() == "auto"
                            else None
                        ),
                        "fixed_thk_cm": fixed_thk_cm if self.t2_calc_mode.get() == "fixed" else None,
                        "alpha": bg_alpha,
                        "fluorescence": fluorescence_audit,
                        "output_format": output_format,
                        "export_calibrated_2d": export_cal2d,
                        "calibrated_2d_dtype": cal2d_dtype if export_cal2d else None,
                        "calibrated_2d_apply_flat": bool(self.t2_cal2d_apply_flat.get()) if export_cal2d else None,
                    },
                    "bg_dark": {
                        "bg_paths": bg_used_paths,
                        "dark_path": references["fixed_dark_path"],
                        "dark_exposure_s": fixed_dark_exposure_s,
                        "fixed_bg_norm": fixed_bg_norm,
                        "bg_library_count": len(bg_library) if 'bg_library' in locals() else 0,
                        "dark_library_count": len(dark_library) if 'dark_library' in locals() else 0,
                    },
                    "integration": {
                        "modes": selected_modes,
                        "sector_specs": sector_specs,
                        "sector_save_each": sector_save_each,
                        "sector_save_combined": sector_save_combined,
                        "qmin_radial_chi": radial_qmin,
                        "qmax_radial_chi": radial_qmax,
                    },
                    "execution": {
                        "workers": workers,
                        "resume": resume,
                        "overwrite": overwrite,
                        "strict_instrument": strict_instrument,
                        "tolerance_pct": tol_pct,
                    },
                    "output": {
                        "root": str(out_root),
                        "report_file": str(report_path),
                        "calibrated_2d_root": str(cal2d_root) if export_cal2d else None,
                        "calibrated_2d_manifest": str(cal2d_manifest_path) if cal2d_manifest_path else None,
                    },
                    "grouping": {
                        "groups_detected": len(getattr(self, "t2_groups", [])),
                        "group_ids": [g.get("id", "") for g in getattr(self, "t2_groups", [])],
                    }
                }
                manifest_path = report_dir / f"batch_manifest_{stamp}.json"
                with open(manifest_path, "w", encoding="utf-8") as f:
                    json.dump(manifest, f, indent=2, ensure_ascii=False)
                self.log(f"[完成] 已生成批处理作业清单: {manifest_path.name}")
            except Exception as manifest_err:
                self.log(f"[警告] 生成 batch_manifest 失败: {manifest_err}")

            tab3_meta_stamp = None
            tab3_meta_latest = None
            tab3_meta_rows = 0
            try:
                tab3_meta_stamp, tab3_meta_latest, tab3_meta_rows = self.export_tab3_metadata_from_report(
                    report_path,
                    stamp=stamp,
                )
            except Exception as e:
                self.log(f"[警告] 自动导出 Tab3 metadata 失败: {e}")

            meta_path = report_dir / f"run_meta_{stamp}.json"
            output_dirs_meta = {}
            for m in selected_modes:
                if m != "1d_sector":
                    output_dirs_meta[m] = str(save_dirs[m])
                    continue
                output_dirs_meta["1d_sector_base"] = str(save_dirs[m])
                if sector_save_each:
                    output_dirs_meta["1d_sector_each"] = {
                        spec["label"]: str(sector_save_dirs.get(spec["key"], save_dirs[m]))
                        for spec in sector_specs
                    }
                if sector_save_combined and sector_combined_dir is not None:
                    output_dirs_meta["1d_sector_sum"] = str(sector_combined_dir)
            if export_cal2d:
                output_dirs_meta["calibrated_2d"] = str(cal2d_root)

            meta = {
                "timestamp": stamp,
                "selected_modes": selected_modes,
                "files_total": len(files),
                "workers": workers,
                "k_factor": k,
                "calibration_context": active_calibration_context.to_dict(),
                "calibration_context_fingerprint": active_calibration_context.fingerprint(),
                "calibration_record_path": str(
                    getattr(self, "calibration_record_path", None) or ""
                ),
                "monitor_mode": monitor_mode,
                "norm_formula": self.monitor_norm_formula(monitor_mode),
                "calc_mode": self.t2_calc_mode.get(),
                "mu_cm^-1": mu if self.t2_calc_mode.get() == "auto" else None,
                "mu_used_in_thickness_model": self.t2_calc_mode.get() == "auto",
                "fixed_thickness_mm": self.t2_fixed_thk.get(),
                "bg_alpha_enabled": bg_alpha_enabled,
                "bg_alpha": bg_alpha,
                "fluorescence": fluorescence_audit,
                "reference_mode": ref_mode,
                "fixed_bg_path": references["fixed_bg_path"],
                "fixed_dark_path": references["fixed_dark_path"],
                "bg_library_count": len(bg_library),
                "dark_library_count": len(dark_library),
                "error_model": error_model,
                "correct_solid_angle": bool(self.t2_apply_solid_angle.get()),
                "k_solid_angle_state": str(self.global_vars["k_solid_angle"].get()),
                "polarization_applied": polarization_applied,
                "polarization_factor": pol,
                "mask_path": self.t2_mask_path.get().strip(),
                "flat_path": self.t2_flat_path.get().strip(),
                "resume_enabled": resume,
                "overwrite": overwrite,
                "existing_output_policy": run_policy.mode,
                "strict_instrument": strict_instrument,
                "instrument_tol_pct": tol_pct,
                "sector_specs": sector_specs,
                "sector_save_each": sector_save_each,
                "sector_save_combined": sector_save_combined,
                "output_root": str(out_root),
                "output_root_custom": bool(custom_out_root),
                "output_dirs": output_dirs_meta,
                "calibrated_2d": {
                    "enabled": export_cal2d,
                    "root": str(cal2d_root) if export_cal2d else None,
                    "manifest_csv": str(cal2d_manifest_path) if cal2d_manifest_path else None,
                    "dtype": cal2d_dtype if export_cal2d else None,
                    "flat_applied_in_image": bool(self.t2_cal2d_apply_flat.get()) if export_cal2d else None,
                },
                "report_csv": str(report_path),
                "tab3_metadata_csv": str(tab3_meta_stamp) if tab3_meta_stamp else None,
                "tab3_metadata_latest": str(tab3_meta_latest) if tab3_meta_latest else None,
                "tab3_metadata_rows": int(tab3_meta_rows),
                "sample_summary": {
                    "success": sample_success,
                    "partial": sample_partial,
                    "skipped": sample_skip,
                    "failed": sample_fail,
                },
                "mode_summary": {
                    m: {"ok": mode_ok_count[m], "skip": mode_skip_count[m], "fail": mode_fail_count[m]}
                    for m in selected_modes
                },
                "versions": {
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "pyFAI": getattr(pyFAI, "__version__", "unknown"),
                    "fabio": getattr(fabio, "__version__", "unknown"),
                },
            }
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)

            if self.language == "en":
                mode_summary = "\n".join(
                    [
                        f"{m}: success {mode_ok_count[m]} / skipped {mode_skip_count[m]} / "
                        f"failed {mode_fail_count[m]}"
                        for m in selected_modes
                    ]
                )
            else:
                mode_summary = "\n".join(
                    [
                        f"{m}: 成功{mode_ok_count[m]} / 跳过{mode_skip_count[m]} / "
                        f"失败{mode_fail_count[m]}"
                        for m in selected_modes
                    ]
                )
            if not mode_summary:
                mode_summary = self.tr("msg_batch_no_1d")
            dir_lines = []
            if export_cal2d:
                dir_lines.append(f"calibrated_2d -> {cal2d_root}")
            for m in selected_modes:
                if m != "1d_sector":
                    dir_lines.append(f"{m} -> {save_dirs[m]}")
                    continue
                if sector_save_each:
                    if len(sector_specs) > 1:
                        dir_lines.append(f"1d_sector(each) -> {save_dirs[m]}/sector_*")
                    else:
                        dir_lines.append(f"1d_sector(each) -> {save_dirs[m]}")
                if sector_save_combined and sector_combined_dir is not None:
                    dir_lines.append(f"1d_sector_sum -> {sector_combined_dir}")
            dir_summary = "\n".join(dir_lines)

            self._show_batch_completion(
                sample_success=sample_success,
                sample_partial=sample_partial,
                sample_skip=sample_skip,
                sample_fail=sample_fail,
                mode_summary=mode_summary,
                dir_summary=dir_summary,
                report=report_path.name,
                cal2d_manifest=(
                    cal2d_manifest_path.name if cal2d_manifest_path else None
                ),
                tab3_metadata=(
                    tab3_meta_stamp.name if tab3_meta_stamp else None
                ),
                meta=meta_path.name,
            )
            self._set_workbench_job_state("t2", "completed")

        except Exception as e:
            self._mark_workbench_job_failed("t2")
            self.show_error("msg_batch_error_title", f"{e}\n{traceback.format_exc()}")

    # --- Helpers ---
    def _format_batch_completion_message(
        self,
        *,
        sample_success,
        sample_partial,
        sample_skip,
        sample_fail,
        mode_summary,
        dir_summary,
        report,
        cal2d_manifest=None,
        tab3_metadata=None,
        meta,
    ):
        """Format the localized Tab 2 completion body from run results."""
        return self.tr("msg_batch_done_body").format(
            sample_success=sample_success,
            sample_partial=sample_partial,
            sample_skip=sample_skip,
            sample_fail=sample_fail,
            mode_summary=mode_summary,
            dir_summary=dir_summary,
            report=report,
            cal2d_manifest=cal2d_manifest or self.tr("msg_not_enabled"),
            tab3_metadata=tab3_metadata or self.tr("msg_export_failed"),
            meta=meta,
        )

    def _show_batch_completion(self, **summary):
        """Show the Tab 2 completion dialog through the I18N message key."""
        self.show_info(
            "msg_batch_done_title",
            self._format_batch_completion_message(**summary),
        )

    def refresh_queue_status(self, invalidate=True):
        if invalidate:
            self._invalidate_workbench_preflight("t2")
        if hasattr(self, "t2_queue_info"):
            total = len(getattr(self, "t2_files", []))
            uniq = len(dict.fromkeys(getattr(self, "t2_files", [])))
            base = self._fmt_queue_info(total, uniq)
            groups = getattr(self, "t2_groups", None) or []
            if groups:
                n_g = len(groups)
                if self.language == "en":
                    grp_label = "session group" if n_g == 1 else "session groups"
                    base = f"{base} | {n_g} {grp_label}"
                else:
                    base = f"{base} | {n_g} 机时分组"
            self.t2_queue_info.set(base)

        if hasattr(self, "t2_out_hint_var"):
            modes = self.get_selected_modes()
            export_cal2d = hasattr(self, "t2_export_cal2d") and bool(self.t2_export_cal2d.get())
            if not modes and not export_cal2d:
                self.t2_out_hint_var.set(self.tr("out_none_mode"))
            else:
                dirs = []
                if export_cal2d:
                    dirs.append("processed_calibrated_2d")
                for m in modes:
                    if m != "1d_sector":
                        dirs.append(f"processed_robust_{m}")
                        continue
                    dirs.append("processed_robust_1d_sector")
                    if hasattr(self, "t2_sector_save_combined") and self.t2_sector_save_combined.get():
                        dirs.append("processed_robust_1d_sector_combined")
                sec_note = ""
                if "1d_sector" in modes:
                    try:
                        n_sec = len(self.get_t2_sector_specs())
                        sec_note = (
                            f" (sectors={n_sec})"
                            if self.language == "en"
                            else f"（扇区数={n_sec}）"
                        )
                    except Exception:
                        sec_note = (
                            " (check sector config)"
                            if self.language == "en"
                            else "（扇区配置待确认）"
                        )
                custom_root = self.t2_output_root.get().strip() if hasattr(self, "t2_output_root") else ""
                if custom_root:
                    self.t2_out_hint_var.set(
                        f"{self.tr('out_write_prefix')} {custom_root}: {', '.join(dirs)}{sec_note}"
                    )
                else:
                    self.t2_out_hint_var.set(f"{self.tr('out_auto_prefix')}: {', '.join(dirs)}{sec_note}")
        if hasattr(self, "_refresh_step_indicators"):
            self._refresh_step_indicators()

    @staticmethod
    def _preflight_var_value(value, default=None):
        if value is None:
            return default
        try:
            value = value.get()
        except (AttributeError, tk.TclError, TypeError, ValueError):
            pass
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    @staticmethod
    def _preflight_var_bool(value):
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    @staticmethod
    def _preflight_file_identity(path, *, active=True):
        text = str(path or "").strip()
        if not active:
            return {
                "path": "",
                "raw_path": text,
                "exists": False,
                "size": None,
                "mtime_ns": None,
                "sha256": None,
                "identity_active": False,
                "identity_valid": None,
                "identity_error": "input not enabled",
            }
        if not text:
            # An active input slot with no path is a missing identity.  Optional
            # slots call this helper with active=False when they are disabled.
            return {
                "path": "",
                "raw_path": "",
                "exists": False,
                "size": None,
                "mtime_ns": None,
                "sha256": None,
                "identity_active": True,
                "identity_valid": False,
                "identity_error": "path not supplied",
            }

        resolved = None

        def failed(*, exists, error, stat_result=None):
            return {
                "path": str(resolved) if resolved is not None else text,
                "raw_path": text,
                "exists": bool(exists),
                "size": int(stat_result.st_size) if stat_result is not None else None,
                "mtime_ns": int(stat_result.st_mtime_ns) if stat_result is not None else None,
                "sha256": None,
                "identity_active": True,
                "identity_valid": False,
                "identity_error": str(error),
            }

        try:
            resolved = Path(text).expanduser().resolve()
            before = resolved.stat()
            if not resolved.is_file():
                return failed(exists=True, error="path is not a regular file", stat_result=before)

            digest = hashlib.sha256()
            bytes_read = 0
            with resolved.open("rb") as stream:
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
                    bytes_read += len(chunk)

            after = resolved.stat()
            if (
                bytes_read != int(before.st_size)
                or int(before.st_size) != int(after.st_size)
                or int(before.st_mtime_ns) != int(after.st_mtime_ns)
            ):
                return failed(
                    exists=True,
                    error="file changed while hashing",
                    stat_result=after,
                )
            return {
                "path": str(resolved),
                "raw_path": text,
                "exists": True,
                "size": int(after.st_size),
                "mtime_ns": int(after.st_mtime_ns),
                "sha256": digest.hexdigest(),
                "identity_active": True,
                "identity_valid": True,
                "identity_error": None,
            }
        except (OSError, RuntimeError) as exc:
            return failed(exists=False, error=f"file identity unavailable: {exc}")

    def _preflight_calibration_identity(self):
        context = getattr(self, "calibration_context", None)
        fingerprint = None
        if context is not None and hasattr(context, "fingerprint"):
            try:
                fingerprint = str(context.fingerprint())
            except (AttributeError, TypeError, ValueError):
                fingerprint = None
        record_path = str(getattr(self, "calibration_record_path", None) or "")
        return {
            "context_fingerprint": fingerprint,
            "record_path": record_path,
            "record_path_identity": self._preflight_file_identity(
                record_path,
                active=bool(record_path.strip()),
            ),
            "provenance_complete": self._preflight_var_value(
                getattr(self, "calibration_record_provenance_complete", None)
            ),
            "source_files_verified": self._preflight_var_value(
                getattr(self, "calibration_record_source_files_verified", None)
            ),
            "calibration_k": self._preflight_var_value(
                getattr(self, "calibration_k_value", None)
            ),
        }

    def _preflight_global_config(self, *, tab=None, reference_mode=None):
        global_vars = getattr(self, "global_vars", {}) or {}
        values = {
            key: self._preflight_var_value(value)
            for key, value in sorted(global_vars.items())
        }

        if reference_mode is None:
            reference_mode = self._preflight_var_value(
                getattr(self, "t2_ref_mode", None), default=""
            )
        reference_mode = str(reference_mode or "").strip().lower()
        for key in ("poni_path", "bg_path", "dark_path", "mask_path", "flat_path"):
            if key in values:
                raw_value = values[key]
                if key == "poni_path":
                    active = tab == "t2" and bool(str(raw_value or "").strip())
                elif key in {"bg_path", "dark_path"}:
                    active = tab == "t2" and reference_mode == "fixed"
                else:
                    active = tab == "t2" and bool(str(raw_value or "").strip())

                if key in {"bg_path", "dark_path"}:
                    paths = self.split_path_list(raw_value)
                    if not paths:
                        paths = [raw_value]
                else:
                    paths = [raw_value]
                values[f"{key}_identity"] = [
                    self._preflight_file_identity(path, active=active)
                    for path in paths
                ]
        return values

    def _t2_preflight_config(self):
        names = (
            "t2_mu", "t2_calc_mode", "t2_fixed_thk", "t2_ref_mode",
            "t2_error_model", "t2_apply_solid_angle", "t2_polarization_enabled",
            "t2_polarization", "t2_output_root", "t2_mask_path", "t2_flat_path",
            "t2_resume_enabled", "t2_overwrite", "t2_workers",
            "t2_strict_instrument", "t2_instr_tol_pct", "t2_alpha",
            "t2_alpha_enabled", "t2_fluo_enabled", "t2_fluo_method",
            "t2_fluo_f0", "t2_fluo_f0_uncertainty", "t2_fluo_beta",
            "t2_fluo_beta_uncertainty", "t2_fluo_qmin", "t2_fluo_qmax",
            "t2_fluo_path", "t2_output_format", "t2_export_cal2d",
            "t2_cal2d_dtype", "t2_cal2d_apply_flat", "t2_mode_full",
            "t2_mode_sector", "t2_mode_chi", "t2_sec_min", "t2_sec_max",
            "t2_sector_ranges_text", "t2_sector_save_each",
            "t2_sector_save_combined", "t2_rad_qmin", "t2_rad_qmax",
        )
        config = {
            name: self._preflight_var_value(getattr(self, name, None))
            for name in names
        }
        calc_mode = str(config.get("t2_calc_mode") or "fixed").strip().lower()
        reference_mode = str(config.get("t2_ref_mode") or "").strip().lower()
        if calc_mode != "auto":
            config["t2_mu"] = None
        for name in ("t2_mask_path", "t2_flat_path"):
            config[f"{name}_identity"] = self._preflight_file_identity(
                config[name], active=bool(str(config[name] or "").strip())
            )
        fluo_method = str(config.get("t2_fluo_method") or "").strip().lower()
        fluo_enabled = self._preflight_var_bool(config.get("t2_fluo_enabled"))
        config["t2_fluo_path_identity"] = self._preflight_file_identity(
            config["t2_fluo_path"],
            active=(
                fluo_enabled
                and fluo_method == "measured"
            ),
        )
        files = list(dict.fromkeys(str(item) for item in getattr(self, "t2_files", [])))
        bg_files = list(
            dict.fromkeys(str(item) for item in getattr(self, "t2_bg_candidates", []))
        )
        dark_files = list(
            dict.fromkeys(str(item) for item in getattr(self, "t2_dark_candidates", []))
        )
        config.update({
            "schema": "saxsabs-workbench-tab2-preflight-v1",
            "mu_provenance": (
                getattr(self, "t2_mu_provenance", None)
                if calc_mode == "auto"
                else None
            ),
            "files": [self._preflight_file_identity(path) for path in files],
            "bg_candidates": [
                self._preflight_file_identity(path, active=reference_mode == "auto")
                for path in bg_files
            ],
            "dark_candidates": [
                self._preflight_file_identity(path, active=reference_mode == "auto")
                for path in dark_files
            ],
            "global": self._preflight_global_config(
                tab="t2", reference_mode=config.get("t2_ref_mode")
            ),
            "calibration": self._preflight_calibration_identity(),
        })
        return config

    def _t3_preflight_config(self):
        names = (
            "t3_pipeline_mode", "t3_corr_mode", "t3_fixed_thk", "t3_x_mode",
            "t3_wavelength_a", "t3_meta_csv_path", "t3_bg1d_path",
            "t3_dark1d_path", "t3_output_root", "t3_use_meta_thk",
            "t3_sample_exp", "t3_sample_i0", "t3_sample_t", "t3_bg_exp",
            "t3_bg_i0", "t3_bg_t", "t3_sync_bg_from_global",
            "t3_resume_enabled", "t3_overwrite", "t3_buffer_enabled",
            "t3_buffer_path", "t3_alpha", "t3_alpha_uncertainty",
            "t3_fluo_enabled", "t3_fluo_method", "t3_fluo_f0",
            "t3_fluo_f0_uncertainty", "t3_fluo_beta", "t3_fluo_beta_uncertainty",
            "t3_fluo_qmin", "t3_fluo_qmax", "t3_fluo_path", "t3_output_format",
        )
        config = {
            name: self._preflight_var_value(getattr(self, name, None))
            for name in names
        }
        pipeline_mode = str(config.get("t3_pipeline_mode") or "").strip().lower()
        buffer_enabled = self._preflight_var_bool(config.get("t3_buffer_enabled"))
        fluo_method = str(config.get("t3_fluo_method") or "").strip().lower()
        fluo_enabled = self._preflight_var_bool(config.get("t3_fluo_enabled"))
        files = list(dict.fromkeys(str(item) for item in getattr(self, "t3_files", [])))
        active_paths = {
            "t3_meta_csv_path": pipeline_mode == "raw"
            and bool(str(config["t3_meta_csv_path"] or "").strip()),
            "t3_bg1d_path": pipeline_mode == "raw",
            "t3_dark1d_path": pipeline_mode == "raw"
            and bool(str(config["t3_dark1d_path"] or "").strip()),
            "t3_buffer_path": buffer_enabled,
            "t3_fluo_path": (
                fluo_enabled
                and fluo_method == "measured"
            ),
        }
        for name, active in active_paths.items():
            config[f"{name}_identity"] = self._preflight_file_identity(
                config[name], active=active
            )
        config.update({
            "schema": "saxsabs-workbench-tab3-preflight-v1",
            "files": [self._preflight_file_identity(path) for path in files],
            "global": self._preflight_global_config(tab="t3"),
            "calibration": self._preflight_calibration_identity(),
        })
        return config

    def _invalidate_workbench_preflight(self, tab):
        setattr(self, f"{tab}_preflight_approval", None)
        setattr(self, f"{tab}_preflight_fingerprint", None)
        setattr(self, f"{tab}_preflight_level", None)
        self._update_workflow_display(tab, "unchecked")
        button = getattr(self, f"{tab}_run_button", None)
        if button is not None:
            try:
                button.configure(state="disabled")
            except (AttributeError, tk.TclError):
                pass

    def _set_workbench_job_state(self, tab, state):
        """Record a small, testable lifecycle state for a Tab 2/3 job."""
        normalized_state = str(state)
        setattr(self, f"{tab}_job_status", normalized_state)
        if normalized_state in {"running", "completed", "failed"}:
            self._update_workflow_display(tab, normalized_state)
        if normalized_state in {"running", "completed", "failed"}:
            self._workbench_last_job_tab = tab
        status_keys = {
            "running": "status_batch_running",
            "completed": "status_batch_completed",
            "failed": "status_batch_failed",
        }
        key = status_keys.get(normalized_state)
        if key is None or not hasattr(self, "_status_var"):
            return
        try:
            self._status_var.set(self.tr(key))
        except (AttributeError, tk.TclError, TypeError, ValueError):
            pass

    def _refresh_workbench_job_status_text(self):
        """Re-localize the visible status bar without changing job state."""
        if not hasattr(self, "_status_var"):
            return
        status_keys = {
            "running": "status_batch_running",
            "completed": "status_batch_completed",
            "failed": "status_batch_failed",
        }
        preferred = getattr(self, "_workbench_last_job_tab", None)
        tabs = [preferred] if preferred in {"t2", "t3"} else []
        tabs.extend(tab for tab in ("t2", "t3") if tab not in tabs)
        for tab in tabs:
            state = getattr(self, f"{tab}_job_status", None)
            key = status_keys.get(str(state))
            if key is None:
                continue
            try:
                self._status_var.set(self.tr(key))
            except (AttributeError, tk.TclError, TypeError, ValueError):
                pass
            return

    def _reset_workbench_job_state(self, tab):
        """Clear stale progress before any new preflight or execution work."""
        bar = getattr(self, "prog_bar" if tab == "t2" else "t3_prog_bar", None)
        if bar is not None:
            try:
                bar["value"] = 0
            except (AttributeError, KeyError, tk.TclError, TypeError, ValueError):
                pass
        self._set_workbench_job_state(tab, "idle")

    def _mark_workbench_job_failed(self, tab):
        """Never leave a failed job displaying the previous run's 100 percent."""
        bar = getattr(self, "prog_bar" if tab == "t2" else "t3_prog_bar", None)
        if bar is not None:
            try:
                bar["value"] = 0
            except (AttributeError, KeyError, tk.TclError, TypeError, ValueError):
                pass
        self._set_workbench_job_state(tab, "failed")

    def _bind_preflight_invalidation(self, tab, variables):
        for variable in variables:
            if variable is None or not hasattr(variable, "trace_add"):
                continue
            variable.trace_add(
                "write", lambda *_args, target=tab: self._invalidate_workbench_preflight(target)
            )

    def _record_workbench_preflight(self, tab, gate):
        if approve_preflight is None:
            raise RuntimeError("Workbench preflight safety helper is unavailable.")
        config = self._t2_preflight_config() if tab == "t2" else self._t3_preflight_config()
        approval = approve_preflight(config, gate.level)
        setattr(self, f"{tab}_preflight_approval", approval)
        setattr(self, f"{tab}_preflight_fingerprint", approval.fingerprint)
        setattr(self, f"{tab}_preflight_level", approval.level)
        self._update_workflow_display(tab, str(approval.level))
        button = getattr(self, f"{tab}_run_button", None)
        if button is not None:
            try:
                button.configure(state="normal" if approval.allows_run else "disabled")
            except (AttributeError, tk.TclError):
                pass
        return approval

    def _require_current_workbench_preflight(self, tab):
        if require_current_preflight is None:
            raise RuntimeError("Run blocked: workbench preflight safety helper is unavailable.")
        config = self._t2_preflight_config() if tab == "t2" else self._t3_preflight_config()
        invalid_paths = []

        def collect(value):
            if isinstance(value, dict):
                if "identity_valid" in value and "path" in value:
                    if value.get("identity_valid") is False:
                        invalid_paths.append(
                            str(value.get("path") or "<unspecified>")
                        )
                for nested in value.values():
                    collect(nested)
            elif isinstance(value, (list, tuple)):
                for nested in value:
                    collect(nested)

        collect(config)
        if invalid_paths:
            preview = ", ".join(dict.fromkeys(invalid_paths))
            raise RuntimeError(
                "Run blocked: input file identity is missing, unreadable, or changed "
                f"({preview}); run Dry Check again."
            )
        approval = getattr(self, f"{tab}_preflight_approval", None)
        return require_current_preflight(approval, config)

    def _evaluate_preflight_gate(self, total_files, failed_files, warnings_count, risky_files=0):
        if evaluate_preflight_gate is not None:
            return evaluate_preflight_gate(
                total_files=total_files,
                failed_files=failed_files,
                warning_count=warnings_count,
                risky_files=risky_files,
            )

        score = int(failed_files) * 5 + int(risky_files) * 2 + int(warnings_count)
        if int(total_files) <= 0 or int(failed_files) > 0:
            level = "BLOCKED"
        elif score > 0:
            level = "CAUTION"
        else:
            level = "READY"
        return SimpleNamespace(
            level=level,
            score=score,
            total_files=int(total_files),
            failed_files=int(failed_files),
            warning_count=int(warnings_count),
            risky_files=int(risky_files),
        )

    def _preflight_label_text(self, gate):
        if self.language == "en":
            return (
                f"Preflight Gate: {gate.level} | score={gate.score} | "
                f"files={gate.total_files}, failed={gate.failed_files}, "
                f"warnings={gate.warning_count}, risky={gate.risky_files}"
            )
        return (
            f"预检关卡: {gate.level} | score={gate.score} | "
            f"文件={gate.total_files}, 失败={gate.failed_files}, "
            f"警告={gate.warning_count}, 风险={gate.risky_files}"
        )

    def dry_run(self):
        if not self.t2_files:
            self.show_info("msg_preview_title", self.tr("msg_t2_queue_empty"))
            return
        original_queue_count = len(self.t2_files)
        files, queue_changed = self.normalize_t2_queue()
        if queue_changed:
            self.log(
                f"[提示] 队列去重：移除重复文件 {original_queue_count - len(files)} 个"
            )
        rows = []
        failed_files = 0
        risky_files = 0
        monitor_mode = self.get_monitor_mode()
        mode = self.t2_calc_mode.get()
        selected_modes = self.get_selected_modes()
        warnings = []
        calibration_gate_error = None
        active_calibration_context = None
        formal_config_errors = []
        try:
            self.validate_t2_mode_contract(
                selected_modes,
                bool(
                    getattr(getattr(self, "t2_fluo_enabled", None), "get", lambda: False)()
                ),
            )
        except ValueError as exc:
            formal_config_errors.append(str(exc))
        if str(mode).strip().lower() != "fixed":
            formal_config_errors.append(
                "Formal Tab2 output requires fixed thickness; per-frame "
                "Beer-Lambert thickness is disabled."
            )
        resume_var = getattr(self, "t2_resume_enabled", None)
        if resume_var is not None and bool(resume_var.get()):
            formal_config_errors.append(
                "Legacy exists-only resume is disabled for formal Tab2 output."
            )
        output_format = str(
            getattr(self, "t2_output_format", None).get()
            if getattr(self, "t2_output_format", None) is not None
            else "tsv"
        ).strip().lower()
        try:
            self.validate_output_format_for_axis(
                output_format,
                "Chi_deg" if "radial_chi" in selected_modes else "Q_A^-1",
            )
        except ValueError as exc:
            formal_config_errors.append(str(exc))
        warnings.extend(formal_config_errors)
        try:
            k_factor = float(self.global_vars["k_factor"].get())
            polarization_applied, polarization_factor = self.resolve_t2_polarization()
            active_calibration_context = self.require_calibration_context_for_batch(
                k_factor=k_factor,
                monitor_mode=monitor_mode,
                poni_path=self.global_vars["poni_path"].get(),
                mask_path=self.t2_mask_path.get().strip(),
                flat_path=self.t2_flat_path.get().strip(),
                correct_solid_angle=bool(self.t2_apply_solid_angle.get()),
                polarization_factor=(
                    polarization_factor if polarization_applied else None
                ),
            )
        except (OSError, RuntimeError, TypeError, ValueError, tk.TclError) as exc:
            calibration_gate_error = str(exc)
            warnings.append(calibration_gate_error)
        try:
            fluorescence_k = (
                float(self.global_vars["k_factor"].get())
                if "k_factor" in getattr(self, "global_vars", {})
                else None
            )
            self.prepare_workbench_fluorescence(
                source="t2",
                pipeline_mode="scaled",
                calibration_context=active_calibration_context,
                k_factor=fluorescence_k,
                require_scaled_pipeline=False,
            )
        except (OSError, RuntimeError, TypeError, ValueError, tk.TclError) as exc:
            formal_config_errors.append(f"Fluorescence configuration invalid: {exc}")
            warnings.append(f"Fluorescence configuration invalid: {exc}")
        alpha_enabled_var = getattr(self, "t2_alpha_enabled", None)
        if alpha_enabled_var is not None and bool(alpha_enabled_var.get()):
            try:
                alpha_val = float(self.t2_alpha.get())
                if not np.isfinite(alpha_val) or alpha_val <= 0:
                    raise ValueError("Background scaling factor alpha must be finite and > 0.")
            except (TypeError, ValueError, tk.TclError) as exc:
                alpha_err = f"Background scaling factor alpha invalid: {exc}"
                formal_config_errors.append(alpha_err)
                warnings.append(alpha_err)
        worker_gate_error = None
        workers_display = "?"
        try:
            workers_val = self.t2_workers.get()
            workers_display = str(workers_val)
            self.validate_batch_workers(workers_val)
        except (TypeError, ValueError, tk.TclError) as exc:
            worker_gate_error = str(exc)
            warnings.append(worker_gate_error)
        try:
            thickness_config = self.resolve_sample_thickness_config(
                mode=mode,
                mu_value=self.t2_mu.get(),
                fixed_thickness_mm=self.t2_fixed_thk.get(),
            )
            thickness_config_error = ""
        except (TypeError, ValueError, tk.TclError) as exc:
            thickness_config = {
                "mode": mode,
                "mu_cm_inv": None,
                "fixed_thickness_cm": None,
            }
            thickness_config_error = str(exc)
            warnings.append(thickness_config_error)
        mu = thickness_config["mu_cm_inv"]
        inst_issues = []
        sample_norms = []
        bg_norm = np.nan
        fixed_reference = None
        if str(self.t2_ref_mode.get()).strip().lower() == "fixed":
            try:
                bg_var = self.global_vars.get("bg_path")
                dark_var = self.global_vars.get("dark_path")
                if bg_var is None or dark_var is None:
                    raise ValueError("fixed BG/Dark reference variables are unavailable")
                fixed_reference = self.prepare_batch_references(
                    ref_mode="fixed",
                    bg_path=bg_var.get(),
                    dark_path=dark_var.get(),
                    monitor_mode=monitor_mode,
                )
                bg_norm = float(fixed_reference["fixed_bg_norm"])
            except (OSError, RuntimeError, TypeError, ValueError, tk.TclError) as exc:
                formal_config_errors.append(
                    f"Fixed BG/Dark reference validation failed: {exc}"
                )
                warnings.append(
                    f"Fixed BG/Dark reference validation failed: {exc}"
                )
        else:
            try:
                bg_norm = self.compute_norm_factor(
                    self.global_vars["bg_exp"].get(),
                    self.global_vars["bg_i0"].get(),
                    1.0,
                    monitor_mode,
                )
            except (TypeError, ValueError, tk.TclError) as exc:
                formal_config_errors.append(f"BG normalization invalid: {exc}")
                warnings.append(f"BG normalization invalid: {exc}")

        export_cal2d = bool(
            getattr(self, "t2_export_cal2d", None).get()
            if getattr(self, "t2_export_cal2d", None) is not None
            else False
        )
        if not selected_modes and not export_cal2d:
            formal_config_errors.append(self.tr("warn_no_integ_mode"))
            warnings.append(self.tr("warn_no_integ_mode"))
        sector_specs = []
        if "1d_sector" in selected_modes:
            try:
                sector_specs = self.get_t2_sector_specs()
                if not self.t2_sector_save_each.get() and not self.t2_sector_save_combined.get():
                    sector_output_error = self.tr("warn_sector_no_output")
                    formal_config_errors.append(sector_output_error)
                    warnings.append(sector_output_error)
            except Exception as e:
                sector_parse_error = self.tr("warn_sector_angle_invalid").format(e=e)
                formal_config_errors.append(sector_parse_error)
                warnings.append(sector_parse_error)
        if "radial_chi" in selected_modes:
            try:
                qmin_val = float(self.t2_rad_qmin.get())
                qmax_val = float(self.t2_rad_qmax.get())
                if not (np.isfinite(qmin_val) and np.isfinite(qmax_val) and qmin_val < qmax_val):
                    raise ValueError(self.tr("warn_texture_q_invalid"))
            except (TypeError, ValueError, tk.TclError):
                radial_q_error = self.tr("warn_texture_q_invalid")
                formal_config_errors.append(radial_q_error)
                warnings.append(radial_q_error)
        if self.t2_ref_mode.get() == "auto":
            if not self.t2_bg_candidates:
                warnings.append(self.tr("warn_auto_bg_empty"))
            if not self.t2_dark_candidates:
                warnings.append(self.tr("warn_auto_dark_empty"))
        if self.t2_strict_instrument.get():
            try:
                tol_pct_val = float(self.t2_instr_tol_pct.get())
                if not np.isfinite(tol_pct_val) or tol_pct_val < 0:
                    raise ValueError("Instrument tolerance must be finite and >= 0.")
                inst_issues = self.check_instrument_consistency(
                    files,
                    poni_path=self.global_vars["poni_path"].get(),
                    tol_pct=tol_pct_val,
                )
            except (TypeError, ValueError, tk.TclError) as exc:
                tol_err = f"Instrument consistency tolerance invalid: {exc}"
                formal_config_errors.append(tol_err)
                warnings.append(tol_err)
            if inst_issues:
                warnings.append(self.tr("warn_inst_issues").format(n=len(inst_issues)))
                # Strict instrument mismatches are deterministic run blockers;
                # keep the summary in the warning panel and details below it.
                formal_config_errors.append(
                    self.tr("warn_inst_issues").format(n=len(inst_issues))
                )

        bg_build_rejected = []
        dark_build_rejected = []
        if self.t2_ref_mode.get() == "auto":
            bg_library, bg_build_rejected = self.build_reference_library(
                self.t2_bg_candidates,
                return_rejections=True,
            )
            dark_library, dark_build_rejected = self.build_reference_library(
                self.t2_dark_candidates,
                return_rejections=True,
            )
            if bg_build_rejected:
                warnings.append("BG reference candidates skipped: " + self.summarize_reference_rejections(bg_build_rejected))
            if dark_build_rejected:
                warnings.append("Dark reference candidates skipped: " + self.summarize_reference_rejections(dark_build_rejected))
        else:
            bg_library = []
            dark_library = []

        for fp in files:
            e, m, t = self.parse_header(fp)
            stat = self.tr("status_ok")
            d_mm = np.nan
            bg_match = "-"
            dark_match = "-"
            bg_reject_reason = ""
            dark_reject_reason = ""

            missing = []
            if e is None:
                missing.append("EXP")
            if m is None:
                missing.append("MON")
            if t is None:
                missing.append("T")

            if missing:
                stat = f"Missing header fields: {','.join(missing)}" if self.language == "en" else f"缺少文件头字段: {','.join(missing)}"
            else:
                if e is not None:
                    e = float(e)
                m = float(m)
                t = float(t)
                n = self.compute_norm_factor(e if e is not None else None, m, t, monitor_mode)
                if np.isfinite(n) and n > 0:
                    sample_norms.append(float(n))
                if e <= 0:
                    stat = "Error: EXP <= 0" if self.language == "en" else "错误: EXP <= 0"
                elif m <= 0:
                    stat = "Error: MON <= 0" if self.language == "en" else "错误: MON <= 0"
                elif not (0 < t <= 1):
                    stat = "Error: T outside (0,1]" if self.language == "en" else "错误: T 超出 (0,1]"
                elif mode == "auto":
                    if thickness_config_error or mu is None:
                        stat = "Error: MU <= 0" if self.language == "en" else "错误: MU <= 0"
                    elif t >= 0.999 or t <= 0.001:
                        stat = "Error: T unsuitable for auto-thickness" if self.language == "en" else "错误: T 不适合自动厚度"
                    else:
                        d_mm = (-math.log(t) / mu) * 10.0
                else:
                    if thickness_config_error:
                        stat = thickness_config_error
                    else:
                        d_mm = float(thickness_config["fixed_thickness_cm"]) * 10.0

            if self.t2_ref_mode.get() == "fixed" and fixed_reference is not None:
                try:
                    self.validate_fixed_reference_shape(fp, fixed_reference)
                except ValueError as exc:
                    stat = f"Error: {exc}"
                except Exception as exc:
                    stat = f"Error: sample image unreadable: {exc}"

            if self.t2_ref_mode.get() == "auto":
                try:
                    loaded = _workbench_load_detector_image(fp, dtype=None)
                    smeta = {
                        "exp": e if (e is not None and np.isfinite(e)) else None,
                        "mon": m if m is not None else None,
                        "trans": t if t is not None else None,
                        "mtime": Path(fp).stat().st_mtime if Path(fp).exists() else None,
                        "shape": tuple(loaded.data.shape),
                    }
                    bg_ref, _, bg_rejected = self.select_best_reference(
                        smeta,
                        bg_library,
                        kind="bg",
                        return_rejections=True,
                    )
                    dk_ref, _, dark_rejected = self.select_best_reference(
                        smeta,
                        dark_library,
                        kind="dark",
                        return_rejections=True,
                    )
                    bg_reject_reason = self.summarize_reference_rejections(bg_rejected)
                    dark_reject_reason = self.summarize_reference_rejections(dark_rejected)
                    bg_match = Path(bg_ref["path"]).name if bg_ref else self.tr("status_no_match")
                    dark_match = Path(dk_ref["path"]).name if dk_ref else self.tr("status_no_match")
                    if bg_ref is None or dk_ref is None:
                        risky_files += 1
                except Exception:
                    bg_match = self.tr("status_match_fail")
                    dark_match = self.tr("status_match_fail")
                    risky_files += 1

            if stat != self.tr("status_ok"):
                failed_files += 1

            rows.append({
                "File": Path(fp).name,
                "Exp_s": e if e is not None else np.nan,
                "Mon": m if m is not None else np.nan,
                "Trans": t if t is not None else np.nan,
                "CalcThk_mm": round(d_mm, 4) if np.isfinite(d_mm) else np.nan,
                "BG_Match": bg_match,
                "Dark_Match": dark_match,
                "BG_Reject_Reason": bg_reject_reason,
                "Dark_Reject_Reason": dark_reject_reason,
                "Status": stat,
            })

        if np.isfinite(bg_norm) and bg_norm > 0 and sample_norms:
            med_sample_norm = float(np.nanmedian(np.asarray(sample_norms, dtype=np.float64)))
            if np.isfinite(med_sample_norm) and med_sample_norm > 0:
                ratio = bg_norm / med_sample_norm
                if ratio < 0.01 or ratio > 100.0:
                    warnings.append(
                        self.tr("warn_bg_norm_mismatch").format(
                            ratio=ratio, bg_norm=bg_norm, med=med_sample_norm,
                        )
                    )

        if (
            calibration_gate_error is not None
            or worker_gate_error is not None
            or formal_config_errors
        ):
            failed_files = max(failed_files, len(files))

        gate = self._evaluate_preflight_gate(
            total_files=len(files),
            failed_files=failed_files,
            warnings_count=len(warnings),
            risky_files=risky_files,
        )
        self._record_workbench_preflight("t2", gate)
        
        top = tk.Toplevel(self.root)
        top.title(self.tr("title_t2_dryrun"))
        dryrun_font = self._get_ui_font(9)
        txt = tk.Text(top, font=dryrun_font)
        txt.pack(fill="both", expand=True)
        self._register_native_widget(txt)
        preflight_text = self._preflight_label_text(gate)
        start = txt.index(tk.END)
        txt.insert(tk.END, preflight_text + "\n")
        level_tag = f"preflight_{gate.level}"
        if level_tag in ("preflight_READY", "preflight_CAUTION", "preflight_BLOCKED"):
            txt.tag_add(level_tag, start, txt.index(tk.END))
        txt.insert(tk.END, f"{self.tr('pre_i0_norm')} {monitor_mode} (norm={self.monitor_norm_formula(monitor_mode)})\n")
        txt.insert(tk.END, f"{self.tr('pre_integ_mode')} {','.join(selected_modes) if selected_modes else self.tr('pre_integ_none')}\n")
        if "1d_sector" in selected_modes:
            txt.insert(
                tk.END,
                f"{self.tr('pre_sector_output')} each={'ON' if self.t2_sector_save_each.get() else 'OFF'}, "
                f"sum={'ON' if self.t2_sector_save_combined.get() else 'OFF'}\n",
            )
            if sector_specs:
                sec_short = "; ".join([f"{s['index']}:{s['label']}" for s in sector_specs[:8]])
                if len(sector_specs) > 8:
                    sec_short += "; ..."
                txt.insert(tk.END, f"{self.tr('pre_sector_list')} {sec_short}\n")
        txt.insert(tk.END, f"{self.tr('pre_ref_mode')} {self.t2_ref_mode.get()}\n")
        txt.insert(tk.END, f"{self.tr('pre_error_model')} {self.t2_error_model.get()}\n")
        txt.insert(tk.END, f"{self.tr('pre_workers')} {workers_display}\n")
        txt.insert(tk.END, "-"*80 + "\n")
        if warnings:
            txt.insert(tk.END, f"{self.tr('pre_warning_header')}\n")
            for w in warnings:
                txt.insert(tk.END, f"- {w}\n")
            if inst_issues:
                for issue in inst_issues[:20]:
                    txt.insert(tk.END, f"  * {issue}\n")
                if len(inst_issues) > 20:
                    txt.insert(tk.END, "  * ...\n")
        else:
            txt.insert(tk.END, f"{self.tr('pre_pass_t2')}\n")
        txt.insert(tk.END, "-"*80 + "\n")
        txt.insert(tk.END, pd.DataFrame(rows).to_string(index=False))

    def get_t2_preview_sample_path(self):
        # 优先使用列表当前选中项；未选中时使用队列第一个；仍为空则弹文件选择。
        try:
            sel = self.lb_batch.curselection() if hasattr(self, "lb_batch") else ()
            if sel:
                idx = int(sel[0])
                if 0 <= idx < len(self.t2_files):
                    return self.t2_files[idx]
        except Exception:
            pass

        if getattr(self, "t2_files", None):
            fs = list(dict.fromkeys(self.t2_files))
            if fs:
                return fs[0]

        return filedialog.askopenfilename(
            filetypes=[("Image", "*.tif *.tiff *.edf *.cbf"), ("All Files", "*.*")]
        )

    def _compute_t2_chi_map_deg(self, ai, shape):
        # 与 pyFAI azimuth_range 定义一致：0°右、+90°下、-90°上、±180°左
        try:
            chi_rad = np.asarray(ai.center_array(shape, unit="chi_rad"), dtype=np.float64)
        except Exception:
            chi_rad = np.asarray(ai.chiArray(shape), dtype=np.float64)
        chi_deg = np.rad2deg(chi_rad)
        chi_deg = ((chi_deg + 180.0) % 360.0) - 180.0
        return chi_deg

    def _compute_t2_q_map_a_inv(self, ai, shape):
        # 优先显式 A^-1；旧版兼容退回 qArray(nm^-1) 再 /10。
        try:
            q_map = np.asarray(ai.center_array(shape, unit="q_A^-1"), dtype=np.float64)
            return q_map, "q_A^-1"
        except Exception:
            q_map = np.asarray(ai.qArray(shape), dtype=np.float64) / 10.0
            return q_map, "q_nm^-1/10"

    def _get_t2_preview_context(self):
        sample_path = self.get_t2_preview_sample_path()
        if not sample_path:
            return None

        poni_path = self.global_vars["poni_path"].get().strip()
        if not poni_path:
            raise ValueError("请先在 Tab1/Tab2 设置 poni 文件。")

        ai = pyFAI.load(poni_path)
        data = _workbench_load_detector_pixels(sample_path)
        if data.ndim != 2:
            raise ValueError(f"样品图像维度错误: {data.shape}")

        valid_mask = np.isfinite(data)
        mask_path = self.t2_mask_path.get().strip() if hasattr(self, "t2_mask_path") else ""
        if mask_path:
            mask_arr = np.asarray(self.load_optional_array(mask_path, "Mask")) != 0
            if mask_arr.shape != data.shape:
                raise ValueError(f"Mask 尺寸不匹配: mask{mask_arr.shape} vs image{data.shape}")
            valid_mask &= ~mask_arr

        finite = data[valid_mask]
        if finite.size == 0:
            raise ValueError("可用图像像素为空（可能被 mask 全部屏蔽）。")

        lo = float(np.nanpercentile(finite, 1.0))
        hi = float(np.nanpercentile(finite, 99.5))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo = float(np.nanmin(finite))
            hi = float(np.nanmax(finite))
            if hi <= lo:
                hi = lo + 1.0
        show_img = np.clip(data, lo, hi)
        show_img = np.where(np.isfinite(show_img), show_img, lo)

        try:
            cy = float(ai.poni1 / ai.pixel1)
            cx = float(ai.poni2 / ai.pixel2)
            if not (np.isfinite(cy) and np.isfinite(cx)):
                raise ValueError("center invalid")
        except Exception:
            cy = (data.shape[0] - 1) / 2.0
            cx = (data.shape[1] - 1) / 2.0

        return {
            "sample_path": sample_path,
            "ai": ai,
            "data": data,
            "valid_mask": valid_mask,
            "show_img": show_img,
            "cx": cx,
            "cy": cy,
        }

    def preview_iq_window_t2(self):
        try:
            ctx = self._get_t2_preview_context()
            if ctx is None:
                return

            use_sector = bool(self.t2_mode_sector.get())
            sector_specs = []
            chi_deg = None

            if use_sector:
                sector_specs = self.get_t2_sector_specs()
                chi_deg = self._compute_t2_chi_map_deg(ctx["ai"], ctx["data"].shape)
                iq_mask = np.zeros_like(ctx["valid_mask"], dtype=bool)
                for spec in sector_specs:
                    m, _, _, _ = self.build_sector_mask(chi_deg, spec["sec_min"], spec["sec_max"])
                    iq_mask |= m
                iq_mask = iq_mask & ctx["valid_mask"]
                sec_desc = "; ".join([f"S{s['index']}{s['label']}" for s in sector_specs[:6]])
                if len(sector_specs) > 6:
                    sec_desc += "; ..."
                mode_desc = self.tr("info_iq_sector").format(n=len(sector_specs), desc=sec_desc)
            else:
                iq_mask = np.asarray(ctx["valid_mask"], dtype=bool)
                mode_desc = self.tr("info_iq_full")

            if not np.any(iq_mask):
                raise ValueError("I-Q 预览区域为空，请检查扇区范围或 mask。")

            top = tk.Toplevel(self.root)
            top.title(self.tr("title_iq_preview").format(name=Path(ctx['sample_path']).name))
            top.configure(background=self._ui_colors["background"])
            info = ttk.Label(
                top,
                text=(
                    self.tr("info_iq_line1").format(name=Path(ctx['sample_path']).name, mode=mode_desc, pct=np.mean(iq_mask)*100) + "\n"
                    + self.tr("info_iq_line2")
                ),
                justify="left",
                style="Hint.TLabel",
            )
            info.pack(fill="x", padx=12, pady=(10, 6))

            fig = self._new_figure("raw_inspection", figsize=(7.2, 6.0))
            ax = fig.add_subplot(111)
            im = ax.imshow(ctx["show_img"], cmap="gray", origin="upper", interpolation="nearest")
            ov = np.ma.masked_where(~iq_mask, np.ones_like(ctx["show_img"]))
            ax.imshow(ov, cmap="autumn", origin="upper", interpolation="nearest", alpha=0.28, vmin=0.0, vmax=1.0)

            ax.plot(ctx["cx"], ctx["cy"], marker="+", color="cyan", ms=12, mew=2, label="Beam center")
            if use_sector:
                ray_len = float(max(ctx["data"].shape) * 0.75)
                palette = [
                    "#00d1ff", "#ff4d4d", "#3cb371", "#ff8c00", "#9370db",
                    "#ffd700", "#20b2aa", "#dc143c", "#1e90ff", "#8b4513",
                ]
                for i, spec in enumerate(sector_specs):
                    color = palette[i % len(palette)]
                    for j, ang_deg in enumerate([spec["sec_min"], spec["sec_max"]]):
                        ang = math.radians(float(ang_deg))
                        x2 = ctx["cx"] + math.cos(ang) * ray_len
                        y2 = ctx["cy"] + math.sin(ang) * ray_len
                        lbl = None
                        if j == 0 and i < 8:
                            lbl = f"S{spec['index']} {spec['label']}"
                        ax.plot(
                            [ctx["cx"], x2],
                            [ctx["cy"], y2],
                            color=color,
                            lw=1.5,
                            ls="-" if j == 0 else "--",
                            label=lbl,
                        )

            ax.set_title(self.tr("info_iq_title"))
            self._style_axis_for_publication(
                ax,
                preset="raw_inspection",
                xlabel="Pixel X",
                ylabel="Pixel Y",
            )
            saxs_mpl_style.style_legend(ax, preset="raw_inspection", loc="upper right")

            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            saxs_mpl_style.style_colorbar(cb, preset="raw_inspection", label="Intensity (clipped)")
            self._track_auxiliary_figure(top, fig)

            self._add_figure_export_bar(top, lambda: fig, "saxsabs_iq_preview")
            canvas = FigureCanvasTkAgg(fig, master=top)
            canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=6)
            canvas.draw()
            toolbar = NavigationToolbar2Tk(canvas, top)
            toolbar.update()

        except Exception as e:
            self.show_error("msg_iq_preview_error_title", f"{e}\n{traceback.format_exc()}")

    def preview_ichi_window_t2(self):
        try:
            ctx = self._get_t2_preview_context()
            if ctx is None:
                return

            qmin = float(self.t2_rad_qmin.get())
            qmax = float(self.t2_rad_qmax.get())
            if not (np.isfinite(qmin) and np.isfinite(qmax) and qmin < qmax):
                raise ValueError("I-chi 预览 q 范围无效：qmin 必须 < qmax。")

            q_map, q_src = self._compute_t2_q_map_a_inv(ctx["ai"], ctx["data"].shape)
            q_mask = np.isfinite(q_map) & (q_map >= qmin) & (q_map <= qmax) & ctx["valid_mask"]
            if not np.any(q_mask):
                raise ValueError("I-chi q 环带为空，请检查 q 范围、poni 或 mask。")

            top = tk.Toplevel(self.root)
            top.title(self.tr("title_ichi_preview").format(name=Path(ctx['sample_path']).name))
            top.configure(background=self._ui_colors["background"])
            info = ttk.Label(
                top,
                text=(
                    self.tr("info_ichi_line1").format(name=Path(ctx['sample_path']).name, qmin=qmin, qmax=qmax, pct=np.mean(q_mask)*100) + "\n"
                    + self.tr("info_ichi_line2").format(src=q_src)
                ),
                justify="left",
                style="Hint.TLabel",
            )
            info.pack(fill="x", padx=12, pady=(10, 6))

            fig = self._new_figure("raw_inspection", figsize=(7.2, 6.0))
            ax = fig.add_subplot(111)
            im = ax.imshow(ctx["show_img"], cmap="gray", origin="upper", interpolation="nearest")
            ov = np.ma.masked_where(~q_mask, np.ones_like(ctx["show_img"]))
            ax.imshow(ov, cmap="spring", origin="upper", interpolation="nearest", alpha=0.30, vmin=0.0, vmax=1.0)

            ax.plot(ctx["cx"], ctx["cy"], marker="+", color="cyan", ms=12, mew=2, label="Beam center")
            try:
                contours = ax.contour(
                    q_map,
                    levels=[qmin, qmax],
                    colors=["#00d1ff", "#ff4d4d"],
                    linewidths=1.2,
                )
                if contours is not None:
                    ax.clabel(contours, inline=True, fontsize=8, fmt="%.3g A^-1")
            except Exception:
                pass

            ax.set_title(self.tr("info_ichi_title"))
            self._style_axis_for_publication(
                ax,
                preset="raw_inspection",
                xlabel="Pixel X",
                ylabel="Pixel Y",
            )
            saxs_mpl_style.style_legend(ax, preset="raw_inspection", loc="upper right")

            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            saxs_mpl_style.style_colorbar(cb, preset="raw_inspection", label="Intensity (clipped)")
            self._track_auxiliary_figure(top, fig)

            self._add_figure_export_bar(top, lambda: fig, "saxsabs_ichi_preview")
            canvas = FigureCanvasTkAgg(fig, master=top)
            canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=6)
            canvas.draw()
            toolbar = NavigationToolbar2Tk(canvas, top)
            toolbar.update()

        except Exception as e:
            self.show_error("msg_ichi_preview_error_title", f"{e}\n{traceback.format_exc()}")

    def preview_sector_window_t2(self):
        # 兼容旧按钮/旧调用入口：转到 I-Q 预览
        self.preview_iq_window_t2()

    def open_mu_tool(self):
        top = tk.Toplevel(self.root)
        top.title(self.tr("title_mu_tool"))
        top.configure(background=self._ui_colors["background"])
        if choose_initial_window_geometry is not None:
            geometry = choose_initial_window_geometry(
                top.winfo_screenwidth(),
                top.winfo_screenheight(),
                preferred_width=700,
                preferred_height=650,
                minimum_width=520,
                minimum_height=420,
                horizontal_margin=48,
                vertical_margin=80,
            )
            top.geometry(geometry.tk_geometry)
        else:
            top.geometry("700x650")
        top.minsize(520, 420)
        if not hasattr(self, "_scroll_canvases"):
            self._scroll_canvases = []
        content = self._make_scrollable_frame(top)

        source_choices = {
            self.tr("opt_mu_source_nist"): "nist30",
            self.tr("opt_mu_source_elam"): "elam",
        }
        source_var = tk.StringVar(value=next(iter(source_choices)))
        frm_source = ttk.LabelFrame(
            content, text=self.tr("lbl_mu_data_source"), style="Group.TLabelframe"
        )
        frm_source.pack(fill="x", padx=10, pady=(8, 4))
        cb_source = ttk.Combobox(
            frm_source,
            values=tuple(source_choices),
            textvariable=source_var,
            state="readonly",
            width=44,
        )
        cb_source.pack(fill="x", padx=2, pady=3)
        self._style_card_tree(frm_source)

        # --- Energy / wavelength ---
        frm_energy = ttk.LabelFrame(
            content, text=self.tr("lbl_mu_energy"), style="Group.TLabelframe"
        )
        frm_energy.pack(fill="x", padx=10, pady=4)

        energy_var = tk.DoubleVar(value=30.0)
        wl_var = tk.DoubleVar(value=round(HC_KEV_A / 30.0, 4))

        def _sync_wl(*_a):
            try:
                e = energy_var.get()
                if e > 0:
                    wl_var.set(round(HC_KEV_A / e, 4))
            except Exception:
                pass

        def _sync_energy(*_a):
            try:
                w = wl_var.get()
                if w > 0:
                    energy_var.set(round(HC_KEV_A / w, 4))
            except Exception:
                pass

        row_e = ttk.Frame(frm_energy)
        row_e.pack(fill="x", pady=2)
        ttk.Label(row_e, text="E (keV):").pack(side="left", padx=4)
        e_energy = ttk.Entry(row_e, textvariable=energy_var, width=10)
        e_energy.pack(side="left")
        e_energy.bind("<FocusOut>", _sync_wl)
        ttk.Label(row_e, text=self.tr("lbl_mu_energy_or_wl")).pack(side="left", padx=(12, 4))
        e_wl = ttk.Entry(row_e, textvariable=wl_var, width=10)
        e_wl.pack(side="left")
        e_wl.bind("<FocusOut>", _sync_energy)

        # Capture detector geometry independently from editable diagnostic
        # fields.  It is refreshed again at calculation and export time.
        poni_energy = self._current_mu_poni_snapshot()
        poni_initial_energy_kev = None
        if poni_energy["energy_kev"] is not None and poni_energy["error"] is None:
            e_keV = float(poni_energy["energy_kev"])
            poni_initial_energy_kev = round(e_keV, 4)
            energy_var.set(poni_initial_energy_kev)
            wl_var.set(round(HC_KEV_A / e_keV, 4))
        last_elam_energy_kev = {
            "value": poni_initial_energy_kev if poni_initial_energy_kev is not None else 30.0
        }
        active_source_code = {"value": "nist30"}

        # --- Material preset ---
        frm_mat = ttk.LabelFrame(content, text=self.tr("lbl_mu_preset"))
        frm_mat.pack(fill="x", padx=8, pady=4)

        elam_preset_payloads = {}
        if MATERIAL_PRESETS:
            for key in MATERIAL_PRESETS:
                display_name, composition, density = MATERIAL_PRESETS[key]
                elam_preset_payloads[display_name] = {
                    "composition": dict(composition),
                    "density": float(density),
                    "material_key": str(key),
                    "material_name": str(display_name),
                }
        nist_preset_payloads = {}
        for spec in (NOMINAL_MATERIALS or {}).values():
            nist_preset_payloads[f"{spec.display_name} [NIST nominal]"] = {
                "composition": spec.composition_dict(),
                "density": None,
                "material_key": spec.key,
                "material_name": spec.display_name,
            }
        preset_payloads = dict(nist_preset_payloads)
        preset_names = list(preset_payloads)
        preset_var = tk.StringVar(value=preset_names[0] if preset_names else "")
        cb_preset = ttk.Combobox(frm_mat, values=preset_names, textvariable=preset_var, width=30, state="readonly")
        cb_preset.pack(side="left", padx=4, pady=4)
        if preset_names:
            cb_preset.current(0)

        # --- Density ---
        rho_var = tk.StringVar(value="")
        row_rho = ttk.Frame(frm_mat)
        row_rho.pack(fill="x", pady=2)
        ttk.Label(row_rho, text=self.tr("lbl_mu_density")).pack(side="left", padx=4)
        e_rho = ttk.Entry(row_rho, textvariable=rho_var, width=8)
        e_rho.pack(side="left")
        porosity_var = tk.BooleanVar(value=False)
        cb_porosity = ttk.Checkbutton(
            row_rho,
            text=self.tr("cb_mu_porosity_risk"),
            variable=porosity_var,
        )
        cb_porosity.pack(side="left", padx=(12, 4))

        def _on_source_changed(*_args):
            source_code = source_choices[source_var.get()]
            if active_source_code["value"] == "elam" and source_code != "elam":
                try:
                    current_e = float(energy_var.get())
                    if np.isfinite(current_e) and current_e > 0:
                        last_elam_energy_kev["value"] = round(current_e, 4)
                except Exception:
                    pass
            active_source_code["value"] = source_code
            if source_code == "nist30":
                energy_var.set(30.0)
                wl_var.set(round(HC_KEV_A / 30.0, 4))
                e_energy.configure(state="disabled")
                e_wl.configure(state="disabled")
                e_rho.configure(state="disabled")
                cb_porosity.configure(state="normal")
            else:
                elam_e = float(last_elam_energy_kev["value"])
                energy_var.set(round(elam_e, 4))
                wl_var.set(round(HC_KEV_A / elam_e, 4))
                e_energy.configure(state="normal")
                e_wl.configure(state="normal")
                e_rho.configure(state="normal")
                porosity_var.set(False)
                cb_porosity.configure(state="disabled")
            active_presets = (
                nist_preset_payloads if source_code == "nist30" else elam_preset_payloads
            )
            preset_payloads.clear()
            preset_payloads.update(active_presets)
            active_names = list(active_presets)
            cb_preset.configure(values=active_names)
            if preset_var.get() not in active_presets:
                preset_var.set(active_names[0] if active_names else "")
            _fill_from_preset()

        cb_source.bind("<<ComboboxSelected>>", _on_source_changed)

        # --- Custom composition ---
        frm_comp = ttk.LabelFrame(content, text=self.tr("lbl_mu_custom_comp"))
        frm_comp.pack(fill="x", padx=8, pady=4)

        comp_var = tk.StringVar(value="")
        ttk.Label(
            frm_comp,
            text="wt fractions or wt% (sum = 1 or 100), e.g. Ti:90, Al:6, V:4",
        ).pack(anchor="w", padx=4)
        e_comp = ttk.Entry(frm_comp, textvariable=comp_var, width=50)
        e_comp.pack(fill="x", padx=4, pady=2)

        def _fill_from_preset(*_a):
            sel = preset_var.get()
            payload = preset_payloads.get(sel)
            if payload is not None:
                comp_dict = payload["composition"]
                density = payload["density"]
                if density is not None:
                    rho_var.set(density)
                else:
                    rho_var.set("")
                comp_var.set(", ".join(f"{el}:{w}" for el, w in comp_dict.items()))
        cb_preset.bind("<<ComboboxSelected>>", _fill_from_preset)
        _on_source_changed()  # initialize source-specific presets and fields

        # --- Result display ---
        frm_res = ttk.LabelFrame(content, text=self.tr("lbl_mu_contrib"))
        frm_res.pack(fill="both", expand=True, padx=8, pady=4)

        result_text = tk.Text(frm_res, height=8, width=55, state="disabled", font=self._get_ui_font(9))
        result_text.pack(fill="both", expand=True, padx=4, pady=4)
        self._register_native_widget(result_text)
        latest_provenance = {"payload": None}
        export_button = {"widget": None}

        def _invalidate_mu_result(*_args, show_message=True):
            latest_provenance["payload"] = None
            self.t2_mu_provenance = None
            if hasattr(self, "t2_mu"):
                self.t2_mu.set("")
            widget = export_button["widget"]
            if widget is not None:
                widget.configure(state="disabled")
            result_text.configure(state="normal")
            result_text.delete("1.0", "end")
            if show_message:
                stale_message = (
                    "Inputs changed; recalculate before using or exporting mu."
                    if self.language == "en"
                    else "\u8f93\u5165\u5df2\u53d8\u66f4\uff1b\u4f7f\u7528\u6216\u5bfc\u51fa mu \u524d\u8bf7\u91cd\u65b0\u8ba1\u7b97\u3002"
                )
                result_text.insert("end", stale_message)
            result_text.configure(state="disabled")

        def _mark_mu_result_current(payload):
            latest_provenance["payload"] = payload
            self.t2_mu_provenance = payload
            widget = export_button["widget"]
            if widget is not None:
                widget.configure(state="normal")

        def do_calc():
            try:
                focused = top.focus_get()
            except Exception:
                focused = None
            if focused is e_wl:
                _sync_energy()
            elif focused is e_energy:
                _sync_wl()
            _invalidate_mu_result(show_message=False)
            try:
                current_poni = self._current_mu_poni_snapshot()
                poni_energy.clear()
                poni_energy.update(current_poni)
                if poni_energy["error"] is not None:
                    raise ValueError(
                        "PONI geometry cannot be bound to mu provenance: "
                        + str(poni_energy["error"])
                    )
                e_keV = energy_var.get()
                comp_str = comp_var.get().strip()
                if not comp_str:
                    raise ValueError("请输入成分或选择预设材料。")
                source_code = source_choices[source_var.get()]
                if source_code == "nist30":
                    if (
                        calculate_material_attenuation is None
                        or calculate_nominal_material_attenuation is None
                        or identify_nominal_material is None
                        or NIST_30_KEV_TABLE is None
                        or parse_weight_composition_string is None
                    ):
                        raise RuntimeError("NIST material attenuation support is unavailable")
                    if not np.isclose(float(e_keV), 30.0, rtol=0.0, atol=1e-9):
                        raise ValueError("The bundled NIST snapshot is valid only at 30 keV")
                    geometry_energy_kev = poni_energy["energy_kev"]
                    if geometry_energy_kev is not None and not np.isclose(
                        float(geometry_energy_kev),
                        30.0,
                        rtol=1.0e-3,
                        atol=0.02,
                    ):
                        raise ValueError(
                            "PONI photon energy "
                            f"({geometry_energy_kev:.6g} keV) is incompatible with the "
                            "bundled NIST 30 keV attenuation snapshot"
                        )
                    comp = parse_weight_composition_string(comp_str)
                    matched_material = identify_nominal_material(comp)
                    if matched_material is not None:
                        nist_result = calculate_nominal_material_attenuation(
                            matched_material.key,
                            porosity_risk=bool(porosity_var.get()),
                        )
                    else:
                        nist_result = calculate_material_attenuation(
                            comp,
                            composition_basis=WT_FRACTION_BASIS,
                            material_key=None,
                            material_name=None,
                            porosity_risk=bool(porosity_var.get()),
                        )
                    payload = nist_result.to_dict()
                    payload.pop("provenance_sha256", None)
                    payload.update(
                        {
                            "geometry_poni_path": poni_energy["path"] or None,
                            "geometry_poni_sha256": poni_energy["sha256"],
                            "geometry_energy_kev": geometry_energy_kev,
                            "geometry_energy_matches_model": (
                                None if geometry_energy_kev is None else True
                            ),
                        }
                    )
                    if provenance_sha256 is not None:
                        payload["provenance_sha256"] = provenance_sha256(payload)

                    result_text.config(state="normal")
                    result_text.delete("1.0", "end")
                    result_text.insert(
                        "end", f"NIST snapshot: {NIST_30_KEV_TABLE.snapshot_id}\n"
                    )
                    result_text.insert(
                        "end", f"table SHA-256: {NIST_30_KEV_TABLE.fingerprint()}\n"
                    )
                    result_text.insert(
                        "end", f"composition basis = {WT_FRACTION_BASIS}\n"
                    )
                    result_text.insert(
                        "end",
                        "PONI energy = "
                        + (
                            "unavailable (not geometry-bound)\n"
                            if geometry_energy_kev is None
                            else f"{geometry_energy_kev:.12g} keV (30 keV match)\n"
                        ),
                    )
                    result_text.insert(
                        "end",
                        "density model = ideal specific-volume additivity "
                        f"({nist_result.ideal_mixture_density_g_cm3:.12g} g/cm^3)\n",
                    )
                    result_text.insert(
                        "end",
                        "mu/rho(mix) = "
                        f"{nist_result.mixture_mass_attenuation_cm2_g:.12g} cm^2/g\n",
                    )
                    result_text.insert(
                        "end",
                        "mu_linear (full precision) = "
                        f"{nist_result.linear_attenuation_cm_inv:.12g} cm^-1\n",
                    )
                    result_text.insert(
                        "end",
                        "uncertainty status = partial; ideal density is not a measured "
                        "bulk-density certification\n",
                    )
                    if nist_result.porosity_warning:
                        result_text.insert(
                            "end", f"WARNING: {nist_result.porosity_warning}\n"
                        )
                    result_text.config(state="disabled")
                    if format_mu_for_batch is not None:
                        self.t2_mu.set(
                            format_mu_for_batch(nist_result.linear_attenuation_cm_inv)
                        )
                    else:
                        self.t2_mu.set(
                            format(nist_result.linear_attenuation_cm_inv, ".12g")
                        )
                    _mark_mu_result_current(payload)
                    return

                if calculate_mu is None:
                    raise ImportError("xraydb 未安装，无法计算。")

                comp = parse_composition_string(comp_str)
                rho = float(rho_var.get())
                res = calculate_mu(comp, rho, e_keV)

                result_text.config(state="normal")
                result_text.delete("1.0", "end")
                result_text.insert("end", self.tr("lbl_mu_source") + "\n")
                result_text.insert(
                    "end",
                    f"mu_linear (full precision) = {res.mu_linear_cm_inv:.12g} cm^-1\n",
                )
                result_text.insert("end", f"Energy: {e_keV:.2f} keV  |  ρ = {rho:.3f} g/cm³\n")
                result_text.insert("end", f"μ/ρ(mix) = {res.mu_rho_cm2_g:.4f} cm²/g\n")
                result_text.insert("end", f"μ_linear = {res.mu_linear_cm_inv:.4f} cm⁻¹\n")
                result_text.insert("end", "-" * 40 + "\n")
                result_text.insert("end", f"{'Element':<8} {'wt-frac':<10} {'μ/ρ':<12} {'Contrib.':<12}\n")
                for el, contrib in res.element_contributions.items():
                    wf = res.composition.get(el, 0)
                    murho_i = contrib / wf if wf > 0 else 0
                    result_text.insert("end", f"{el:<8} {wf:<10.4f} {murho_i:<12.4f} {contrib:<12.4f}\n")
                result_text.config(state="disabled")

                if format_mu_for_batch is not None:
                    self.t2_mu.set(format_mu_for_batch(res.mu_linear_cm_inv))
                else:
                    self.t2_mu.set(format(res.mu_linear_cm_inv, ".12g"))
                payload = {
                    "schema": "saxsabs.material_attenuation.diagnostic.v1",
                    "parameter_source": "xraydb_elam_diagnostic",
                    "xraydb_version": XRAYDB_VERSION,
                    "energy_kev": float(e_keV),
                    "geometry_poni_path": poni_energy["path"] or None,
                    "geometry_poni_sha256": poni_energy["sha256"],
                    "geometry_energy_kev": poni_energy["energy_kev"],
                    "geometry_energy_matches_model": (
                        None
                        if poni_energy["energy_kev"] is None
                        else bool(
                            np.isclose(
                                float(poni_energy["energy_kev"]),
                                float(e_keV),
                                rtol=1.0e-3,
                                atol=0.02,
                            )
                        )
                    ),
                    "composition_basis": "wt_fraction",
                    "composition_wt_fraction": dict(res.composition),
                    "density_g_cm3": float(rho),
                    "mixture_mass_attenuation_cm2_g": float(res.mu_rho_cm2_g),
                    "linear_attenuation_cm_inv": float(res.mu_linear_cm_inv),
                    "uncertainty_status": "partial",
                    "uncertainty_limitations": [
                        "density_is_user_supplied_not_certified_by_this_calculation",
                        "database_difference_is_not_a_total_uncertainty_budget",
                    ],
                }
                if provenance_sha256 is not None:
                    payload["provenance_sha256"] = provenance_sha256(payload)
                _mark_mu_result_current(payload)
            except Exception as exc:
                self.show_error("msg_input_error_title", self.tr("msg_mu_fail").format(e=exc))

        def export_provenance():
            payload = latest_provenance["payload"]
            if payload is None:
                messagebox.showwarning(
                    self.tr("msg_warning_title"),
                    self.tr("msg_mu_export_requires_calculation"),
                    parent=top,
                )
                return
            current_poni = self._current_mu_poni_snapshot()
            if not self._mu_payload_geometry_is_current(payload, current_poni):
                _invalidate_mu_result(show_message=True)
                messagebox.showwarning(
                    self.tr("msg_warning_title"),
                    self.tr("msg_mu_geometry_changed"),
                    parent=top,
                )
                return
            target = filedialog.asksaveasfilename(
                parent=top,
                title=self.tr("title_mu_export"),
                defaultextension=".json",
                filetypes=[("JSON", "*.json"), ("All files", "*.*")],
                initialfile="material_attenuation_provenance.json",
            )
            if not target:
                return
            target_path = Path(target)
            temporary = target_path.with_name(
                f".{target_path.name}.{uuid.uuid4().hex}.tmp"
            )
            try:
                temporary.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
                    + "\n",
                    encoding="utf-8",
                )
                os.replace(temporary, target_path)
            finally:
                if temporary.exists():
                    temporary.unlink()
            messagebox.showinfo(
                self.tr("title_mu_export"),
                self.tr("msg_mu_export_success").format(path=target_path),
                parent=top,
            )

        row_actions = ttk.Frame(content)
        row_actions.pack(fill="x", padx=10, pady=10)
        ttk.Button(
            row_actions,
            text=self.tr("btn_mu_apply"),
            command=do_calc,
            style="PrimaryAction.TButton",
        ).pack(side="left", expand=True, fill="x", padx=(0, 6))
        export_button["widget"] = ttk.Button(
            row_actions,
            text=self.tr("btn_mu_export_json"),
            command=export_provenance,
            state="disabled",
            style="Secondary.TButton",
        )
        export_button["widget"].pack(side="left", expand=True, fill="x", padx=(6, 0))
        for card in (frm_energy, frm_mat, frm_comp, frm_res):
            card.configure(style="Group.TLabelframe")
            self._style_card_tree(card)

        for variable in (
            source_var,
            energy_var,
            wl_var,
            preset_var,
            comp_var,
            rho_var,
            porosity_var,
        ):
            variable.trace_add("write", _invalidate_mu_result)

        poni_path_var = getattr(self, "global_vars", {}).get("poni_path")
        poni_trace_id = None
        if poni_path_var is not None and hasattr(poni_path_var, "trace_add"):
            poni_trace_id = poni_path_var.trace_add("write", _invalidate_mu_result)

        def _remove_poni_trace(event):
            if event.widget is not top or poni_trace_id is None:
                return
            try:
                poni_path_var.trace_remove("write", poni_trace_id)
            except (AttributeError, tk.TclError):
                pass

        top.bind("<Destroy>", _remove_poni_trace, add="+")

    def add_file_row(self, p, label_text, v, pat, cmd=None, label_key=None, *, compact=False):
        key = label_key or (label_text if label_text in I18N.get("en", {}) else None)
        display_text = self.tr(key) if key else label_text
        f = ttk.Frame(p)
        f.pack(fill="x", pady=2 if compact else 3)
        if compact:
            input_row = ttk.Frame(f)
            input_row.pack(fill="x")
            lbl = ttk.Label(input_row, text=display_text, anchor="w", width=16)
            lbl.pack(side="left", padx=(0, 4))
        else:
            lbl = ttk.Label(f, text=display_text, anchor="w", justify="left")
            lbl.pack(fill="x", pady=(0, 2))
            self._wrap_label(lbl)
            input_row = ttk.Frame(f)
            input_row.pack(fill="x")
        if key:
            self._register_i18n_widget(lbl, key)
        ent = ttk.Entry(input_row, textvariable=v, width=8 if compact else 20)
        ent.pack(side="left", fill="x", expand=True, padx=(0, 4))

        def b():
            fp = filedialog.askopenfilename(filetypes=[("File", pat)])
            if fp:
                v.set(fp)
                if cmd:
                    cmd(fp)

        btn = ttk.Button(input_row, text="…", width=3, command=b)
        btn.pack(side="left")
        self.add_tooltip(btn, "tip_browse_file")
        return {"frame": f, "input_row": input_row, "label": lbl, "entry": ent, "button": btn}

    def add_dir_row(self, p, label_text, v, label_key=None, *, compact=False):
        key = label_key or (label_text if label_text in I18N.get("en", {}) else None)
        display_text = self.tr(key) if key else label_text
        f = ttk.Frame(p)
        f.pack(fill="x", pady=2 if compact else 3)
        if compact:
            input_row = ttk.Frame(f)
            input_row.pack(fill="x")
            lbl = ttk.Label(input_row, text=display_text, anchor="w", width=12)
            lbl.pack(side="left", padx=(0, 4))
        else:
            lbl = ttk.Label(f, text=display_text, anchor="w", justify="left")
            lbl.pack(fill="x", pady=(0, 2))
            self._wrap_label(lbl)
            input_row = ttk.Frame(f)
            input_row.pack(fill="x")
        if key:
            self._register_i18n_widget(lbl, key)
        ent = ttk.Entry(input_row, textvariable=v)
        ent.pack(side="left", fill="x", expand=True, padx=(0, 4))

        def b():
            dp = filedialog.askdirectory()
            if dp:
                v.set(dp)

        btn = ttk.Button(input_row, text="…", width=3, command=b)
        btn.pack(side="left")
        self.add_tooltip(btn, "tip_browse_dir")
        return {"frame": f, "input_row": input_row, "label": lbl, "entry": ent, "button": btn}

    def add_grid_entry(self, p, v, r, c):
        e = ttk.Entry(p, textvariable=v, width=8, justify="center")
        e.grid(row=r, column=c, padx=3, pady=3, sticky="ew")
        return e

    def _sync_t1_standard_rows(self, key):
        """Show/hide conditional Water temperature or reference-curve rows without TclError."""
        water_row = getattr(self, "t1_water_row", None)
        ref_row = getattr(self, "t1_ref_row", None)
        ref_frame = ref_row["frame"] if isinstance(ref_row, dict) else None
        std_row = getattr(self, "t1_std_row", None)
        std_frame = std_row["frame"] if isinstance(std_row, dict) else None
        anchor_kwargs = {}
        if std_frame is not None:
            try:
                if std_frame.winfo_manager() == "pack":
                    anchor_kwargs["before"] = std_frame
            except Exception:
                pass

        if water_row is not None:
            water_row.pack_forget()
        if ref_frame is not None:
            ref_frame.pack_forget()

        if key == "Water_20C" and water_row is not None:
            water_row.pack(fill="x", pady=1, **anchor_kwargs)
        elif key in ("Lupolen", "Custom") and ref_frame is not None:
            ref_frame.pack(fill="x", pady=1, **anchor_kwargs)

    def _on_std_type_changed(self, event=None):
        """Show/hide water temp and ref-curve rows based on standard selection."""
        sel_text = self.t1_std_combo.get()
        key = self._t1_std_option_map.get(sel_text, "SRM3600")
        self.t1_std_type.set(key)
        if hasattr(self, "_refresh_status_telemetry"):
            self._refresh_status_telemetry()
        if hasattr(self, "t1_params") and "std_thk" in self.t1_params:
            # SRM 3600 has a certificate-mandated coupon thickness. Other
            # standards require an explicit path length from the operator.
            self.t1_params["std_thk"].set(
                DEFAULT_STANDARD_THICKNESS_MM if key == "SRM3600" else 0.0
            )
        entry = getattr(self, "t1_std_thk_entry", None)
        if entry is not None:
            try:
                entry.configure(state="disabled" if key == "SRM3600" else "normal")
            except Exception:
                pass

        self._sync_t1_standard_rows(key)

    def _get_std_reference_data(self):
        """Return (q_ref, i_ref) based on the current standard selection.

        For SRM3600: built-in NIST Certificate Table 1 curve.
        For Water: flat curve at user-specified temperature.
        For Lupolen/Custom: load from user-supplied file.
        """
        key = self.t1_std_type.get()

        if get_reference_data is not None:
            if key in ("Lupolen", "Custom"):
                ref_path = self.t1_std_ref_path.get()
                if not ref_path:
                    raise ValueError("请选择标准参考曲线文件。")
                from saxsabs.io.parsers import read_external_1d_profile
                prof = read_external_1d_profile(ref_path)
                # Reuse the same strict axis boundary as external 1D input.
                # Reference curves are physical Q data for K fitting; accepting
                # raw x values here would silently mix nm^-1, chi, or 2theta.
                prepared = self.prepare_external_profile_axis(
                    ref_path,
                    prof,
                    mode="auto",
                )
                if prepared.get("x_label") != "Q_A^-1" or prepared.get(
                    "x_conversion"
                ) not in {
                    "none",
                    "q_nm^-1_to_q_a^-1",
                    "q_m^-1_to_q_a^-1",
                }:
                    raise ValueError(
                        "标准参考曲线必须明确标记为 Q 轴（A^-1、nm^-1 或 m^-1）；"
                        "缺失、chi 或 2theta 轴语义均不允许用于 K 标定。"
                    )
                q_user = prepared["x"]
                i_user = _profile_intensity(prof)
                return get_reference_data(key, q_user=q_user, i_user=i_user)
            elif key == "Water_20C":
                temp_c = self.t1_water_temp.get()
                return get_reference_data(key, temperature_C=temp_c)
            else:
                return get_reference_data(key)
        else:
            # Fallback: only SRM3600 available
            return NIST_SRM3600_DATA[:, 0], NIST_SRM3600_DATA[:, 1]

    def on_load_std_t1(self, fp):
        e, m, t = self.parse_header(fp)
        if e is not None:
            self.t1_params["std_exp"].set(e)
        if m is not None:
            self.t1_params["std_i0"].set(m)
        if t is not None:
            self.t1_params["std_t"].set(t)

    def on_load_bg_t1(self, fp):
        e, m, t = self.parse_header(fp)
        if e is not None:
            self.t1_params["bg_exp"].set(e)
        if m is not None:
            self.t1_params["bg_i0"].set(m)
        if t is not None:
            self.t1_params["bg_t"].set(t)

    def select_multi_bg_t1(self):
        fs = filedialog.askopenfilenames(filetypes=[("Image", "*.tif *.tiff *.edf *.cbf")])
        if not fs:
            return
        self.global_vars["bg_path"].set(";".join(fs))
        self.on_load_bg_t1(fs[0])

    def add_batch_files(self):
        fs = filedialog.askopenfilenames(filetypes=[("Image", "*.tif *.tiff *.edf *.cbf")])
        for f in fs:
            if f not in self.t2_files:
                self.t2_files.append(f)
                self.lb_batch.insert(tk.END, Path(f).name)
        self.refresh_queue_status()

    def add_batch_folder_recursive(self):
        directory = filedialog.askdirectory()
        if not directory:
            return
        added = 0
        for f in self._collect_image_files_recursive(directory):
            if f not in self.t2_files:
                self.t2_files.append(f)
                self.lb_batch.insert(tk.END, Path(f).name)
                added += 1
        self.log(f"[队列] 递归添加 {added} 个样品候选文件。")
        self.refresh_queue_status()

    def clear_batch_files(self):
        if self.t2_files and not self.confirm_action("confirm_clear_t2_queue"):
            return
        self.t2_files = []
        self.lb_batch.delete(0, tk.END)
        self.t2_groups = []
        self.refresh_queue_status()

    def detect_batch_groups(self):
        """Detect same-机时 groups using the new core session_grouper (or simple mtime fallback)."""
        if not self.t2_files:
            self.log("[机时分组] 队列为空，无需分组。")
            return

        files = list(self.t2_files)

        groups = []
        if _core_cluster_by_acquisition_time is not None:
            try:
                # Pass a small adapter that uses our existing parse_header + mtime
                def _ts_extractor(p):
                    try:
                        _, _, _, ts = self.parse_header(p, return_timestamp=True)
                        return ts
                    except Exception:
                        return None

                raw_groups = _core_cluster_by_acquisition_time(
                    files,
                    gap_minutes=90.0,
                    use_header_timestamps=True,
                    header_ts_extractor=_ts_extractor,
                )
                # Convert to lightweight dicts for UI (avoid dataclass dependency in old GUI path)
                for g in raw_groups:
                    groups.append({
                        "id": g.group_id,
                        "files": [str(f) for f in g.files],
                        "start": g.start_ts,
                        "size": g.size,
                    })
            except Exception as ex:
                self.log(f"[机时分组] 核心分组器异常，回退到简单mtime分组: {ex}")

        if not groups:
            # Very simple fallback: single group containing everything
            groups = [{
                "id": "all_files",
                "files": files,
                "start": None,
                "size": len(files),
            }]

        self.t2_groups = groups
        n = len(groups)
        total = sum(g["size"] for g in groups)
        self.log(f"[机时分组] 检测到 {n} 个分组，共 {total} 个文件。")
        for g in groups[:6]:
            self.log(f"  - {g['id']}: {g['size']} 文件")
        if n > 6:
            self.log(f"  ... 其余 {n-6} 组")

        # For now just update the info label (visual grouped list comes in follow-up)
        self.refresh_queue_status()

    def _clear_calibration_state(self):
        """Clear all cached K/context fields after rejected session provenance."""
        self.calibration_context = None
        self.calibration_k_value = None
        self.calibration_uncertainty = None
        self.calibration_record_path = None
        self.calibration_record_provenance_complete = False
        self.calibration_record_source_files_verified = False
        global_vars = getattr(self, "global_vars", {})
        k_var = global_vars.get("k_factor") if isinstance(global_vars, dict) else None
        if k_var is not None:
            try:
                k_var.set("")
            except Exception:
                pass
        if hasattr(self, "_update_calibration_kpis"):
            self._update_calibration_kpis()

    # =========================================================================
    # Smart Folder Discovery & Reusable Calibration Profiles / Presets
    # =========================================================================
    @staticmethod
    def _discover_calibration_folder_fallback(folder):
        """Deterministic fallback discovery for calibration assets when core.discovery is unavailable."""
        root = Path(folder).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Directory does not exist: {root}")
        image_exts = {".tif", ".tiff", ".edf", ".cbf"}
        mask_exts = {".tif", ".tiff", ".edf", ".npy"}
        found = {
            "poni": None,
            "std": None,
            "bg": None,
            "dark": None,
            "mask": None,
            "flat": None,
            "samples": [],
            "warnings": [],
            "source": "workbench_fallback",
        }
        all_files = sorted(
            (p for p in root.rglob("*") if p.is_file()),
            key=lambda p: (len(p.parts), p.name.casefold()),
        )
        for path in all_files:
            suffix = path.suffix.lower()
            stem = path.stem.casefold()
            if suffix == ".poni" and found["poni"] is None:
                found["poni"] = str(path)
                continue
            if suffix in mask_exts and any(tok in stem for tok in ("mask", "badpixel")):
                if found["mask"] is None:
                    found["mask"] = str(path)
                continue
            if suffix in mask_exts and any(tok in stem for tok in ("flat", "flatfield")):
                if found["flat"] is None:
                    found["flat"] = str(path)
                continue
            if suffix not in image_exts:
                continue
            if any(tok in stem for tok in ("dark", "drk")):
                if found["dark"] is None:
                    found["dark"] = str(path)
            elif any(tok in stem for tok in ("blank", "empty", "bkg", "background", "_bg", "bg_", "air")):
                if found["bg"] is None:
                    found["bg"] = str(path)
            elif any(tok in stem for tok in ("srm3600", "srm_3600", "3600", "glassy", "gc", "std", "standard", "lupolen", "water")):
                if found["std"] is None:
                    found["std"] = str(path)
            else:
                found["samples"].append(str(path))
        return found

    def discover_calibration_folder(self, folder):
        """Discover calibration assets using saxsabs.core.discovery when installed, else fallback."""
        root = Path(folder).expanduser().resolve()
        if _core_discover_dataset is not None:
            try:
                summary = _core_discover_dataset(root, recursive=True, read_headers=True)

                def _asset_path(asset):
                    if asset is None:
                        return None
                    return str(getattr(asset, "path", asset))

                return {
                    "poni": _asset_path(getattr(summary, "recommended_geometry", None)),
                    "std": _asset_path(getattr(summary, "recommended_standard", None)),
                    "bg": _asset_path(getattr(summary, "recommended_background", None)),
                    "dark": _asset_path(getattr(summary, "recommended_dark", None)),
                    "mask": _asset_path(getattr(summary, "recommended_mask", None)),
                    "flat": _asset_path(getattr(summary, "recommended_flat", None)),
                    "samples": [
                        _asset_path(item)
                        for item in (getattr(summary, "samples", ()) or ())
                        if _asset_path(item)
                    ],
                    "warnings": list(getattr(summary, "warnings", ()) or ()),
                    "source": "saxsabs.core.discovery",
                }
            except Exception as exc:
                logger.warning("Core discovery fallback triggered: %s", exc)
        return self._discover_calibration_folder_fallback(root)

    def autofill_calibration_folder(self, folder=None, *, overwrite_existing=False):
        """Scan a folder and populate empty calibration fields with explicit report logging."""
        if folder is None:
            folder = filedialog.askdirectory(
                parent=self.root, title=self.tr("t1_autofill_title")
            )
            if not folder:
                return {}
        try:
            discovered = self.discover_calibration_folder(folder)
        except Exception as exc:
            self.show_error("t1_autofill_title", str(exc))
            return {}

        slot_map = (
            ("std", self.t1_files.get("std") if hasattr(self, "t1_files") else None, self.on_load_std_t1, "Standard"),
            ("bg", self.global_vars.get("bg_path"), self.on_load_bg_t1, "Background"),
            ("dark", self.global_vars.get("dark_path"), None, "Dark"),
            ("poni", self.global_vars.get("poni_path"), None, "PONI"),
            ("mask", self.global_vars.get("mask_path"), None, "Mask"),
            ("flat", self.global_vars.get("flat_path"), None, "Flat"),
        )
        applied = {}
        for key, variable, callback, label in slot_map:
            candidate = discovered.get(key)
            if not candidate or variable is None:
                continue
            current = str(variable.get() or "").strip()
            if current and not overwrite_existing:
                continue
            variable.set(candidate)
            applied[key] = candidate
            if callback is not None:
                try:
                    callback(candidate)
                except Exception as exc:
                    self.report(f"[WARNING] Header read failed for {label} ({Path(candidate).name}): {exc}")

        if applied:
            summary_items = ", ".join(f"{k}={Path(v).name}" for k, v in applied.items())
            self.report(
                f"[Auto-detect | {discovered.get('source', 'fallback')}] Populated: {summary_items}"
            )
        else:
            self.report(
                f"[Auto-detect] No empty calibration slots filled from: {folder}"
            )
        for warning in discovered.get("warnings", ()):
            self.report(f"[WARNING] Discovery: {warning}")
        if hasattr(self, "_refresh_step_indicators"):
            self._refresh_step_indicators()
        return applied

    def build_workbench_profile_payload(self, *, name="Workbench Profile", description=""):
        """Build a reusable profile payload compatible with saxsabs.calibration_profile.v1."""
        std_key = (
            str(self.t1_std_type.get() or "SRM3600")
            if hasattr(self, "t1_std_type")
            else "SRM3600"
        )
        std_thk_cm = (DEFAULT_STANDARD_THICKNESS_MM / 10.0) if std_key == "SRM3600" else None
        if std_key != "SRM3600" and hasattr(self, "t1_params") and "std_thk" in self.t1_params:
            try:
                thk_mm = float(self.t1_params["std_thk"].get())
                if math.isfinite(thk_mm) and thk_mm > 0:
                    std_thk_cm = thk_mm / 10.0
            except Exception:
                pass
        water_temp = None
        if std_key == "Water_20C" and hasattr(self, "t1_water_temp"):
            try:
                temp_val = float(self.t1_water_temp.get())
                if math.isfinite(temp_val):
                    water_temp = temp_val
            except Exception:
                water_temp = None
        pol_enabled = bool(self.global_vars["polarization_enabled"].get())
        pol_factor = None
        if pol_enabled:
            try:
                pol_factor = float(self.global_vars["polarization_factor"].get())
            except (tk.TclError, TypeError, ValueError) as exc:
                raise ValueError(
                    "Polarization factor must be finite and in [-1, 1] when enabled."
                ) from exc
            if not math.isfinite(pol_factor) or not (-1.0 <= pol_factor <= 1.0):
                raise ValueError(
                    "Polarization factor must be finite and in [-1, 1] when enabled."
                )

        ui_prefs = {
            "t2_mode_full": bool(self.t2_mode_full.get()) if hasattr(self, "t2_mode_full") else True,
            "t2_mode_sector": bool(self.t2_mode_sector.get()) if hasattr(self, "t2_mode_sector") else False,
            "t2_mode_chi": bool(self.t2_mode_chi.get()) if hasattr(self, "t2_mode_chi") else False,
            "t2_sec_min": float(self.t2_sec_min.get()) if hasattr(self, "t2_sec_min") else -20.0,
            "t2_sec_max": float(self.t2_sec_max.get()) if hasattr(self, "t2_sec_max") else 20.0,
            "t2_sector_ranges_text": str(self.t2_sector_ranges_text.get()) if hasattr(self, "t2_sector_ranges_text") else "",
            "t2_sector_save_each": bool(self.t2_sector_save_each.get()) if hasattr(self, "t2_sector_save_each") else True,
            "t2_sector_save_combined": bool(self.t2_sector_save_combined.get()) if hasattr(self, "t2_sector_save_combined") else False,
            "t2_rad_qmin": float(self.t2_rad_qmin.get()) if hasattr(self, "t2_rad_qmin") else 0.5,
            "t2_rad_qmax": float(self.t2_rad_qmax.get()) if hasattr(self, "t2_rad_qmax") else 2.5,
            "t2_error_model": str(self.t2_error_model.get()) if hasattr(self, "t2_error_model") else "azimuthal",
            "t2_output_format": str(self.t2_output_format.get()) if hasattr(self, "t2_output_format") else "tsv",
            "t2_export_cal2d": bool(self.t2_export_cal2d.get()) if hasattr(self, "t2_export_cal2d") else False,
            "t2_cal2d_dtype": str(self.t2_cal2d_dtype.get()) if hasattr(self, "t2_cal2d_dtype") else "float32",
            "t2_cal2d_apply_flat": bool(self.t2_cal2d_apply_flat.get()) if hasattr(self, "t2_cal2d_apply_flat") else True,
            "t2_ref_mode": str(self.t2_ref_mode.get()) if hasattr(self, "t2_ref_mode") else "fixed",
            "t2_strict_instrument": bool(self.t2_strict_instrument.get()) if hasattr(self, "t2_strict_instrument") else True,
            "t3_corr_mode": str(self.t3_corr_mode.get()) if hasattr(self, "t3_corr_mode") else "k_over_d",
            "t3_x_mode": str(self.t3_x_mode.get()) if hasattr(self, "t3_x_mode") else "auto",
            "t3_output_format": str(self.t3_output_format.get()) if hasattr(self, "t3_output_format") else "tsv",
            "calibration_record_path": (
                str(self.calibration_record_path) if self.calibration_record_path else None
            ),
        }

        def _nonempty(val):
            text = str(val or "").strip()
            return text or None

        paths_obj = {
            "poni": _nonempty(self.global_vars["poni_path"].get()),
            "mask": _nonempty(self.global_vars["mask_path"].get()),
            "flat": _nonempty(self.global_vars["flat_path"].get()),
            "standard": _nonempty(
                self.t1_files["std"].get() if hasattr(self, "t1_files") else ""
            ),
            "background": _nonempty(self.global_vars["bg_path"].get()),
            "dark": _nonempty(self.global_vars["dark_path"].get()),
        }

        return {
            "schema": _CORE_CALIBRATION_PROFILE_SCHEMA,
            "name": str(name or "Workbench Profile").strip() or "Workbench Profile",
            "description": str(description or "").strip(),
            "standard_key": std_key,
            "standard_thickness_cm": std_thk_cm,
            "water_temperature_C": water_temp,
            "monitor_mode": str(self.global_vars["monitor_mode"].get() or "rate"),
            "formula_version": WORKBENCH_FORMULA_VERSION,
            "correct_solid_angle": bool(self.global_vars["apply_solid_angle"].get()),
            "polarization_factor": pol_factor,
            "thickness_mode": "fixed",
            "paths": paths_obj,
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "metadata": {"workbench_ui": ui_prefs},
        }

    def save_workbench_profile(self, path, *, name="Workbench Profile", description=""):
        """Persist a reusable calibration/workflow profile using core API when available."""
        target = Path(path).expanduser().resolve()
        payload = self.build_workbench_profile_payload(name=name, description=description)
        paths_obj = payload.get("paths") or {}
        if _CoreCalibrationProfile is not None:
            profile = _CoreCalibrationProfile(
                name=payload["name"],
                description=payload["description"],
                standard_key=payload["standard_key"],
                standard_thickness_cm=payload["standard_thickness_cm"],
                water_temperature_C=payload["water_temperature_C"],
                monitor_mode=payload["monitor_mode"],
                formula_version=payload["formula_version"],
                correct_solid_angle=payload["correct_solid_angle"],
                polarization_factor=payload["polarization_factor"],
                thickness_mode=payload["thickness_mode"],
                poni_path=paths_obj.get("poni"),
                mask_path=paths_obj.get("mask"),
                flat_path=paths_obj.get("flat"),
                standard_path=paths_obj.get("standard"),
                background_path=paths_obj.get("background"),
                dark_path=paths_obj.get("dark"),
                calibration_context=self.calibration_context,
                metadata=payload["metadata"],
            )
            profile.save(target, overwrite=True)
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return target

    def load_workbench_profile(self, path):
        """Load a reusable profile JSON safely without bypassing calibration record verification."""
        profile_file = Path(path).expanduser().resolve()
        if not profile_file.is_file():
            raise FileNotFoundError(f"Profile file not found: {profile_file}")

        raw_payload = json.loads(profile_file.read_text(encoding="utf-8"))
        if not isinstance(raw_payload, dict):
            raise ValueError("Profile payload must be a JSON object")

        raw_schema = raw_payload.get("schema")
        core_schemas = {_CORE_CALIBRATION_PROFILE_SCHEMA, "saxsabs.calibration_profile.v1"}
        legacy_schemas = {
            "saxsabs.workbench.profile.v1",
            "saxsabs.session.v1",
            "saxsabs.workbench.session.v1",
        }
        if raw_schema is not None and str(raw_schema) not in (core_schemas | legacy_schemas):
            raise ValueError(f"Unsupported profile schema: {raw_schema!r}")

        loaded_profile = None
        if _CoreCalibrationProfile is not None and str(raw_schema) in core_schemas:
            # Never swallow integrity/tamper/validation failures for calibration_profile.v1.
            loaded_profile = _CoreCalibrationProfile.load(profile_file, verify_files=False)
            payload = loaded_profile.to_dict()
        else:
            payload = raw_payload

        if not isinstance(payload, dict):
            raise ValueError("Profile payload must be a JSON object")

        # Apply non-measured calibration settings cleanly
        monitor_mode = str(payload.get("monitor_mode") or "").strip().lower()
        if monitor_mode in MONITOR_NORM_MODES:
            self.global_vars["monitor_mode"].set(monitor_mode)
        if "correct_solid_angle" in payload and payload["correct_solid_angle"] is not None:
            self.global_vars["apply_solid_angle"].set(bool(payload["correct_solid_angle"]))
        pol = payload.get("polarization_factor")
        if pol is not None:
            pol_val = float(pol)
            if not math.isfinite(pol_val) or not (-1.0 <= pol_val <= 1.0):
                raise ValueError("Profile polarization_factor must be finite and in [-1, 1]")
            self.global_vars["polarization_enabled"].set(True)
            self.global_vars["polarization_factor"].set(pol_val)
        elif "polarization_factor" in payload:
            self.global_vars["polarization_enabled"].set(False)
            self.global_vars["polarization_factor"].set(0.0)

        std_key = str(payload.get("standard_key") or "").strip()
        if std_key and hasattr(self, "t1_std_combo") and hasattr(self, "_t1_std_option_map"):
            label = next(
                (opt for opt, key in self._t1_std_option_map.items() if key == std_key),
                None,
            )
            if label is not None:
                self.t1_std_combo.set(label)
                self._on_std_type_changed()
        if (
            std_key != "SRM3600"
            and payload.get("standard_thickness_cm") is not None
            and hasattr(self, "t1_params")
            and "std_thk" in self.t1_params
        ):
            thk_cm_val = float(payload["standard_thickness_cm"])
            if math.isfinite(thk_cm_val) and thk_cm_val > 0:
                self.t1_params["std_thk"].set(thk_cm_val * 10.0)
        if payload.get("water_temperature_C") is not None and hasattr(self, "t1_water_temp"):
            temp_val = float(payload["water_temperature_C"])
            if math.isfinite(temp_val):
                self.t1_water_temp.set(temp_val)

        nested_paths = payload.get("paths") if isinstance(payload.get("paths"), dict) else {}

        def _extract_profile_path(short_key, flat_key):
            if loaded_profile is not None:
                direct = getattr(loaded_profile, flat_key, None)
                if direct:
                    return direct
            nested_val = nested_paths.get(short_key)
            if nested_val:
                return nested_val
            return payload.get(flat_key)

        profile_dir = profile_file.parent
        for short_key, flat_key, var_key in (
            ("poni", "poni_path", "poni_path"),
            ("mask", "mask_path", "mask_path"),
            ("flat", "flat_path", "flat_path"),
            ("background", "background_path", "bg_path"),
            ("dark", "dark_path", "dark_path"),
        ):
            raw = _extract_profile_path(short_key, flat_key)
            if not raw:
                continue
            if var_key == "bg_path" and ";" in str(raw):
                parts = [p.strip() for p in str(raw).split(";") if p.strip()]
                resolved_parts = [self._resolve_session_path(profile_dir, p) for p in parts]
                if resolved_parts and all(Path(p).is_file() for p in resolved_parts):
                    self.global_vars[var_key].set(";".join(resolved_parts))
                continue
            resolved = self._resolve_session_path(profile_dir, raw)
            if Path(resolved).is_file():
                self.global_vars[var_key].set(resolved)
        std_raw = _extract_profile_path("standard", "standard_path")
        if std_raw and hasattr(self, "t1_files"):
            resolved_std = self._resolve_session_path(profile_dir, std_raw)
            if Path(resolved_std).is_file():
                self.t1_files["std"].set(resolved_std)

        # Apply optional UI preferences (never fabricating measured thickness/T/I0/K)
        metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
        ui_prefs = metadata.get("workbench_ui") if isinstance(metadata.get("workbench_ui"), dict) else {}
        bool_attrs = (
            "t2_mode_full",
            "t2_mode_sector",
            "t2_mode_chi",
            "t2_sector_save_each",
            "t2_sector_save_combined",
            "t2_export_cal2d",
            "t2_cal2d_apply_flat",
            "t2_strict_instrument",
        )
        for attr in bool_attrs:
            if attr in ui_prefs and hasattr(self, attr):
                getattr(self, attr).set(bool(ui_prefs[attr]))
        float_attrs = ("t2_sec_min", "t2_sec_max", "t2_rad_qmin", "t2_rad_qmax")
        for attr in float_attrs:
            if attr in ui_prefs and hasattr(self, attr):
                val = float(ui_prefs[attr])
                if math.isfinite(val):
                    getattr(self, attr).set(val)
        str_choices = {
            "t2_error_model": {"azimuthal", "poisson", "none"},
            "t2_output_format": set(OUTPUT_FORMAT_TOKENS),
            "t2_cal2d_dtype": {"float32", "float64"},
            "t2_ref_mode": {"fixed", "auto"},
            "t3_corr_mode": {"k_over_d", "k_only"},
            "t3_x_mode": {"auto", "q_A^-1", "two_theta_deg", "chi_deg"},
            "t3_output_format": set(OUTPUT_FORMAT_TOKENS),
        }
        for attr, allowed in str_choices.items():
            if attr in ui_prefs and hasattr(self, attr) and str(ui_prefs[attr]) in allowed:
                getattr(self, attr).set(str(ui_prefs[attr]))
        if "t2_sector_ranges_text" in ui_prefs and hasattr(self, "t2_sector_ranges_text"):
            self.t2_sector_ranges_text.set(str(ui_prefs["t2_sector_ranges_text"] or ""))

        # Load linked calibration record ONLY through the verified loader
        record_raw = ui_prefs.get("calibration_record_path") or payload.get("calibration_record_path")
        if record_raw:
            record_resolved = Path(self._resolve_session_path(profile_dir, record_raw))
            if record_resolved.is_file():
                try:
                    self.load_calibration_record(record_resolved)
                except Exception as exc:
                    self._clear_calibration_state()
                    self.report(f"[WARNING] Linked calibration record rejected: {exc}")

        if hasattr(self, "_refresh_output_format_combos"):
            self._refresh_output_format_combos()
        if hasattr(self, "_refresh_step_indicators"):
            self._refresh_step_indicators()
        return str(payload.get("name") or profile_file.stem)

    def apply_workflow_preset(self, preset_key):
        """Apply a built-in non-measured workflow preset (never fabricates K, T, I0, or d)."""
        presets = {
            "iso_2d": {
                "name_key": "preset_iso_2d",
                "t2_mode_full": True,
                "t2_mode_sector": False,
                "t2_mode_chi": False,
                "t2_error_model": "azimuthal",
                "t2_output_format": "tsv",
                "t2_export_cal2d": False,
                "solid_angle": True,
                "tab": "tab2",
            },
            "aniso_2d": {
                "name_key": "preset_aniso_2d",
                "t2_mode_full": True,
                "t2_mode_sector": True,
                "t2_mode_chi": True,
                "t2_error_model": "azimuthal",
                "t2_output_format": "tsv",
                "t2_export_cal2d": False,
                "solid_angle": True,
                "tab": "tab2",
            },
            "cal2d_pkg": {
                "name_key": "preset_cal2d_pkg",
                "t2_mode_full": True,
                "t2_mode_sector": False,
                "t2_mode_chi": False,
                "t2_error_model": "azimuthal",
                "t2_output_format": "tsv",
                "t2_export_cal2d": True,
                "t2_cal2d_dtype": "float32",
                "t2_cal2d_apply_flat": True,
                "solid_angle": True,
                "tab": "tab2",
            },
            "ext_1d": {
                "name_key": "preset_ext_1d",
                "t3_corr_mode": "k_over_d",
                "t3_x_mode": "auto",
                "t3_output_format": "tsv",
                "tab": "tab3",
            },
        }
        spec = presets.get(preset_key)
        if spec is None:
            raise ValueError(f"Unknown workflow preset: {preset_key!r}")
        if "solid_angle" in spec:
            self.global_vars["apply_solid_angle"].set(bool(spec["solid_angle"]))
        for attr in (
            "t2_mode_full",
            "t2_mode_sector",
            "t2_mode_chi",
            "t2_error_model",
            "t2_output_format",
            "t2_export_cal2d",
            "t2_cal2d_dtype",
            "t2_cal2d_apply_flat",
            "t3_corr_mode",
            "t3_x_mode",
            "t3_output_format",
        ):
            if attr in spec and hasattr(self, attr):
                getattr(self, attr).set(spec[attr])
        if hasattr(self, "_refresh_output_format_combos"):
            self._refresh_output_format_combos()
        if hasattr(self, "nb") and hasattr(self, spec["tab"]):
            self.nb.select(getattr(self, spec["tab"]))
        if hasattr(self, "_refresh_step_indicators"):
            self._refresh_step_indicators()
        label = self.tr(spec["name_key"])
        self.report(self.tr("profile_preset_applied").format(name=label))
        return label

    def open_profile_manager(self):
        """Open the reusable Calibration Profiles & Workflow Presets dialog."""
        top = tk.Toplevel(self.root)
        top.title(self.tr("profile_dialog_title"))
        top.configure(background=self._ui_colors["background"])
        top.geometry("560x420")
        top.minsize(480, 360)

        body = ttk.Frame(top, padding=(14, 12))
        body.pack(fill="both", expand=True)

        # Card 1: Reusable JSON Profile
        f_prof = ttk.LabelFrame(
            body, text=self.tr("profile_section_file"), style="Group.TLabelframe"
        )
        f_prof.pack(fill="x", pady=(0, 10))
        name_var = tk.StringVar(value="Beamtime Profile")
        desc_var = tk.StringVar(value="")

        grid = ttk.Frame(f_prof)
        grid.pack(fill="x", pady=(2, 6))
        grid.columnconfigure(1, weight=1)
        ttk.Label(grid, text=self.tr("profile_name_label")).grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=3
        )
        e_name = ttk.Entry(grid, textvariable=name_var)
        e_name.grid(row=0, column=1, sticky="ew", pady=3)
        self.add_tooltip(e_name, "tip_profile_save")
        ttk.Label(grid, text=self.tr("profile_desc_label")).grid(
            row=1, column=0, sticky="w", padx=(0, 8), pady=3
        )
        e_desc = ttk.Entry(grid, textvariable=desc_var)
        e_desc.grid(row=1, column=1, sticky="ew", pady=3)
        self.add_tooltip(e_desc, "tip_profile_save")

        prof_btns = ttk.Frame(f_prof)
        prof_btns.pack(fill="x", pady=(4, 0))

        def _do_save():
            fp = filedialog.asksaveasfilename(
                parent=top,
                title=self.tr("profile_save_btn"),
                defaultextension=".json",
                initialfile="saxsabs_profile.json",
                filetypes=[("Calibration profile", "*.json")],
            )
            if not fp:
                return
            try:
                out = self.save_workbench_profile(
                    fp, name=name_var.get(), description=desc_var.get()
                )
                self.report(f"Saved workbench profile: {out}")
                self.show_info(
                    "profile_dialog_title",
                    self.tr("profile_saved_msg").format(path=out),
                )
            except Exception as exc:
                self.show_error("profile_dialog_title", str(exc))

        def _do_load():
            fp = filedialog.askopenfilename(
                parent=top,
                title=self.tr("profile_load_btn"),
                filetypes=[("Calibration profile", "*.json")],
            )
            if not fp:
                return
            try:
                loaded_name = self.load_workbench_profile(fp)
                self.report(self.tr("profile_loaded_msg").format(name=loaded_name))
                self.show_info(
                    "profile_dialog_title",
                    self.tr("profile_loaded_msg").format(name=loaded_name),
                )
                top.destroy()
            except Exception as exc:
                self.show_error("profile_dialog_title", str(exc))

        btn_save = ttk.Button(
            prof_btns,
            text=self.tr("profile_save_btn"),
            command=_do_save,
            style="PrimaryAction.TButton",
        )
        btn_save.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.add_tooltip(btn_save, "tip_profile_save")

        btn_load = ttk.Button(
            prof_btns,
            text=self.tr("profile_load_btn"),
            command=_do_load,
            style="Secondary.TButton",
        )
        btn_load.pack(side="left", fill="x", expand=True, padx=(6, 0))
        self.add_tooltip(btn_load, "tip_profile_load")
        self._style_card_tree(f_prof)

        # Card 2: Quick Workflow Presets
        f_pre = ttk.LabelFrame(
            body, text=self.tr("profile_section_presets"), style="Group.TLabelframe"
        )
        f_pre.pack(fill="both", expand=True)
        preset_keys = ("iso_2d", "aniso_2d", "cal2d_pkg", "ext_1d")
        for key in preset_keys:
            row = ttk.Frame(f_pre)
            row.pack(fill="x", pady=3)
            ttk.Label(row, text=self.tr(f"preset_{key}"), anchor="w").pack(
                side="left", fill="x", expand=True, padx=(0, 8)
            )
            btn_apply = ttk.Button(
                row,
                text=self.tr("profile_apply_preset_btn"),
                command=lambda pk=key: (self.apply_workflow_preset(pk), top.destroy()),
                style="Secondary.TButton",
            )
            btn_apply.pack(side="right")
            self.add_tooltip(btn_apply, "tip_profile_preset")
        self._style_card_tree(f_pre)

    @staticmethod
    def _resolve_session_path(session_dir, value):
        text = str(value or "").strip()
        if not text:
            return ""
        path = Path(text).expanduser()
        return str((path if path.is_absolute() else Path(session_dir) / path).resolve())

    def apply_session(self, session_path: str):
        session_file = Path(session_path).expanduser().resolve()
        try:
            sess = _validate_session_payload(load_session(session_file))
        except Exception as exc:
            self._clear_calibration_state()
            self.show_error(
                "session_error_title",
                self.tr("session_error_body").format(err=exc),
            )
            return

        notes = []
        session_dir = session_file.parent
        self.session_geometry_fallback = {}
        try:
            geom = session_geometry(sess)
            if geom:
                _validate_session_payload({"geometry": geom})
                px_mm = geom.get("px_mm")
                wl_a = geom.get("wl_A")
                dist_mm = geom.get("dist_mm")
                self.session_geometry_fallback = {
                    "wavelength_a": float(wl_a) if wl_a is not None else None,
                    "distance_m": (float(dist_mm) / 1000.0) if dist_mm is not None else None,
                    "pixel1_m": (float(px_mm) / 1000.0) if px_mm is not None else None,
                    "pixel2_m": (float(px_mm) / 1000.0) if px_mm is not None else None,
                    "energy_kev": (HC_KEV_A / float(wl_a)) if wl_a is not None else None,
                }
                notes.append(
                    "Session geometry loaded (used as consistency fallback when headers are missing)."
                )
        except Exception as exc:
            self._clear_calibration_state()
            self.show_error(
                "session_error_title",
                self.tr("session_error_body").format(err=exc),
            )
            return

        cal = sess.get("calibration", {}) if isinstance(sess.get("calibration"), dict) else {}
        candidate_values = {
            "poni": cal.get("poni_path", sess.get("poni_path", "")),
            "bg": cal.get("bg_path", sess.get("bg_path", "")),
            "dark": cal.get("dark_path", sess.get("dark_path", "")),
            "std": cal.get("std_path", sess.get("std_path", "")),
        }
        candidate_paths = {
            key: self._resolve_session_path(session_dir, value)
            for key, value in candidate_values.items()
        }

        def load_file_setting(key, variable, label, callback=None, *, allow_multi=False):
            raw_value = str(candidate_values.get(key) or "").strip()
            if not raw_value:
                return
            if allow_multi and ";" in raw_value:
                parts = [part.strip() for part in raw_value.split(";") if part.strip()]
                resolved_paths = [Path(self._resolve_session_path(session_dir, p)) for p in parts]
                missing = [str(p) for p in resolved_paths if not p.is_file()]
                if missing:
                    try:
                        variable.set("")
                    except Exception:
                        pass
                    notes.append(f"{label} path not found: {missing[0]}")
                    return
                joined = ";".join(str(p) for p in resolved_paths)
                variable.set(joined)
                names = ", ".join(p.name for p in resolved_paths)
                notes.append(f"{label} loaded from session: {names}")
                if callback is not None and resolved_paths:
                    try:
                        callback(str(resolved_paths[0]))
                    except Exception as exc:
                        notes.append(f"Session callback load failed for {label}: {exc}")
                return
            value = candidate_paths[key]
            if not value:
                return
            path = Path(value)
            if not path.is_file():
                try:
                    variable.set("")
                except Exception:
                    pass
                notes.append(f"{label} path not found: {path}")
                return
            variable.set(str(path))
            notes.append(f"{label} loaded from session: {path.name}")
            if callback is not None:
                try:
                    callback(str(path))
                except Exception as exc:
                    notes.append(f"Session callback load failed for {label}: {exc}")

        for key, variable_key, label, cb, multi in (
            ("poni", "poni_path", "PONI", None, False),
            ("bg", "bg_path", "Background", self.on_load_bg_t1, True),
            ("dark", "dark_path", "Dark", None, False),
        ):
            variable = self.global_vars.get(variable_key)
            if variable is not None:
                load_file_setting(key, variable, label, callback=cb, allow_multi=multi)
        if hasattr(self, "t1_files") and "std" in self.t1_files:
            load_file_setting(
                "std",
                self.t1_files["std"],
                "Std image",
                callback=self.on_load_std_t1,
            )

        record_value = cal.get(
            "calibration_record_path",
            cal.get("record_path", sess.get("calibration_record_path", "")),
        )
        record_text = str(record_value or "").strip()
        if record_text:
            record_path = Path(self._resolve_session_path(session_dir, record_text))
            try:
                self.load_calibration_record(record_path)
                notes.append(f"Complete calibration record loaded: {record_path.name}")
            except Exception as exc:
                self._clear_calibration_state()
                notes.append(f"Calibration record rejected: {exc}")
        elif "k_factor" in cal or "k_factor" in sess:
            self._clear_calibration_state()
            notes.append(
                "Legacy/manual K ignored because the session has no complete CalibrationContext record."
            )

        data_value = sess.get("data_path", "")
        data_text = self._resolve_session_path(session_dir, data_value)
        if data_text:
            path = Path(data_text)
            if path.is_file() and path.suffix.lower() in (".tif", ".tiff", ".edf", ".cbf"):
                if hasattr(self, "t1_files") and "std" in self.t1_files:
                    self.t1_files["std"].set(str(path))
                try:
                    self.on_load_std_t1(str(path))
                except Exception as exc:
                    notes.append(f"Session callback load failed for data: {exc}")
                notes.append(f"Std image loaded from session: {path.name}")
            elif path.is_file():
                notes.append(
                    f"Session data is not a supported detector image, skipped for Std: {path.name}"
                )
            else:
                notes.append(f"Session data path not found: {path}")

        if not notes:
            notes.append("Session loaded.")
        self.show_info("session_loaded_title", "\n".join(notes))


BL19B2_RobustApp = SAXSAbsWorkbenchApp


def main(argv=None):
    parser = argparse.ArgumentParser(description=APP_NAME)
    parser.add_argument("--session", type=str, default="", help="Path to session json")
    parser.add_argument("--lang", choices=SUPPORTED_LANGUAGES, default="en", help="UI language")
    parser.add_argument("--version", action="version", version=f"%(prog)s {APP_VERSION}")
    args = parser.parse_args(argv)

    root = tk.Tk()
    app = SAXSAbsWorkbenchApp(root, language=args.lang)
    if args.session:
        root.after(80, lambda: app.apply_session(args.session))
    root.mainloop()

if __name__ == "__main__":
    main()
