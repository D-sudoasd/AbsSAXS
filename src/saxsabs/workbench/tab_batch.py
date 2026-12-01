"""Tab 2 detector batch UI, sample queue, reference matching libraries, dry run & execution."""

from __future__ import annotations

from types import SimpleNamespace
import concurrent.futures
import datetime
import json
import math
import threading
import traceback

import numpy as np
import pandas as pd

from . import _runtime as _rt
from ._runtime import (
    APP_NAME,
    APP_VERSION,
    DEFAULT_LEGACY_RESUME_ENABLED,
    DEFAULT_SAMPLE_MU_CM_INV,
    DEFAULT_SAMPLE_THICKNESS_MODE,
    EXTERNAL_1D_FILE_PATTERN,
    MAX_BATCH_WORKERS,
    MONITOR_NORM_MODES,
)


class BatchTabMixin:
    def init_tab2_batch(self):
        self._create_workflow_dock(self.tab2, "t2", self.dry_run, self.run_batch)
        p = self._make_scrollable_frame(self.tab2)

        self.t2_files = []
        self.t2_groups = []  # list of AcquisitionGroup (or simple dicts for UI)
        self.t2_mu = _rt.tk.StringVar(
            value="" if DEFAULT_SAMPLE_MU_CM_INV is None else str(DEFAULT_SAMPLE_MU_CM_INV)
        )
        self.t2_mu_provenance = None
        self.t2_calc_mode = _rt.tk.StringVar(value=DEFAULT_SAMPLE_THICKNESS_MODE)
        # No implicit scientific thickness: dry-check requires an explicit
        # positive value or a future group-derived thickness plan.
        self.t2_fixed_thk = _rt.tk.DoubleVar(value=0.0)
        self.t2_ref_mode = _rt.tk.StringVar(value="fixed")
        self.t2_error_model = _rt.tk.StringVar(value="azimuthal")
        self.t2_apply_solid_angle = self.global_vars["apply_solid_angle"]
        self.t2_polarization_enabled = self.global_vars["polarization_enabled"]
        self.t2_polarization = self.global_vars["polarization_factor"]
        self.t2_output_root = _rt.tk.StringVar(value="")
        self.t2_mask_path = self.global_vars["mask_path"]
        self.t2_flat_path = self.global_vars["flat_path"]
        self.t2_resume_enabled = _rt.tk.BooleanVar(value=DEFAULT_LEGACY_RESUME_ENABLED)
        self.t2_overwrite = _rt.tk.BooleanVar(value=False)
        self.t2_workers = _rt.tk.IntVar(value=self.default_batch_workers())
        self.t2_strict_instrument = _rt.tk.BooleanVar(value=True)
        self.t2_instr_tol_pct = _rt.tk.DoubleVar(value=0.5)
        self.t2_alpha = _rt.tk.DoubleVar(value=1.0)
        self.t2_alpha_enabled = _rt.tk.BooleanVar(value=False)
        self.t2_fluo_enabled = _rt.tk.BooleanVar(value=False)
        self.t2_fluo_method = _rt.tk.StringVar(value="constant")
        self.t2_fluo_f0 = _rt.tk.StringVar(value="")
        self.t2_fluo_f0_uncertainty = _rt.tk.StringVar(value="")
        self.t2_fluo_beta = _rt.tk.DoubleVar(value=1.0)
        self.t2_fluo_beta_uncertainty = _rt.tk.StringVar(value="")
        self.t2_fluo_qmin = _rt.tk.StringVar(value="")
        self.t2_fluo_qmax = _rt.tk.StringVar(value="")
        self.t2_fluo_path = _rt.tk.StringVar()
        self.t2_fluo_status = _rt.tk.StringVar(value=self.tr("lbl_t3_fluo_status"))
        self.t2_output_format = _rt.tk.StringVar(value="tsv")
        self.t2_export_cal2d = _rt.tk.BooleanVar(value=False)
        self.t2_cal2d_dtype = _rt.tk.StringVar(value="float32")
        self.t2_cal2d_apply_flat = _rt.tk.BooleanVar(value=True)
        self.t2_bg_candidates = []
        self.t2_dark_candidates = []
        self.t2_bg_lib_info = _rt.tk.StringVar(value=self.tr("var_bg_lib").format(n=0))
        self.t2_dark_lib_info = _rt.tk.StringVar(value=self.tr("var_dark_lib").format(n=0))

        self.t2_mode_full = _rt.tk.BooleanVar(value=True)
        self.t2_mode_sector = _rt.tk.BooleanVar(value=False)
        self.t2_mode_chi = _rt.tk.BooleanVar(value=False)
        self.t2_sec_min = _rt.tk.DoubleVar(value=-20)
        self.t2_sec_max = _rt.tk.DoubleVar(value=20)
        self.t2_sector_ranges_text = _rt.tk.StringVar(value="")
        self.t2_sector_save_each = _rt.tk.BooleanVar(value=True)
        self.t2_sector_save_combined = _rt.tk.BooleanVar(value=False)
        self.t2_rad_qmin = _rt.tk.DoubleVar(value=0.5)
        self.t2_rad_qmax = _rt.tk.DoubleVar(value=2.5)

        # Guided 4-step live stepper
        f_guide = _rt.ttk.LabelFrame(p, text=self.tr("t2_guide_title"), style="Group.TLabelframe")
        self._register_i18n_widget(f_guide, "t2_guide_title")
        f_guide.pack(fill="x", padx=10, pady=(8, 4))
        t2_step_row = _rt.ttk.Frame(f_guide, style="Surface.TFrame")
        t2_step_row.pack(fill="x", pady=(0, 4))
        t2_badges = []
        for idx, step_key in enumerate(("t2_step1", "t2_step2", "t2_step3", "t2_step4")):
            if idx > 0:
                _rt.ttk.Label(t2_step_row, text="→", style="SurfaceHint.TLabel").pack(side="left", padx=4)
            badge = self._make_badge(t2_step_row, text=self.tr(step_key), variant="neutral")
            badge.pack(side="left")
            t2_badges.append(badge)
        self._step_badges["t2"] = tuple(t2_badges)
        guide = self.tr("t2_guide_text")
        lbl_guide = _rt.ttk.Label(f_guide, text=guide, justify="left", style="SurfaceHint.TLabel")
        self._register_i18n_widget(lbl_guide, "t2_guide_text")
        lbl_guide.pack(fill="x", padx=2, pady=(1, 0))
        self._wrap_label(lbl_guide)
        self.add_tooltip(lbl_guide, "tip_t2_guide")
        self._style_card_tree(f_guide)

        # --- Settings ---
        top_frame = _rt.ttk.Frame(p)
        top_frame.pack(fill="x", padx=10, pady=4)
        top_frame.columnconfigure(0, weight=1, uniform="t2_top")
        top_frame.columnconfigure(1, weight=1, uniform="t2_top")

        # 1. Global
        c1 = _rt.ttk.LabelFrame(top_frame, text=self.tr("lf_t2_global"), style="Group.TLabelframe")
        c1.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self._register_i18n_widget(c1, "lf_t2_global")
        self.add_hint(c1, "hint_t2_global", wraplength=300)
        c1_grid = _rt.ttk.Frame(c1)
        c1_grid.pack(fill="x", pady=(2, 0))
        c1_grid.columnconfigure(2, weight=1)

        # === Premium K-Factor Treatment ===
        lbl_k = _rt.ttk.Label(c1_grid, text=self.tr("lbl_t2_k_factor"), style="Bold.TLabel")
        lbl_k.grid(row=0, column=0, sticky="e", pady=3, padx=(0, 6))
        self._register_i18n_widget(lbl_k, "lbl_t2_k_factor")

        e_k = _rt.ttk.Entry(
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

        lbl_k_source = _rt.ttk.Label(
            c1_grid,
            text=self.tr("lbl_k_record_readonly"),
            style="Hint.TLabel",
            wraplength=220,
            justify="left",
        )
        lbl_k_source.grid(row=0, column=2, sticky="ew")
        self._register_i18n_widget(lbl_k_source, "lbl_k_record_readonly")

        lbl_bgf = _rt.ttk.Label(c1_grid, text=self.tr("lbl_t2_bg_file"))
        lbl_bgf.grid(row=1, column=0, sticky="e", pady=3, padx=(0, 6))
        self._register_i18n_widget(lbl_bgf, "lbl_t2_bg_file")
        self._t2_bg_display_var = _rt.tk.StringVar(value=self.tr("bg_not_selected"))
        lbl_bg = _rt.ttk.Label(
            c1_grid,
            textvariable=self._t2_bg_display_var,
            style="Hint.TLabel",
            wraplength=260,
            justify="left",
        )
        lbl_bg.grid(row=1, column=1, columnspan=2, pady=3, sticky="w")
        lbl_i0 = _rt.ttk.Label(c1_grid, text=self.tr("lbl_t2_i0_semantic"))
        lbl_i0.grid(row=2, column=0, sticky="e", pady=3, padx=(0, 6))
        self._register_i18n_widget(lbl_i0, "lbl_t2_i0_semantic")
        cb_norm_t2 = _rt.ttk.Combobox(
            c1_grid,
            textvariable=self.global_vars["monitor_mode"],
            width=11,
            state="readonly",
            values=MONITOR_NORM_MODES,
        )
        cb_norm_t2.grid(row=2, column=1, pady=3, sticky="w")
        lbl_norm_hint_t2 = _rt.ttk.Label(c1_grid, text="rate: exp·I0·T | integrated: I0·T", style="Hint.TLabel")
        lbl_norm_hint_t2.grid(row=2, column=2, sticky="w", padx=(6, 0))
        self.add_tooltip(e_k, "tip_t2_k_factor")
        self.add_tooltip(lbl_bg, "tip_t2_bg_label")
        self.add_tooltip(cb_norm_t2, "tip_t2_norm_mode")
        self.add_tooltip(lbl_norm_hint_t2, "tip_t2_norm_hint")
        self._style_card_tree(c1)

        # 2. Thickness
        c2 = _rt.ttk.LabelFrame(top_frame, text=self.tr("lf_t2_thickness"), style="Group.TLabelframe")
        c2.grid(row=0, column=1, sticky="nsew", padx=4, pady=4)
        self._register_i18n_widget(c2, "lf_t2_thickness")
        self.add_hint(c2, "hint_t2_thickness", wraplength=320)

        # Formal fixed thickness placed cleanly at top for primary clarity
        r2 = _rt.ttk.Frame(c2)
        r2.pack(fill="x", pady=(4, 6))
        rb_fix = _rt.ttk.Radiobutton(r2, text=self.tr("rb_t2_fix_thk"), variable=self.t2_calc_mode, value="fixed")
        rb_fix.pack(side="left")
        self._register_i18n_widget(rb_fix, "rb_t2_fix_thk")
        e_fix = _rt.ttk.Entry(r2, textvariable=self.t2_fixed_thk, width=8)
        e_fix.pack(side="left", padx=(6, 0))

        thk_sep = _rt.tk.Frame(c2, height=1, background=self._ui_colors["border"], highlightthickness=0)
        thk_sep.pack(fill="x", pady=(4, 6))
        self._themed_hairlines.append(thk_sep)

        r1 = _rt.ttk.Frame(c2)
        r1.pack(fill="x")
        rb_auto = _rt.ttk.Radiobutton(r1, text=self.tr("rb_t2_auto_thk"), variable=self.t2_calc_mode, value="auto")
        rb_auto.pack(anchor="w")
        rb_auto.configure(state="disabled")
        self._register_i18n_widget(rb_auto, "rb_t2_auto_thk")
        mu_row = _rt.ttk.Frame(r1)
        mu_row.pack(fill="x", pady=(4, 2))
        lbl_mu = _rt.ttk.Label(mu_row, text=self.tr("lbl_t2_mu"))
        lbl_mu.pack(side="left")
        self._register_i18n_widget(lbl_mu, "lbl_t2_mu")
        e_mu = _rt.ttk.Entry(mu_row, textvariable=self.t2_mu, width=14, state="readonly")
        e_mu.pack(side="left", padx=(4, 6))
        btn_est = _rt.ttk.Button(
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
        c3 = _rt.ttk.LabelFrame(top_frame, text=self.tr("lf_t2_integration"), style="Group.TLabelframe")
        c3.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=5, pady=4)
        self._register_i18n_widget(c3, "lf_t2_integration")
        self.add_hint(c3, "hint_t2_integration", wraplength=320)
        c3_grid = _rt.ttk.Frame(c3)
        c3_grid.pack(fill="x")

        cb_full = _rt.ttk.Checkbutton(c3_grid, text=self.tr("cb_t2_full_ring"), variable=self.t2_mode_full)
        cb_full.grid(row=0, column=0, sticky="w")
        self._register_i18n_widget(cb_full, "cb_t2_full_ring")
        f_sec = _rt.ttk.Frame(c3_grid)
        f_sec.grid(row=1, column=0, sticky="w")
        cb_sec = _rt.ttk.Checkbutton(f_sec, text=self.tr("cb_t2_sector"), variable=self.t2_mode_sector)
        cb_sec.pack(side="left")
        self._register_i18n_widget(cb_sec, "cb_t2_sector")
        _rt.ttk.Label(f_sec, text=" [").pack(side="left")
        e_sec_min = _rt.ttk.Entry(f_sec, textvariable=self.t2_sec_min, width=4)
        e_sec_min.pack(side="left")
        _rt.ttk.Label(f_sec, text=",").pack(side="left")
        e_sec_max = _rt.ttk.Entry(f_sec, textvariable=self.t2_sec_max, width=4)
        e_sec_max.pack(side="left")
        _rt.ttk.Label(f_sec, text="] deg").pack(side="left")
        btn_sec_preview = _rt.ttk.Button(f_sec, text=self.tr("btn_t2_iq_preview"), command=self.preview_iq_window_t2)
        btn_sec_preview.pack(side="left", padx=(4, 0))
        self._register_i18n_widget(btn_sec_preview, "btn_t2_iq_preview")

        f_sec_multi = _rt.ttk.Frame(c3_grid)
        f_sec_multi.grid(row=2, column=0, sticky="w")
        lbl_msec = _rt.ttk.Label(f_sec_multi, text=self.tr("lbl_t2_multi_sector"))
        lbl_msec.grid(row=0, column=0, sticky="w")
        self._register_i18n_widget(lbl_msec, "lbl_t2_multi_sector")
        e_sec_multi = _rt.ttk.Entry(f_sec_multi, textvariable=self.t2_sector_ranges_text, width=26)
        e_sec_multi.grid(row=0, column=1, sticky="w", padx=(2, 0))
        lbl_sec_ex = _rt.ttk.Label(f_sec_multi, text=self.tr("lbl_t2_sector_example"))
        lbl_sec_ex.grid(row=0, column=2, sticky="w", padx=(4, 0))
        self._register_i18n_widget(lbl_sec_ex, "lbl_t2_sector_example")
        cb_sec_each = _rt.ttk.Checkbutton(f_sec_multi, text=self.tr("cb_t2_sec_save_each"), variable=self.t2_sector_save_each)
        cb_sec_each.grid(row=1, column=1, sticky="w", pady=(2, 0))
        self._register_i18n_widget(cb_sec_each, "cb_t2_sec_save_each")
        cb_sec_sum = _rt.ttk.Checkbutton(f_sec_multi, text=self.tr("cb_t2_sec_save_sum"), variable=self.t2_sector_save_combined)
        cb_sec_sum.grid(row=1, column=2, sticky="w", padx=(4, 0), pady=(2, 0))
        self._register_i18n_widget(cb_sec_sum, "cb_t2_sec_save_sum")

        f_tex = _rt.ttk.Frame(c3_grid)
        f_tex.grid(row=3, column=0, sticky="w")
        cb_tex = _rt.ttk.Checkbutton(f_tex, text=self.tr("cb_t2_texture"), variable=self.t2_mode_chi)
        cb_tex.pack(side="left")
        self._register_i18n_widget(cb_tex, "cb_t2_texture")
        _rt.ttk.Label(f_tex, text=" Q[").pack(side="left")
        e_qmin = _rt.ttk.Entry(f_tex, textvariable=self.t2_rad_qmin, width=4)
        e_qmin.pack(side="left")
        _rt.ttk.Label(f_tex, text=",").pack(side="left")
        e_qmax = _rt.ttk.Entry(f_tex, textvariable=self.t2_rad_qmax, width=4)
        e_qmax.pack(side="left")
        _rt.ttk.Label(f_tex, text="] A⁻¹").pack(side="left")
        btn_chi_preview = _rt.ttk.Button(f_tex, text=self.tr("btn_t2_chi_preview"), command=self.preview_ichi_window_t2)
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
        adv_frame = _rt.ttk.Frame(p)
        adv_frame.pack(fill="x", padx=10, pady=(2, 4))
        adv_frame.columnconfigure(0, weight=1)

        c4 = _rt.ttk.LabelFrame(adv_frame, text=self.tr("lf_t2_correction"), style="Group.TLabelframe")
        c4.grid(row=0, column=0, sticky="ew", padx=5, pady=4)
        self._register_i18n_widget(c4, "lf_t2_correction")
        self.add_hint(c4, "hint_t2_correction", wraplength=480)

        c4_row1 = _rt.ttk.Frame(c4)
        c4_row1.pack(fill="x", pady=2)
        cb_solid = _rt.ttk.Checkbutton(c4_row1, text=self.tr("cb_t2_solid_angle"), variable=self.t2_apply_solid_angle)
        cb_solid.pack(side="left")
        self._register_i18n_widget(cb_solid, "cb_t2_solid_angle")
        lbl_err = _rt.ttk.Label(c4_row1, text=self.tr("lbl_t2_error_model"))
        lbl_err.pack(side="left", padx=(8, 2))
        self._register_i18n_widget(lbl_err, "lbl_t2_error_model")
        cb_err = _rt.ttk.Combobox(c4_row1, textvariable=self.t2_error_model, width=10, state="readonly")
        cb_err["values"] = ("azimuthal", "poisson", "none")
        cb_err.pack(side="left")
        cb_pol = _rt.ttk.Checkbutton(c4_row1, text="Polarization", variable=self.t2_polarization_enabled)
        cb_pol.pack(side="left", padx=(8, 2))
        _rt.ttk.Label(c4_row1, text="factor:").pack(side="left", padx=(2, 2))
        e_pol = _rt.ttk.Entry(c4_row1, textvariable=self.t2_polarization, width=6)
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

        c5 = _rt.ttk.LabelFrame(adv_frame, text=self.tr("lf_t2_execution"), style="Group.TLabelframe")
        c5.grid(row=1, column=0, sticky="ew", padx=5, pady=4)
        self._register_i18n_widget(c5, "lf_t2_execution")
        self.add_hint(c5, "hint_t2_execution", wraplength=480)

        row_ref = _rt.ttk.Frame(c5)
        row_ref.pack(fill="x")
        rb_ref_fixed = _rt.ttk.Radiobutton(row_ref, text=self.tr("rb_t2_ref_fixed"), variable=self.t2_ref_mode, value="fixed")
        rb_ref_fixed.pack(side="left")
        self._register_i18n_widget(rb_ref_fixed, "rb_t2_ref_fixed")
        rb_ref_auto = _rt.ttk.Radiobutton(row_ref, text=self.tr("rb_t2_ref_auto"), variable=self.t2_ref_mode, value="auto")
        rb_ref_auto.pack(side="left", padx=(8, 0))
        self._register_i18n_widget(rb_ref_auto, "rb_t2_ref_auto")

        row_lib = _rt.ttk.Frame(c5)
        row_lib.pack(fill="x", pady=2)
        btn_bg_lib = _rt.ttk.Button(row_lib, text=self.tr("btn_t2_bg_lib"), command=self.add_bg_library_files)
        btn_bg_lib.pack(side="left")
        self._register_i18n_widget(btn_bg_lib, "btn_t2_bg_lib")
        btn_dark_lib = _rt.ttk.Button(row_lib, text=self.tr("btn_t2_dark_lib"), command=self.add_dark_library_files)
        btn_dark_lib.pack(side="left", padx=(5, 0))
        self._register_i18n_widget(btn_dark_lib, "btn_t2_dark_lib")
        btn_bg_lib_folder = _rt.ttk.Button(
            row_lib,
            text=self.tr("btn_t2_bg_lib_folder"),
            command=self.add_bg_library_folder_recursive,
        )
        btn_bg_lib_folder.pack(side="left", padx=(5, 0))
        self._register_i18n_widget(btn_bg_lib_folder, "btn_t2_bg_lib_folder")
        btn_dark_lib_folder = _rt.ttk.Button(
            row_lib,
            text=self.tr("btn_t2_dark_lib_folder"),
            command=self.add_dark_library_folder_recursive,
        )
        btn_dark_lib_folder.pack(side="left", padx=(5, 0))
        self._register_i18n_widget(btn_dark_lib_folder, "btn_t2_dark_lib_folder")
        btn_clear_lib = _rt.ttk.Button(
            row_lib,
            text=self.tr("btn_t2_clear_lib"),
            command=self.clear_reference_libraries,
            style="Danger.TButton",
        )
        btn_clear_lib.pack(side="left", padx=(5, 0))
        self._register_i18n_widget(btn_clear_lib, "btn_t2_clear_lib")

        row_lib_info = _rt.ttk.Frame(c5)
        row_lib_info.pack(fill="x")
        _rt.ttk.Label(row_lib_info, textvariable=self.t2_bg_lib_info, style="Hint.TLabel").pack(side="left")
        _rt.ttk.Label(row_lib_info, textvariable=self.t2_dark_lib_info, style="Hint.TLabel").pack(side="left", padx=(10, 0))

        row_exec = _rt.ttk.Frame(c5)
        row_exec.pack(fill="x", pady=2)
        lbl_wk = _rt.ttk.Label(row_exec, text=self.tr("lbl_t2_workers"))
        lbl_wk.pack(side="left")
        self._register_i18n_widget(lbl_wk, "lbl_t2_workers")
        e_workers = _rt.ttk.Entry(row_exec, textvariable=self.t2_workers, width=4)
        e_workers.pack(side="left")
        cb_resume = _rt.ttk.Checkbutton(row_exec, text=self.tr("cb_t2_resume"), variable=self.t2_resume_enabled)
        cb_resume.pack(side="left", padx=(8, 0))
        cb_resume.configure(state="disabled")
        self._register_i18n_widget(cb_resume, "cb_t2_resume")
        cb_overwrite = _rt.ttk.Checkbutton(row_exec, text=self.tr("cb_t2_overwrite"), variable=self.t2_overwrite)
        cb_overwrite.pack(side="left", padx=(8, 0))
        self._register_i18n_widget(cb_overwrite, "cb_t2_overwrite")

        row_strict = _rt.ttk.Frame(c5)
        row_strict.pack(fill="x")
        cb_strict = _rt.ttk.Checkbutton(row_strict, text=self.tr("cb_t2_strict"), variable=self.t2_strict_instrument)
        cb_strict.pack(side="left")
        self._register_i18n_widget(cb_strict, "cb_t2_strict")
        lbl_tol = _rt.ttk.Label(row_strict, text=self.tr("lbl_t2_tolerance"))
        lbl_tol.pack(side="left", padx=(8, 2))
        self._register_i18n_widget(lbl_tol, "lbl_t2_tolerance")
        e_tol = _rt.ttk.Entry(row_strict, textvariable=self.t2_instr_tol_pct, width=5)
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
        row_alpha_fmt = _rt.ttk.Frame(c5)
        row_alpha_fmt.pack(fill="x", pady=(4, 0))
        cb_alpha = _rt.ttk.Checkbutton(row_alpha_fmt, text=self.tr("cb_t2_buffer_enable"), variable=self.t2_alpha_enabled)
        cb_alpha.pack(side="left")
        self._register_i18n_widget(cb_alpha, "cb_t2_buffer_enable")
        lbl_a2 = _rt.ttk.Label(row_alpha_fmt, text=self.tr("lbl_t2_alpha"))
        lbl_a2.pack(side="left", padx=(8, 2))
        self._register_i18n_widget(lbl_a2, "lbl_t2_alpha")
        _rt.ttk.Entry(row_alpha_fmt, textvariable=self.t2_alpha, width=6).pack(side="left")

        fluo2 = _rt.ttk.LabelFrame(c5, text=self.tr("lf_t2_fluo"), style="Group.TLabelframe")
        fluo2.pack(fill="x", pady=(4, 0))
        self._register_i18n_widget(fluo2, "lf_t2_fluo")
        cb_fluo2 = _rt.ttk.Checkbutton(
            fluo2, text=self.tr("cb_t2_fluo_enable"), variable=self.t2_fluo_enabled
        )
        cb_fluo2.pack(anchor="w")
        self._register_i18n_widget(cb_fluo2, "cb_t2_fluo_enable")
        row_fluo2_m = _rt.ttk.Frame(fluo2)
        row_fluo2_m.pack(fill="x")
        lbl_fluo2_m = _rt.ttk.Label(row_fluo2_m, text=self.tr("lbl_t2_fluo_method"))
        lbl_fluo2_m.pack(side="left", padx=(3, 2))
        self._register_i18n_widget(lbl_fluo2_m, "lbl_t2_fluo_method")
        cb_fluo2_method = _rt.ttk.Combobox(
            row_fluo2_m,
            textvariable=self.t2_fluo_method,
            values=["constant", "high_q_mean", "high_q_median", "measured"],
            width=16,
            state="readonly",
        )
        cb_fluo2_method.pack(side="left", padx=(0, 6))
        lbl_fluo2_f0 = _rt.ttk.Label(row_fluo2_m, text=self.tr("lbl_t2_fluo_f0"))
        lbl_fluo2_f0.pack(side="left", padx=(2, 2))
        self._register_i18n_widget(lbl_fluo2_f0, "lbl_t2_fluo_f0")
        e_fluo2_f0 = _rt.ttk.Entry(row_fluo2_m, textvariable=self.t2_fluo_f0, width=8)
        e_fluo2_f0.pack(side="left", padx=(0, 5))
        lbl_fluo2_f0u = _rt.ttk.Label(
            row_fluo2_m, text=self.tr("lbl_t2_fluo_f0_uncertainty")
        )
        lbl_fluo2_f0u.pack(side="left", padx=(2, 2))
        self._register_i18n_widget(lbl_fluo2_f0u, "lbl_t2_fluo_f0_uncertainty")
        e_fluo2_f0u = _rt.ttk.Entry(
            row_fluo2_m, textvariable=self.t2_fluo_f0_uncertainty, width=8
        )
        e_fluo2_f0u.pack(side="left", padx=(0, 3))

        row_fluo2_b = _rt.ttk.Frame(fluo2)
        row_fluo2_b.pack(fill="x")
        lbl_fluo2_b = _rt.ttk.Label(row_fluo2_b, text=self.tr("lbl_t2_fluo_beta"))
        lbl_fluo2_b.pack(side="left", padx=(3, 2))
        self._register_i18n_widget(lbl_fluo2_b, "lbl_t2_fluo_beta")
        e_fluo2_b = _rt.ttk.Entry(row_fluo2_b, textvariable=self.t2_fluo_beta, width=8)
        e_fluo2_b.pack(side="left", padx=(0, 8))
        lbl_fluo2_bu = _rt.ttk.Label(
            row_fluo2_b, text=self.tr("lbl_t2_fluo_beta_uncertainty")
        )
        lbl_fluo2_bu.pack(side="left", padx=(2, 2))
        self._register_i18n_widget(lbl_fluo2_bu, "lbl_t2_fluo_beta_uncertainty")
        e_fluo2_bu = _rt.ttk.Entry(
            row_fluo2_b, textvariable=self.t2_fluo_beta_uncertainty, width=8
        )
        e_fluo2_bu.pack(side="left", padx=(0, 3))

        row_fluo2_w = _rt.ttk.Frame(fluo2)
        row_fluo2_w.pack(fill="x")
        lbl_fluo2_qmin = _rt.ttk.Label(row_fluo2_w, text=self.tr("lbl_t2_fluo_qmin"))
        lbl_fluo2_qmin.pack(side="left", padx=(3, 2))
        self._register_i18n_widget(lbl_fluo2_qmin, "lbl_t2_fluo_qmin")
        e_fluo2_qmin = _rt.ttk.Entry(row_fluo2_w, textvariable=self.t2_fluo_qmin, width=8)
        e_fluo2_qmin.pack(side="left", padx=(0, 8))
        lbl_fluo2_qmax = _rt.ttk.Label(row_fluo2_w, text=self.tr("lbl_t2_fluo_qmax"))
        lbl_fluo2_qmax.pack(side="left", padx=(2, 2))
        self._register_i18n_widget(lbl_fluo2_qmax, "lbl_t2_fluo_qmax")
        e_fluo2_qmax = _rt.ttk.Entry(row_fluo2_w, textvariable=self.t2_fluo_qmax, width=8)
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
        _rt.ttk.Label(fluo2, textvariable=self.t2_fluo_status, style="Hint.TLabel").pack(anchor="w")

        row_fmt2 = _rt.ttk.Frame(c5)
        row_fmt2.pack(fill="x", pady=(2, 0))
        lbl_ofmt2 = _rt.ttk.Label(row_fmt2, text=self.tr("lbl_output_format"))
        lbl_ofmt2.pack(side="left")
        self._register_i18n_widget(lbl_ofmt2, "lbl_output_format")
        self.t2_fmt_combo = _rt.ttk.Combobox(
            row_fmt2,
            width=18,
            state="readonly",
        )
        self.t2_fmt_combo.pack(side="left", padx=5)
        self._configure_output_format_combo(self.t2_fmt_combo, self.t2_output_format)
        self.add_tooltip(self.t2_fmt_combo, "tip_output_format")

        row_cal2d = _rt.ttk.Frame(c5)
        row_cal2d.pack(fill="x", pady=(2, 0))
        cb_cal2d = _rt.ttk.Checkbutton(
            row_cal2d,
            text=self.tr("cb_t2_export_cal2d"),
            variable=self.t2_export_cal2d,
        )
        cb_cal2d.pack(side="left")
        self._register_i18n_widget(cb_cal2d, "cb_t2_export_cal2d")
        lbl_cal2d_dtype = _rt.ttk.Label(row_cal2d, text=self.tr("lbl_t2_cal2d_dtype"))
        lbl_cal2d_dtype.pack(side="left", padx=(8, 2))
        self._register_i18n_widget(lbl_cal2d_dtype, "lbl_t2_cal2d_dtype")
        cb_cal2d_dtype = _rt.ttk.Combobox(
            row_cal2d,
            textvariable=self.t2_cal2d_dtype,
            values=["float32", "float64"],
            width=8,
            state="readonly",
        )
        cb_cal2d_dtype.current(0)
        cb_cal2d_dtype.pack(side="left")
        cb_cal2d_flat = _rt.ttk.Checkbutton(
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
        mid_frame = _rt.ttk.LabelFrame(p, text=self.tr("t2_mid_title"), style="Group.TLabelframe")
        self._register_i18n_widget(mid_frame, "t2_mid_title")
        mid_frame.pack(fill="both", expand=True, padx=10, pady=4)
        self.add_hint(mid_frame, "hint_t2_queue")

        tb = _rt.ttk.Frame(mid_frame)
        tb.pack(fill="x", pady=(2, 4))
        btn_add = _rt.ttk.Button(tb, text=self.tr("t2_add_btn"), command=self.add_batch_files, style="Secondary.TButton")
        self._register_i18n_widget(btn_add, "t2_add_btn")
        btn_add.pack(side="left")
        btn_add_folder = _rt.ttk.Button(tb, text=self.tr("t2_add_folder_btn"), command=self.add_batch_folder_recursive, style="Secondary.TButton")
        self._register_i18n_widget(btn_add_folder, "t2_add_folder_btn")
        btn_add_folder.pack(side="left", padx=(6, 0))
        btn_group = _rt.ttk.Button(tb, text=self.tr("t2_group_btn"), command=self.detect_batch_groups, style="Secondary.TButton")
        self._register_i18n_widget(btn_group, "t2_group_btn")
        btn_group.pack(side="left", padx=(6, 0))
        self.add_tooltip(btn_group, "tip_t2_group")
        btn_clear = _rt.ttk.Button(
            tb,
            text=self.tr("t2_clear_btn"),
            command=self.clear_batch_files,
            style="Danger.TButton",
        )
        self._register_i18n_widget(btn_clear, "t2_clear_btn")
        btn_clear.pack(side="left", padx=(6, 0))

        btn_check = _rt.ttk.Button(tb, text=self.tr("t2_check_btn"), command=self.dry_run, style="Accent.TButton")
        self._register_i18n_widget(btn_check, "t2_check_btn")
        btn_check.pack(side="right", padx=(6, 0))
        self.add_tooltip(btn_add, "tip_t2_add")
        self.add_tooltip(btn_add_folder, "tip_t2_add_folder")
        self.add_tooltip(btn_clear, "tip_t2_clear")
        self.add_tooltip(btn_check, "tip_t2_check")

        self.t2_queue_info = _rt.tk.StringVar(value=self._fmt_queue_info(0, 0))
        lbl_queue = _rt.ttk.Label(mid_frame, textvariable=self.t2_queue_info, style="SurfaceHint.TLabel")
        lbl_queue.pack(anchor="w", padx=4, pady=(2, 0))

        self.lb_batch = self._make_queue_listbox(mid_frame, height=4)
        self.add_tooltip(self.lb_batch, "tip_t2_listbox")
        self._style_card_tree(mid_frame)
        mid_frame.pack_configure(before=top_frame)

        # --- Action ---
        bot_frame = _rt.ttk.LabelFrame(p, text=self.tr("lbl_t2_outdir"), style="Group.TLabelframe")
        self._register_i18n_widget(bot_frame, "lbl_t2_outdir")
        bot_frame.pack(fill="x", padx=10, pady=(4, 10))
        btn_run = self.t2_run_button
        row_out_dir = self.add_dir_row(bot_frame, "lbl_t2_outdir", self.t2_output_root, compact=True)
        self.add_tooltip(btn_run, "tip_t2_run")
        self.add_tooltip(self.prog_bar, "tip_t2_progress")
        self.add_tooltip(row_out_dir["entry"], "tip_t2_outdir")

        self.t2_out_hint_var = _rt.tk.StringVar(value=f"{self.tr('out_auto_prefix')}: processed_robust_1d_full")
        lbl_out = _rt.ttk.Label(bot_frame, textvariable=self.t2_out_hint_var, style="SurfaceHint.TLabel")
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
                key = str(_rt.Path(text).expanduser().resolve()).casefold()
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
                    listbox.delete(0, _rt.tk.END)
                    for value in normalized:
                        listbox.insert(_rt.tk.END, _rt.Path(value).name)
                except Exception:
                    pass
            self.refresh_queue_status()
            self._invalidate_workbench_preflight("t2")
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
        loaded_sample = _rt._workbench_load_detector_image(sample_path, dtype=None)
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
        fs = _rt.filedialog.askopenfilenames(filetypes=[("Image", "*.tif *.tiff *.edf *.cbf")])
        initial_count = len(self.t2_bg_candidates)
        for f in fs:
            if f not in self.t2_bg_candidates:
                self.t2_bg_candidates.append(f)
        self.t2_bg_lib_info.set(self.tr("var_bg_lib").format(n=len(self.t2_bg_candidates)))
        if len(self.t2_bg_candidates) != initial_count:
            self._invalidate_workbench_preflight("t2")

    def add_dark_library_files(self):
        fs = _rt.filedialog.askopenfilenames(filetypes=[("Image", "*.tif *.tiff *.edf *.cbf")])
        initial_count = len(self.t2_dark_candidates)
        for f in fs:
            if f not in self.t2_dark_candidates:
                self.t2_dark_candidates.append(f)
        self.t2_dark_lib_info.set(self.tr("var_dark_lib").format(n=len(self.t2_dark_candidates)))
        if len(self.t2_dark_candidates) != initial_count:
            self._invalidate_workbench_preflight("t2")

    def _collect_image_files_recursive(self, root_dir):
        root = _rt.Path(root_dir)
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
        directory = _rt.filedialog.askdirectory()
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
        directory = _rt.filedialog.askdirectory()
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

    def add_batch_files(self):
        fs = _rt.filedialog.askopenfilenames(filetypes=[("Image", "*.tif *.tiff *.edf *.cbf")])
        for f in fs:
            if f not in self.t2_files:
                self.t2_files.append(f)
                self.lb_batch.insert(_rt.tk.END, _rt.Path(f).name)
        self.refresh_queue_status()

    def add_batch_folder_recursive(self):
        directory = _rt.filedialog.askdirectory()
        if not directory:
            return
        added = 0
        for f in self._collect_image_files_recursive(directory):
            if f not in self.t2_files:
                self.t2_files.append(f)
                self.lb_batch.insert(_rt.tk.END, _rt.Path(f).name)
                added += 1
        self.log(f"[队列] 递归添加 {added} 个样品候选文件。")
        self.refresh_queue_status()

    def clear_batch_files(self):
        if self.t2_files and not self.confirm_action("confirm_clear_t2_queue"):
            return
        self.t2_files = []
        self.lb_batch.delete(0, _rt.tk.END)
        self.t2_groups = []
        self.refresh_queue_status()

    def detect_batch_groups(self):
        """Detect same-机时 groups using the new core session_grouper (or simple mtime fallback)."""
        if not self.t2_files:
            self.log("[机时分组] 队列为空，无需分组。")
            return

        files = list(self.t2_files)

        groups = []
        if _rt._core_cluster_by_acquisition_time is not None:
            try:
                # Pass a small adapter that uses our existing parse_header + mtime
                def _ts_extractor(p):
                    try:
                        _, _, _, ts = self.parse_header(p, return_timestamp=True)
                        return ts
                    except Exception:
                        return None

                raw_groups = _rt._core_cluster_by_acquisition_time(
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

    @staticmethod
    def default_batch_workers():
        """Compute an auto-sized default worker count for the Tab 2 GUI batch runner."""
        try:
            policy = _rt.resolve_compute_policy("auto")
            workers = _rt.resolve_workers(
                "auto",
                None,
                gpu_active=policy.gpu_active,
                max_workers=MAX_BATCH_WORKERS,
            )
            return max(1, min(int(workers), MAX_BATCH_WORKERS))
        except Exception:
            return 1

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
        fixed_dark_data = _rt._workbench_load_detector_pixels(dark_text)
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
        except (OSError, RuntimeError, TypeError, ValueError, _rt.tk.TclError) as exc:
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
        except (OSError, RuntimeError, TypeError, ValueError, _rt.tk.TclError) as exc:
            formal_config_errors.append(f"Fluorescence configuration invalid: {exc}")
            warnings.append(f"Fluorescence configuration invalid: {exc}")
        alpha_enabled_var = getattr(self, "t2_alpha_enabled", None)
        if alpha_enabled_var is not None and bool(alpha_enabled_var.get()):
            try:
                alpha_val = float(self.t2_alpha.get())
                if not np.isfinite(alpha_val) or alpha_val <= 0:
                    raise ValueError("Background scaling factor alpha must be finite and > 0.")
            except (TypeError, ValueError, _rt.tk.TclError) as exc:
                alpha_err = f"Background scaling factor alpha invalid: {exc}"
                formal_config_errors.append(alpha_err)
                warnings.append(alpha_err)
        worker_gate_error = None
        workers_display = "?"
        try:
            workers_val = self.t2_workers.get()
            workers_display = str(workers_val)
            self.validate_batch_workers(workers_val)
        except (TypeError, ValueError, _rt.tk.TclError) as exc:
            worker_gate_error = str(exc)
            warnings.append(worker_gate_error)
        try:
            thickness_config = self.resolve_sample_thickness_config(
                mode=mode,
                mu_value=self.t2_mu.get(),
                fixed_thickness_mm=self.t2_fixed_thk.get(),
            )
            thickness_config_error = ""
        except (TypeError, ValueError, _rt.tk.TclError) as exc:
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
            except (OSError, RuntimeError, TypeError, ValueError, _rt.tk.TclError) as exc:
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
            except (TypeError, ValueError, _rt.tk.TclError) as exc:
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
            except (TypeError, ValueError, _rt.tk.TclError):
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
            except (TypeError, ValueError, _rt.tk.TclError) as exc:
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
                    loaded = _rt._workbench_load_detector_image(fp, dtype=None)
                    smeta = {
                        "exp": e if (e is not None and np.isfinite(e)) else None,
                        "mon": m if m is not None else None,
                        "trans": t if t is not None else None,
                        "mtime": _rt.Path(fp).stat().st_mtime if _rt.Path(fp).exists() else None,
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
                    bg_match = _rt.Path(bg_ref["path"]).name if bg_ref else self.tr("status_no_match")
                    dark_match = _rt.Path(dk_ref["path"]).name if dk_ref else self.tr("status_no_match")
                    if bg_ref is None or dk_ref is None:
                        risky_files += 1
                except Exception:
                    bg_match = self.tr("status_match_fail")
                    dark_match = self.tr("status_match_fail")
                    risky_files += 1

            if stat != self.tr("status_ok"):
                failed_files += 1

            rows.append({
                "File": _rt.Path(fp).name,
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

        top = _rt.tk.Toplevel(self.root)
        top.title(self.tr("title_t2_dryrun"))
        dryrun_font = self._get_ui_font(9)
        txt = _rt.tk.Text(top, font=dryrun_font)
        txt.pack(fill="both", expand=True)
        self._register_native_widget(txt)
        preflight_text = self._preflight_label_text(gate)
        start = txt.index(_rt.tk.END)
        txt.insert(_rt.tk.END, preflight_text + "\n")
        level_tag = f"preflight_{gate.level}"
        if level_tag in ("preflight_READY", "preflight_CAUTION", "preflight_BLOCKED"):
            txt.tag_add(level_tag, start, txt.index(_rt.tk.END))
        txt.insert(_rt.tk.END, f"{self.tr('pre_i0_norm')} {monitor_mode} (norm={self.monitor_norm_formula(monitor_mode)})\n")
        txt.insert(_rt.tk.END, f"{self.tr('pre_integ_mode')} {','.join(selected_modes) if selected_modes else self.tr('pre_integ_none')}\n")
        if "1d_sector" in selected_modes:
            txt.insert(
                _rt.tk.END,
                f"{self.tr('pre_sector_output')} each={'ON' if self.t2_sector_save_each.get() else 'OFF'}, "
                f"sum={'ON' if self.t2_sector_save_combined.get() else 'OFF'}\n",
            )
            if sector_specs:
                sec_short = "; ".join([f"{s['index']}:{s['label']}" for s in sector_specs[:8]])
                if len(sector_specs) > 8:
                    sec_short += "; ..."
                txt.insert(_rt.tk.END, f"{self.tr('pre_sector_list')} {sec_short}\n")
        txt.insert(_rt.tk.END, f"{self.tr('pre_ref_mode')} {self.t2_ref_mode.get()}\n")
        txt.insert(_rt.tk.END, f"{self.tr('pre_error_model')} {self.t2_error_model.get()}\n")
        txt.insert(_rt.tk.END, f"{self.tr('pre_workers')} {workers_display}\n")
        txt.insert(_rt.tk.END, "-"*80 + "\n")
        if warnings:
            txt.insert(_rt.tk.END, f"{self.tr('pre_warning_header')}\n")
            for w in warnings:
                txt.insert(_rt.tk.END, f"- {w}\n")
            if inst_issues:
                for issue in inst_issues[:20]:
                    txt.insert(_rt.tk.END, f"  * {issue}\n")
                if len(inst_issues) > 20:
                    txt.insert(_rt.tk.END, "  * ...\n")
        else:
            txt.insert(_rt.tk.END, f"{self.tr('pre_pass_t2')}\n")
        txt.insert(_rt.tk.END, "-"*80 + "\n")
        txt.insert(_rt.tk.END, pd.DataFrame(rows).to_string(index=False))

    def process_sample_task(self, idx, fpath, out_stem, context):
        logs = []
        mode_stats = {m: {"ok": 0, "fail": 0, "skip": 0} for m in context["selected_modes"]}

        def log_line(msg):
            logs.append(msg)

        def load_data(path):
            if context["parallel"]:
                return _rt._workbench_load_detector_pixels(path)
            with context["cache_lock"]:
                if path in context["image_cache"]:
                    return context["image_cache"][path]
            d = _rt._workbench_load_detector_pixels(path)
            with context["cache_lock"]:
                context["image_cache"][path] = d
            return d

        fname = _rt.Path(fpath).name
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
            if (not context.get("export_cal2d")) and expected_targets and _rt.should_skip_all_existing(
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
                        "FileMTime": datetime.datetime.fromtimestamp(_rt.Path(fpath).stat().st_mtime).isoformat(timespec="seconds") if _rt.Path(fpath).exists() else "",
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
                    return {
                        "row": row,
                        "logs": logs,
                        "mode_stats": mode_stats,
                        "compute": {
                            "backend": "skipped",
                            "gpu_device": None,
                            "fallback_reason": None,
                        },
                    }

            compute_policy = context.get("compute_policy")
            use_shared_ai = (not context["parallel"]) or bool(context.get("share_ai_on_gpu"))
            ai = (
                context["ai_shared"]
                if use_shared_ai
                else _rt.pyFAI.load(context["poni_path"])
            )
            ai_lock = context.get("ai_lock") if (use_shared_ai and context["parallel"]) else None
            exec_backends = []
            exec_gpu_devices = []
            exec_fallbacks = []
            loaded_sample = _rt._workbench_load_detector_image(fpath)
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
                "mtime": _rt.Path(fpath).stat().st_mtime if _rt.Path(fpath).exists() else None,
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
                if _rt.validate_blank_transmission is None or _rt.normalize_detector_frame is None:
                    raise RuntimeError("shared detector reduction support is unavailable")
                _rt.validate_blank_transmission(bg_ref.get("trans"))
                bg_frame = _rt.normalize_detector_frame(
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

            if _rt.normalize_detector_frame is None:
                raise RuntimeError("shared detector reduction support is unavailable")
            sample_frame = _rt.normalize_detector_frame(
                d_s,
                d_dark,
                image_exposure_s=exp,
                dark_exposure_s=dark_exposure_s,
                monitor=mon,
                transmission=trans,
                monitor_mode=monitor_mode,
                policy=compute_policy,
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
                    _rt.Calibrated2DExportConfig is None
                    or _rt.build_absolute_detector_image is None
                    or _rt.make_sample_id is None
                    or _rt.write_calibrated2d_package is None
                ):
                    raise RuntimeError("calibrated 2D 导出模块不可用。")
                try:
                    cal2d_sample_id = _rt.make_sample_id(out_stem, fpath)
                    cal2d_root = _rt.Path(context["cal2d_root"])
                    if run_policy.mode == "always-run":
                        cal2d_sample_id = _rt._allocate_calibrated2d_rerun_id(
                            cal2d_root, cal2d_sample_id
                        )
                    cal2d_paths = _rt._calibrated2d_package_paths(cal2d_root, cal2d_sample_id)
                    cal2d_target = cal2d_paths["image"]
                    flat_for_export = (
                        flat_arr if context.get("cal2d_apply_flat") else None
                    )
                    cal2d_img = _rt.build_absolute_detector_image(
                        img_net,
                        k_factor=context["k_factor"],
                        thickness_cm=thk_cm,
                        flat=flat_for_export,
                        apply_flat=(
                            bool(context.get("cal2d_apply_flat"))
                            and flat_arr is not None
                        ),
                        policy=compute_policy,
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
                            "pyFAI_version": getattr(_rt.pyFAI, "__version__", "unknown"),
                            "fabio_version": getattr(_rt.fabio, "__version__", "unknown"),
                        },
                        "source": {
                            "file_mtime": (
                                datetime.datetime.fromtimestamp(
                                    _rt.Path(fpath).stat().st_mtime
                                ).isoformat(timespec="seconds")
                                if _rt.Path(fpath).exists()
                                else ""
                            ),
                            "output_stem": out_stem,
                            "cal2d_dtype": context.get("cal2d_dtype", "float32"),
                        },
                    }
                    cal2d_has_existing = any(path.exists() for path in cal2d_paths.values())
                    if run_policy.should_skip_existing(cal2d_has_existing):
                        cal2d_paths = _rt._validate_existing_calibrated2d_package(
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
                        result_cal2d = _rt.write_calibrated2d_package(
                            _rt.Calibrated2DExportConfig(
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
                        if ai_lock is not None:
                            with ai_lock:
                                res, resolved_1d = _rt.integrate1d_with_policy(
                                    ai,
                                    img_net,
                                    1000,
                                    requested_method=None,
                                    compute="auto",
                                    policy=compute_policy,
                                    unit="q_A^-1",
                                    **integ_kwargs_common,
                                )
                        else:
                            res, resolved_1d = _rt.integrate1d_with_policy(
                                ai,
                                img_net,
                                1000,
                                requested_method=None,
                                compute="auto",
                                policy=compute_policy,
                                unit="q_A^-1",
                                **integ_kwargs_common,
                            )
                        exec_backends.append(resolved_1d.backend if resolved_1d.gpu_active else "cpu")
                        if resolved_1d.gpu_active and resolved_1d.device_name:
                            exec_gpu_devices.append(resolved_1d.device_name)
                        if resolved_1d.fallback_reason:
                            exec_fallbacks.append(resolved_1d.fallback_reason)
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
                                if ai_lock is not None:
                                    with ai_lock:
                                        (
                                            res,
                                            sec_min_n,
                                            sec_max_n,
                                            sec_wrap,
                                            sec_resolutions,
                                        ) = self.integrate1d_sector(
                                            ai,
                                            img_net,
                                            1000,
                                            spec["sec_min"],
                                            spec["sec_max"],
                                            compute="auto",
                                            policy=compute_policy,
                                            return_resolution=True,
                                            **integ_kwargs_common,
                                        )
                                else:
                                    (
                                        res,
                                        sec_min_n,
                                        sec_max_n,
                                        sec_wrap,
                                        sec_resolutions,
                                    ) = self.integrate1d_sector(
                                        ai,
                                        img_net,
                                        1000,
                                        spec["sec_min"],
                                        spec["sec_max"],
                                        compute="auto",
                                        policy=compute_policy,
                                        return_resolution=True,
                                        **integ_kwargs_common,
                                    )
                                for sec_res in sec_resolutions:
                                    exec_backends.append(
                                        sec_res.backend if sec_res.gpu_active else "cpu"
                                    )
                                    if sec_res.gpu_active and sec_res.device_name:
                                        exec_gpu_devices.append(sec_res.device_name)
                                    if sec_res.fallback_reason:
                                        exec_fallbacks.append(sec_res.fallback_reason)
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
            "FileMTime": datetime.datetime.fromtimestamp(_rt.Path(fpath).stat().st_mtime).isoformat(timespec="seconds") if _rt.Path(fpath).exists() else "",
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
        gpu_used = [b for b in exec_backends if b in {"opencl", "cupy", "torch"}]
        if status == "已跳过":
            item_compute_backend = "skipped"
            item_gpu_dev = None
        elif gpu_used:
            item_compute_backend = gpu_used[0]
            item_gpu_dev = exec_gpu_devices[0] if exec_gpu_devices else None
        elif exec_backends or status in {"成功", "部分成功"}:
            item_compute_backend = "cpu"
            item_gpu_dev = None
        else:
            item_compute_backend = None
            item_gpu_dev = None
        return {
            "row": row,
            "logs": logs,
            "mode_stats": mode_stats,
            "compute": {
                "backend": item_compute_backend,
                "gpu_device": item_gpu_dev,
                "fallback_reason": "; ".join(dict.fromkeys(exec_fallbacks)) or None,
            },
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
            if export_cal2d and _rt.write_calibrated2d_package is None:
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

            ai = _rt.pyFAI.load(poni)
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
                except (_rt.tk.TclError, TypeError, ValueError) as exc:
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
                except (_rt.tk.TclError, TypeError, ValueError) as exc:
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
                except (_rt.tk.TclError, TypeError, ValueError):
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
                out_root = _rt.Path(custom_out_root).expanduser()
                out_root.mkdir(parents=True, exist_ok=True)
                self.log(f"[配置] 输出根目录(自定义): {out_root}")
            else:
                out_root = _rt.Path(files[0]).parent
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
            run_policy = _rt.parse_run_policy(resume_enabled=resume, overwrite_existing=overwrite)
            self.log(f"[配置] Existing-output 策略: {run_policy.mode} (resume={resume}, overwrite={overwrite})")

            bg_alpha_enabled = bool(
                getattr(self, "t2_alpha_enabled", None).get()
                if getattr(self, "t2_alpha_enabled", None) is not None
                else False
            )
            if bg_alpha_enabled:
                try:
                    bg_alpha = float(self.t2_alpha.get())
                except (_rt.tk.TclError, TypeError, ValueError) as exc:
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

            compute_policy = _rt.resolve_compute_policy("auto")
            context = {
                "selected_modes": selected_modes,
                "save_dirs": save_dirs,
                "poni_path": poni,
                "ai_shared": ai,
                "ai_lock": threading.Lock(),
                "share_ai_on_gpu": bool(compute_policy.pyfai_backend == "opencl"),
                "compute_policy": compute_policy,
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
            compute_backends = []
            compute_gpu_devices = []
            compute_fallbacks = []

            if workers == 1:
                for idx, fpath, out_stem in tasks:
                    result = self.process_sample_task(idx, fpath, out_stem, context)
                    rows.append(result["row"])
                    comp = result.get("compute") or {}
                    if comp.get("backend") not in (None, "skipped"):
                        compute_backends.append(comp.get("backend"))
                        compute_gpu_devices.append(comp.get("gpu_device"))
                    if comp.get("fallback_reason"):
                        compute_fallbacks.append(comp.get("fallback_reason"))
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
                with (
                    _rt.blas_thread_guard(1),
                    concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex,
                ):
                    futures = {
                        ex.submit(self.process_sample_task, idx, fpath, out_stem, context): (idx, fpath)
                        for idx, fpath, out_stem in tasks
                    }
                    for fut in concurrent.futures.as_completed(futures):
                        result = fut.result()
                        rows.append(result["row"])
                        comp = result.get("compute") or {}
                        if comp.get("backend") not in (None, "skipped"):
                            compute_backends.append(comp.get("backend"))
                            compute_gpu_devices.append(comp.get("gpu_device"))
                        if comp.get("fallback_reason"):
                            compute_fallbacks.append(comp.get("fallback_reason"))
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

            batch_compute_summary = _rt.summarize_batch_compute(
                compute_backends,
                gpu_devices=compute_gpu_devices,
                skipped_count=sample_skip,
                policy=compute_policy,
                fallback_reasons=compute_fallbacks,
            )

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
                        "compute_backend": batch_compute_summary["compute_backend"],
                        "gpu_device": batch_compute_summary["gpu_device"],
                        "gpu_frames": batch_compute_summary["gpu_frames"],
                        "cpu_frames": batch_compute_summary["cpu_frames"],
                        "fallback_reasons": list(batch_compute_summary["fallback_reasons"]),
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
                "compute_backend": batch_compute_summary["compute_backend"],
                "gpu_device": batch_compute_summary["gpu_device"],
                "gpu_frames": batch_compute_summary["gpu_frames"],
                "cpu_frames": batch_compute_summary["cpu_frames"],
                "fallback_reasons": list(batch_compute_summary["fallback_reasons"]),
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
                    "pyFAI": getattr(_rt.pyFAI, "__version__", "unknown"),
                    "fabio": getattr(_rt.fabio, "__version__", "unknown"),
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
