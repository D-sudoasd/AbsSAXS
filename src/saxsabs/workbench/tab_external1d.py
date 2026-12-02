"""Tab 3 external 1D UI, help tab, provenance/buffer/fluorescence/axis helpers, dry run & batch."""

from __future__ import annotations

from io import StringIO
import datetime
import json
import re
import traceback
import unicodedata

import numpy as np
import pandas as pd

from . import _runtime as _rt
from ._runtime import (
    DEFAULT_LEGACY_RESUME_ENABLED,
    EXTERNAL_1D_FILE_PATTERN,
    FLOAT_PATTERN,
)


class External1DTabMixin:
    def init_tab3_external_1d(self):
        self._create_workflow_dock(self.tab3, "t3", self.dry_run_external_1d,
                                   self.run_external_1d_batch)
        p = self._make_scrollable_frame(self.tab3)

        self.t3_files = []
        self.t3_pipeline_mode = _rt.tk.StringVar(value="scaled")
        self.t3_corr_mode = _rt.tk.StringVar(value="k_over_d")
        self.t3_fixed_thk = _rt.tk.DoubleVar(value=0.0)
        self.t3_x_mode = _rt.tk.StringVar(value="auto")
        self.t3_wavelength_a = _rt.tk.StringVar(value="")
        self.t3_meta_csv_path = _rt.tk.StringVar()
        self.t3_bg1d_path = _rt.tk.StringVar()
        self.t3_dark1d_path = _rt.tk.StringVar()
        self.t3_output_root = _rt.tk.StringVar(value="")
        self.t3_use_meta_thk = _rt.tk.BooleanVar(value=True)
        # Blank values are intentional: raw reduction parameters must come from
        # per-file metadata/header or an explicit operator entry.
        self.t3_sample_exp = _rt.tk.StringVar(value="")
        self.t3_sample_i0 = _rt.tk.StringVar(value="")
        self.t3_sample_t = _rt.tk.StringVar(value="")
        self.t3_bg_exp = _rt.tk.StringVar(value="")
        self.t3_bg_i0 = _rt.tk.StringVar(value="")
        self.t3_bg_t = _rt.tk.StringVar(value="")
        self.t3_sync_bg_from_global = _rt.tk.BooleanVar(value=False)
        self.t3_resume_enabled = _rt.tk.BooleanVar(value=DEFAULT_LEGACY_RESUME_ENABLED)
        self.t3_overwrite = _rt.tk.BooleanVar(value=False)
        self.t3_queue_info = _rt.tk.StringVar(value=self._fmt_queue_info(0, 0))
        self.t3_out_hint = _rt.tk.StringVar(value=f"{self.tr('out_auto_prefix')}: processed_external_1d_abs")
        self.t3_output_format = _rt.tk.StringVar(value="tsv")

        f_guide = _rt.ttk.LabelFrame(p, text=self.tr("t3_guide_title"), style="Group.TLabelframe")
        self._register_i18n_widget(f_guide, "t3_guide_title")
        f_guide.pack(fill="x", padx=10, pady=(8, 4))
        t3_step_row = _rt.ttk.Frame(f_guide, style="Surface.TFrame")
        t3_step_row.pack(fill="x", pady=(0, 4))
        t3_badges = []
        for idx, step_key in enumerate(("t3_step1", "t3_step2", "t3_step3", "t3_step4")):
            if idx > 0:
                _rt.ttk.Label(t3_step_row, text="→", style="SurfaceHint.TLabel").pack(side="left", padx=4)
            badge = self._make_badge(t3_step_row, text=self.tr(step_key), variant="neutral")
            badge.pack(side="left")
            t3_badges.append(badge)
        self._step_badges["t3"] = tuple(t3_badges)
        guide = self.tr("t3_guide_text")
        lbl_guide = _rt.ttk.Label(f_guide, text=guide, justify="left", style="SurfaceHint.TLabel")
        self._register_i18n_widget(lbl_guide, "t3_guide_text")
        lbl_guide.pack(fill="x", padx=2, pady=(1, 0))
        self._wrap_label(lbl_guide)
        self.add_tooltip(lbl_guide, "tip_t3_guide")
        self._style_card_tree(f_guide)

        top = _rt.ttk.Frame(p)
        top.pack(fill="x", padx=10, pady=4)
        top.columnconfigure(0, weight=1, uniform="t3_top")
        top.columnconfigure(1, weight=1, uniform="t3_top")

        c1 = _rt.ttk.LabelFrame(top, text=self.tr("lf_t3_global"), style="Group.TLabelframe")
        c1.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self._register_i18n_widget(c1, "lf_t3_global")
        self.add_hint(c1, "hint_t3_global", wraplength=380)

        c1_grid = _rt.ttk.Frame(c1)
        c1_grid.pack(fill="x", pady=(2, 0))
        lbl_k3 = _rt.ttk.Label(c1_grid, text=self.tr("lbl_t3_k_factor"), style="Bold.TLabel")
        lbl_k3.grid(row=0, column=0, sticky="e", padx=(0, 6), pady=3)
        self._register_i18n_widget(lbl_k3, "lbl_t3_k_factor")
        e_k = _rt.ttk.Entry(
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
        lbl_pl = _rt.ttk.Label(c1_grid, text=self.tr("lbl_t3_pipeline"))
        lbl_pl.grid(row=1, column=0, sticky="e", padx=(0, 6), pady=2)
        self._register_i18n_widget(lbl_pl, "lbl_t3_pipeline")
        rb_scaled = _rt.ttk.Radiobutton(
            c1_grid, text=self.tr("rb_t3_scaled"), variable=self.t3_pipeline_mode, value="scaled"
        )
        rb_scaled.grid(row=1, column=1, sticky="w")
        self._register_i18n_widget(rb_scaled, "rb_t3_scaled")
        rb_raw = _rt.ttk.Radiobutton(
            c1_grid, text=self.tr("rb_t3_raw"), variable=self.t3_pipeline_mode, value="raw"
        )
        rb_raw.grid(row=2, column=1, sticky="w")
        self._register_i18n_widget(rb_raw, "rb_t3_raw")
        rb_raw.configure(state="disabled")

        rb_kd = _rt.ttk.Radiobutton(
            c1_grid,
            text=self.tr("rb_t3_kd_formula"),
            variable=self.t3_corr_mode,
            value="k_over_d",
        )
        rb_kd.grid(row=3, column=0, columnspan=2, sticky="w", pady=(5, 2))
        self._register_i18n_widget(rb_kd, "rb_t3_kd_formula")
        lbl_thk = _rt.ttk.Label(c1_grid, text=self.tr("lbl_t3_thk"))
        lbl_thk.grid(row=4, column=0, sticky="e", padx=(0, 6), pady=2)
        self._register_i18n_widget(lbl_thk, "lbl_t3_thk")
        e_thk = _rt.ttk.Entry(c1_grid, textvariable=self.t3_fixed_thk, width=9)
        e_thk.grid(row=4, column=1, pady=2, sticky="w")

        rb_k = _rt.ttk.Radiobutton(
            c1_grid,
            text=self.tr("rb_t3_k_formula"),
            variable=self.t3_corr_mode,
            value="k_only",
        )
        rb_k.grid(row=5, column=0, columnspan=2, sticky="w", pady=(5, 2))
        self._register_i18n_widget(rb_k, "rb_t3_k_formula")

        lbl_xt = _rt.ttk.Label(c1_grid, text=self.tr("lbl_t3_x_type"))
        lbl_xt.grid(row=6, column=0, sticky="e", padx=(0, 6), pady=2)
        self._register_i18n_widget(lbl_xt, "lbl_t3_x_type")
        cb_x = _rt.ttk.Combobox(c1_grid, textvariable=self.t3_x_mode, width=13, state="readonly")
        cb_x["values"] = ("auto", "q_A^-1", "two_theta_deg", "chi_deg")
        cb_x.grid(row=6, column=1, pady=2, sticky="w")
        _rt.ttk.Label(c1_grid, text="2θ wavelength (Å):").grid(row=7, column=0, sticky="e", padx=(0, 6), pady=2)
        _rt.ttk.Entry(c1_grid, textvariable=self.t3_wavelength_a, width=13).grid(
            row=7, column=1, pady=2, sticky="w"
        )
        lbl_i0_3 = _rt.ttk.Label(c1_grid, text=self.tr("lbl_t3_i0_semantic"), style="Hint.TLabel")
        lbl_i0_3.grid(row=8, column=0, sticky="e", padx=(0, 6), pady=2)
        self._register_i18n_widget(lbl_i0_3, "lbl_t3_i0_semantic")
        lbl_i0_3_val = _rt.ttk.Label(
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

        c2 = _rt.ttk.LabelFrame(top, text=self.tr("lf_t3_execution"), style="Group.TLabelframe")
        c2.grid(row=0, column=1, sticky="nsew", padx=4, pady=4)
        self._register_i18n_widget(c2, "lf_t3_execution")
        self.add_hint(c2, "hint_t3_execution", wraplength=320)
        row_exec = _rt.ttk.Frame(c2)
        row_exec.pack(fill="x")
        cb_resume = _rt.ttk.Checkbutton(c2, text=self.tr("cb_t3_resume"), variable=self.t3_resume_enabled)
        cb_resume.pack(anchor="w", pady=(2, 1))
        cb_resume.configure(state="disabled")
        self._register_i18n_widget(cb_resume, "cb_t3_resume")
        cb_overwrite = _rt.ttk.Checkbutton(c2, text=self.tr("cb_t3_overwrite"), variable=self.t3_overwrite)
        cb_overwrite.pack(anchor="w", pady=(1, 4))
        self._register_i18n_widget(cb_overwrite, "cb_t3_overwrite")
        lbl_fmt = _rt.ttk.Label(
            row_exec,
            text=self.tr("lbl_t3_formats"),
            style="Hint.TLabel",
            wraplength=440,
            justify="left",
        )
        lbl_fmt.pack(fill="x", anchor="w", pady=(0, 2))
        self._wrap_label(lbl_fmt)
        self._register_i18n_widget(lbl_fmt, "lbl_t3_formats")
        fmt_row = _rt.ttk.Frame(c2)
        fmt_row.pack(fill="x", pady=(6, 2))
        lbl_ofmt = _rt.ttk.Label(fmt_row, text=self.tr("lbl_output_format"), anchor="e")
        lbl_ofmt.pack(side="left")
        self._register_i18n_widget(lbl_ofmt, "lbl_output_format")
        self.t3_fmt_combo = _rt.ttk.Combobox(fmt_row, width=18, state="readonly")
        self.t3_fmt_combo.pack(side="left", padx=6)
        self._configure_output_format_combo(self.t3_fmt_combo, self.t3_output_format)
        self.add_tooltip(self.t3_fmt_combo, "tip_output_format")
        self.add_tooltip(cb_resume, "tip_t3_resume")
        self.add_tooltip(cb_overwrite, "tip_t3_overwrite")
        self._style_card_tree(c2)

        c3 = _rt.ttk.LabelFrame(top, text=self.tr("lf_t3_raw_params"), style="Group.TLabelframe")
        c3.grid(row=1, column=0, sticky="nsew", padx=5, pady=4)
        self._register_i18n_widget(c3, "lf_t3_raw_params")
        self.add_hint(c3, "hint_t3_raw", wraplength=420)

        row_meta = self.add_file_row(c3, "lbl_t3_meta_csv", self.t3_meta_csv_path, "*.csv")
        row_bg = self.add_file_row(c3, "lbl_t3_bg1d_file", self.t3_bg1d_path, EXTERNAL_1D_FILE_PATTERN)
        row_dark = self.add_file_row(c3, "lbl_t3_dark1d_file", self.t3_dark1d_path, EXTERNAL_1D_FILE_PATTERN)

        row_meta_ops = _rt.ttk.Frame(c3)
        row_meta_ops.pack(fill="x", pady=(1, 1))
        btn_meta_from_batch = _rt.ttk.Button(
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

        cb_meta_thk = _rt.ttk.Checkbutton(c3, text=self.tr("cb_t3_meta_thk"), variable=self.t3_use_meta_thk)
        cb_meta_thk.pack(anchor="w", padx=3, pady=(2, 1))
        self._register_i18n_widget(cb_meta_thk, "cb_t3_meta_thk")
        self.add_tooltip(cb_meta_thk, "tip_t3_meta_thk")
        cb_sync_bg = _rt.ttk.Checkbutton(
            c3,
            text=self.tr("cb_t3_sync_bg"),
            variable=self.t3_sync_bg_from_global,
            command=self.on_t3_sync_bg_toggle,
        )
        cb_sync_bg.pack(anchor="w", padx=3, pady=(0, 1))
        self._register_i18n_widget(cb_sync_bg, "cb_t3_sync_bg")
        self.add_tooltip(cb_sync_bg, "tip_t3_sync_bg")

        f_sample = _rt.ttk.Frame(c3)
        f_sample.pack(fill="x", pady=(2, 1))
        lbl_sp = _rt.ttk.Label(f_sample, text=self.tr("lbl_t3_sample_params"), style="Hint.TLabel")
        lbl_sp.grid(row=0, column=0, columnspan=6, sticky="w")
        self._register_i18n_widget(lbl_sp, "lbl_t3_sample_params")
        _rt.ttk.Label(f_sample, text="exp").grid(row=1, column=0, sticky="e")
        _rt.ttk.Entry(f_sample, textvariable=self.t3_sample_exp, width=7).grid(row=1, column=1, padx=2)
        _rt.ttk.Label(f_sample, text="i0").grid(row=1, column=2, sticky="e")
        _rt.ttk.Entry(f_sample, textvariable=self.t3_sample_i0, width=7).grid(row=1, column=3, padx=2)
        _rt.ttk.Label(f_sample, text="T").grid(row=1, column=4, sticky="e")
        _rt.ttk.Entry(f_sample, textvariable=self.t3_sample_t, width=7).grid(row=1, column=5, padx=2)

        f_bg = _rt.ttk.Frame(c3)
        f_bg.pack(fill="x", pady=(2, 1))
        lbl_bp = _rt.ttk.Label(f_bg, text=self.tr("lbl_t3_bg_params"), style="Hint.TLabel")
        lbl_bp.grid(row=0, column=0, columnspan=6, sticky="w")
        self._register_i18n_widget(lbl_bp, "lbl_t3_bg_params")
        _rt.ttk.Label(f_bg, text="exp").grid(row=1, column=0, sticky="e")
        self.t3_bg_entry_exp = _rt.ttk.Entry(f_bg, textvariable=self.t3_bg_exp, width=7)
        self.t3_bg_entry_exp.grid(row=1, column=1, padx=2)
        _rt.ttk.Label(f_bg, text="i0").grid(row=1, column=2, sticky="e")
        self.t3_bg_entry_i0 = _rt.ttk.Entry(f_bg, textvariable=self.t3_bg_i0, width=7)
        self.t3_bg_entry_i0.grid(row=1, column=3, padx=2)
        _rt.ttk.Label(f_bg, text="T").grid(row=1, column=4, sticky="e")
        self.t3_bg_entry_t = _rt.ttk.Entry(f_bg, textvariable=self.t3_bg_t, width=7)
        self.t3_bg_entry_t.grid(row=1, column=5, padx=2)

        # ---- Buffer/Solvent subtraction panel ----
        self.t3_buffer_enabled = _rt.tk.BooleanVar(value=False)
        self.t3_buffer_path = _rt.tk.StringVar()
        self.t3_alpha = _rt.tk.DoubleVar(value=1.0)
        self.t3_alpha_uncertainty = _rt.tk.StringVar(value="")
        self.t3_buffer_status = _rt.tk.StringVar(value=self.tr("lbl_t3_buffer_status"))

        buf_frame = _rt.ttk.LabelFrame(top, text=self.tr("lf_t3_buffer"), style="Group.TLabelframe")
        buf_frame.grid(row=1, column=1, sticky="nsew", padx=5, pady=4)
        self._register_i18n_widget(buf_frame, "lf_t3_buffer")
        cb_buf = _rt.ttk.Checkbutton(buf_frame, text=self.tr("cb_t3_buffer_enable"), variable=self.t3_buffer_enabled)
        cb_buf.pack(anchor="w", padx=3, pady=2)
        self._register_i18n_widget(cb_buf, "cb_t3_buffer_enable")
        self.add_file_row(buf_frame, "lbl_t3_buffer_file", self.t3_buffer_path, EXTERNAL_1D_FILE_PATTERN)
        row_alpha = _rt.ttk.Frame(buf_frame)
        row_alpha.pack(fill="x", pady=1)
        lbl_alpha = _rt.ttk.Label(row_alpha, text=self.tr("lbl_t3_alpha"), anchor="e")
        lbl_alpha.pack(side="left")
        self._register_i18n_widget(lbl_alpha, "lbl_t3_alpha")
        _rt.ttk.Entry(row_alpha, textvariable=self.t3_alpha, width=8).pack(side="left", padx=5)
        lbl_alpha_unc = _rt.ttk.Label(
            row_alpha,
            text=self.tr("lbl_t3_alpha_uncertainty"),
            anchor="e",
        )
        lbl_alpha_unc.pack(side="left", padx=(8, 0))
        self._register_i18n_widget(lbl_alpha_unc, "lbl_t3_alpha_uncertainty")
        _rt.ttk.Entry(
            row_alpha,
            textvariable=self.t3_alpha_uncertainty,
            width=8,
        ).pack(side="left", padx=5)
        self.add_hint(buf_frame, "hint_t3_alpha_uncertainty", wraplength=360)
        _rt.ttk.Label(buf_frame, textvariable=self.t3_buffer_status, style="Hint.TLabel").pack(anchor="w", padx=3)

        self.t3_fluo_enabled = _rt.tk.BooleanVar(value=False)
        self.t3_fluo_method = _rt.tk.StringVar(value="constant")
        self.t3_fluo_f0 = _rt.tk.StringVar(value="")
        self.t3_fluo_f0_uncertainty = _rt.tk.StringVar(value="")
        self.t3_fluo_beta = _rt.tk.DoubleVar(value=1.0)
        self.t3_fluo_beta_uncertainty = _rt.tk.StringVar(value="")
        self.t3_fluo_qmin = _rt.tk.StringVar(value="")
        self.t3_fluo_qmax = _rt.tk.StringVar(value="")
        self.t3_fluo_path = _rt.tk.StringVar()
        self.t3_fluo_status = _rt.tk.StringVar(value=self.tr("lbl_t3_fluo_status"))

        fluo_frame = _rt.ttk.LabelFrame(top, text=self.tr("lf_t3_fluo"), style="Group.TLabelframe")
        fluo_frame.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=5, pady=4)
        self._register_i18n_widget(fluo_frame, "lf_t3_fluo")
        cb_fluo = _rt.ttk.Checkbutton(
            fluo_frame, text=self.tr("cb_t3_fluo_enable"), variable=self.t3_fluo_enabled
        )
        cb_fluo.pack(anchor="w", padx=3, pady=2)
        self._register_i18n_widget(cb_fluo, "cb_t3_fluo_enable")
        row_fluo_m = _rt.ttk.Frame(fluo_frame)
        row_fluo_m.pack(fill="x", pady=1)
        lbl_fluo_m = _rt.ttk.Label(row_fluo_m, text=self.tr("lbl_t3_fluo_method"))
        lbl_fluo_m.pack(side="left")
        self._register_i18n_widget(lbl_fluo_m, "lbl_t3_fluo_method")
        self.t3_fluo_method_combo = _rt.ttk.Combobox(
            row_fluo_m,
            textvariable=self.t3_fluo_method,
            values=["constant", "high_q_mean", "high_q_median", "measured"],
            width=16,
            state="readonly",
        )
        self.t3_fluo_method_combo.pack(side="left", padx=5)
        self.add_tooltip(self.t3_fluo_method_combo, "tip_t2_fluo_method")
        lbl_fluo_f0 = _rt.ttk.Label(row_fluo_m, text=self.tr("lbl_t3_fluo_f0"))
        lbl_fluo_f0.pack(side="left", padx=(8, 0))
        self._register_i18n_widget(lbl_fluo_f0, "lbl_t3_fluo_f0")
        e_fluo_f0 = _rt.ttk.Entry(row_fluo_m, textvariable=self.t3_fluo_f0, width=8)
        e_fluo_f0.pack(side="left", padx=5)
        self.add_tooltip(e_fluo_f0, "tip_t2_fluo_f0")
        lbl_fluo_f0u = _rt.ttk.Label(row_fluo_m, text=self.tr("lbl_t3_fluo_f0_uncertainty"))
        lbl_fluo_f0u.pack(side="left")
        self._register_i18n_widget(lbl_fluo_f0u, "lbl_t3_fluo_f0_uncertainty")
        e_fluo_f0u = _rt.ttk.Entry(
            row_fluo_m, textvariable=self.t3_fluo_f0_uncertainty, width=8
        )
        e_fluo_f0u.pack(side="left", padx=5)
        self.add_tooltip(e_fluo_f0u, "tip_t2_fluo_f0_uncertainty")
        row_fluo_b = _rt.ttk.Frame(fluo_frame)
        row_fluo_b.pack(fill="x", pady=1)
        lbl_fluo_b = _rt.ttk.Label(row_fluo_b, text=self.tr("lbl_t3_fluo_beta"))
        lbl_fluo_b.pack(side="left")
        self._register_i18n_widget(lbl_fluo_b, "lbl_t3_fluo_beta")
        e_fluo_b = _rt.ttk.Entry(row_fluo_b, textvariable=self.t3_fluo_beta, width=8)
        e_fluo_b.pack(side="left", padx=5)
        self.add_tooltip(e_fluo_b, "tip_t2_fluo_beta")
        lbl_fluo_bu = _rt.ttk.Label(
            row_fluo_b, text=self.tr("lbl_t3_fluo_beta_uncertainty")
        )
        lbl_fluo_bu.pack(side="left", padx=(4, 0))
        self._register_i18n_widget(lbl_fluo_bu, "lbl_t3_fluo_beta_uncertainty")
        e_fluo_bu = _rt.ttk.Entry(
            row_fluo_b, textvariable=self.t3_fluo_beta_uncertainty, width=8
        )
        e_fluo_bu.pack(side="left", padx=5)
        self.add_tooltip(e_fluo_bu, "tip_t3_fluo_beta_uncertainty")

        row_fluo_w = _rt.ttk.Frame(fluo_frame)
        row_fluo_w.pack(fill="x", pady=1)
        lbl_fluo_w = _rt.ttk.Label(row_fluo_w, text=self.tr("lbl_t3_fluo_window"))
        lbl_fluo_w.pack(side="left")
        self._register_i18n_widget(lbl_fluo_w, "lbl_t3_fluo_window")
        lbl_fluo_qmin = _rt.ttk.Label(row_fluo_w, text=self.tr("lbl_t3_fluo_qmin"))
        lbl_fluo_qmin.pack(side="left", padx=(4, 2))
        self._register_i18n_widget(lbl_fluo_qmin, "lbl_t3_fluo_qmin")
        e_fluo_qmin = _rt.ttk.Entry(row_fluo_w, textvariable=self.t3_fluo_qmin, width=8)
        e_fluo_qmin.pack(side="left", padx=(0, 6))
        self.add_tooltip(e_fluo_qmin, "tip_t3_fluo_qmin")
        lbl_fluo_qmax = _rt.ttk.Label(row_fluo_w, text=self.tr("lbl_t3_fluo_qmax"))
        lbl_fluo_qmax.pack(side="left", padx=(2, 2))
        self._register_i18n_widget(lbl_fluo_qmax, "lbl_t3_fluo_qmax")
        e_fluo_qmax = _rt.ttk.Entry(row_fluo_w, textvariable=self.t3_fluo_qmax, width=8)
        e_fluo_qmax.pack(side="left")
        self.add_tooltip(e_fluo_qmax, "tip_t3_fluo_qmax")
        row_fluo_file = self.add_file_row(
            fluo_frame, "lbl_t3_fluo_file", self.t3_fluo_path, EXTERNAL_1D_FILE_PATTERN
        )
        self.add_tooltip(row_fluo_file["entry"], "tip_t2_fluo_file")
        self.add_hint(fluo_frame, "hint_t3_fluo", wraplength=720)
        _rt.ttk.Label(fluo_frame, textvariable=self.t3_fluo_status, style="Hint.TLabel").pack(
            anchor="w", padx=3
        )

        self._style_card_tree(c3)
        self._style_card_tree(buf_frame)
        self._style_card_tree(fluo_frame)

        mid = _rt.ttk.LabelFrame(p, text=self.tr("t3_mid_title"), style="Group.TLabelframe")
        self._register_i18n_widget(mid, "t3_mid_title")
        mid.pack(fill="both", expand=True, padx=10, pady=4)
        self.add_hint(mid, "hint_t3_queue")

        tb = _rt.ttk.Frame(mid)
        tb.pack(fill="x", pady=(2, 4))
        btn_add = _rt.ttk.Button(tb, text=self.tr("t3_add_btn"), command=self.add_external_1d_files, style="Secondary.TButton")
        self._register_i18n_widget(btn_add, "t3_add_btn")
        btn_add.pack(side="left")
        btn_clear = _rt.ttk.Button(
            tb,
            text=self.tr("t3_clear_btn"),
            command=self.clear_external_1d_files,
            style="Danger.TButton",
        )
        self._register_i18n_widget(btn_clear, "t3_clear_btn")
        btn_clear.pack(side="left", padx=(6, 0))
        btn_check = _rt.ttk.Button(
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

        _rt.ttk.Label(mid, textvariable=self.t3_queue_info, style="SurfaceHint.TLabel").pack(anchor="w", padx=4, pady=(2, 0))
        self.lb_ext1d = self._make_queue_listbox(mid, height=4)
        self.add_tooltip(self.lb_ext1d, "tip_t3_listbox")
        self._style_card_tree(mid)
        mid.pack_configure(before=top)

        bot = _rt.ttk.LabelFrame(p, text=self.tr("lbl_t3_outdir"), style="Group.TLabelframe")
        self._register_i18n_widget(bot, "lbl_t3_outdir")
        bot.pack(fill="x", padx=10, pady=(4, 10))
        btn_run = self.t3_run_button
        row_out_dir = self.add_dir_row(bot, "lbl_t3_outdir", self.t3_output_root, compact=True)
        _rt.ttk.Label(bot, textvariable=self.t3_out_hint, style="SurfaceHint.TLabel").pack(anchor="w", padx=2, pady=(2, 0))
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
                    except _rt.tk.TclError:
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
        fs = _rt.filedialog.askopenfilenames(
            filetypes=[("1D Files", EXTERNAL_1D_FILE_PATTERN), ("All Files", "*.*")]
        )
        for f in fs:
            if f not in self.t3_files:
                self.t3_files.append(f)
                self.lb_ext1d.insert(_rt.tk.END, _rt.Path(f).name)
        self.refresh_external_1d_status()

    def clear_external_1d_files(self):
        if self.t3_files and not self.confirm_action("confirm_clear_t3_queue"):
            return
        self.t3_files = []
        self.lb_ext1d.delete(0, _rt.tk.END)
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
                root_path = _rt.Path(custom_root)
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
            lines = _rt.Path(path).read_text(encoding="utf-8-sig", errors="strict").splitlines()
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
        if _rt.require_relative_input_for_absolute_scaling is None:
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
        assessment = _rt.require_relative_input_for_absolute_scaling(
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
        if _rt._core_read_external_1d_profile is not None:
            profile = dict(_rt._core_read_external_1d_profile(path))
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
            lines = _rt.Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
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
            raise ValueError(f"无法解析文件: {_rt.Path(path).name} ({'; '.join(errs[:2])})")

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
                default_cols=cols,
            ):
                best = None
                best_score = 0
                for c in default_cols if candidates is None else candidates:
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
            raise ValueError(f"无法从 {_rt.Path(path).name} 识别有效数值列（至少需要 X 和 I 两列）")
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
            except (_rt.tk.TclError, TypeError, ValueError) as exc:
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

            buffer_path = _rt.Path(path_text).expanduser().resolve()
            profile = self.prepare_external_profile_axis(
                buffer_path, self.read_external_1d_profile(buffer_path)
            )
            if _rt.require_absolute_input_for_buffer_subtraction is None:
                raise RuntimeError("absolute buffer-state validation is unavailable")
            buffer_state = _rt.require_absolute_input_for_buffer_subtraction(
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

        if _rt.subtract_buffer is None:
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
            _rt._profile_intensity(buffer_profile),
            _rt._profile_uncertainty(buffer_profile),
        )
        result = _rt.subtract_buffer(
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
            if _rt.parse_fluorescence_method is not None:
                _rt.parse_fluorescence_method(method)
            elif method not in {"constant", "high_q_mean", "high_q_median", "measured"}:
                raise ValueError(
                    "Fluorescence method must be constant, high_q_mean, high_q_median, or measured"
                )
            try:
                beta = float(getattr(self, f"{source}_fluo_beta").get())
            except (_rt.tk.TclError, TypeError, ValueError) as exc:
                raise ValueError("Fluorescence beta must be finite and > 0") from exc
            if not np.isfinite(beta) or beta <= 0:
                raise ValueError("Fluorescence beta must be finite and > 0")
            try:
                f0_text = str(getattr(self, f"{source}_fluo_f0").get()).strip()
                f0 = float(f0_text) if f0_text else None
            except (_rt.tk.TclError, TypeError, ValueError) as exc:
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
                if _rt.require_absolute_input_for_fluorescence_subtraction is None:
                    raise RuntimeError("fluorescence-state validation is unavailable")
                fluo_path = _rt.Path(path_text).expanduser().resolve()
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
                _rt.require_absolute_input_for_fluorescence_subtraction(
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
            payload["fluorescence_source_name"] = _rt.Path(fluo_info["path"]).name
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

        if _rt.subtract_fluorescence is None:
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
            i_f = _rt._profile_intensity(fluo_profile)
            e_f = _rt._profile_uncertainty(fluo_profile)
        result = _rt.subtract_fluorescence(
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
            if _rt._core_canonicalize_q_unit is not None:
                canonical = _rt._core_canonicalize_q_unit(value)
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
        fname = _rt.Path(path).name.lower()
        named_axis = None
        q_unit = None
        axis_kind = (
            _rt._core_q_axis_kind(raw_name)
            if _rt._core_q_axis_kind is not None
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
                p = _rt.Path(nm)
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
        report_path = _rt.Path(report_csv_path)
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
            report_path = _rt.filedialog.askopenfilename(
                filetypes=[("Batch Report", "batch_report_*.csv"), ("CSV", "*.csv"), ("All Files", "*.*")]
            )
            if not report_path:
                return
            out_stamp, out_latest, n_rows = self.export_tab3_metadata_from_report(report_path)
            self.t3_meta_csv_path.set(str(out_latest))
            _rt.messagebox.showinfo(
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
        p = _rt.Path(file_path)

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
            _rt._profile_intensity(ref_profile),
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
        except (TypeError, ValueError, _rt.tk.TclError):
            return np.nan, self.tr("warn_k_missing_invalid")
        if not np.isfinite(value):
            return np.nan, self.tr("warn_k_missing_invalid")
        if value <= 0:
            return value, self.tr("warn_k_le_zero")
        return value, None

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
                key = str(_rt.Path(text).expanduser().resolve()).casefold()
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
                    listbox.delete(0, _rt.tk.END)
                    for value in normalized:
                        listbox.insert(_rt.tk.END, _rt.Path(value).name)
                except Exception:
                    pass
            self.refresh_external_1d_status()
            self._invalidate_workbench_preflight("t3")
        return normalized, changed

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
        except (TypeError, ValueError, _rt.tk.TclError):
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
            if pipeline_mode == "raw":
                warnings.append(
                    "Tab3 legacy raw 1D pipeline is disabled for formal absolute output: "
                    "its dark-exposure and NIST blank normalization contract is not yet shared "
                    "with the validated 2D workflow. Use relative input with explicit intensity "
                    "state, or reintegrate the strict calibrated-2D package."
                )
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
        except (OSError, RuntimeError, TypeError, ValueError, _rt.tk.TclError) as exc:
            buffer_gate_error = str(exc)
            warnings.append(buffer_gate_error)

        try:
            self.prepare_workbench_fluorescence(
                source="t3",
                pipeline_mode=pipeline_mode,
                calibration_context=active_calibration_context,
                k_factor=k,
            )
        except (OSError, RuntimeError, TypeError, ValueError, _rt.tk.TclError) as exc:
            fluorescence_gate_error = str(exc)
            warnings.append(fluorescence_gate_error)

        for fp in files:
            try:
                prof = self.prepare_external_profile_axis(
                    fp, self.read_external_1d_profile(fp)
                )
                self.require_relative_external_profile_for_scaling(
                    prof,
                    _rt.Path(fp).name,
                    correction_mode=mode,
                    apply_buffer=buffer_enabled,
                    apply_fluorescence=fluorescence_enabled,
                )
                x_label = prof["x_label"]
                x_conversion = prof["x_conversion"]
                self.validate_output_format_for_axis(output_format, x_label)
                if active_calibration_context is not None:
                    self.require_external_profile_operator_provenance(
                        prof, active_calibration_context, _rt.Path(fp).name
                    )
                status = self.tr("status_ok")
                reason = ""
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

                if status != self.tr("status_ok"):
                    failed_files += 1

                rows.append({
                    "File": _rt.Path(fp).name,
                    "Points": len(prof["x"]),
                    "XCol": prof.get("x_col", ""),
                    "ICol": prof.get("i_col", ""),
                    "ErrCol": prof.get("err_col", ""),
                    "XLabel": x_label,
                    "XConversion": x_conversion,
                    "Norm_s": np.nan,
                    "Thk_cm": np.nan,
                    "MetaSrc": "-",
                    "BG_OutsidePts": 0,
                    "Dark_OutsidePts": 0,
                    "Buffer_OutsidePts": outside_buffer,
                    "Status": status,
                    "Reason": reason,
                })
            except Exception as e:
                failed_files += 1
                rows.append({
                    "File": _rt.Path(fp).name,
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

        top = _rt.tk.Toplevel(self.root)
        top.title(self.tr("title_t3_dryrun"))
        txt = _rt.tk.Text(top, font=self._get_ui_font(9))
        txt.pack(fill="both", expand=True)
        self._register_native_widget(txt)
        preflight_text = self._preflight_label_text(gate)
        start = txt.index(_rt.tk.END)
        txt.insert(_rt.tk.END, preflight_text + "\n")
        level_tag = f"preflight_{gate.level}"
        if level_tag in ("preflight_READY", "preflight_CAUTION", "preflight_BLOCKED"):
            txt.tag_add(level_tag, start, txt.index(_rt.tk.END))
        txt.insert(_rt.tk.END, f"{self.tr('pre_k_factor')} {k}\n")
        txt.insert(_rt.tk.END, f"{self.tr('pre_pipeline')} {pipeline_mode}\n")
        txt.insert(_rt.tk.END, f"{self.tr('pre_corr_mode')} {mode}\n")
        txt.insert(_rt.tk.END, f"{self.tr('pre_fixed_thk')} {thk_mm}\n")
        txt.insert(_rt.tk.END, f"{self.tr('pre_x_mode')} {self.t3_x_mode.get()}\n")
        txt.insert(_rt.tk.END, "-" * 80 + "\n")
        if warnings:
            txt.insert(_rt.tk.END, f"{self.tr('pre_warning_header')}\n")
            for w in warnings:
                txt.insert(_rt.tk.END, f"- {w}\n")
            txt.insert(_rt.tk.END, "-" * 80 + "\n")
        else:
            txt.insert(_rt.tk.END, f"{self.tr('pre_pass_t3')}\n")
            txt.insert(_rt.tk.END, "-" * 80 + "\n")
        txt.insert(_rt.tk.END, pd.DataFrame(rows).to_string(index=False))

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

            bg_norm = np.nan
            custom_out_root = (
                self.t3_output_root.get().strip() if hasattr(self, "t3_output_root") else ""
            )
            if custom_out_root:
                out_root = _rt.Path(custom_out_root).expanduser()
                out_root.mkdir(parents=True, exist_ok=True)
            else:
                out_root = _rt.Path(files[0]).parent
            out_dir = out_root / "processed_external_1d_abs"
            report_dir = out_root / "processed_external_1d_reports"
            out_dir.mkdir(parents=True, exist_ok=True)
            report_dir.mkdir(parents=True, exist_ok=True)

            resume = bool(self.t3_resume_enabled.get())
            overwrite = bool(self.t3_overwrite.get())
            run_policy = _rt.parse_run_policy(resume_enabled=resume, overwrite_existing=overwrite)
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
                fname = _rt.Path(fp).name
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
                        _rt.Path(fp).name,
                        correction_mode=corr_mode,
                        apply_buffer=bool(buffer_info["enabled"]),
                        apply_fluorescence=bool(fluorescence_info["enabled"]),
                    )
                    points = len(prof["x"])
                    x_label = prof["x_label"]
                    x_conversion = prof["x_conversion"]
                    operator_fingerprint = (
                        self.require_external_profile_operator_provenance(
                            prof, active_calibration_context, _rt.Path(fp).name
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
                        scale_factor = scale_factor_global
                        if corr_mode == "k_only":
                            provenance = prof.get("operator_provenance") or {}
                            thk_cm_used = float(provenance["thickness_cm"])
                            thickness_source = str(provenance["thickness_source"])
                        else:
                            thk_cm_used = fixed_thk_cm
                            thickness_source = "tab3_fixed_thickness_input"
                        i_abs = _rt._profile_intensity(prof) * scale_factor
                        err_abs = _rt._profile_uncertainty(prof) * abs(scale_factor)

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
                                "buffer_source_name": _rt.Path(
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
                                    "corrections_applied": _rt.serialize_correction_ledger(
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
                            if _rt.combine_sequential_standard_uncertainties is None:
                                raise RuntimeError(
                                    "fluorescence uncertainty composition helper is unavailable"
                                )
                            err_abs, combined_uncertainty = (
                                _rt.combine_sequential_standard_uncertainties(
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
                        if buffer_info["enabled"]:
                            output_corrections.append("buffer")
                        if fluorescence_info["enabled"]:
                            output_corrections.append("fluorescence")
                        corrections_applied_serialized = _rt.serialize_correction_ledger(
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
                    "BufferCorrectionsApplied": _rt.serialize_correction_ledger(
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

        head = _rt.ttk.LabelFrame(p, text=self.tr("help_panel_title"), style="Group.TLabelframe")
        self._register_i18n_widget(head, "help_panel_title")
        head.pack(fill="x", padx=10, pady=(8, 6))
        lbl_intro = _rt.ttk.Label(
            head,
            text=self.tr("help_panel_intro"),
            justify="left",
            style="SurfaceHint.TLabel",
        )
        self._register_i18n_widget(lbl_intro, "help_panel_intro")
        lbl_intro.pack(fill="x", padx=2, pady=(2, 6))
        self._wrap_label(lbl_intro)

        jump_bar = _rt.ttk.Frame(head, style="Surface.TFrame")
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
            btn_jump = _rt.ttk.Button(
                jump_bar,
                text=self.tr(btn_key),
                command=lambda ms=markers: self._jump_help_section(ms),
                style="Compact.TButton",
            )
            btn_jump.pack(side="left", padx=(0 if idx == 0 else 4, 0))
            self._register_i18n_widget(btn_jump, btn_key)
            self.add_tooltip(btn_jump, "tip_help_jump")
        self._style_card_tree(head)

        bar = _rt.ttk.Frame(p)
        bar.pack(fill="x", padx=10, pady=(0, 4))
        lbl_scroll = _rt.ttk.Label(bar, text=self.tr("help_scroll_label"), style="Bold.TLabel")
        self._register_i18n_widget(lbl_scroll, "help_scroll_label")
        lbl_scroll.pack(side="left")

        text_wrap = _rt.ttk.Frame(p)
        text_wrap.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        y_scroll = _rt.ttk.Scrollbar(text_wrap, orient="vertical")
        y_scroll.pack(side="right", fill="y")
        # Use a font that supports both English and Chinese well
        help_font = self._get_ui_font(9, prefer_chinese=True)
        txt = _rt.tk.Text(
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

        btn_copy = _rt.ttk.Button(bar, text=self.tr("help_copy_btn"), command=copy_help, style="Secondary.TButton")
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
        txt.delete("1.0", _rt.tk.END)
        for line in content.splitlines(keepends=True):
            stripped = line.strip()
            if stripped.startswith("=====") or stripped.startswith("-----"):
                txt.insert(_rt.tk.END, line, "help_muted")
            elif stripped.startswith(("[", "Step ", "BL19B2", "SAXSAbs Workbench")):
                tag = "help_h1" if stripped.startswith(("BL19B2", "SAXSAbs Workbench")) else "help_h2"
                txt.insert(_rt.tk.END, line, tag)
            else:
                txt.insert(_rt.tk.END, line)
        txt.config(state="disabled")

    def _jump_help_section(self, markers):
        txt = getattr(self, "help_text_widget", None)
        if txt is None:
            return
        for marker in markers:
            pos = txt.search(marker, "1.0", stopindex=_rt.tk.END)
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
