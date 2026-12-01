"""Tab 1 calibration UI, K calculation, calibration record & K history persistence."""

from __future__ import annotations

import datetime
import json
import math
import uuid

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
import numpy as np
import pandas as pd

from . import _runtime as _rt
from ._runtime import (
    CALIBRATION_RECORD_SCHEMA,
    DEFAULT_STANDARD_THICKNESS_MM,
    MONITOR_NORM_MODES,
    NIST_SRM3600_DATA,
    STANDARD_REGISTRY,
    WORKBENCH_FORMULA_VERSION,
)


class CalibrationTabMixin:
    def init_tab1_k_calc(self):
        p = self.tab1
        self._calibration_split = _rt.ttk.Panedwindow(p, orient="horizontal")
        self._calibration_split.pack(fill="both", expand=True, padx=8, pady=6)
        left_panel_holder = _rt.ttk.Frame(self._calibration_split, width=448)
        self._calibration_split.add(left_panel_holder, weight=0)
        left_panel = self._make_scrollable_frame(left_panel_holder)
        right_panel = _rt.ttk.Frame(self._calibration_split)
        self._calibration_split.add(right_panel, weight=1)
        self.result_nb = _rt.ttk.Notebook(right_panel)
        self.result_nb.pack(fill="both", expand=True, padx=(8, 0))
        self.plot_panel = _rt.ttk.Frame(self.result_nb, style="Surface.TFrame", padding=(12, 10))
        self.report_panel = _rt.ttk.Frame(self.result_nb, style="Surface.TFrame", padding=(12, 10))
        self.result_nb.add(self.plot_panel, text=self.tr("result_plot"))
        self.result_nb.add(self.report_panel, text=self.tr("result_report"))

        # Compact live 3-step readiness strip
        f_guide = _rt.ttk.LabelFrame(left_panel, text=self.tr("t1_guide_title"), style="Group.TLabelframe")
        self._register_i18n_widget(f_guide, "t1_guide_title")
        f_guide.pack(fill="x", padx=(0, 6), pady=(2, 6))
        step_row = _rt.ttk.Frame(f_guide, style="Surface.TFrame")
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
        lbl_guide = _rt.ttk.Label(f_guide, text=guide_text, justify="left", style="SurfaceHint.TLabel")
        self._register_i18n_widget(lbl_guide, "t1_guide_text")
        lbl_guide.pack(fill="x", padx=2, pady=(1, 0))
        self._wrap_label(lbl_guide)
        self.add_tooltip(lbl_guide, "tip_t1_guide")
        self._style_card_tree(f_guide)

        # 1. 文件区
        f_files = _rt.ttk.LabelFrame(left_panel, text=self.tr("t1_files_title"), style="Group.TLabelframe")
        self._register_i18n_widget(f_files, "t1_files_title")
        f_files.pack(fill="x", padx=(0, 6), pady=(0, 6))
        self.add_hint(f_files, "hint_t1_files", wraplength=380)

        self.t1_files = {
            "std": _rt.tk.StringVar(), "bg": self.global_vars["bg_path"],
            "dark": self.global_vars["dark_path"], "poni": self.global_vars["poni_path"]
        }
        for file_var in self.t1_files.values():
            file_var.trace_add("write", self._refresh_step_indicators)

        # --- Standard type selector & Smart Auto-detect row ---
        self.t1_std_type = _rt.tk.StringVar(value="SRM3600")
        self.t1_water_temp = _rt.tk.DoubleVar(value=20.0)
        self.t1_std_ref_path = _rt.tk.StringVar()

        row_std_type = _rt.ttk.Frame(f_files)
        row_std_type.pack(fill="x", pady=(2, 3))
        lbl_std_type = _rt.ttk.Label(row_std_type, text=self.tr("lbl_t1_std_type"), anchor="w", width=16)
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
        self.t1_std_combo = _rt.ttk.Combobox(row_std_type, values=std_options, width=18, state="readonly")
        self.t1_std_combo.current(0)
        self.t1_std_combo.pack(side="left", fill="x", expand=True)
        self.t1_std_combo.bind("<<ComboboxSelected>>", self._on_std_type_changed)

        row_autofill = _rt.ttk.Frame(f_files)
        row_autofill.pack(fill="x", pady=(0, 4))
        self.btn_t1_autofill = _rt.ttk.Button(
            row_autofill,
            text=self.tr("t1_autofill_btn"),
            command=self.autofill_calibration_folder,
            style="Compact.TButton",
        )
        self.btn_t1_autofill.pack(side="right")
        self._register_i18n_widget(self.btn_t1_autofill, "t1_autofill_btn")
        self.add_tooltip(self.btn_t1_autofill, "tip_t1_autofill")

        # Water temperature row (hidden by default)
        self.t1_water_row = _rt.ttk.Frame(f_files)
        lbl_wt = _rt.ttk.Label(self.t1_water_row, text=self.tr("lbl_t1_water_temp"), anchor="w", width=16)
        lbl_wt.pack(side="left", padx=(0, 4))
        self._register_i18n_widget(lbl_wt, "lbl_t1_water_temp")
        _rt.ttk.Entry(self.t1_water_row, textvariable=self.t1_water_temp, width=10).pack(side="left")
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
        btn_bg_multi = _rt.ttk.Button(row_bg["input_row"], text="+", width=3, command=self.select_multi_bg_t1)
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
        f_phys = _rt.ttk.LabelFrame(left_panel, text=self.tr("t1_phys_title"), style="Group.TLabelframe")
        self._register_i18n_widget(f_phys, "t1_phys_title")
        f_phys.pack(fill="x", padx=(0, 6), pady=(0, 6))
        self.add_hint(f_phys, "hint_t1_phys", wraplength=380)
        f_phys_grid = _rt.ttk.Frame(f_phys)
        f_phys_grid.pack(fill="x", pady=(2, 2))
        for col in range(1, 5):
            f_phys_grid.columnconfigure(col, weight=1)

        self.t1_params = {
            "std_exp": _rt.tk.DoubleVar(value=1.0), "std_i0": _rt.tk.DoubleVar(value=1.0),
            "std_t": _rt.tk.DoubleVar(value=1.0),
            "std_thk": _rt.tk.DoubleVar(value=DEFAULT_STANDARD_THICKNESS_MM),
            "bg_exp": self.global_vars["bg_exp"], "bg_i0": self.global_vars["bg_i0"], "bg_t": self.global_vars["bg_t"]
        }

        headers = ["Time (s)", "I0 (Mon)", "Trans (T)", "Thk (mm)"]
        for i, h in enumerate(headers):
            _rt.ttk.Label(f_phys_grid, text=h, style="Hint.TLabel").grid(row=0, column=i + 1, pady=(0, 2))

        _rt.ttk.Label(f_phys_grid, text="Std:", style="Bold.TLabel").grid(row=1, column=0, sticky="e", padx=(0, 4), pady=2)
        e_std_exp = self.add_grid_entry(f_phys_grid, self.t1_params["std_exp"], 1, 1)
        e_std_i0 = self.add_grid_entry(f_phys_grid, self.t1_params["std_i0"], 1, 2)
        e_std_t = self.add_grid_entry(f_phys_grid, self.t1_params["std_t"], 1, 3)
        e_std_thk = self.add_grid_entry(f_phys_grid, self.t1_params["std_thk"], 1, 4)
        self.t1_std_thk_entry = e_std_thk
        e_std_thk.configure(state="disabled")

        _rt.ttk.Label(f_phys_grid, text="BG:", style="Bold.TLabel").grid(row=2, column=0, sticky="e", padx=(0, 4), pady=2)
        e_bg_exp = self.add_grid_entry(f_phys_grid, self.t1_params["bg_exp"], 2, 1)
        e_bg_i0 = self.add_grid_entry(f_phys_grid, self.t1_params["bg_i0"], 2, 2)
        e_bg_t = self.add_grid_entry(f_phys_grid, self.t1_params["bg_t"], 2, 3)
        _rt.ttk.Label(f_phys_grid, text="—", style="Hint.TLabel").grid(row=2, column=4)

        norm_row = _rt.ttk.Frame(f_phys)
        norm_row.pack(fill="x", pady=(6, 0))
        lbl_i0_t1 = _rt.ttk.Label(norm_row, text=self.tr("lbl_i0_semantic"))
        lbl_i0_t1.pack(side="left")
        self._register_i18n_widget(lbl_i0_t1, "lbl_i0_semantic")
        cb_norm_t1 = _rt.ttk.Combobox(
            norm_row,
            textvariable=self.global_vars["monitor_mode"],
            width=11,
            state="readonly",
            values=MONITOR_NORM_MODES,
        )
        cb_norm_t1.pack(side="left", padx=(6, 8))
        lbl_norm_hint_t1 = _rt.ttk.Label(
            norm_row,
            text="rate: exp·I0·T | integrated: I0·T",
            style="Hint.TLabel",
        )
        lbl_norm_hint_t1.pack(side="left")

        correction_row = _rt.ttk.Frame(f_phys)
        correction_row.pack(fill="x", pady=(5, 0))
        cb_solid_t1 = _rt.ttk.Checkbutton(
            correction_row,
            text=self.tr("cb_solid_angle"),
            variable=self.global_vars["apply_solid_angle"],
        )
        cb_solid_t1.pack(side="left")
        self._register_i18n_widget(cb_solid_t1, "cb_solid_angle")
        cb_pol_t1 = _rt.ttk.Checkbutton(
            correction_row,
            text="Polarization",
            variable=self.global_vars["polarization_enabled"],
        )
        cb_pol_t1.pack(side="left", padx=(10, 4))
        e_pol_t1 = _rt.ttk.Entry(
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
        btn_shell = _rt.ttk.Frame(left_panel_holder, style="Dock.TFrame")
        btn_shell.pack(side="bottom", fill="x", before=left_panel_holder.winfo_children()[0])
        t1_dock_line = _rt.tk.Frame(
            btn_shell, height=1, background=self._ui_colors["border"], highlightthickness=0
        )
        t1_dock_line.pack(fill="x")
        self._themed_hairlines.append(t1_dock_line)
        btn_row = _rt.ttk.Frame(btn_shell, style="Dock.TFrame", padding=(4, 8))
        btn_row.pack(fill="x")
        btn_cal = _rt.ttk.Button(
            btn_row,
            text=self.tr("t1_run_btn"),
            command=self.run_calibration,
            style="PrimaryAction.TButton",
        )
        self._register_i18n_widget(btn_cal, "t1_run_btn")
        btn_cal.pack(side="left", fill="x", expand=True)
        btn_hist = _rt.ttk.Button(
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
        rep_bar = _rt.ttk.Frame(self.report_panel, style="Surface.TFrame")
        rep_bar.pack(fill="x", pady=(0, 6))
        lbl_rep_head = _rt.ttk.Label(
            rep_bar, text=self.tr("t1_report_title"), style="SurfaceBold.TLabel"
        )
        lbl_rep_head.pack(side="left")
        self._register_i18n_widget(lbl_rep_head, "t1_report_title")
        btn_copy_rep = _rt.ttk.Button(
            rep_bar,
            text=self.tr("report_copy_btn"),
            command=self._copy_activity_report,
            style="Compact.TButton",
        )
        btn_copy_rep.pack(side="right")
        self._register_i18n_widget(btn_copy_rep, "report_copy_btn")
        self.add_tooltip(btn_copy_rep, "tip_report_copy")

        f_rep = _rt.ttk.Frame(self.report_panel, style="Surface.TFrame")
        f_rep.pack(fill="both", expand=True)
        report_font = self._get_ui_font(9)
        report_scroll = _rt.ttk.Scrollbar(f_rep, orient="vertical")
        report_scroll.pack(side="right", fill="y")
        self.txt_report = _rt.tk.Text(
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
        kpi_bar = _rt.ttk.Frame(right_panel, style="Surface.TFrame")
        kpi_bar.pack(fill="x", pady=(0, 8))
        for col in range(4):
            kpi_bar.columnconfigure(col, weight=1, uniform="kpi")

        self._kpi_vars = {
            "k": _rt.tk.StringVar(value="—"),
            "spread": _rt.tk.StringVar(value="—"),
            "qrange": _rt.tk.StringVar(value="—"),
            "points": _rt.tk.StringVar(value="—"),
        }
        kpi_specs = (
            ("k", "kpi_k_label", "KpiAccent.TLabel"),
            ("spread", "kpi_spread_label", "KpiValue.TLabel"),
            ("qrange", "kpi_qrange_label", "KpiValue.TLabel"),
            ("points", "kpi_points_label", "KpiValue.TLabel"),
        )
        for idx, (metric_key, label_key, value_style) in enumerate(kpi_specs):
            tile_outer = _rt.tk.Frame(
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
            tile = _rt.ttk.Frame(tile_outer, style="Surface.TFrame", padding=(7, 5))
            tile.pack(fill="both", expand=True, padx=1, pady=1)
            lbl_m = _rt.ttk.Label(tile, text=self.tr(label_key), style="KpiLabel.TLabel")
            lbl_m.pack(anchor="w")
            self._register_i18n_widget(lbl_m, label_key)
            _rt.ttk.Label(
                tile, textvariable=self._kpi_vars[metric_key], style=value_style
            ).pack(anchor="w", pady=(2, 0))

        lbl_plot_tip = _rt.ttk.Label(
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
        if hasattr(_rt.saxs_mpl_style, "render_empty_calibration_placeholder"):
            self._empty_plot_title, self._empty_plot_body = (
                _rt.saxs_mpl_style.render_empty_calibration_placeholder(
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

        if _rt.get_reference_data is not None:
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
                i_user = _rt._profile_intensity(prof)
                return _rt.get_reference_data(key, q_user=q_user, i_user=i_user)
            elif key == "Water_20C":
                temp_c = self.t1_water_temp.get()
                return _rt.get_reference_data(key, temperature_C=temp_c)
            else:
                return _rt.get_reference_data(key)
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
        fs = _rt.filedialog.askopenfilenames(filetypes=[("Image", "*.tif *.tiff *.edf *.cbf")])
        if not fs:
            return
        self.global_vars["bg_path"].set(";".join(fs))
        self.on_load_bg_t1(fs[0])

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
        if _rt._core_write_calibration_record is None:
            raise RuntimeError("calibration record support is unavailable")
        return _rt._core_write_calibration_record(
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
        if _rt._core_read_calibration_record is None:
            raise RuntimeError("calibration record support is unavailable")
        loaded = _rt._core_read_calibration_record(path)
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
        if _rt.normalize_detector_frame is None or _rt.validate_blank_transmission is None:
            raise RuntimeError("shared detector reduction support is unavailable")
        nets = []
        norms = []
        used_paths = []
        records = []
        dark = np.asarray(d_dark, dtype=np.float64)

        for bg_path in bg_paths:
            loaded = _rt._workbench_load_detector_image(bg_path)
            d_bg = np.asarray(loaded.data, dtype=np.float64)
            self._assert_same_shape(d_bg, dark, "bg", "dark")
            if ref_shape is not None and tuple(d_bg.shape) != tuple(ref_shape):
                raise ValueError(f"BG 尺寸不匹配: {d_bg.shape} vs {ref_shape}")

            exp, mon, trans = self.parse_header(bg_path, header_dict=loaded.header)
            exp_use = exp if exp is not None else fallback_triplet[0]
            mon_use = mon if mon is not None else fallback_triplet[1]
            trans_use = trans if trans is not None else fallback_triplet[2]
            _rt.validate_blank_transmission(trans_use)
            normalized = _rt.normalize_detector_frame(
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

            ai = _rt.pyFAI.load(files["poni"])
            d_std = _rt._workbench_load_detector_pixels(files["std"])
            d_dark = _rt._workbench_load_detector_pixels(files["dark"])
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
            if _rt.normalize_detector_frame is None:
                raise RuntimeError("shared detector reduction support is unavailable")
            cal_compute_policy = _rt.resolve_compute_policy("auto")
            std_frame = _rt.normalize_detector_frame(
                d_std,
                d_dark,
                image_exposure_s=p["std_exp"],
                dark_exposure_s=dark_exposure_s,
                monitor=p["std_i0"],
                transmission=p["std_t"],
                monitor_mode=monitor_mode,
                policy=cal_compute_policy,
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
            res, _cal_resolved = _rt.integrate1d_with_policy(
                ai,
                img_net,
                1000,
                requested_method=None,
                compute="auto",
                policy=cal_compute_policy,
                unit="q_A^-1",
                **calibration_integration_kwargs,
            )

            integration_method_used = str(
                getattr(res, "method_called", None)
                or getattr(res, "method", None)
                or "pyFAI.integrate1d:auto"
            )
            integration_engine_version = str(
                getattr(_rt.pyFAI, "version", None)
                or getattr(_rt.pyFAI, "__version__", None)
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
                k_res = _rt.estimate_k_factor_robust(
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
                k_res = _rt.estimate_k_factor_robust(**estimate_kwargs)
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

            if k_val <= 0:
                raise ValueError(f"计算得到的 K <= 0 ({k_val})，请检查本底缩放和参数。")

            if _rt.CalibrationContext is None:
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
                if _rt.builtin_reference_identity is None:
                    raise RuntimeError("built-in reference identity support is unavailable")
                reference_identity = _rt.builtin_reference_identity(
                    std_key,
                    water_temperature_C=water_temperature_c,
                )
                reference_model_id = reference_identity.model_id
                reference_model_version = reference_identity.model_version
                reference_canonical_sha256 = reference_identity.canonical_sha256
            else:
                if _rt.canonical_reference_sha256 is None:
                    raise RuntimeError("canonical reference hashing support is unavailable")
                reference_model_id = "EXTERNAL_REFERENCE_CURVE"
                reference_model_version = "canonical-float64-v1"
                reference_canonical_sha256 = _rt.canonical_reference_sha256(q_ref, i_ref)

            calibration_context = _rt.CalibrationContext(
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
            colors = _rt.saxs_mpl_style.SCIENCE_COLORS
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
            if hasattr(_rt.saxs_mpl_style, "style_canvas_for_theme"):
                _rt.saxs_mpl_style.style_canvas_for_theme(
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
                hasattr(_rt.CalibrationContext, "from_dict")
                and _rt.CalibrationContext.from_dict(context_readback) != calibration_context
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
            validated_record = _rt._core_read_calibration_record(record_path)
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
            base = _rt.Path(standard_text).expanduser().parent
        else:
            base = _rt.Path.cwd()
        out_dir = base / "saxsabs_calibration_outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def get_k_history_path(self, standard_path=None):
        current = getattr(self, "_last_k_history_path", None)
        if current:
            return _rt.Path(current)
        standard_text = str(standard_path or "").strip()
        if not standard_text and hasattr(self, "t1_files"):
            try:
                standard_text = self.t1_files["std"].get()
            except Exception:
                standard_text = ""
        if standard_text:
            return self.get_calibration_output_dir(standard_text) / "k_factor_history.csv"
        legacy = _rt.Path(__file__).resolve().parent / "k_factor_history.csv"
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
                CalibrationTabMixin._history_relative_path(item, history_dir)
                for item in text.split(";")
                if item.strip()
            )
        path = _rt.Path(text).expanduser()
        if not path.is_absolute():
            path = (_rt.Path.cwd() / path).resolve()
        try:
            relative = _rt.os.path.relpath(path, start=_rt.Path(history_dir).resolve())
        except ValueError:
            return str(path)
        return relative.replace(_rt.os.sep, "/")

    @staticmethod
    def _write_k_history_atomic(frame, history_path):
        history_path = _rt.Path(history_path)
        temporary = history_path.with_name(
            f".{history_path.name}.{uuid.uuid4().hex}.tmp"
        )
        try:
            frame.to_csv(temporary, index=False, encoding="utf-8-sig")
            with temporary.open("r+b") as stream:
                _rt.os.fsync(stream.fileno())
            _rt.os.replace(temporary, history_path)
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
            output_dir = _rt.Path(output_dir)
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
