"""Theme, style, widget lifecycle, i18n, tooltips, status, and figure export helpers."""

from __future__ import annotations

import math
import sys

from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk

from . import _runtime as _rt
from ._runtime import (
    OUTPUT_FORMAT_TOKENS,
    WORKBENCH_MIN_SIZE,
)
from .i18n import I18N


class WorkbenchUIHelpersMixin:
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
            target.set(_rt.Path(parts[0]).name)
        else:
            target.set(f"{_rt.Path(parts[0]).name} (+{len(parts) - 1})")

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
            if not _rt.theme_backend_available():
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
        display_var = _rt.tk.StringVar(value=self._output_format_label(token_var.get()))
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
        _rt.messagebox.showinfo(self.tr(title_key), message)

    def show_error(self, title_key, message):
        _rt.messagebox.showerror(self.tr(title_key), message)

    def show_warning(self, title_key, message):
        _rt.messagebox.showwarning(self.tr(title_key), message)

    def confirm_action(self, message_key):
        return _rt.messagebox.askyesno(self.tr("confirm_clear_title"), self.tr(message_key))

    def set_style(self, *, initialize_theme=False):
        if initialize_theme:
            _rt.apply_ios_theme(self.root)
        style = _rt.ttk.Style(self.root)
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
            _rt.tkfont.nametofont(name, root=self.root).configure(family=family, size=9)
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
        badge = _rt.tk.Label(parent, **kwargs)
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
        if hasattr(_rt.saxs_mpl_style, "style_canvas_for_theme"):
            _rt.saxs_mpl_style.style_canvas_for_theme(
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
        if isinstance(widget, _rt.tk.Text):
            widget.configure(insertbackground=colors["text"])
        if isinstance(widget, _rt.tk.Listbox):
            widget.configure(font=self._get_ui_font(), activestyle="none", exportselection=False)

    def _get_ui_font(self, size=9, weight="normal", prefer_chinese=False):
        # Tk silently substitutes unknown families; creating a Font is not an availability test.
        available = set(_rt.tkfont.families(root=self.root))
        candidates = (
            ["Microsoft YaHei UI", "Microsoft YaHei", "Noto Sans CJK SC", "Segoe UI",
             "Noto Sans", "DejaVu Sans", "Helvetica"]
            if prefer_chinese or sys.platform == "win32" else
            ["Noto Sans CJK SC", "Noto Sans", "DejaVu Sans", "Helvetica", "Arial"]
        )
        family = next((name for name in candidates if name in available),
                      _rt.tkfont.nametofont("TkDefaultFont", root=self.root).actual("family"))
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
            if isinstance(widget, _rt.tk.Text):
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
        _rt.matplotlib.rcParams.update({"figure.facecolor": colors["surface"],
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
            if hasattr(_rt.saxs_mpl_style, "style_canvas_for_theme"):
                _rt.saxs_mpl_style.style_canvas_for_theme(figure, colors, is_dark=is_dark)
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
        canvas = _rt.tk.Canvas(parent, highlightthickness=0, borderwidth=0,
                           bg=self._ui_colors["background"], yscrollincrement=24)
        vsb = _rt.ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        inner = _rt.ttk.Frame(canvas)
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
        if not isinstance(event.widget, _rt.tk.Misc):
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
        dock_shell = _rt.ttk.Frame(parent, style="Dock.TFrame")
        dock_shell.pack(side="bottom", fill="x")
        top_line = _rt.tk.Frame(
            dock_shell, height=1, background=self._ui_colors["border"], highlightthickness=0
        )
        top_line.pack(fill="x")
        self._themed_hairlines.append(top_line)

        dock = _rt.ttk.Frame(dock_shell, style="Dock.TFrame", padding=(14, 9))
        dock.pack(fill="x")
        dock.columnconfigure(0, weight=1)

        status_holder = _rt.ttk.Frame(dock, style="Dock.TFrame")
        status_holder.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        status_holder.columnconfigure(1, weight=1)

        badge_var = _rt.tk.StringVar(value=self.tr("badge_unchecked"))
        badge = self._make_badge(status_holder, textvariable=badge_var, variant="neutral")
        badge.grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.add_tooltip(badge, "tip_workflow_badge")
        self._workflow_badges[tab] = (badge, badge_var)

        status = _rt.tk.StringVar(value=self.tr("workflow_unchecked"))
        label = _rt.ttk.Label(status_holder, textvariable=status, style="Workflow.TLabel", justify="left")
        label.grid(row=0, column=1, sticky="ew")
        self._wrap_label(label)
        self._workflow_status_vars[tab] = status
        self._workflow_status_labels[tab] = label
        self._workflow_display_states[tab] = "unchecked"

        report = _rt.ttk.Button(
            dock,
            text=self.tr("view_report"),
            command=self._show_activity_report,
            style="Secondary.TButton",
        )
        report.grid(row=0, column=1, padx=(0, 6))
        self._register_i18n_widget(report, "view_report")

        check = _rt.ttk.Button(
            dock,
            text=self.tr(f"{tab}_check_btn"),
            command=check_command,
            style="Secondary.TButton",
        )
        check.grid(row=0, column=2, padx=(0, 6))
        self._register_i18n_widget(check, f"{tab}_check_btn")
        self.add_tooltip(check, f"tip_{tab}_check")

        run = _rt.ttk.Button(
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

        progress = _rt.ttk.Progressbar(dock, mode="determinate")
        progress.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(7, 0))
        setattr(self, "prog_bar" if tab == "t2" else "t3_prog_bar", progress)

    def _make_queue_listbox(self, parent, height):
        frame = _rt.ttk.Frame(parent, style="Surface.TFrame")
        frame.pack(fill="both", expand=True, padx=4, pady=(4, 2))
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        vertical = _rt.ttk.Scrollbar(frame, orient="vertical")
        horizontal = _rt.ttk.Scrollbar(frame, orient="horizontal")
        queue = _rt.tk.Listbox(frame, height=height, xscrollcommand=horizontal.set,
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
        button = _rt.ttk.Button(section, style="Secondary.TButton")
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
        tt = _rt.ToolTip(widget, resolved)
        self._tooltips.append(tt)
        if is_key:
            if not hasattr(self, "_i18n_tooltips"):
                self._i18n_tooltips = []
            self._i18n_tooltips.append((tt, text_or_key))

    def add_hint(self, parent, text_or_key, wraplength=420):
        lang_pack = I18N.get("en", {})
        is_key = text_or_key in lang_pack
        resolved = self.tr(text_or_key) if is_key else text_or_key
        lbl = _rt.ttk.Label(parent, text=f"{self.tr('hint_prefix')}: {resolved}", style="Hint.TLabel", justify="left", wraplength=wraplength)
        lbl.pack(fill="x", padx=4, pady=(2, 5))
        self._wrap_label(lbl)
        if is_key:
            if not hasattr(self, "_i18n_hints"):
                self._i18n_hints = []
            self._i18n_hints.append((lbl, text_or_key))
        return lbl

    def _plot_preset_options(self):
        return [(key, label) for key, label in _rt.saxs_mpl_style.preset_choices()]

    def _plot_preset_labels(self):
        return [label for _, label in self._plot_preset_options()]

    def _plot_preset_key_from_label(self, label):
        for key, preset_label in self._plot_preset_options():
            if preset_label == label:
                return key
        return "publication"

    def _new_figure(self, preset="raw_inspection", **kwargs):
        return _rt.saxs_mpl_style.create_figure(preset=preset, **kwargs)

    def _style_axis_for_publication(self, ax, preset="publication", xlabel=None, ylabel=None, *, grid=False):
        _rt.saxs_mpl_style.style_axes(ax, preset=preset, xlabel=xlabel, ylabel=ylabel, grid=grid)
        _rt.saxs_mpl_style.style_legend(ax, preset=preset)
        return ax

    def _add_figure_export_bar(self, parent, fig_getter, default_name):
        bar = _rt.ttk.Frame(parent, style="Surface.TFrame", padding=(0, 2, 0, 6))
        bar.pack(fill="x")

        preset_var = _rt.tk.StringVar(value=_rt.saxs_mpl_style.PRESET_LABELS["publication"])
        fmt_var = _rt.tk.StringVar(value="png")

        lbl_preset = _rt.ttk.Label(bar, text=self.tr("plot_preset_label"), style="SurfaceHint.TLabel")
        self._register_i18n_widget(lbl_preset, "plot_preset_label")

        preset_combo = _rt.ttk.Combobox(
            bar,
            textvariable=preset_var,
            values=self._plot_preset_labels(),
            state="readonly",
            width=18,
        )

        lbl_fmt = _rt.ttk.Label(bar, text=self.tr("plot_format_label"), style="SurfaceHint.TLabel")
        self._register_i18n_widget(lbl_fmt, "plot_format_label")

        fmt_combo = _rt.ttk.Combobox(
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

        btn_export = _rt.ttk.Button(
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
                self.txt_report.insert(_rt.tk.END, line + "\n")
            finally:
                self.txt_report.configure(state="disabled")
            if tag:
                end_idx = self.txt_report.index(_rt.tk.END)
                self.txt_report.tag_add(tag, start_idx, end_idx)
            self.txt_report.see(_rt.tk.END)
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

    def add_file_row(self, p, label_text, v, pat, cmd=None, label_key=None, *, compact=False):
        key = label_key or (label_text if label_text in I18N.get("en", {}) else None)
        display_text = self.tr(key) if key else label_text
        f = _rt.ttk.Frame(p)
        f.pack(fill="x", pady=2 if compact else 3)
        if compact:
            input_row = _rt.ttk.Frame(f)
            input_row.pack(fill="x")
            lbl = _rt.ttk.Label(input_row, text=display_text, anchor="w", width=16)
            lbl.pack(side="left", padx=(0, 4))
        else:
            lbl = _rt.ttk.Label(f, text=display_text, anchor="w", justify="left")
            lbl.pack(fill="x", pady=(0, 2))
            self._wrap_label(lbl)
            input_row = _rt.ttk.Frame(f)
            input_row.pack(fill="x")
        if key:
            self._register_i18n_widget(lbl, key)
        ent = _rt.ttk.Entry(input_row, textvariable=v, width=8 if compact else 20)
        ent.pack(side="left", fill="x", expand=True, padx=(0, 4))

        def b():
            fp = _rt.filedialog.askopenfilename(filetypes=[("File", pat)])
            if fp:
                v.set(fp)
                if cmd:
                    cmd(fp)

        btn = _rt.ttk.Button(input_row, text="…", width=3, command=b)
        btn.pack(side="left")
        self.add_tooltip(btn, "tip_browse_file")
        return {"frame": f, "input_row": input_row, "label": lbl, "entry": ent, "button": btn}

    def add_dir_row(self, p, label_text, v, label_key=None, *, compact=False):
        key = label_key or (label_text if label_text in I18N.get("en", {}) else None)
        display_text = self.tr(key) if key else label_text
        f = _rt.ttk.Frame(p)
        f.pack(fill="x", pady=2 if compact else 3)
        if compact:
            input_row = _rt.ttk.Frame(f)
            input_row.pack(fill="x")
            lbl = _rt.ttk.Label(input_row, text=display_text, anchor="w", width=12)
            lbl.pack(side="left", padx=(0, 4))
        else:
            lbl = _rt.ttk.Label(f, text=display_text, anchor="w", justify="left")
            lbl.pack(fill="x", pady=(0, 2))
            self._wrap_label(lbl)
            input_row = _rt.ttk.Frame(f)
            input_row.pack(fill="x")
        if key:
            self._register_i18n_widget(lbl, key)
        ent = _rt.ttk.Entry(input_row, textvariable=v)
        ent.pack(side="left", fill="x", expand=True, padx=(0, 4))

        def b():
            dp = _rt.filedialog.askdirectory()
            if dp:
                v.set(dp)

        btn = _rt.ttk.Button(input_row, text="…", width=3, command=b)
        btn.pack(side="left")
        self.add_tooltip(btn, "tip_browse_dir")
        return {"frame": f, "input_row": input_row, "label": lbl, "entry": ent, "button": btn}

    def add_grid_entry(self, p, v, r, c):
        e = _rt.ttk.Entry(p, textvariable=v, width=8, justify="center")
        e.grid(row=r, column=c, padx=3, pady=3, sticky="ew")
        return e
