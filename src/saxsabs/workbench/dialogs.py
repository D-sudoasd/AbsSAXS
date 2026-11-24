"""Modal dialogs and 2D preview windows (mu calculator, K history, profiles, previews, figure export)."""

from __future__ import annotations

import json
import math
import traceback
import uuid

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
import numpy as np
import pandas as pd

from . import _runtime as _rt
from ._runtime import HC_KEV_A


class WorkbenchDialogsMixin:
    def _browse_calibration_record(self):
        path = _rt.filedialog.askopenfilename(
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
        path = _rt.filedialog.asksaveasfilename(
            title=self.tr("plot_export_title"),
            defaultextension=f".{fmt}",
            initialfile=f"{default_name}.{fmt}",
            filetypes=filetypes,
        )
        if not path:
            return
        try:
            out = _rt.saxs_mpl_style.save_figure(fig, path, preset=preset_key)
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

        top = _rt.tk.Toplevel(self.root)
        top.title(self.tr("title_k_history"))
        top.geometry("980x640")
        top.configure(background=self._ui_colors["background"])

        upper = _rt.ttk.Frame(top, padding=(12, 10, 12, 6))
        upper.pack(fill="both", expand=True)
        lower = _rt.ttk.Frame(top, padding=(12, 0, 12, 12))
        lower.pack(fill="both", expand=True)

        fig = self._new_figure("raw_inspection", figsize=(7.2, 3.4))
        ax = fig.add_subplot(111)
        x = np.arange(len(df))
        y = pd.to_numeric(df["K_Factor"], errors="coerce").to_numpy(dtype=np.float64)
        e = pd.to_numeric(df.get("K_Std", np.nan), errors="coerce").to_numpy(dtype=np.float64)
        colors = _rt.saxs_mpl_style.SCIENCE_COLORS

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

        txt = _rt.tk.Text(lower, font=self._get_ui_font(9), padx=10, pady=8)
        txt.pack(fill="both", expand=True)
        self._register_native_widget(txt)
        show_cols = [c for c in ["Timestamp", "Norm_Mode", "SolidAngle_On", "K_Factor", "K_Std", "RelStd_pct", "PointsUsed", "Q_Min", "Q_Max"] if c in df.columns]
        txt.insert(_rt.tk.END, df[show_cols].to_string(index=False))
        txt.configure(state="disabled")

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

        return _rt.filedialog.askopenfilename(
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

        ai = _rt.pyFAI.load(poni_path)
        data = _rt._workbench_load_detector_pixels(sample_path)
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

            top = _rt.tk.Toplevel(self.root)
            top.title(self.tr("title_iq_preview").format(name=_rt.Path(ctx['sample_path']).name))
            top.configure(background=self._ui_colors["background"])
            info = _rt.ttk.Label(
                top,
                text=(
                    self.tr("info_iq_line1").format(name=_rt.Path(ctx['sample_path']).name, mode=mode_desc, pct=np.mean(iq_mask)*100) + "\n"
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
            _rt.saxs_mpl_style.style_legend(ax, preset="raw_inspection", loc="upper right")

            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            _rt.saxs_mpl_style.style_colorbar(cb, preset="raw_inspection", label="Intensity (clipped)")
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

            top = _rt.tk.Toplevel(self.root)
            top.title(self.tr("title_ichi_preview").format(name=_rt.Path(ctx['sample_path']).name))
            top.configure(background=self._ui_colors["background"])
            info = _rt.ttk.Label(
                top,
                text=(
                    self.tr("info_ichi_line1").format(name=_rt.Path(ctx['sample_path']).name, qmin=qmin, qmax=qmax, pct=np.mean(q_mask)*100) + "\n"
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
            _rt.saxs_mpl_style.style_legend(ax, preset="raw_inspection", loc="upper right")

            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            _rt.saxs_mpl_style.style_colorbar(cb, preset="raw_inspection", label="Intensity (clipped)")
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
        top = _rt.tk.Toplevel(self.root)
        top.title(self.tr("title_mu_tool"))
        top.configure(background=self._ui_colors["background"])
        if _rt.choose_initial_window_geometry is not None:
            geometry = _rt.choose_initial_window_geometry(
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
        source_var = _rt.tk.StringVar(value=next(iter(source_choices)))
        frm_source = _rt.ttk.LabelFrame(
            content, text=self.tr("lbl_mu_data_source"), style="Group.TLabelframe"
        )
        frm_source.pack(fill="x", padx=10, pady=(8, 4))
        cb_source = _rt.ttk.Combobox(
            frm_source,
            values=tuple(source_choices),
            textvariable=source_var,
            state="readonly",
            width=44,
        )
        cb_source.pack(fill="x", padx=2, pady=3)
        self._style_card_tree(frm_source)

        # --- Energy / wavelength ---
        frm_energy = _rt.ttk.LabelFrame(
            content, text=self.tr("lbl_mu_energy"), style="Group.TLabelframe"
        )
        frm_energy.pack(fill="x", padx=10, pady=4)

        energy_var = _rt.tk.DoubleVar(value=30.0)
        wl_var = _rt.tk.DoubleVar(value=round(HC_KEV_A / 30.0, 4))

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

        row_e = _rt.ttk.Frame(frm_energy)
        row_e.pack(fill="x", pady=2)
        _rt.ttk.Label(row_e, text="E (keV):").pack(side="left", padx=4)
        e_energy = _rt.ttk.Entry(row_e, textvariable=energy_var, width=10)
        e_energy.pack(side="left")
        e_energy.bind("<FocusOut>", _sync_wl)
        _rt.ttk.Label(row_e, text=self.tr("lbl_mu_energy_or_wl")).pack(side="left", padx=(12, 4))
        e_wl = _rt.ttk.Entry(row_e, textvariable=wl_var, width=10)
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
        frm_mat = _rt.ttk.LabelFrame(content, text=self.tr("lbl_mu_preset"))
        frm_mat.pack(fill="x", padx=8, pady=4)

        elam_preset_payloads = {}
        if _rt.MATERIAL_PRESETS:
            for key in _rt.MATERIAL_PRESETS:
                display_name, composition, density = _rt.MATERIAL_PRESETS[key]
                elam_preset_payloads[display_name] = {
                    "composition": dict(composition),
                    "density": float(density),
                    "material_key": str(key),
                    "material_name": str(display_name),
                }
        nist_preset_payloads = {}
        for spec in (_rt.NOMINAL_MATERIALS or {}).values():
            nist_preset_payloads[f"{spec.display_name} [NIST nominal]"] = {
                "composition": spec.composition_dict(),
                "density": None,
                "material_key": spec.key,
                "material_name": spec.display_name,
            }
        preset_payloads = dict(nist_preset_payloads)
        preset_names = list(preset_payloads)
        preset_var = _rt.tk.StringVar(value=preset_names[0] if preset_names else "")
        cb_preset = _rt.ttk.Combobox(frm_mat, values=preset_names, textvariable=preset_var, width=30, state="readonly")
        cb_preset.pack(side="left", padx=4, pady=4)
        if preset_names:
            cb_preset.current(0)

        # --- Density ---
        rho_var = _rt.tk.StringVar(value="")
        row_rho = _rt.ttk.Frame(frm_mat)
        row_rho.pack(fill="x", pady=2)
        _rt.ttk.Label(row_rho, text=self.tr("lbl_mu_density")).pack(side="left", padx=4)
        e_rho = _rt.ttk.Entry(row_rho, textvariable=rho_var, width=8)
        e_rho.pack(side="left")
        porosity_var = _rt.tk.BooleanVar(value=False)
        cb_porosity = _rt.ttk.Checkbutton(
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
        frm_comp = _rt.ttk.LabelFrame(content, text=self.tr("lbl_mu_custom_comp"))
        frm_comp.pack(fill="x", padx=8, pady=4)

        comp_var = _rt.tk.StringVar(value="")
        _rt.ttk.Label(
            frm_comp,
            text="wt fractions or wt% (sum = 1 or 100), e.g. Ti:90, Al:6, V:4",
        ).pack(anchor="w", padx=4)
        e_comp = _rt.ttk.Entry(frm_comp, textvariable=comp_var, width=50)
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
        frm_res = _rt.ttk.LabelFrame(content, text=self.tr("lbl_mu_contrib"))
        frm_res.pack(fill="both", expand=True, padx=8, pady=4)

        result_text = _rt.tk.Text(frm_res, height=8, width=55, state="disabled", font=self._get_ui_font(9))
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
                        _rt.calculate_material_attenuation is None
                        or _rt.calculate_nominal_material_attenuation is None
                        or _rt.identify_nominal_material is None
                        or _rt.NIST_30_KEV_TABLE is None
                        or _rt.parse_weight_composition_string is None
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
                    comp = _rt.parse_weight_composition_string(comp_str)
                    matched_material = _rt.identify_nominal_material(comp)
                    if matched_material is not None:
                        nist_result = _rt.calculate_nominal_material_attenuation(
                            matched_material.key,
                            porosity_risk=bool(porosity_var.get()),
                        )
                    else:
                        nist_result = _rt.calculate_material_attenuation(
                            comp,
                            composition_basis=_rt.WT_FRACTION_BASIS,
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
                    if _rt.provenance_sha256 is not None:
                        payload["provenance_sha256"] = _rt.provenance_sha256(payload)

                    result_text.config(state="normal")
                    result_text.delete("1.0", "end")
                    result_text.insert(
                        "end", f"NIST snapshot: {_rt.NIST_30_KEV_TABLE.snapshot_id}\n"
                    )
                    result_text.insert(
                        "end", f"table SHA-256: {_rt.NIST_30_KEV_TABLE.fingerprint()}\n"
                    )
                    result_text.insert(
                        "end", f"composition basis = {_rt.WT_FRACTION_BASIS}\n"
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
                    if _rt.format_mu_for_batch is not None:
                        self.t2_mu.set(
                            _rt.format_mu_for_batch(nist_result.linear_attenuation_cm_inv)
                        )
                    else:
                        self.t2_mu.set(
                            format(nist_result.linear_attenuation_cm_inv, ".12g")
                        )
                    _mark_mu_result_current(payload)
                    return

                if _rt.calculate_mu is None:
                    raise ImportError("xraydb 未安装，无法计算。")

                comp = _rt.parse_composition_string(comp_str)
                rho = float(rho_var.get())
                res = _rt.calculate_mu(comp, rho, e_keV)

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

                if _rt.format_mu_for_batch is not None:
                    self.t2_mu.set(_rt.format_mu_for_batch(res.mu_linear_cm_inv))
                else:
                    self.t2_mu.set(format(res.mu_linear_cm_inv, ".12g"))
                payload = {
                    "schema": "saxsabs.material_attenuation.diagnostic.v1",
                    "parameter_source": "xraydb_elam_diagnostic",
                    "xraydb_version": _rt.XRAYDB_VERSION,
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
                if _rt.provenance_sha256 is not None:
                    payload["provenance_sha256"] = _rt.provenance_sha256(payload)
                _mark_mu_result_current(payload)
            except Exception as exc:
                self.show_error("msg_input_error_title", self.tr("msg_mu_fail").format(e=exc))

        def export_provenance():
            payload = latest_provenance["payload"]
            if payload is None:
                _rt.messagebox.showwarning(
                    self.tr("msg_warning_title"),
                    self.tr("msg_mu_export_requires_calculation"),
                    parent=top,
                )
                return
            current_poni = self._current_mu_poni_snapshot()
            if not self._mu_payload_geometry_is_current(payload, current_poni):
                _invalidate_mu_result(show_message=True)
                _rt.messagebox.showwarning(
                    self.tr("msg_warning_title"),
                    self.tr("msg_mu_geometry_changed"),
                    parent=top,
                )
                return
            target = _rt.filedialog.asksaveasfilename(
                parent=top,
                title=self.tr("title_mu_export"),
                defaultextension=".json",
                filetypes=[("JSON", "*.json"), ("All files", "*.*")],
                initialfile="material_attenuation_provenance.json",
            )
            if not target:
                return
            target_path = _rt.Path(target)
            temporary = target_path.with_name(
                f".{target_path.name}.{uuid.uuid4().hex}.tmp"
            )
            try:
                temporary.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
                    + "\n",
                    encoding="utf-8",
                )
                _rt.os.replace(temporary, target_path)
            finally:
                if temporary.exists():
                    temporary.unlink()
            _rt.messagebox.showinfo(
                self.tr("title_mu_export"),
                self.tr("msg_mu_export_success").format(path=target_path),
                parent=top,
            )

        row_actions = _rt.ttk.Frame(content)
        row_actions.pack(fill="x", padx=10, pady=10)
        _rt.ttk.Button(
            row_actions,
            text=self.tr("btn_mu_apply"),
            command=do_calc,
            style="PrimaryAction.TButton",
        ).pack(side="left", expand=True, fill="x", padx=(0, 6))
        export_button["widget"] = _rt.ttk.Button(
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
            except (AttributeError, _rt.tk.TclError):
                pass

        top.bind("<Destroy>", _remove_poni_trace, add="+")

    def open_profile_manager(self):
        """Open the reusable Calibration Profiles & Workflow Presets dialog."""
        top = _rt.tk.Toplevel(self.root)
        top.title(self.tr("profile_dialog_title"))
        top.configure(background=self._ui_colors["background"])
        top.geometry("560x420")
        top.minsize(480, 360)

        body = _rt.ttk.Frame(top, padding=(14, 12))
        body.pack(fill="both", expand=True)

        # Card 1: Reusable JSON Profile
        f_prof = _rt.ttk.LabelFrame(
            body, text=self.tr("profile_section_file"), style="Group.TLabelframe"
        )
        f_prof.pack(fill="x", pady=(0, 10))
        name_var = _rt.tk.StringVar(value="Beamtime Profile")
        desc_var = _rt.tk.StringVar(value="")

        grid = _rt.ttk.Frame(f_prof)
        grid.pack(fill="x", pady=(2, 6))
        grid.columnconfigure(1, weight=1)
        _rt.ttk.Label(grid, text=self.tr("profile_name_label")).grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=3
        )
        e_name = _rt.ttk.Entry(grid, textvariable=name_var)
        e_name.grid(row=0, column=1, sticky="ew", pady=3)
        self.add_tooltip(e_name, "tip_profile_save")
        _rt.ttk.Label(grid, text=self.tr("profile_desc_label")).grid(
            row=1, column=0, sticky="w", padx=(0, 8), pady=3
        )
        e_desc = _rt.ttk.Entry(grid, textvariable=desc_var)
        e_desc.grid(row=1, column=1, sticky="ew", pady=3)
        self.add_tooltip(e_desc, "tip_profile_save")

        prof_btns = _rt.ttk.Frame(f_prof)
        prof_btns.pack(fill="x", pady=(4, 0))

        def _do_save():
            fp = _rt.filedialog.asksaveasfilename(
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
            fp = _rt.filedialog.askopenfilename(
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

        btn_save = _rt.ttk.Button(
            prof_btns,
            text=self.tr("profile_save_btn"),
            command=_do_save,
            style="PrimaryAction.TButton",
        )
        btn_save.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.add_tooltip(btn_save, "tip_profile_save")

        btn_load = _rt.ttk.Button(
            prof_btns,
            text=self.tr("profile_load_btn"),
            command=_do_load,
            style="Secondary.TButton",
        )
        btn_load.pack(side="left", fill="x", expand=True, padx=(6, 0))
        self.add_tooltip(btn_load, "tip_profile_load")
        self._style_card_tree(f_prof)

        # Card 2: Quick Workflow Presets
        f_pre = _rt.ttk.LabelFrame(
            body, text=self.tr("profile_section_presets"), style="Group.TLabelframe"
        )
        f_pre.pack(fill="both", expand=True)
        preset_keys = ("iso_2d", "aniso_2d", "cal2d_pkg", "ext_1d")
        for key in preset_keys:
            row = _rt.ttk.Frame(f_pre)
            row.pack(fill="x", pady=3)
            _rt.ttk.Label(row, text=self.tr(f"preset_{key}"), anchor="w").pack(
                side="left", fill="x", expand=True, padx=(0, 8)
            )
            btn_apply = _rt.ttk.Button(
                row,
                text=self.tr("profile_apply_preset_btn"),
                command=lambda pk=key: (self.apply_workflow_preset(pk), top.destroy()),
                style="Secondary.TButton",
            )
            btn_apply.pack(side="right")
            self.add_tooltip(btn_apply, "tip_profile_preset")
        self._style_card_tree(f_pre)
