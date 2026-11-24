"""Main SAXSAbs desktop workbench application class and CLI entrypoint."""

from __future__ import annotations

import argparse

from . import _runtime as _rt
from ._runtime import (
    APP_NAME,
    APP_VERSION,
    HC_KEV_A,
    SUPPORTED_LANGUAGES,
    WORKBENCH_MIN_SIZE,
)
from .dialogs import WorkbenchDialogsMixin
from .helpers import WorkbenchScientificHelpersMixin
from .tab_batch import BatchTabMixin
from .tab_calibration import CalibrationTabMixin
from .tab_external1d import External1DTabMixin
from .ui_helpers import WorkbenchUIHelpersMixin


class SAXSAbsWorkbenchApp(
    CalibrationTabMixin,
    BatchTabMixin,
    External1DTabMixin,
    WorkbenchDialogsMixin,
    WorkbenchUIHelpersMixin,
    WorkbenchScientificHelpersMixin,
):
    def __init__(self, root, language="en"):
        # Select the interactive backend only when a real Tk workbench is starting.
        _rt.matplotlib.use("TkAgg")
        self.root = root
        self.language = (language or "en").strip().lower()
        if self.language not in SUPPORTED_LANGUAGES:
            self.language = "en"
        self.root.title(self.tr("app_title"))
        geometry = None
        if _rt.choose_initial_window_geometry is not None:
            geometry = _rt.choose_initial_window_geometry(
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
        _rt.saxs_mpl_style.apply_nature_style("raw_inspection")
        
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
        self._header_shell = _rt.ttk.Frame(self.root, style="Header.TFrame", padding=(14, 10, 14, 10))
        self._header_shell.pack(fill="x")
        self._header_shell.columnconfigure(1, weight=1)

        brand_bar = _rt.tk.Frame(
            self._header_shell,
            width=4,
            background=self._ui_colors["accent"],
            highlightthickness=0,
            borderwidth=0,
        )
        brand_bar.grid(row=0, column=0, rowspan=2, sticky="ns", padx=(0, 11), pady=(2, 2))
        self._themed_brand_bars.append(brand_bar)

        title_row = _rt.ttk.Frame(self._header_shell, style="Header.TFrame")
        title_row.grid(row=0, column=1, sticky="w")
        self.lbl_header_title = _rt.ttk.Label(
            title_row, text=self.tr("header_title"), style="HeaderTitle.TLabel"
        )
        self.lbl_header_title.pack(side="left")
        self._version_badge = self._make_badge(
            title_row, text=f"v{APP_VERSION}", variant="accent"
        )
        self._version_badge.pack(side="left", padx=(8, 0), pady=(2, 0))

        self.lbl_header_subtitle = _rt.ttk.Label(
            self._header_shell, text=self.tr("header_subtitle"), style="HeaderSub.TLabel"
        )
        self.lbl_header_subtitle.grid(row=1, column=1, sticky="w", pady=(2, 0))
        self._register_i18n_widget(self.lbl_header_subtitle, "header_subtitle")

        header_actions = _rt.ttk.Frame(self._header_shell, style="Header.TFrame")
        header_actions.grid(row=0, column=2, sticky="e")

        self.btn_profile = _rt.ttk.Button(
            header_actions,
            text=self.tr("profile_open"),
            command=self.open_profile_manager,
            style="Secondary.TButton",
        )
        self.btn_profile.pack(side="left", padx=(6, 0))
        self._register_i18n_widget(self.btn_profile, "profile_open")
        self.add_tooltip(self.btn_profile, "tip_profile_dialog")

        self.btn_calibration_load = _rt.ttk.Button(
            header_actions,
            text=self.tr("calibration_load"),
            command=self._browse_calibration_record,
            style="Secondary.TButton",
        )
        self.btn_calibration_load.pack(side="left", padx=(6, 0))
        self._register_i18n_widget(self.btn_calibration_load, "calibration_load")

        self.btn_lang = _rt.ttk.Button(
            header_actions,
            text=self._lang_button_text(),
            width=8,
            command=self.toggle_language,
            style="Secondary.TButton",
        )
        self.btn_lang.pack(side="left", padx=(6, 0))

        self.btn_theme = _rt.ttk.Button(
            header_actions,
            text=self.tr("theme_toggle"),
            command=lambda: _rt.toggle_theme(self.root),
            style="Secondary.TButton",
        )
        self.btn_theme.pack(side="left", padx=(6, 0))
        if not _rt.theme_backend_available():
            self.btn_theme.configure(
                state="disabled",
                text=f"{self.tr('theme_toggle')} ({self.tr('theme_unavailable')})",
            )

        self._calibration_summary_var = _rt.tk.StringVar(value=self.tr("calibration_badge_empty"))
        self._calibration_badge = self._make_badge(
            self._header_shell,
            textvariable=self._calibration_summary_var,
            variant="neutral",
        )
        self._calibration_badge.grid(row=1, column=2, sticky="e", pady=(4, 0))
        self.add_tooltip(self._calibration_badge, "tip_calibration_badge")

        header_line = _rt.tk.Frame(
            self.root, height=1, background=self._ui_colors["border"], highlightthickness=0
        )
        header_line.pack(fill="x")
        self._themed_hairlines.append(header_line)

        # === 全局共享状态 ===
        self.global_vars = {
            "k_factor": _rt.tk.StringVar(value=""),
            "poni_path": _rt.tk.StringVar(),
            "bg_path": _rt.tk.StringVar(),
            "dark_path": _rt.tk.StringVar(),
            "bg_exp": _rt.tk.DoubleVar(value=1.0),
            "bg_i0": _rt.tk.DoubleVar(value=1.0),
            "bg_t": _rt.tk.DoubleVar(value=1.0),
            "monitor_mode": _rt.tk.StringVar(value="rate"),
            "apply_solid_angle": _rt.tk.BooleanVar(value=True),
            "k_solid_angle": _rt.tk.StringVar(value="unknown"),
            "mask_path": _rt.tk.StringVar(),
            "flat_path": _rt.tk.StringVar(),
            "polarization_enabled": _rt.tk.BooleanVar(value=False),
            "polarization_factor": _rt.tk.DoubleVar(value=0.0),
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
        self.nb = _rt.ttk.Notebook(root)

        self.tab1 = _rt.ttk.Frame(self.nb)
        self.tab2 = _rt.ttk.Frame(self.nb)
        self.tab3 = _rt.ttk.Frame(self.nb)
        self.tab_help = _rt.ttk.Frame(self.nb)

        self.nb.add(self.tab1, text=self.tr("tab1"))
        self.nb.add(self.tab2, text=self.tr("tab2"))
        self.nb.add(self.tab3, text=self.tr("tab3"))
        self.nb.add(self.tab_help, text=self.tr("tab4"))

        # --- Elevated Status Bar ---
        status_line = _rt.tk.Frame(
            self.root, height=1, background=self._ui_colors["border"], highlightthickness=0
        )
        status_line.pack(fill="x", side="bottom")
        self._themed_hairlines.append(status_line)

        self._status_bar_frame = _rt.ttk.Frame(self.root, style="StatusBar.TFrame", padding=(12, 4))
        self._status_bar_frame.pack(fill="x", side="bottom")
        self._status_bar_frame.columnconfigure(0, weight=1)
        self._status_var = _rt.tk.StringVar(value=self.tr("status_ready"))
        self._status_bar = _rt.ttk.Label(
            self._status_bar_frame,
            textvariable=self._status_var,
            style="Status.TLabel",
            anchor="w",
        )
        self._status_bar.grid(row=0, column=0, sticky="ew")
        self._telemetry_var = _rt.tk.StringVar(value="")
        self._status_telemetry_lbl = _rt.ttk.Label(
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
        _rt.promote_primary_buttons(self.root)
        _rt.install_context_help(self.root)
        self._sync_native_widget_colors()
        self.root.bind_all("<MouseWheel>", self._on_workbench_mousewheel, add="+")
        self.root.bind_all("<Button-4>", self._on_workbench_mousewheel, add="+")
        self.root.bind_all("<Button-5>", self._on_workbench_mousewheel, add="+")
        self.root.bind_all("<FocusIn>", self._on_workbench_focus, add="+")

    @staticmethod
    def _resolve_session_path(session_dir, value):
        text = str(value or "").strip()
        if not text:
            return ""
        path = _rt.Path(text).expanduser()
        return str((path if path.is_absolute() else _rt.Path(session_dir) / path).resolve())

    def apply_session(self, session_path: str):
        session_file = _rt.Path(session_path).expanduser().resolve()
        try:
            sess = _rt._validate_session_payload(_rt.load_session(session_file))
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
            geom = _rt.session_geometry(sess)
            if geom:
                _rt._validate_session_payload({"geometry": geom})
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
                resolved_paths = [_rt.Path(self._resolve_session_path(session_dir, p)) for p in parts]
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
            path = _rt.Path(value)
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
            record_path = _rt.Path(self._resolve_session_path(session_dir, record_text))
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
            path = _rt.Path(data_text)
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
    parser.add_argument(
        "--lang", choices=SUPPORTED_LANGUAGES, default="en", help="UI language"
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {APP_VERSION}"
    )
    args = parser.parse_args(argv)

    root = _rt.tk.Tk()
    app = SAXSAbsWorkbenchApp(root, language=args.lang)
    if args.session:
        root.after(80, lambda: app.apply_session(args.session))
    root.mainloop()
