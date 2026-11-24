import importlib.util
import os
from pathlib import Path
import sys

from matplotlib.figure import Figure
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
STYLE_PATH = REPO_ROOT / "saxs_mpl_style.py"
STYLE_SPEC = importlib.util.spec_from_file_location("saxs_mpl_style", STYLE_PATH)
assert STYLE_SPEC is not None
assert STYLE_SPEC.loader is not None
saxs_mpl_style = importlib.util.module_from_spec(STYLE_SPEC)
sys.modules.setdefault("saxs_mpl_style", saxs_mpl_style)
STYLE_SPEC.loader.exec_module(saxs_mpl_style)


def test_plot_presets_cover_required_export_modes():
    required = {
        "single_column",
        "double_column",
        "presentation",
        "raw_inspection",
        "publication",
    }
    assert required <= set(saxs_mpl_style.PLOT_PRESETS)
    assert saxs_mpl_style.PLOT_PRESETS["publication"].dpi >= 600
    assert saxs_mpl_style.PLOT_PRESETS["raw_inspection"].dpi >= 150


def test_save_figure_uses_tight_publication_export(tmp_path):
    fig = Figure(figsize=(4, 3), dpi=100)
    ax = fig.add_subplot(111)
    ax.plot([0, 1], [1, 2], label="data")
    ax.set_xlabel("q (A$^{-1}$)")
    ax.set_ylabel("Intensity (cm$^{-1}$)")
    ax.legend()

    out = tmp_path / "figure.pdf"
    result = saxs_mpl_style.save_figure(fig, out, preset="publication")

    assert result == out
    assert out.exists()
    assert out.stat().st_size > 0


def test_save_figure_does_not_mutate_live_figure(tmp_path):
    fig = Figure(figsize=(4, 3), dpi=100)
    ax = fig.add_subplot(111)
    ax.plot([0, 1], [1, 2], label="data")
    ax.set_title("Screen title")
    ax.legend(frameon=True)

    original_size = tuple(fig.get_size_inches())
    original_dpi = fig.get_dpi()
    original_facecolor = fig.get_facecolor()
    original_top_spine_visible = ax.spines["top"].get_visible()
    original_legend_frame = ax.get_legend().get_frame_on()

    out = tmp_path / "figure.png"
    saxs_mpl_style.save_figure(fig, out, preset="publication")

    assert out.exists()
    assert tuple(fig.get_size_inches()) == original_size
    assert fig.get_dpi() == original_dpi
    assert fig.get_facecolor() == original_facecolor
    assert ax.spines["top"].get_visible() == original_top_spine_visible
    assert ax.get_legend().get_frame_on() == original_legend_frame


def test_saxsabs_dynamic_load_finds_style_module_outside_repo_cwd(tmp_path, monkeypatch):
    pytest.importorskip("fabio")
    pytest.importorskip("pyFAI")
    import matplotlib
    import matplotlib.pyplot as pyplot

    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "SASAbs.py"
    original_style_module = sys.modules.pop("saxs_mpl_style", None)
    original_path = list(sys.path)

    try:
        matplotlib.use("Agg", force=True)
        assert pyplot.get_backend().lower() == "agg"
        monkeypatch.chdir(tmp_path)
        sys.path = [
            item
            for item in sys.path
            if Path(item or os.getcwd()).resolve() != repo_root.resolve()
        ]

        spec = importlib.util.spec_from_file_location("saxsabs_legacy_dynamic_test", script_path)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        assert pyplot.get_backend().lower() == "agg"
        assert hasattr(module.saxs_mpl_style, "PRESET_LABELS")
        assert ("single_column", "Single-column figure") in list(
            module.saxs_mpl_style.preset_choices()
        )
    finally:
        sys.path = original_path
        sys.modules.pop("saxs_mpl_style", None)
        if original_style_module is not None:
            sys.modules["saxs_mpl_style"] = original_style_module


def test_apply_figure_preset_preserves_colorbar_spines_image_limits_and_placeholder(tmp_path):
    import numpy as np

    fig = saxs_mpl_style.create_figure("raw_inspection")
    ax_img = fig.add_subplot(121)
    im = ax_img.imshow(np.arange(16, dtype=float).reshape(4, 4), origin="upper")
    ax_img.margins(0.0)
    expected_xlim = ax_img.get_xlim()
    expected_ylim = ax_img.get_ylim()
    cb = fig.colorbar(im, ax=ax_img)

    ax_placeholder = fig.add_subplot(122)
    saxs_mpl_style.render_empty_calibration_placeholder(
        ax_placeholder,
        "Empty",
        "Waiting for data",
        {"surface": "#1c222e", "well": "#161b25", "border": "#334155", "text": "#eef2f8", "muted": "#94a3b8"},
    )

    saxs_mpl_style.apply_figure_preset(fig, preset="publication")

    for side in ("top", "right", "bottom", "left"):
        assert cb.ax.spines[side].get_visible() is True
    assert ax_img.get_xlim() == expected_xlim
    assert ax_img.get_ylim() == expected_ylim
    assert ax_placeholder.axison is False

    out = tmp_path / "preview_with_colorbar.png"
    saxs_mpl_style.save_figure(fig, out, preset="publication")
    assert out.is_file() and out.stat().st_size > 0


def test_ichi_contour_clabel_format_string_exports_without_pickling_error(tmp_path):
    import numpy as np

    fig = saxs_mpl_style.create_figure("raw_inspection")
    ax = fig.add_subplot(111)
    y, x = np.mgrid[-20:20, -20:20]
    q_map = np.hypot(x, y) * 0.05
    im = ax.imshow(q_map, cmap="gray", origin="upper")
    contours = ax.contour(q_map, levels=[0.3, 0.7], colors=["#00d1ff", "#ff4d4d"])
    ax.clabel(contours, inline=True, fontsize=8, fmt="%.3g A^-1")
    fig.colorbar(im, ax=ax)

    out = tmp_path / "ichi_preview.png"
    saved = saxs_mpl_style.save_figure(fig, out, preset="publication")
    assert saved == out and out.is_file() and out.stat().st_size > 0


def test_saxsabs_dynamic_load_finds_help_and_src_without_preloaded_modules(tmp_path, monkeypatch):
    pytest.importorskip("fabio")
    pytest.importorskip("pyFAI")
    import matplotlib

    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    script_path = repo_root / "SASAbs.py"
    saved_modules = {}
    for mod_name in list(sys.modules):
        if mod_name in {"saxs_gui_help", "saxs_mpl_style"} or mod_name == "saxsabs" or mod_name.startswith("saxsabs."):
            saved_modules[mod_name] = sys.modules.pop(mod_name)
    original_path = list(sys.path)

    try:
        matplotlib.use("Agg", force=True)
        monkeypatch.chdir(tmp_path)
        sys.path = [
            item
            for item in sys.path
            if Path(item or os.getcwd()).resolve() not in {repo_root.resolve(), src_dir.resolve()}
        ]

        spec = importlib.util.spec_from_file_location("saxsabs_clean_checkout_load_test", script_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        assert callable(module.install_context_help)
        assert module.estimate_k_factor_robust is not None
        assert module.CalibrationContext is not None
    finally:
        sys.path = original_path
        sys.modules.pop("saxsabs_clean_checkout_load_test", None)
        for mod_name in list(sys.modules):
            if mod_name in {"saxs_gui_help", "saxs_mpl_style"} or mod_name == "saxsabs" or mod_name.startswith("saxsabs."):
                sys.modules.pop(mod_name, None)
        sys.modules.update(saved_modules)


@pytest.mark.parametrize(
    "import_stmt",
    [
        "import SASAbs, saxs_mpl_style, saxs_gui_help",
        "import saxs_mpl_style, SASAbs, saxs_gui_help",
    ],
)
def test_wheel_style_root_shims_preserve_module_identity_and_exports(import_stmt):
    import subprocess

    pytest.importorskip("fabio")
    pytest.importorskip("pyFAI")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT / "src"), str(REPO_ROOT)])
    script = (
        f"{import_stmt}\n"
        "import saxsabs.workbench as wb\n"
        "import saxsabs.workbench.help as wb_help\n"
        "import saxsabs.workbench.help_text as wb_ht\n"
        "import saxsabs.workbench.launcher as wb_launcher\n"
        "import saxsabs.workbench_help_text as legacy_ht\n"
        "import saxsabs.workbench_launcher as legacy_launcher\n"
        "assert SASAbs.saxs_mpl_style is saxs_mpl_style\n"
        "assert SASAbs.SAXSAbsWorkbenchApp is wb.SAXSAbsWorkbenchApp\n"
        "assert saxs_gui_help.install_context_help is wb_help.install_context_help\n"
        "assert legacy_ht.HELP_TEXT is wb_ht.HELP_TEXT\n"
        "assert legacy_launcher is wb_launcher\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        cwd=REPO_ROOT,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_workbench_i18n_deduplicated_bilingual_parity():
    from saxsabs.workbench.i18n import I18N

    assert set(I18N) == {"en", "zh"}
    assert set(I18N["en"]) == set(I18N["zh"])
    assert len(I18N["en"]) > 400
    for lang in ("en", "zh"):
        assert all(isinstance(v, str) and v.strip() for v in I18N[lang].values())


def test_root_sasabs_facade_propagates_monkeypatches_to_runtime(monkeypatch):
    pytest.importorskip("fabio")
    pytest.importorskip("pyFAI")
    import saxsabs.workbench._runtime as wb_rt

    spec = importlib.util.spec_from_file_location("saxsabs_facade_patch_test", REPO_ROOT / "SASAbs.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        sentinel = object()
        original_est = wb_rt.estimate_k_factor_robust
        monkeypatch.setattr(module, "estimate_k_factor_robust", sentinel)
        assert wb_rt.estimate_k_factor_robust is sentinel
        monkeypatch.setattr(module, "_sv_ttk", None)
        assert wb_rt._sv_ttk is None
        assert module.theme_backend_available() is False
        monkeypatch.undo()
        assert wb_rt.estimate_k_factor_robust is original_est
    finally:
        sys.modules.pop(spec.name, None)
