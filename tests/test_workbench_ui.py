"""Safety and assertion regressions for the isolated-desktop UI harness."""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def harness():
    source = Path(__file__).resolve().parents[1] / "scripts" / "check_workbench_ui.py"
    spec = importlib.util.spec_from_file_location("workbench_ui_harness_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("outer", "inner", "expected"),
    [
        ((0, 0, 900, 600), (10, 20, 880, 590), True),
        ((0, 0, 900, 600), (10, 20, 910, 590), False),
        ((0, 0, 900, 600), (10, -5, 880, 590), False),
        ((0, 0, 900, 600), (10, 20, 880, 610), False),
    ],
)
def test_control_bounds_detect_clipped_buttons(harness, outer, inner, expected):
    assert harness._rectangle_contains(outer, inner) is expected


def test_worker_refuses_default_desktop_before_creating_any_window(harness, tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "_windows_libraries", lambda: (object(), object()))
    monkeypatch.setattr(harness, "_desktop_name", lambda _: "Default")
    created = []
    monkeypatch.setattr(harness, "_probe", lambda _: created.append("Tk"))
    monkeypatch.setattr(harness, "_verify_app", lambda *_: created.append("app"))
    args = SimpleNamespace(output=tmp_path, desktop="AbsSAXS_UI_test", probe=True)

    assert harness._run_worker(args) == 1
    assert created == []
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert "not the assigned isolated desktop" in report["error"]


def test_failed_layout_assertion_is_preserved_in_report(harness):
    report = {"checks": []}

    def clipped_button():
        raise AssertionError("Clipped Run button")

    harness._check(report, "900x600-actions", clipped_button)
    harness._check(report, "unrelated-check", lambda: None)

    assert report["checks"][0]["passed"] is False
    assert "Clipped Run button" in report["checks"][0]["error"]
    assert report["checks"][1]["passed"] is True


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 process structures")
@pytest.mark.parametrize("timeout", [False, True])
def test_native_process_receives_desktop_and_closes_handles(harness, monkeypatch, timeout):
    calls = []

    class Function:
        def __init__(self, callback):
            self.callback = callback

        def __call__(self, *args):
            return self.callback(*args)

    def create(*args):
        calls.append(("desktop", args[8]._obj.desktop))
        args[9]._obj.process = 42
        args[9]._obj.thread = 43
        return True

    waits = iter([258, 0] if timeout else [0])

    def exit_code(_handle, pointer):
        pointer._obj.value = 9
        return True

    library = SimpleNamespace(
        CreateProcessW=Function(create),
        WaitForSingleObject=Function(lambda *_: next(waits)),
        GetExitCodeProcess=Function(exit_code),
        TerminateProcess=Function(lambda handle, code: calls.append(("terminate", handle, code))),
        CloseHandle=Function(lambda handle: calls.append(("close", handle))),
    )
    monkeypatch.setattr(harness.ctypes, "WinDLL", lambda *_args, **_kwargs: library)

    if timeout:
        with pytest.raises(RuntimeError, match="failed to finish"):
            harness._create_isolated_process([sys.executable, "worker.py"], "AbsSAXS_UI_test")
        assert ("terminate", 42, 1) in calls
    else:
        assert harness._create_isolated_process(
            [sys.executable, "worker.py"], "AbsSAXS_UI_test"
        ) == 9
    assert ("desktop", "winsta0\\AbsSAXS_UI_test") in calls
    assert calls[-2:] == [("close", 43), ("close", 42)]


def test_preflight_interactions_work_without_optional_sv_ttk(harness, monkeypatch):
    monkeypatch.setattr(harness, "_optional_sv_ttk", lambda: None)
    monkeypatch.setattr(harness, "_settle", lambda _root: None)

    class FakeVar:
        def __init__(self, value):
            self._value = value
            self._callbacks = []

        def get(self):
            return self._value

        def set(self, value):
            self._value = value
            for cb in self._callbacks:
                cb()

    class FakeButton:
        def __init__(self, *, state="normal", command=None):
            self._state = state
            self._command = command

        def cget(self, key):
            assert key == "state"
            return self._state

        def instate(self, states):
            return "disabled" in states and self._state == "disabled"

        def invoke(self):
            if self._state != "disabled" and self._command is not None:
                self._command()

    class FakeApp:
        def __init__(self):
            self.language = "en"
            self.tab2 = object()
            self.tab3 = object()
            self.nb = SimpleNamespace(select=lambda _page: None)
            self.t2_fixed_thk = FakeVar(1.0)
            self.t3_fixed_thk = FakeVar(1.0)
            self.t2_preflight_approval = None
            self.t3_preflight_approval = None
            self.t2_run_button = FakeButton(state="disabled")
            self.t3_run_button = FakeButton(state="disabled")
            self.btn_lang = FakeButton(command=self._toggle_lang)
            self.btn_theme = FakeButton(state="disabled")
            self._i18n_widgets = [
                (FakeButton(command=lambda: None), "t2_check_btn"),
                (FakeButton(command=lambda: None), "t3_check_btn"),
            ]
            self.t2_fixed_thk._callbacks.append(lambda: self._invalidate("t2"))
            self.t3_fixed_thk._callbacks.append(lambda: self._invalidate("t3"))

        def _toggle_lang(self):
            self.language = "zh" if self.language == "en" else "en"

        def _invalidate(self, tab):
            setattr(self, f"{tab}_preflight_approval", None)
            getattr(self, f"{tab}_run_button")._state = "disabled"

        def _record_workbench_preflight(self, tab, gate):
            approval = SimpleNamespace(level=gate.level)
            setattr(self, f"{tab}_preflight_approval", approval)
            getattr(self, f"{tab}_run_button")._state = (
                "normal" if gate.level == "READY" else "disabled"
            )
            return approval

        def _require_current_workbench_preflight(self, tab):
            approval = getattr(self, f"{tab}_preflight_approval")
            if approval is None or approval.level != "READY":
                raise RuntimeError("blocked")
            return approval

        def _t2_preflight_config(self):
            return {"thk": self.t2_fixed_thk.get()}

        def _t3_preflight_config(self):
            return {"thk": self.t3_fixed_thk.get()}

    app = FakeApp()
    assert harness._check_preflight_interactions(app, object()) == 0
    assert app.language == "en"


def test_tab3_layout_check_detects_overlapping_card_grid_cells(harness, monkeypatch):
    monkeypatch.setattr(harness, "_require_visible", lambda _w: None)

    class FakeCard:
        def __init__(self, row, col, cspan, rect):
            self._info = {"row": row, "column": col, "rowspan": 1, "columnspan": cspan}
            self._rect = rect

        def grid_info(self):
            return dict(self._info)

        def winfo_rootx(self):
            return self._rect[0]

        def winfo_rooty(self):
            return self._rect[1]

        def winfo_width(self):
            return self._rect[2] - self._rect[0]

        def winfo_height(self):
            return self._rect[3] - self._rect[1]

    class FakeCanvas:
        def bbox(self, _tag):
            return (0, 0, 800, 800)

        def canvasy(self, y):
            return y

        def winfo_rooty(self):
            return 0

        def winfo_height(self):
            return 600

        def yview_moveto(self, _frac):
            pass

    canvas = FakeCanvas()

    class FakeControl:
        master = canvas

        def winfo_rooty(self):
            return 100

    def _make_app(overlap: bool):
        run_master = SimpleNamespace(winfo_children=lambda: [])
        cards = [
            (FakeCard(0, 0, 1, (0, 0, 400, 200)), "lf_t3_global"),
            (FakeCard(0, 1, 1, (410, 0, 810, 200)), "lf_t3_execution"),
            (
                FakeCard(1, 0, 2 if overlap else 1, (0, 210, 810 if overlap else 400, 410)),
                "lf_t3_raw_params",
            ),
            (FakeCard(1, 1, 1, (410, 210, 810, 410)), "lf_t3_buffer"),
            (FakeCard(2, 0, 2, (0, 420, 810, 620)), "lf_t3_fluo"),
        ]
        return SimpleNamespace(
            btn_lang=object(),
            btn_theme=object(),
            _status_bar=object(),
            t3_run_button=SimpleNamespace(master=run_master),
            _workflow_status_labels={"t3": object()},
            _scroll_canvases=[canvas],
            root=SimpleNamespace(update=lambda: None),
            _i18n_widgets=[
                (object(), "t3_check_btn"),
                (object(), "t3_run_btn"),
                (FakeControl(), "t3_add_btn"),
                (FakeControl(), "t3_clear_btn"),
                *cards,
            ],
        )

    harness._check_page_layout(_make_app(overlap=False), "tab3")
    with pytest.raises(AssertionError, match="overlap at grid cell"):
        harness._check_page_layout(_make_app(overlap=True), "tab3")


def test_wrap_label_suppresses_configure_oscillation_loop():
    pytest.importorskip("fabio")
    pytest.importorskip("pyFAI")
    source = Path(__file__).resolve().parents[1] / "SASAbs.py"
    spec = importlib.util.spec_from_file_location("workbench_wrap_label_test", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    app = module.SAXSAbsWorkbenchApp.__new__(module.SAXSAbsWorkbenchApp)
    callbacks = []
    wrap_calls = []

    class FakeLabel:
        def bind(self, event, callback, add=None):
            assert event == "<Configure>"
            callbacks.append(callback)

        def configure(self, **kwargs):
            wrap_calls.append(kwargs["wraplength"])

    app._wrap_label(FakeLabel())
    assert len(callbacks) == 1
    cb = callbacks[0]

    # Repeated Configure notifications with identical or +-2px jitter must not re-configure.
    cb(SimpleNamespace(width=400))
    cb(SimpleNamespace(width=400))
    cb(SimpleNamespace(width=398))
    cb(SimpleNamespace(width=402))
    assert wrap_calls == [392]

    # Genuine resize updates wraplength cleanly.
    cb(SimpleNamespace(width=620))
    assert wrap_calls == [392, 612]
