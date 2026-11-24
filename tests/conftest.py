from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType


TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
SRC_DIR = REPO_ROOT / "src"

for _path in (TESTS_DIR, REPO_ROOT, SRC_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def load_repo_script(script_name: str, module_name: str | None = None) -> ModuleType:
    """Load a script under ``scripts/`` by explicit path without ambient shadowing."""
    script_path = REPO_ROOT / "scripts" / script_name
    mod_name = module_name or f"_saxsabs_script_{script_path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load script from {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module
