"""The workflow is closed: every module that a script imports is in the folder, a declared dependency, or part of Python, and every step of run_all.py exists."""
import ast
import sys
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[1] / "workflow"
SCRIPTS = sorted(WORKFLOW.glob("*.py"))
DECLARED = {"cv2", "duckdb", "joblib", "numpy", "pandas", "pyproj", "rasterio", "requests", "scipy", "shapely", "sklearn"}


def imported(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (name.name.split(".")[0] for name in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield node.module.split(".")[0]


def test_imports_are_available():
    local = {p.stem for p in SCRIPTS}
    missing = {(p.name, m) for p in SCRIPTS for m in imported(p) if m not in local | DECLARED | set(sys.stdlib_module_names)}
    assert not missing


def test_steps_exist():
    sys.path.insert(0, str(WORKFLOW))
    from run_all import STEPS

    names = {p.name for p in SCRIPTS}
    assert {script for script, _, _ in STEPS} <= names
    assert all(cities is None or len(set(cities)) == len(cities) for _, cities, _ in STEPS)
