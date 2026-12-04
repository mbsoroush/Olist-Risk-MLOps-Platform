"""Notebooks are read-only views on the package: valid, clean, and without training code."""

import ast
import importlib
import json
import re
from pathlib import Path

NOTEBOOKS = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb"))
FORBIDDEN = re.compile(
    r"\.fit\(|LogisticRegression|LGBMClassifier|fit_model|fit_baseline|fit_lightgbm"
)


def _cells(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return notebook, notebook["cells"]


def _code(cell):
    return "".join(cell["source"])


def test_the_expected_notebooks_exist():
    names = [path.name for path in NOTEBOOKS]
    assert "01_drift_and_errors.ipynb" in names
    assert "02_experiments.ipynb" in names


def test_notebooks_are_valid_and_saved_without_outputs():
    for path in NOTEBOOKS:
        notebook, cells = _cells(path)
        assert notebook["nbformat"] == 4, path.name
        for cell in cells:
            assert cell.get("id"), path.name
            if cell["cell_type"] == "code":
                assert cell["outputs"] == [], f"{path.name} has saved outputs"
                assert cell["execution_count"] is None, path.name


def test_every_code_cell_compiles():
    for path in NOTEBOOKS:
        for number, cell in enumerate(_cells(path)[1]):
            if cell["cell_type"] == "code":
                compile(_code(cell), f"{path.name}[{number}]", "exec")


def test_notebooks_contain_no_training_code():
    for path in NOTEBOOKS:
        for cell in _cells(path)[1]:
            if cell["cell_type"] == "code":
                assert not FORBIDDEN.search(_code(cell)), f"training code in {path.name}"


def test_everything_a_notebook_imports_from_the_package_exists():
    for path in NOTEBOOKS:
        for cell in _cells(path)[1]:
            if cell["cell_type"] != "code":
                continue
            for node in ast.walk(ast.parse(_code(cell))):
                if not isinstance(node, ast.ImportFrom):
                    continue
                if not (node.module or "").startswith("olist_risk"):
                    continue
                module = importlib.import_module(node.module)
                for alias in node.names:
                    assert hasattr(module, alias.name), f"{node.module}.{alias.name}"
