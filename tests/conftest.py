"""Skip tests whose optional dependencies are not installed (training and serving extras)."""

import importlib.util


def _missing(*modules: str) -> bool:
    return any(importlib.util.find_spec(module) is None for module in modules)


collect_ignore_glob: list[str] = []
if _missing("numpy", "pandas", "sklearn", "matplotlib"):
    collect_ignore_glob += [
        "test_training_*.py",
        "test_serving_logic.py",
        "test_serving_model_store.py",
        "training_helpers.py",
        "serving_helpers.py",
    ]
if _missing("yaml"):
    collect_ignore_glob += ["test_monitoring.py", "test_airflow_stack.py", "test_ci_parity.py"]
if _missing("fastapi", "pydantic", "prometheus_client", "httpx"):
    collect_ignore_glob += ["test_serving_app.py", "test_serving_schemas.py"]
