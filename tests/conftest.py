"""Skip the training tests when the optional ML dependencies are not installed."""

import importlib.util

_TRAIN_MODULES = ("numpy", "pandas", "sklearn", "matplotlib")

collect_ignore_glob: list[str] = []
if any(importlib.util.find_spec(module) is None for module in _TRAIN_MODULES):
    collect_ignore_glob = ["test_training_*.py", "training_helpers.py"]
