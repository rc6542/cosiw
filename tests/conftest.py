"""Shared test helpers. Tests never call a paid API."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ragebait import config  # noqa: E402


def load_script(name: str):
    """Import ``scripts/<name>.py`` (file names start with digits, so plain import does not work)."""
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def data_root() -> Path:
    """The study data; tests that need it are skipped when it is absent (public checkout)."""
    if not (config.DATA_ROOT / "annotation_both").exists():
        pytest.skip("study data not available")
    return config.DATA_ROOT
