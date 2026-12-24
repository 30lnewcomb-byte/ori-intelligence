"""Startup checks for the lightweight HTTP entry point."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_runtime_import_does_not_load_tensorflow_before_server_startup() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    script = (
        "import sys; "
        "import runtime; "
        "assert runtime.app is not None; "
        "assert 'tensorflow' not in sys.modules; "
        "assert 'tensorflow_core.ori_model' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repository_root,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
