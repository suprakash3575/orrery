"""Tests for the scratch split generator (tests/data/sft_check_scratch/make_sft_split.py)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

# PYTHON_DIR is python/, where the script must run so `scripts` imports.
PYTHON_DIR = Path(__file__).resolve().parents[1]
SCRIPT = PYTHON_DIR / "tests" / "data" / "sft_check_scratch" / "make_sft_split.py"


def test_make_sft_split_refuses_a_directory_with_files(tmp_path):
    # A destination that already holds data, as runs/datasets/teacher-v1 would.
    kept = tmp_path / "train" / "v2" / "examples.jsonl"
    kept.parent.mkdir(parents=True)
    kept.write_text("real data\n")

    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(tmp_path)],
        cwd=PYTHON_DIR,
        env={**os.environ, "PYTHONPATH": "."},
        capture_output=True,
        text=True,
        check=False,
    )

    # It stops with a message, and the file is untouched.
    assert result.returncode != 0
    assert "is not a new or empty directory" in result.stderr
    assert kept.read_text() == "real data\n"
