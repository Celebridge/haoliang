"""The public evaluator uses explicit external inputs."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_public_export_requires_both_user_supplied_files(tmp_path):
    output = tmp_path / "host.json"
    process = subprocess.run(
        [sys.executable, str(ROOT / "eval" / "host_jargon_eval.py"), "export", "--out", str(output)],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )

    assert process.returncode == 2
    assert "--drafts" in process.stderr and "--labels" in process.stderr
    assert not output.exists()
