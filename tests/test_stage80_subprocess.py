"""Subprocess test for Streamlit app execution.

Validates that `streamlit run app.py` starts in a subprocess without any
ImportError or unhandled traceback.
"""

import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import pytest


def get_free_port() -> int:
    """Find a free ephemeral localhost port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def test_streamlit_app_subprocess_startup():
    """Start app.py in a subprocess on a free port for 10 seconds and assert no tracebacks or ImportErrors."""
    repo_root = Path(__file__).resolve().parent.parent
    app_py = repo_root / "app.py"
    port = get_free_port()

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_py),
        f"--server.port={port}",
        "--server.headless=true",
        "--server.address=localhost",
    ]

    # Run in a separate working directory to guarantee root-independence
    proc = subprocess.Popen(
        cmd,
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        # Allow server 10 seconds to spin up
        time.sleep(10)
    finally:
        proc.terminate()
        try:
            out, _ = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()

    # Assert no ImportErrors or Tracebacks occurred
    assert "ImportError" not in out, f"ImportError encountered in app startup:\n{out}"
    assert "ModuleNotFoundError" not in out, f"ModuleNotFoundError encountered in app startup:\n{out}"
    assert "Traceback (most recent call last):" not in out, f"Traceback encountered in app startup:\n{out}"
    assert f"http://localhost:{port}" in out or "Uvicorn server started" in out or "started on" in out, (
        f"Server failed to start cleanly on port {port}. Output:\n{out}"
    )
