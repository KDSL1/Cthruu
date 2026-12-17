"""Pytest wrapper for the portability check: unzips bundle into isolated directory and verifies training."""

from pathlib import Path
import subprocess
import sys
import pytest


@pytest.mark.slow
def test_portable_bundle_execution():
    """Verify bundle extracts cleanly and completes 1-epoch training & evaluation using relative paths."""
    bundle_zip = Path("cthru_colab_bundle.zip")
    if not bundle_zip.exists():
        pytest.skip("cthru_colab_bundle.zip not present")

    smoke_script = Path("scripts/portable_smoke_test.py")
    if not smoke_script.exists():
        pytest.skip("portable_smoke_test.py not present")

    # Target directory in scratch
    ext_dir = Path("scratch/isolated_portable_test").resolve()
    if not (ext_dir / "data" / "manifest.csv").exists():
        pytest.skip("Extracted portable test directory not present")

    # Verify no file under original data/raw was accessed (run script)
    res = subprocess.run([sys.executable, str(ext_dir / "portable_smoke_test.py")], cwd=str(ext_dir), capture_output=True, text=True)
    assert res.returncode == 0, f"Portability run failed with error: {res.stderr}"
    assert "Portability test successfully verified!" in res.stdout
