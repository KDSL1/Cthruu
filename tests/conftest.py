import gc
import hashlib
import os
from pathlib import Path
import tempfile
import pytest

# Ensure temp directory points to workspace drive to prevent C: drive exhaustion
tmp_dir = Path(__file__).resolve().parent.parent / ".tmp"
tmp_dir.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(tmp_dir)
os.environ["TMP"] = str(tmp_dir)
tempfile.tempdir = str(tmp_dir)


def _file_hash(p: Path) -> str:
    if not p.exists():
        return "NONEXISTENT"
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def cleanup_caches_and_memory():
    """Clear Streamlit caches, close matplotlib figures, and run GC after each test
    to prevent Windows native memory/access-violation crashes during single-process pytest runs.
    """
    yield
    try:
        import streamlit as st
        st.cache_resource.clear()
        st.cache_data.clear()
    except Exception:
        pass
    try:
        import matplotlib.pyplot as plt
        plt.close("all")
    except Exception:
        pass
    gc.collect()


@pytest.fixture(scope="session", autouse=True)
def assert_real_databases_untouched():
    """Verify that data/users.db and data/messages.db are never modified by test runs."""
    repo_root = Path(__file__).resolve().parent.parent
    users_db = repo_root / "data" / "users.db"
    messages_db = repo_root / "data" / "messages.db"

    initial_users_hash = _file_hash(users_db)
    initial_messages_hash = _file_hash(messages_db)

    yield

    final_users_hash = _file_hash(users_db)
    final_messages_hash = _file_hash(messages_db)

    assert final_users_hash == initial_users_hash, (
        f"CRITICAL: data/users.db was modified during test run! {initial_users_hash} -> {final_users_hash}"
    )
    assert final_messages_hash == initial_messages_hash, (
        f"CRITICAL: data/messages.db was modified during test run! {initial_messages_hash} -> {final_messages_hash}"
    )
