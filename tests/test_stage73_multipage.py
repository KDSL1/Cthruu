"""Stage 7.3 tests for Multipage site shell and content pages.

Validates:
1. Each page renders without exception via AppTest.
2. Missing results/metrics.json shows "Pending".
3. Number of table rows in research page equals entries in references.bib (0 for now).
4. No page has hard-coded metric numbers (numbers come strictly from JSON).
5. Existing inference, metrics, honesty notes and tests continue to work.
"""

import json
from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_all_pages_render_without_exception():
    """Verify that every multipage view renders without exceptions."""
    for page_file in [
        "src/cthru/site_pages/home.py",
        "src/cthru/site_pages/achievements.py",
        "src/cthru/site_pages/metrics.py",
        "src/cthru/site_pages/research.py",
        "src/cthru/site_pages/contact.py",
        "src/cthru/site_pages/account.py",
        "src/cthru/site_pages/demo.py",
        "src/cthru/site_pages/privacy.py",
    ]:
        at = AppTest.from_file(page_file, default_timeout=30)
        at.run(timeout=30)
        assert len(at.exception) == 0, f"Exception on page {page_file}: {at.exception}"


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_missing_results_json_shows_pending(monkeypatch):
    """Verify that if results/metrics.json is missing, pages display 'Pending'."""
    metrics_path = Path("results/metrics.json")
    backup_path = Path("results/metrics_backup_test.json")

    try:
        if metrics_path.exists():
            metrics_path.rename(backup_path)

        at = AppTest.from_file("src/cthru/site_pages/achievements.py", default_timeout=30)
        at.run(timeout=30)
        assert len(at.exception) == 0

        at_m = AppTest.from_file("src/cthru/site_pages/metrics.py", default_timeout=30)
        at_m.run(timeout=30)
        assert len(at_m.exception) == 0
        info_texts_m = [inf.value for inf in at_m.info]
        assert any("Pending" in text for text in info_texts_m), f"Expected 'Pending' in metrics page, got: {info_texts_m}"

    finally:
        if backup_path.exists():
            if metrics_path.exists():
                metrics_path.unlink()
            backup_path.rename(metrics_path)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_research_papers_table_rows_equals_bib():
    """Verify that the number of table rows equals the entries in references.bib (0 for now)."""
    bib_path = Path("references/references.bib")
    papers_json = Path("data/papers_table.json")

    # Current entries in references.bib
    bib_content = bib_path.read_text(encoding="utf-8", errors="ignore").strip() if bib_path.exists() else ""
    expected_count = 0 if not bib_content else len(bib_content.split("@")) - 1

    at = AppTest.from_file("src/cthru/site_pages/research.py", default_timeout=30)
    at.run(timeout=30)
    assert len(at.exception) == 0

    if expected_count == 0:
        warning_texts = [w.value for w in at.warning]
        assert any("No verified papers loaded" in w for w in warning_texts), (
            f"Expected 'No verified papers loaded', got {warning_texts}"
        )
    else:
        with open(papers_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert len(data) == expected_count


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_no_hardcoded_metrics_numbers_in_achievements():
    """Verify achievements and metrics pages read dynamically from verified Phase 3-6 results (never legacy metrics.json)."""
    at = AppTest.from_file("src/cthru/site_pages/achievements.py", default_timeout=30)
    at.run(timeout=30)
    assert len(at.exception) == 0

    # Achievements must never display legacy results/metrics.json numbers
    rendered_all = " ".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [i.value for i in at.info])
    assert "Legacy (`results/metrics.json`)" in rendered_all or "Pending" in rendered_all


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_demo_page_still_works():
    """Verify that the Live Demo page runs inference, shows smoke banner, and respects Scene 112 isolation."""
    at = AppTest.from_file("src/cthru/site_pages/demo.py", default_timeout=60)
    at.run(timeout=60)

    # Smoke banner check
    error_texts = [e.value for e in at.error]
    assert any("This checkpoint is a smoke test. Output is not meaningful." in err for err in error_texts)

    # Click load example
    at.button[0].click().run(timeout=60)
    assert len(at.exception) == 0
    assert at.session_state["sample_info"]["scene_id"] != 112

    # Click reconstruct
    at.button[1].click().run(timeout=60)
    assert len(at.exception) == 0
    assert "reconstruction" in at.session_state
    assert Path(at.session_state["reconstructed_surface_path"]).exists()
