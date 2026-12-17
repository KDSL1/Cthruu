"""Tests for Phase 4 beginner Colab helper tools (preflight, quicktest flag, after_colab.ps1, notebook).

All tiny smoke runs use clearly labelled temporary fixtures/subsets and are NEVER reported as results.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import runpy
import subprocess
import time
import zipfile

import pandas as pd
import pytest
import torch
import yaml

from cthru.data.preprocess import DEFAULT_PREPROCESS_CONFIG_PATH
from cthru.paths import resolve_path

REPO_ROOT = resolve_path(".")
PREFLIGHT_SCRIPT = resolve_path("scripts/colab_preflight.py")
TRAIN_SCRIPT = resolve_path("scripts/train_unet.py")
IMPORT_SCRIPT = resolve_path("scripts/import_colab_run.py")
EVAL_SCRIPT = resolve_path("scripts/eval_unet.py")
AFTER_COLAB_PS1 = resolve_path("scripts/after_colab.ps1")
NOTEBOOK_PATH = resolve_path("notebooks/colab_phase4.ipynb")
REAL_PACK_DIR = resolve_path("data/processed/colab_pack")


def _make_mini_repo(tmp_path: Path) -> dict:
    """Create a minimal isolated repo layout for testing preflight missing/stale zip checks."""
    repo = tmp_path / "mini_repo"
    (repo / "src" / "cthru").mkdir(parents=True)
    (repo / "scripts").mkdir(parents=True)
    (repo / "configs").mkdir(parents=True)
    (repo / "notebooks").mkdir(parents=True)
    pack_dir = repo / "data" / "processed" / "colab_pack"
    (pack_dir / "tiles").mkdir(parents=True)

    (repo / "pyproject.toml").write_text("[project]\nname='dummy'\n", encoding="utf-8")
    (repo / "src" / "cthru" / "__init__.py").write_text("# v1\n", encoding="utf-8")
    (repo / "scripts" / "train_unet.py").write_text("# v1\n", encoding="utf-8")
    (repo / "configs" / "preprocess.yaml").write_text("version: '2.0'\n", encoding="utf-8")

    # Minimal valid notebook with required top settings
    nb_obj = {
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": {},
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    'CONFIG = "unet_sar_opt_mask"\n',
                    "NUM_SEEDS = 3\n",
                    "QUICK_TEST = True\n",
                    "MAX_MINUTES = 40\n",
                ],
            }
        ],
    }
    nb_p = repo / "notebooks" / "colab_phase4.ipynb"
    nb_p.write_text(json.dumps(nb_obj), encoding="utf-8")

    # Minimal pack_manifest.json + colab_pack.zip
    tile_p = pack_dir / "tiles" / "tile_001.npz"
    tile_p.write_bytes(b"FAKE_TEST_FIXTURE_NPZ_BYTES")
    preflight_mod = runpy.run_path(str(PREFLIGHT_SCRIPT))
    tile_sha = preflight_mod["sha256_file"](tile_p)

    manifest_obj = {
        "tile_count": 1,
        "files": {
            "tiles/tile_001.npz": {"sha256": tile_sha, "size_bytes": tile_p.stat().st_size, "category": "tile"}
        },
    }
    manifest_p = pack_dir / "pack_manifest.json"
    manifest_p.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")
    manifest_sha = preflight_mod["sha256_file"](manifest_p)

    pack_zip = repo / "data" / "processed" / "colab_pack.zip"
    with zipfile.ZipFile(pack_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(tile_p, arcname="tiles/tile_001.npz")
        zf.write(manifest_p, arcname="pack_manifest.json")
    pack_zip_sha = preflight_mod["sha256_file"](pack_zip)

    return {
        "mod": preflight_mod,
        "repo": repo,
        "pack_dir": pack_dir,
        "pack_zip": pack_zip,
        "code_zip": repo / "data" / "processed" / "cthru_code.zip",
        "notebook": nb_p,
        "pack_zip_sha": pack_zip_sha,
        "manifest_sha": manifest_sha,
    }


def test_preflight_catches_missing_and_stale_zips_and_rebuilds(tmp_path):
    """Preflight must FAIL on missing or stale zips (--no-rebuild) and PASS after rebuilding."""
    env = _make_mini_repo(tmp_path)
    run_preflight = env["mod"]["run_preflight"]

    # 1. Missing cthru_code.zip with auto_rebuild=False -> FAIL
    rep_missing_code = run_preflight(
        repo_root=env["repo"],
        pack_dir=env["pack_dir"],
        pack_zip=env["pack_zip"],
        code_zip=env["code_zip"],
        notebook_path=env["notebook"],
        expected_pack_zip_sha256=env["pack_zip_sha"],
        expected_pack_manifest_sha256=env["manifest_sha"],
        previous_code_zip_sha256=None,
        auto_rebuild=False,
    )
    assert rep_missing_code["ok"] is False
    code_chk = next(c for c in rep_missing_code["checks"] if c["name"] == "cthru_code.zip up to date")
    assert code_chk["ok"] is False

    # 2. Missing colab_pack.zip -> FAIL even with auto_rebuild=True
    rep_missing_pack = run_preflight(
        repo_root=env["repo"],
        pack_dir=env["pack_dir"],
        pack_zip=tmp_path / "does_not_exist.zip",
        code_zip=env["code_zip"],
        notebook_path=env["notebook"],
        expected_pack_zip_sha256=env["pack_zip_sha"],
        expected_pack_manifest_sha256=env["manifest_sha"],
        previous_code_zip_sha256=None,
        auto_rebuild=True,
    )
    assert rep_missing_pack["ok"] is False
    assert any(not c["ok"] and "colab_pack.zip" in c["name"] for c in rep_missing_pack["checks"])

    # 3. Hash mismatch on colab_pack.zip -> FAIL
    rep_bad_hash = run_preflight(
        repo_root=env["repo"],
        pack_dir=env["pack_dir"],
        pack_zip=env["pack_zip"],
        code_zip=env["code_zip"],
        notebook_path=env["notebook"],
        expected_pack_zip_sha256="0" * 64,
        expected_pack_manifest_sha256=env["manifest_sha"],
        previous_code_zip_sha256=None,
        auto_rebuild=True,
    )
    assert rep_bad_hash["ok"] is False
    assert any(not c["ok"] and "colab_pack.zip SHA-256" in c["name"] for c in rep_bad_hash["checks"])

    # 4. Auto-build code zip cleanly -> PASS
    rep_built = run_preflight(
        repo_root=env["repo"],
        pack_dir=env["pack_dir"],
        pack_zip=env["pack_zip"],
        code_zip=env["code_zip"],
        notebook_path=env["notebook"],
        expected_pack_zip_sha256=env["pack_zip_sha"],
        expected_pack_manifest_sha256=env["manifest_sha"],
        previous_code_zip_sha256=None,
        auto_rebuild=True,
    )
    assert rep_built["ok"] is True
    assert env["code_zip"].exists()

    # 5. Make cthru_code.zip older than an edited source file -> stale!
    src_file = env["repo"] / "src" / "cthru" / "__init__.py"
    src_file.write_text("# v2 modified\n", encoding="utf-8")
    past_t = src_file.stat().st_mtime - 10.0
    os.utime(env["code_zip"], (past_t, past_t))

    rep_stale = run_preflight(
        repo_root=env["repo"],
        pack_dir=env["pack_dir"],
        pack_zip=env["pack_zip"],
        code_zip=env["code_zip"],
        notebook_path=env["notebook"],
        expected_pack_zip_sha256=env["pack_zip_sha"],
        expected_pack_manifest_sha256=env["manifest_sha"],
        previous_code_zip_sha256=None,
        auto_rebuild=False,
    )
    assert rep_stale["ok"] is False
    stale_chk = next(c for c in rep_stale["checks"] if c["name"] == "cthru_code.zip up to date")
    assert stale_chk["ok"] is False
    assert "newer than zip" in stale_chk["detail"]

    # 6. Auto-rebuild resolves staleness -> PASS, and subsequent --no-rebuild check PASSES
    rep_rebuilt = run_preflight(
        repo_root=env["repo"],
        pack_dir=env["pack_dir"],
        pack_zip=env["pack_zip"],
        code_zip=env["code_zip"],
        notebook_path=env["notebook"],
        expected_pack_zip_sha256=env["pack_zip_sha"],
        expected_pack_manifest_sha256=env["manifest_sha"],
        previous_code_zip_sha256=None,
        auto_rebuild=True,
    )
    assert rep_rebuilt["ok"] is True
    assert rep_rebuilt["rebuilt_code_zip"] is True

    rep_fresh = run_preflight(
        repo_root=env["repo"],
        pack_dir=env["pack_dir"],
        pack_zip=env["pack_zip"],
        code_zip=env["code_zip"],
        notebook_path=env["notebook"],
        expected_pack_zip_sha256=env["pack_zip_sha"],
        expected_pack_manifest_sha256=env["manifest_sha"],
        previous_code_zip_sha256=None,
        auto_rebuild=False,
    )
    assert rep_fresh["ok"] is True
    assert rep_fresh["rebuilt_code_zip"] is False


def test_quicktest_runs_flagged_not_reportable_end_to_end(tmp_path, capsys):
    """Tiny CPU quicktest run must be flagged NOT REPORTABLE by train, import, and eval_unet."""
    if not (REAL_PACK_DIR / "pack_manifest.json").exists():
        pytest.skip("Real data/processed/colab_pack not present")

    train_mod = runpy.run_path(str(TRAIN_SCRIPT))
    import_mod = runpy.run_path(str(IMPORT_SCRIPT))
    eval_mod = runpy.run_path(str(EVAL_SCRIPT))

    cfg = yaml.safe_load(resolve_path("configs/unet_sar_opt_mask.yaml").read_text(encoding="utf-8"))
    cfg["model"]["base_channels"] = 8
    cfg["model"]["depth"] = 2
    cfg["training"]["crop_size"] = 64
    cfg["training"]["batch_size"] = 2

    # 1. Train 2-epoch quicktest into a *_quicktest folder
    raw_run_dir = tmp_path / "colab_drive" / "unet_sar_opt_mask_seed42_quicktest"
    train_mod["train_single_seed"](
        cfg=cfg,
        seed=42,
        out_dir=raw_run_dir,
        manifest_path=REAL_PACK_DIR / "meta" / "manifest.csv",
        splits_path=REAL_PACK_DIR / "meta" / "splits.json",
        preprocess_config_path=REAL_PACK_DIR / "meta" / "preprocess.yaml",
        pack_dir=REAL_PACK_DIR,
        device_str="cpu",
        epochs_override=2,
        max_train_tiles=2,
        max_val_tiles=2,
        quick_test=True,
    )
    train_out = capsys.readouterr().out
    assert "NOT REPORTABLE" in train_out

    meta = json.loads((raw_run_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["config"]["quick_test"] is True
    assert meta["config"]["reportable"] is False

    ckpt = torch.load(raw_run_dir / "checkpoints" / "best.pth", map_location="cpu", weights_only=False)
    assert ckpt["quick_test"] is True
    assert ckpt["reportable"] is False

    # 2. Import run -> marked NOT REPORTABLE in verification record and stdout
    imported_root = tmp_path / "imported"
    rec = import_mod["verify_and_import_colab_run"](
        raw_run_dir,
        dest_root=imported_root,
        preprocess_config_path=resolve_path(DEFAULT_PREPROCESS_CONFIG_PATH),
        splits_path=resolve_path("data/splits.json"),
        pack_manifest_path=REAL_PACK_DIR / "pack_manifest.json",
    )
    imp_out = capsys.readouterr().out
    assert rec["quick_test"] is True
    assert rec["reportable"] is False
    assert "NOT REPORTABLE" in rec["reportable_note"]
    assert "NOT REPORTABLE" in imp_out

    imp_ver = json.loads((Path(rec["imported_dir"]) / "import_verification.json").read_text(encoding="utf-8"))
    assert imp_ver["quick_test"] is True
    assert imp_ver["reportable"] is False

    # 3. Eval on val -> prints NOT REPORTABLE warning and flags CSV/JSON outputs
    eval_out_dir = tmp_path / "eval_results"
    eval_res = eval_mod["evaluate_unet_checkpoint"](
        checkpoint_path=Path(rec["imported_dir"]) / "checkpoints" / "best.pth",
        split_name="val",
        final_test=False,
        pack_dir=REAL_PACK_DIR,
        out_dir=eval_out_dir,
        baselines_per_tile_csv=resolve_path("results/baselines_per_tile.csv"),
        max_tiles=2,
        bootstrap_resamples=50,
    )
    eval_out = capsys.readouterr().out
    assert "NOT REPORTABLE" in eval_out
    assert eval_res["quick_test"] is True
    assert eval_res["reportable"] is False

    summary_df = pd.read_csv(eval_res["summary_csv"])
    assert (summary_df["reportable"] == False).all()  # noqa: E712
    assert summary_df["ci_note"].str.contains("NOT REPORTABLE").all()

    per_tile_df = pd.read_csv(eval_res["per_tile_csv"])
    assert (per_tile_df["reportable"] == False).all()  # noqa: E712

    eval_meta = json.loads(Path(eval_res["run_meta_json"]).read_text(encoding="utf-8"))
    assert eval_meta["config"]["quick_test"] is True
    assert eval_meta["config"]["reportable"] is False


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--final-test"],
        ["-FinalTest"],
        ["--split", "test"],
    ],
)
def test_after_colab_ps1_refuses_final_test(tmp_path, extra_args):
    """scripts/after_colab.ps1 MUST refuse to run when --final-test or test-split flags are passed."""
    assert AFTER_COLAB_PS1.exists()
    dummy_run = tmp_path / "dummy_run"
    dummy_run.mkdir()

    cmd = [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(AFTER_COLAB_PS1),
        "-RunDir",
        str(dummy_run),
        *extra_args,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    assert proc.returncode != 0, f"after_colab.ps1 unexpectedly succeeded with {extra_args}: {combined}"
    assert "REFUSED" in combined, f"Expected explicit REFUSED message, got:\n{combined}"

    # Static guarantee: after_colab.ps1 invokes eval_unet.py ONLY with --split val
    script_text = AFTER_COLAB_PS1.read_text(encoding="utf-8")
    assert '"--split", "val"' in script_text


def test_colab_notebook_has_quicktest_settings_and_download_cell():
    """Verify notebooks/colab_phase4.ipynb has CONFIG/NUM_SEEDS/QUICK_TEST top cell and download list."""
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 6

    settings_cell = code_cells[0]
    assert 'CONFIG = "unet_sar_opt_mask"' in settings_cell
    assert "unet_opt_mask" in settings_cell
    assert "NUM_SEEDS =" in settings_cell
    assert "QUICK_TEST =" in settings_cell

    all_code = "\n".join(code_cells)
    assert "--quick-test" in all_code
    assert "--resume" in all_code
    assert "DOWNLOAD THESE FILES" in all_code
    assert "after_colab.ps1" in all_code
