"""Phase 4 unit & tiny CPU smoke tests (clearly labelled test fixtures; never reported as results).

Covers:
  - Skill score & cloud-coverage bin assignment
  - Lossless compact Colab pack byte-identity vs raw GeoTIFFs (random sample of real tiles)
  - Dataset equivalence between pack reader and raw GeoTIFF reader
  - Pack hash verifier catching corruption
  - 1-step CPU U-Net smoke training for BOTH ablations (unet_opt_mask & unet_sar_opt_mask) + resume
  - Colab run importer accepting verified runs and REFUSING mismatched hashes or missing files
  - Local eval_unet.py refusing test split without --final-test and running val evaluation cleanly
  - Colab notebook JSON validity
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import runpy

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch
import yaml

from cthru.data.dataset import SatelliteFusionDataset
from cthru.data.preprocess import DEFAULT_PREPROCESS_CONFIG_PATH, load_preprocess_config
from cthru.data.splits import _resolve_manifest_path
from cthru.paths import resolve_path
from cthru.utils.metrics import (
    assign_cloud_bin,
    compute_skill_score_bootstrap,
    paired_diff_bootstrap_ci,
)

REAL_PACK_DIR = resolve_path("data/processed/colab_pack")
REAL_MANIFEST = resolve_path("data/manifest.csv")
REAL_SPLITS = resolve_path("data/splits.json")
FIXTURE_MANIFEST = resolve_path("tests/fixtures/sen12mscr/fixture_manifest.csv")


def test_skill_score_and_cloud_bins():
    """Verify cloud-coverage bins (10-30, 30-60, 60-95) and skill score properties."""
    assert assign_cloud_bin(9.9) == "<10"
    assert assign_cloud_bin(10.0) == "10-30"
    assert assign_cloud_bin(29.99) == "10-30"
    assert assign_cloud_bin(30.0) == "30-60"
    assert assign_cloud_bin(59.99) == "30-60"
    assert assign_cloud_bin(60.0) == "60-95"
    assert assign_cloud_bin(95.0) == "60-95"
    assert assign_cloud_bin(95.1) == ">95"

    # Train-mean baseline vs itself -> skill == 0.0 and CI == [0.0, 0.0] by definition
    ref = [0.04, 0.05, 0.03, 0.06]
    sk_self = compute_skill_score_bootstrap(ref, ref, n_resamples=300, seed=42)
    assert sk_self["skill"] == pytest.approx(0.0, abs=1e-12)
    assert sk_self["ci_low"] == pytest.approx(0.0, abs=1e-12)
    assert sk_self["ci_high"] == pytest.approx(0.0, abs=1e-12)

    # Half the MSE -> skill == +0.5
    better = [0.5 * v for v in ref]
    sk_better = compute_skill_score_bootstrap(better, ref, n_resamples=300, seed=42)
    assert sk_better["skill"] == pytest.approx(0.5, abs=1e-12)

    # Double the MSE -> skill == -1.0
    worse = [2.0 * v for v in ref]
    sk_worse = compute_skill_score_bootstrap(worse, ref, n_resamples=300, seed=42)
    assert sk_worse["skill"] == pytest.approx(-1.0, abs=1e-12)

    # Paired difference bootstrap
    pd_res = paired_diff_bootstrap_ci([2.0, 4.0, 6.0], [1.0, 3.0, 5.0], n_resamples=300, seed=42)
    assert pd_res["mean"] == pytest.approx(1.0, abs=1e-12)


def test_real_colab_pack_byte_identical_and_dataset_equivalence():
    """Random sample of real packed tiles is byte-identical to raw bands and yields identical tensors."""
    pack_man = REAL_PACK_DIR / "pack_manifest.json"
    if not pack_man.exists():
        pytest.skip("Real data/processed/colab_pack not yet built")

    manifest_data = json.loads(pack_man.read_text(encoding="utf-8"))
    assert manifest_data["tile_count"] == 1272
    assert manifest_data["lossless_native_dtypes"] is True
    assert manifest_data["scaling_or_clipping_applied"] is False

    df = pd.read_csv(REAL_MANIFEST, dtype={"pair_id": str, "scene_id": str, "patch_id": str})
    df_by_id = df.set_index("pair_id", drop=False)

    rng = random.Random(2026)
    all_pids = df["pair_id"].tolist()
    sample_pids = rng.sample(all_pids, k=min(20, len(all_pids)))

    # 1. Byte-level identity against raw GeoTIFF bands (no scaling, no clipping, native dtypes)
    for pid in sample_pids:
        row = df_by_id.loc[pid]
        npz_p = REAL_PACK_DIR / "tiles" / f"{pid}.npz"
        assert npz_p.exists()

        with np.load(npz_p, allow_pickle=False) as z:
            p_sar = z["sar"]
            p_s2c = z["s2_cloudy"]
            p_s2f = z["s2_clear"]
            p_tf = tuple(float(v) for v in z["transform"][:6])
            p_crs = str(z["crs"].item())

        s1_p = _resolve_manifest_path(str(row["sar_vv_path"]), resolve_path("."))
        s2c_p = _resolve_manifest_path(str(row["cloudy_optical_path"]), resolve_path("."))
        s2f_p = _resolve_manifest_path(str(row["clear_optical_path"]), resolve_path("."))

        with rasterio.open(s1_p) as src:
            raw_sar = src.read([1, 2])
        with rasterio.open(s2c_p) as src:
            raw_s2c = src.read([3, 4, 8, 11])
            raw_tf = tuple(float(v) for v in tuple(src.transform)[:6])
            raw_crs = str(src.crs)
        with rasterio.open(s2f_p) as src:
            raw_s2f = src.read([3, 4, 8, 11])

        assert p_sar.dtype == raw_sar.dtype and p_sar.tobytes() == raw_sar.tobytes()
        assert p_s2c.dtype == raw_s2c.dtype and p_s2c.tobytes() == raw_s2c.tobytes()
        assert p_s2f.dtype == raw_s2f.dtype and p_s2f.tobytes() == raw_s2f.tobytes()
        assert p_tf == raw_tf
        assert p_crs == raw_crs

    # 2. PyTorch Dataset equivalence (pack_dir vs raw GeoTIFFs)
    ds_raw = SatelliteFusionDataset(
        manifest_csv=REAL_MANIFEST,
        split_pair_ids=sample_pids,
        data_root=resolve_path("."),
        pack_dir=None,
        augment=False,
    )
    ds_pack = SatelliteFusionDataset(
        manifest_csv=REAL_MANIFEST,
        split_pair_ids=sample_pids,
        data_root=resolve_path("."),
        pack_dir=REAL_PACK_DIR,
        augment=False,
    )
    assert len(ds_raw) == len(ds_pack) == len(sample_pids)
    for i in range(len(sample_pids)):
        a = ds_raw[i]
        b = ds_pack[i]
        for tk in ("x", "y", "mask", "sar", "cloudy_optical", "clear_optical", "transform"):
            assert torch.equal(a[tk], b[tk]), f"Tensor mismatch on {tk} for {a['pair_id']}"
        assert a["pair_id"] == b["pair_id"]
        assert a["scene_id"] == b["scene_id"]
        assert a["patch_id"] == b["patch_id"]
        assert a["crs"] == b["crs"]


def test_pack_verifier_detects_corruption_on_fixture_pack(tmp_path: Path):
    """verify_colab_pack passes on intact pack and FAILS when 1 byte of a packed tile is corrupted."""
    pack_mod = runpy.run_path(str(resolve_path("scripts/build_colab_pack.py")))
    df = pd.read_csv(FIXTURE_MANIFEST, dtype=str)
    splits_p = tmp_path / "fixture_splits.json"
    splits_p.write_text(
        json.dumps(
            {
                "train": df["pair_id"].tolist()[:2],
                "val": [],
                "test": [],
                "scenes": {"train": ["102"], "val": [], "test": []},
            }
        ),
        encoding="utf-8",
    )
    out_pack = tmp_path / "mini_pack"
    pack_mod["build_colab_pack"](
        splits_path=splits_p,
        manifest_path=FIXTURE_MANIFEST,
        preprocess_config_path=resolve_path(DEFAULT_PREPROCESS_CONFIG_PATH),
        data_root=resolve_path("."),
        out_dir=out_pack,
        zip_path=None,
    )

    v_ok = pack_mod["verify_colab_pack"](out_pack)
    assert v_ok["ok"] is True

    # Corrupt 1 byte in first tile .npz -> verifier must catch SHA-256 mismatch
    tile_file = next((out_pack / "tiles").glob("*.npz"))
    orig = bytearray(tile_file.read_bytes())
    orig[-1] ^= 0xFF
    tile_file.write_bytes(bytes(orig))

    v_bad = pack_mod["verify_colab_pack"](out_pack)
    assert v_bad["ok"] is False
    assert any("SHA-256 mismatch" in e for e in v_bad["errors"])


def test_train_unet_smoke_both_ablations_resume_import_and_eval_guards(tmp_path: Path):
    """End-to-end tiny CPU smoke test: train 1 epoch (both ablations), resume, import guard, eval guard."""
    train_mod = runpy.run_path(str(resolve_path("scripts/train_unet.py")))
    import_mod = runpy.run_path(str(resolve_path("scripts/import_colab_run.py")))
    eval_mod = runpy.run_path(str(resolve_path("scripts/eval_unet.py")))
    pack_mod = runpy.run_path(str(resolve_path("scripts/build_colab_pack.py")))

    # Build a tiny 2-scene fixture manifest/splits? Use fixture Scene 102 tiles (train=2, val=2)
    # Note: for smoke training & import/eval unit test, use distinct pair_ids from real fixtures
    df_fix = pd.read_csv(FIXTURE_MANIFEST, dtype=str)
    assert len(df_fix) >= 4
    # Create a tiny valid splits.json using real Scene 102 + real Scene 108 tiles if available on disk,
    # otherwise fall back to fixture-only train/val (skipping verify_splits cross-scene check only if raw absent)
    if not (REAL_SPLITS.exists() and REAL_MANIFEST.exists()):
        pytest.skip("Real data/splits.json and data/manifest.csv required for end-to-end smoke test")

    # Build a tiny 4-tile pack (2 real train from Scene 102, 2 real val from Scene 108, 1 real test from Scene 112)
    real_sp = json.loads(REAL_SPLITS.read_text(encoding="utf-8"))
    mini_splits_p = tmp_path / "mini_splits.json"
    mini_splits_p.write_text(
        json.dumps(
            {
                "train": real_sp["train"][:2],
                "val": real_sp["val"][:2],
                "test": real_sp["test"][:1],
                "scenes": {"train": ["102"], "val": ["108"], "test": ["112"]},
            }
        ),
        encoding="utf-8",
    )
    mini_pack = tmp_path / "mini_pack"
    pack_info = pack_mod["build_colab_pack"](
        splits_path=mini_splits_p,
        manifest_path=REAL_MANIFEST,
        preprocess_config_path=resolve_path(DEFAULT_PREPROCESS_CONFIG_PATH),
        data_root=resolve_path("."),
        out_dir=mini_pack,
        zip_path=None,
    )

    # 1. Tiny CPU smoke train for BOTH ablations (base_channels=8, depth=2, crop_size=64, 1 epoch)
    for cfg_file in ("configs/unet_opt_mask.yaml", "configs/unet_sar_opt_mask.yaml"):
        cfg = yaml.safe_load(resolve_path(cfg_file).read_text(encoding="utf-8"))
        cfg["model"]["base_channels"] = 8
        cfg["model"]["depth"] = 2
        cfg["training"]["crop_size"] = 64
        cfg["training"]["batch_size"] = 2
        cfg["training"]["epochs"] = 1
        cfg["training"]["mixed_precision"] = False

        run_dir = tmp_path / "raw_runs" / f"{cfg['experiment_name']}_seed42"
        res1 = train_mod["train_single_seed"](
            cfg=cfg,
            seed=42,
            out_dir=run_dir,
            manifest_path=mini_pack / "meta" / "manifest.csv",
            splits_path=mini_pack / "meta" / "splits.json",
            preprocess_config_path=mini_pack / "meta" / "preprocess.yaml",
            pack_dir=mini_pack,
            device_str="cpu",
            resume=False,
        )
        assert res1["last_epoch"] == 1
        assert math.isfinite(res1["best_val_loss"])
        assert (run_dir / "checkpoints" / "best.pth").exists()
        assert (run_dir / "checkpoints" / "last.pth").exists()
        assert (run_dir / "run_meta.json").exists()
        assert (run_dir / "train_log.csv").exists()

        # Verify provenance metadata embedded inside best.pth
        ckpt = torch.load(run_dir / "checkpoints" / "best.pth", map_location="cpu", weights_only=False)
        assert ckpt["pack_manifest_sha256"] == pack_info["pack_manifest_sha256"]
        assert ckpt["preprocess_config_sha256"] == load_preprocess_config().config_sha256
        assert ckpt["seed"] == 42

    # 2. Verify resume works (epoch 1 -> epoch 2 on unet_sar_opt_mask)
    sar_cfg = yaml.safe_load(resolve_path("configs/unet_sar_opt_mask.yaml").read_text(encoding="utf-8"))
    sar_cfg["model"]["base_channels"] = 8
    sar_cfg["model"]["depth"] = 2
    sar_cfg["training"]["crop_size"] = 64
    sar_cfg["training"]["batch_size"] = 2
    sar_cfg["training"]["epochs"] = 2
    sar_cfg["training"]["mixed_precision"] = False
    sar_run_dir = tmp_path / "raw_runs" / "unet_sar_opt_mask_seed42"

    res2 = train_mod["train_single_seed"](
        cfg=sar_cfg,
        seed=42,
        out_dir=sar_run_dir,
        manifest_path=mini_pack / "meta" / "manifest.csv",
        splits_path=mini_pack / "meta" / "splits.json",
        preprocess_config_path=mini_pack / "meta" / "preprocess.yaml",
        pack_dir=mini_pack,
        device_str="cpu",
        resume=True,
    )
    assert res2["last_epoch"] == 2
    log_df = pd.read_csv(sar_run_dir / "train_log.csv")
    assert log_df["epoch"].tolist() == [1, 2]

    # 3. Verify import_colab_run.py accepts valid run and REFUSES mismatched hashes / missing files
    import_dest = tmp_path / "imported_runs"
    imp_ok = import_mod["verify_and_import_colab_run"](
        sar_run_dir,
        dest_root=import_dest,
        preprocess_config_path=resolve_path(DEFAULT_PREPROCESS_CONFIG_PATH),
        splits_path=mini_splits_p,
        pack_manifest_path=mini_pack / "pack_manifest.json",
    )
    assert (Path(imp_ok["imported_dir"]) / "import_verification.json").exists()

    # Refuses mismatched preprocess hash
    bad_meta_dir = tmp_path / "tampered_hash_run"
    import shutil
    shutil.copytree(sar_run_dir, bad_meta_dir)
    rm = json.loads((bad_meta_dir / "run_meta.json").read_text(encoding="utf-8"))
    rm["preprocess_config_sha256"] = "0" * 64
    (bad_meta_dir / "run_meta.json").write_text(json.dumps(rm), encoding="utf-8")
    with pytest.raises(ValueError, match="preprocess_config_sha256 mismatch"):
        import_mod["verify_and_import_colab_run"](
            bad_meta_dir,
            dest_root=import_dest,
            preprocess_config_path=resolve_path(DEFAULT_PREPROCESS_CONFIG_PATH),
            splits_path=mini_splits_p,
            pack_manifest_path=mini_pack / "pack_manifest.json",
            overwrite=True,
        )

    # Refuses missing required file (train_log.csv)
    missing_file_dir = tmp_path / "missing_file_run"
    shutil.copytree(sar_run_dir, missing_file_dir)
    (missing_file_dir / "train_log.csv").unlink()
    with pytest.raises(ValueError, match="missing files"):
        import_mod["verify_and_import_colab_run"](
            missing_file_dir,
            dest_root=import_dest,
            preprocess_config_path=resolve_path(DEFAULT_PREPROCESS_CONFIG_PATH),
            splits_path=mini_splits_p,
            pack_manifest_path=mini_pack / "pack_manifest.json",
            overwrite=True,
        )

    # 4. Verify eval_unet.py REFUSES test split without --final-test, and succeeds on val
    imported_ckpt = Path(imp_ok["imported_dir"]) / "checkpoints" / "best.pth"
    with pytest.raises(PermissionError, match="--final-test"):
        eval_mod["evaluate_unet_checkpoint"](
            imported_ckpt,
            split_name="test",
            final_test=False,
            manifest_path=REAL_MANIFEST,
            splits_path=mini_splits_p,
            pack_dir=mini_pack,
            out_dir=tmp_path / "eval_out",
        )

    eval_out = eval_mod["evaluate_unet_checkpoint"](
        imported_ckpt,
        split_name="val",
        final_test=False,
        manifest_path=REAL_MANIFEST,
        splits_path=mini_splits_p,
        pack_dir=mini_pack,
        out_dir=tmp_path / "eval_out",
        bootstrap_resamples=100,
        save_visuals=True,
    )
    assert Path(eval_out["summary_csv"]).exists()
    assert Path(eval_out["per_tile_csv"]).exists()
    assert Path(eval_out["paired_csv"]).exists()
    assert Path(eval_out["run_meta_json"]).exists()
    assert Path(eval_out["best_visual"]).exists()
    assert Path(eval_out["worst_visual"]).exists()


def test_colab_notebook_is_valid_nbformat4():
    """Verify notebooks/colab_phase4.ipynb parses cleanly and includes required Colab workflow steps."""
    nb_path = resolve_path("notebooks/colab_phase4.ipynb")
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "drive.mount" in all_src
    assert "verify_colab_pack" in all_src
    assert "scripts/train_unet.py" in all_src
    assert "unet_opt_mask.yaml" in all_src
    assert "unet_sar_opt_mask.yaml" in all_src
