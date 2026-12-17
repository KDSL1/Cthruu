"""Stage 2 tests: SAR-conditioned diffusion denoiser, DDIM sampler, and TEAF compositing.

Runs strictly on CPU with tiny step counts and real SEN12MS-CR pack tiles from
the train split ONLY (held-out Test Scene 112 is never touched).
"""

from __future__ import annotations

import json
import numpy as np
import pytest
import torch

from cthru.data.dataset import SatelliteFusionDataset
from cthru.models.diffusion import (
    SARConditionedDiffusion,
    SARConditionedDiffusionUNet,
    count_parameters,
    make_beta_schedule,
    summarize_diffusion_samples,
)
from cthru.paths import resolve_path
from cthru.teaf.fusion import (
    PROVENANCE_ESTIMATED,
    PROVENANCE_INSUFFICIENT,
    PROVENANCE_OBSERVED,
    composite_diffusion_samples,
    fuse_model_prediction,
)

REAL_PACK_DIR = resolve_path("data/processed/colab_pack")


def _load_real_train_tiles(count: int = 2, crop_size: int = 64) -> list[dict]:
    """Load real train-split tiles (never Scene 112) having both clear and cloud pixels."""
    if not (REAL_PACK_DIR / "pack_manifest.json").exists():
        pytest.skip("Real data/processed/colab_pack not present")

    splits = json.loads((REAL_PACK_DIR / "meta" / "splits.json").read_text(encoding="utf-8"))
    train_ids = list(splits["train"])
    # Verify no Scene 112 test tiles are ever loaded here
    assert all("_112_" not in pid for pid in train_ids)

    ds = SatelliteFusionDataset(
        manifest_csv=REAL_PACK_DIR / "meta" / "manifest.csv",
        split_pair_ids=train_ids[:40],
        pack_dir=REAL_PACK_DIR,
        preprocess_config=REAL_PACK_DIR / "meta" / "preprocess.yaml",
        augment=False,
        crop_size=None,
    )

    selected = []
    for idx in range(len(ds)):
        item = ds[idx]
        mask_full = item["mask"][0]  # (256, 256)
        # Find a deterministic crop_size x crop_size window containing both cloud and clear pixels
        found = False
        for top in range(0, 256 - crop_size + 1, 32):
            for left in range(0, 256 - crop_size + 1, 32):
                m_win = mask_full[top : top + crop_size, left : left + crop_size]
                cloud_frac = float((m_win > 0.5).float().mean().item())
                if 0.05 <= cloud_frac <= 0.95:
                    selected.append(
                        {
                            "x": item["x"][:, top : top + crop_size, left : left + crop_size].contiguous(),
                            "y": item["y"][:, top : top + crop_size, left : left + crop_size].contiguous(),
                            "mask": item["mask"][:, top : top + crop_size, left : left + crop_size].contiguous(),
                            "pair_id": item["pair_id"],
                        }
                    )
                    found = True
                    break
            if found:
                break
        if len(selected) >= count:
            break

    assert len(selected) == count, "Could not find real train tiles with mixed clear/cloud pixels"
    return selected


def _make_tiny_diffusion(*, use_sar: bool = True, schedule: str = "cosine") -> SARConditionedDiffusion:
    """Small-channel CPU instance for fast unit testing (architecture identical to default)."""
    torch.manual_seed(1234)
    return SARConditionedDiffusion(
        timesteps=1000,
        schedule=schedule,  # type: ignore[arg-type]
        use_sar=use_sar,
        base_channels=8,
        depth=2,
        time_emb_dim=32,
        dropout=0.1,
        default_ddim_steps=3,
        default_eta=0.0,
    )


def test_default_denoiser_parameter_count_measured_and_compact():
    """Parameter count must be measured by a function (not hardcoded) and well below 30M."""
    sar_diff = SARConditionedDiffusion(use_sar=True)
    opt_diff = SARConditionedDiffusion(use_sar=False)

    n_sar_fn = count_parameters(sar_diff.denoiser)
    n_sar_method = sar_diff.parameter_count()
    n_sar_direct = sum(p.numel() for p in sar_diff.denoiser.parameters())
    assert n_sar_fn == n_sar_method == n_sar_direct
    assert 1_000_000 < n_sar_fn < 30_000_000

    n_opt_fn = count_parameters(opt_diff.denoiser)
    assert n_opt_fn == opt_diff.parameter_count()
    assert n_opt_fn < n_sar_fn  # 7 input channels vs 9 input channels


def test_schedules_and_cloud_weighted_training_loss_on_real_tiles():
    """Both cosine and linear schedules work; cloud-weighted eps-MSE runs on real [0, 1] tiles."""
    b_cos = make_beta_schedule(1000, schedule="cosine")
    b_lin = make_beta_schedule(1000, schedule="linear")
    assert b_cos.shape == (1000,) and b_lin.shape == (1000,)
    assert torch.isfinite(b_cos).all() and torch.isfinite(b_lin).all()
    assert float(b_cos.min()) > 0.0 and float(b_cos.max()) < 1.0
    assert float(b_lin.min()) > 0.0 and float(b_lin.max()) < 1.0

    tiles = _load_real_train_tiles(count=2, crop_size=64)
    cond = torch.stack([t["x"] for t in tiles], dim=0)  # (2, 6, 64, 64)
    target = torch.stack([t["y"] for t in tiles], dim=0)  # (2, 3, 64, 64) in [0, 1]

    for sched in ("cosine", "linear"):
        model = _make_tiny_diffusion(use_sar=True, schedule=sched)
        t_fixed = torch.tensor([10, 500], dtype=torch.long)
        noise_fixed = torch.zeros_like(target)
        loss_uniform = model.training_loss(
            target, cond, timesteps=t_fixed, noise=noise_fixed, cloud_weight=1.0, clear_weight=1.0
        )
        loss_cloud_heavy = model.training_loss(
            target, cond, timesteps=t_fixed, noise=noise_fixed, cloud_weight=8.0, clear_weight=1.0
        )
        assert loss_uniform.ndim == 0 and torch.isfinite(loss_uniform) and float(loss_uniform.detach().item()) > 0.0
        assert loss_cloud_heavy.ndim == 0 and torch.isfinite(loss_cloud_heavy) and float(loss_cloud_heavy.detach().item()) > 0.0
        assert not torch.isclose(loss_uniform, loss_cloud_heavy)

    # Backward pass check (no actual training loop)
    model = _make_tiny_diffusion(use_sar=True, schedule="cosine")
    loss = model.training_loss(target, cond, cloud_weight=5.0)
    loss.backward()
    has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.denoiser.parameters())
    assert has_grad


def test_ddim_shapes_finiteness_reproducibility_and_mean_std():
    """Batched DDIM returns finite [0, 1] samples; same seed is identical, different seeds differ."""
    tiles = _load_real_train_tiles(count=2, crop_size=64)
    cond_batch = torch.stack([t["x"] for t in tiles], dim=0)  # (2, 6, 64, 64)
    cond_single = tiles[0]["x"]  # (6, 64, 64)

    model = _make_tiny_diffusion(use_sar=True, schedule="cosine")

    # 4D batched input -> (N, B, 3, H, W)
    s_a = model.sample(cond_batch, n_samples=3, seed=42, num_steps=3, eta=0.0)
    s_b = model.sample(cond_batch, n_samples=3, seed=42, num_steps=3, eta=0.0)
    s_c = model.sample(cond_batch, n_samples=3, seed=99, num_steps=3, eta=0.0)

    assert s_a.shape == (3, 2, 3, 64, 64)
    assert torch.isfinite(s_a).all()
    assert float(s_a.min()) >= 0.0 and float(s_a.max()) <= 1.0
    assert torch.equal(s_a, s_b), "Same seed must produce identical DDIM samples"
    assert not torch.allclose(s_a, s_c), "Different seeds must produce different DDIM samples"

    # Chunked sample_batch_size with eta > 0 matches unchunked within float32 conv precision,
    # and repeats bit-identically under the same seed
    s_eta_full = model.sample(cond_batch, n_samples=2, seed=7, num_steps=3, eta=0.5)
    s_eta_chunk_a = model.sample(cond_batch, n_samples=2, seed=7, num_steps=3, eta=0.5, sample_batch_size=2)
    s_eta_chunk_b = model.sample(cond_batch, n_samples=2, seed=7, num_steps=3, eta=0.5, sample_batch_size=2)
    assert torch.equal(s_eta_chunk_a, s_eta_chunk_b)
    assert torch.allclose(s_eta_full, s_eta_chunk_a, atol=1e-5)

    # 3D single tile -> (N, 3, H, W) and summarize_diffusion_samples helper
    s_single = model.sample(cond_single, n_samples=3, seed=42, num_steps=3, eta=0.0)
    assert s_single.shape == (3, 3, 64, 64)
    stats = summarize_diffusion_samples(s_single)
    assert stats["mean"].shape == (3, 64, 64)
    assert stats["per_band_std"].shape == (3, 64, 64)
    assert stats["std"].shape == (64, 64)
    assert torch.isfinite(stats["mean"]).all() and torch.isfinite(stats["std"]).all()
    assert float(stats["std"].max()) > 0.0


def test_sar_conditioning_changes_output_and_opt_only_ablation_ignores_sar():
    """Changing SAR channels changes output for use_sar=True, and has zero effect for use_sar=False."""
    tile = _load_real_train_tiles(count=1, crop_size=64)[0]
    cond_orig = tile["x"].clone()  # (6, 64, 64)
    cond_sar_mod = tile["x"].clone()
    cond_sar_mod[4:6] = (1.0 - cond_sar_mod[4:6]).clamp(0.0, 1.0)

    sar_model = _make_tiny_diffusion(use_sar=True)
    out_orig = sar_model.sample(cond_orig, n_samples=2, seed=42, num_steps=3, eta=0.0)
    out_sar_mod = sar_model.sample(cond_sar_mod, n_samples=2, seed=42, num_steps=3, eta=0.0)
    diff = float((out_orig - out_sar_mod).abs().max().item())
    assert diff > 1e-5, f"SAR conditioning did not affect diffusion output (max abs diff={diff})"

    opt_model = _make_tiny_diffusion(use_sar=False)
    out_opt_6ch_a = opt_model.sample(cond_orig, n_samples=2, seed=42, num_steps=3, eta=0.0)
    out_opt_6ch_b = opt_model.sample(cond_sar_mod, n_samples=2, seed=42, num_steps=3, eta=0.0)
    out_opt_4ch = opt_model.sample(cond_orig[:4], n_samples=2, seed=42, num_steps=3, eta=0.0)
    assert torch.equal(out_opt_6ch_a, out_opt_6ch_b)
    assert torch.equal(out_opt_6ch_a, out_opt_4ch)


def test_diffusion_compositing_keeps_clear_pixels_byte_identical():
    """Routing diffusion sampler output through teaf/fusion.py keeps clear pixels byte-identical."""
    tile = _load_real_train_tiles(count=1, crop_size=64)[0]
    cond = tile["x"]  # (6, 64, 64)
    cloudy_opt = cond[:3].numpy().astype(np.float32, copy=True)
    cloud_mask = tile["mask"][0].numpy().astype(np.float32, copy=True)
    is_clear = cloud_mask <= 0.5
    is_cloud = cloud_mask > 0.5
    assert np.any(is_clear) and np.any(is_cloud)

    model = _make_tiny_diffusion(use_sar=True)

    # 1. Direct sampler -> composite_diffusion_samples -> fuse_evidence_preserving
    samples = model.sample(cond, n_samples=3, seed=42, num_steps=3, eta=0.0)
    comp = composite_diffusion_samples(cloudy_opt, samples, cloud_mask)

    assert comp["fused"].shape == cloudy_opt.shape
    assert comp["fused"].dtype == cloudy_opt.dtype
    assert np.array_equal(comp["fused"][:, is_clear], cloudy_opt[:, is_clear])
    assert comp["fused"][:, is_clear].tobytes() == cloudy_opt[:, is_clear].tobytes()
    assert np.all(comp["provenance"][is_clear] == PROVENANCE_OBSERVED)
    assert np.all(comp["provenance"][is_cloud] == PROVENANCE_ESTIMATED)
    assert comp["uncertainty_map"] is not None
    assert comp["uncertainty_map"].shape == cloud_mask.shape

    # 2. Model dispatcher fuse_model_prediction with an insufficient-evidence threshold
    thresh = float(np.median(comp["uncertainty_map"][is_cloud]))
    dispatched = fuse_model_prediction(
        model,
        cloudy_opt,
        cond,
        cloud_mask,
        n_passes=3,
        seed=42,
        num_steps=3,
        eta=0.0,
        insufficient_threshold=thresh,
    )
    assert dispatched["prediction"]["method"] == "diffusion_std"
    assert dispatched["fused"][:, is_clear].tobytes() == cloudy_opt[:, is_clear].tobytes()
    assert np.all(dispatched["provenance"][is_clear] == PROVENANCE_OBSERVED)
    assert np.any(dispatched["provenance"][is_cloud] == PROVENANCE_INSUFFICIENT)
    ins_mask = dispatched["provenance"] == PROVENANCE_INSUFFICIENT
    assert np.isnan(dispatched["fused"][:, ins_mask]).all()
