"""Unit tests for Stage 3: cGAN generator, discriminator, metrics, and training sanity.

Uses ONLY real tiles from tests/fixtures/sen12mscr/.
No simulated or synthetic arrays standing in for imagery.
"""

from pathlib import Path
import pytest
import numpy as np
import torch

from cthru.data.dataset import SatelliteFusionDataset
from cthru.models.gan_model import Pix2PixModel
from cthru.models.patchgan import PatchGANDiscriminator, compute_patchgan_receptive_field
from cthru.models.unet import Pix2PixGenerator
from cthru.utils.metrics import (
    calculate_mse,
    calculate_psnr,
    calculate_sam,
    calculate_ssim,
    compute_all_metrics,
)

FIXTURES_DIR = Path("tests/fixtures/sen12mscr")


def get_real_fixture_dataset() -> SatelliteFusionDataset:
    """Load dataset from real fixture tiles."""
    from cthru.data.manifest import PairingConfig, scan_and_build_manifest
    manifest_csv = FIXTURES_DIR / "fixture_manifest.csv"
    if not manifest_csv.exists():
        config = PairingConfig(
            min_cloud_pct=0.0,
            max_cloud_pct=100.0,
            target_max_cloud_pct=100.0,
            train_scenes=["102"],
            val_scenes=[],
            test_scenes=[],
        )
        scan_and_build_manifest(FIXTURES_DIR, manifest_csv, config)
    return SatelliteFusionDataset(manifest_csv=manifest_csv, augment=False)


def test_generator_architecture_and_output_range():
    """Verify 8-level U-Net Generator maps (B, 6, 256, 256) -> (B, 3, 256, 256) in [0, 1]."""
    dataset = get_real_fixture_dataset()
    sample = dataset[0]
    real_x = sample["x"].unsqueeze(0)  # (1, 6, 256, 256)

    generator = Pix2PixGenerator(in_channels=6, out_channels=3)
    generator.eval()

    with torch.no_grad():
        out = generator(real_x)

    assert out.shape == (1, 3, 256, 256), f"Expected (1, 3, 256, 256), got {out.shape}"
    assert out.dtype == torch.float32
    assert 0.0 <= out.min().item() and out.max().item() <= 1.0, "Output not bounded in [0, 1] by Sigmoid"


def test_patchgan_receptive_field():
    """Verify theoretical receptive field of PatchGAN discriminator is exactly 70x70."""
    rf = compute_patchgan_receptive_field()
    assert rf == 70, f"Expected receptive field 70, got {rf}"

    # Also test forward shape on real data: (B, 9, 256, 256)
    dataset = get_real_fixture_dataset()
    sample = dataset[0]
    real_x = sample["x"].unsqueeze(0)  # (1, 6, 256, 256)
    real_y = sample["y"].unsqueeze(0)  # (1, 3, 256, 256)
    real_pair = torch.cat([real_x, real_y], dim=1)  # (1, 9, 256, 256)

    disc = PatchGANDiscriminator(in_channels=9)
    disc.eval()

    with torch.no_grad():
        d_out = disc(real_pair)

    # 256 -> 128 -> 64 -> 32 -> 31 -> 30 (standard 30x30 output map)
    assert d_out.shape == (1, 1, 30, 30)


def test_metric_sanity_on_real_tile():
    """Verify metric identity: PSNR(x,x) is inf, SSIM(x,x)=1.0, SAM(x,x)=0.0, MSE(x,x)=0.0."""
    dataset = get_real_fixture_dataset()
    sample = dataset[0]
    real_target = sample["y"]  # (3, 256, 256)
    real_mask = sample["mask"]  # (1, 256, 256)

    metrics = compute_all_metrics(real_target, real_target, real_mask)

    assert np.isinf(metrics["psnr_full"]), f"Expected inf PSNR, got {metrics['psnr_full']}"
    assert abs(metrics["ssim_full"] - 1.0) < 1e-4, f"Expected SSIM=1.0, got {metrics['ssim_full']}"
    assert abs(metrics["sam_full"] - 0.0) < 1e-4, f"Expected SAM=0.0, got {metrics['sam_full']}"
    assert abs(metrics["mse_full"] - 0.0) < 1e-6, f"Expected MSE=0.0, got {metrics['mse_full']}"

    # Handle empty cloud mask properly
    empty_mask = torch.zeros_like(real_mask)
    empty_metrics = compute_all_metrics(real_target, real_target, empty_mask)
    assert np.isnan(empty_metrics["psnr_cloud"]), "Expected NaN for empty cloud mask region"
    assert np.isnan(empty_metrics["ssim_cloud"]), "Expected NaN for empty cloud mask region"
    assert np.isnan(empty_metrics["sam_cloud"]), "Expected NaN for empty cloud mask region"
    assert np.isnan(empty_metrics["mse_cloud"]), "Expected NaN for empty cloud mask region"
