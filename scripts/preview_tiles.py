#!/usr/bin/env python
"""Generate visual preview grid of real input tiles X and target tiles Y."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

from cthru.data.dataset import SatelliteFusionDataset


def preview_dataset_samples(
    manifest_csv: Path, output_png: Path, num_samples: int = 4
):
    """Generate visual preview showing real Input X [RGB composite, Cloud Mask, SAR VV/VH] and Target Y [RGB]."""
    dataset = SatelliteFusionDataset(manifest_csv=manifest_csv, augment=False)
    if len(dataset) == 0:
        print("[!] Dataset is empty. Cannot preview.")
        return

    n = min(num_samples, len(dataset))
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for i in range(n):
        sample = dataset[i]
        x = sample["x"].numpy()  # (6, 256, 256) -> [Green, Red, NIR, Mask, VV, VH]
        y = sample["y"].numpy()  # (3, 256, 256) -> [Green, Red, NIR]

        # Optical FCC composite (NIR, Red, Green) for input and target
        in_fcc = np.stack([x[2], x[1], x[0]], axis=-1)
        target_fcc = np.stack([y[2], y[1], y[0]], axis=-1)
        mask = x[3]
        sar_composite = np.stack([x[4], x[5], (x[4] + x[5]) / 2.0], axis=-1)

        axes[i, 0].imshow(in_fcc)
        axes[i, 0].set_title(f"Input Optical (NIR/R/G)\nPair: {sample['pair_id']}", fontsize=10)
        axes[i, 0].axis("off")

        axes[i, 1].imshow(mask, cmap="gray")
        axes[i, 1].set_title("Real Cloud Mask", fontsize=10)
        axes[i, 1].axis("off")

        axes[i, 2].imshow(sar_composite)
        axes[i, 2].set_title("Input Sentinel-1 SAR (VV/VH)", fontsize=10)
        axes[i, 2].axis("off")

        axes[i, 3].imshow(target_fcc)
        axes[i, 3].set_title("Target Clear Ground Truth (NIR/R/G)", fontsize=10)
        axes[i, 3].axis("off")

    plt.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Preview grid saved to: {output_png.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Preview real paired tiles from manifest.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifest.csv"),
        help="Path to data/manifest.csv (default: data/manifest.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/tile_preview.png"),
        help="Path to save preview image (default: outputs/tile_preview.png)",
    )
    parser.add_argument(
        "--samples", type=int, default=4, help="Number of samples to visualize"
    )
    args = parser.parse_args()

    if not args.manifest.exists():
        print(f"[!] Manifest not found at {args.manifest.resolve()}. Run build_manifest.py first.")
        sys.exit(1)

    preview_dataset_samples(args.manifest, args.output, args.samples)


if __name__ == "__main__":
    main()
