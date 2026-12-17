#!/usr/bin/env python
"""Generate visual mask review overlays on real SEN12MS-CR scenes.

Saves false-colour composites with detected cloud masks outlined in outputs/mask_review/,
printing threshold values and cloud % per scene. Does NOT alter any raster in data/raw/.
"""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import rasterio

from cthru.data.raster import extract_s2_bands_and_mask


def generate_mask_overlay(
    optical_path: Path, output_png: Path, scale_factor: float = 10000.0
) -> dict:
    """Read real cloudy optical raster, compute mask from real pixels, export visual composite."""
    with rasterio.open(optical_path) as src:
        bands = src.read()

    rgb_nir, mask, cloud_pct, meta_info = extract_s2_bands_and_mask(
        bands, scale_factor=scale_factor, dilation_radius_px=3
    )

    # rgb_nir is [Green=0, Red=1, NIR=2]
    # False-colour composite: R=NIR, G=Red, B=Green
    fcc_r = rgb_nir[2]
    fcc_g = rgb_nir[1]
    fcc_b = rgb_nir[0]
    binary_mask = mask[0] > 0.5

    def stretch(channel):
        p2, p98 = np.percentile(channel, 2), np.percentile(channel, 98)
        if p98 > p2:
            return np.clip((channel - p2) / (p98 - p2), 0.0, 1.0)
        return np.clip(channel, 0.0, 1.0)

    rgb_disp = np.stack([stretch(fcc_r), stretch(fcc_g), stretch(fcc_b)], axis=-1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(rgb_disp)
    axes[0].set_title(f"Real Optical: {optical_path.name}\nFalse-Colour (NIR/Red/Green)", fontsize=10)
    axes[0].axis("off")

    axes[1].imshow(rgb_disp)
    overlay = np.zeros((*binary_mask.shape, 4), dtype=np.float32)
    overlay[binary_mask] = [0.0, 0.9, 1.0, 0.45]
    axes[1].imshow(overlay)
    if np.any(binary_mask):
        axes[1].contour(binary_mask, levels=[0.5], colors=["yellow"], linewidths=[1.0])
    axes[1].set_title(f"Detected Cloud Mask (Yellow Outline)\nCloud: {cloud_pct:.2f}%", fontsize=10)
    axes[1].axis("off")

    plt.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    meta_info["output_png"] = str(output_png)
    return meta_info


def main():
    parser = argparse.ArgumentParser(description="Inspect cloud masks on real SEN12MS-CR patches.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/sen12mscr"),
        help="Path to data/raw/sen12mscr (default: data/raw/sen12mscr)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/mask_review"),
        help="Path to save review PNGs (default: outputs/mask_review)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=15,
        help="Maximum patches to inspect and save (default: 15)",
    )
    args = parser.parse_args()

    print("=" * 65)
    print(" C-THRU: Real SEN12MS-CR Cloud Mask Inspection")
    print("=" * 65)
    print(f"Scanning directory: {args.raw_dir.resolve()}")
    print(f"Output directory:   {args.output_dir.resolve()}\n")

    if not args.raw_dir.exists():
        print(f"[!] Directory not found: {args.raw_dir}. No real scenes to review.")
        sys.exit(0)

    # Target the cloudy folders
    cloudy_root = args.raw_dir / "ROIs2017_winter_s2_cloudy"
    if cloudy_root.exists():
        all_cloudy = sorted(list(cloudy_root.rglob("*.tif")))
    else:
        all_cloudy = sorted(list(args.raw_dir.rglob("*cloudy*.tif*")))

    if not all_cloudy:
        print(f"No real cloudy optical files found in {args.raw_dir}")
        sys.exit(0)

    # Sample across available scenes evenly
    selected = all_cloudy[: args.max_samples]
    print(f"Inspecting {len(selected)} real patches:\n")

    for opt_path in selected:
        out_png = args.output_dir / f"{opt_path.stem}_mask_review.png"
        info = generate_mask_overlay(opt_path, out_png)
        print(f"Patch: {opt_path.stem}")
        print(f"  • File:         {opt_path.name}")
        print(f"  • Used Cirrus:  {info.get('used_cirrus')}")
        print(f"  • Cloud Cover:  {info.get('cloud_pct')}%")
        print(f"  • Overlay PNG:  {out_png.resolve()}\n")

    print(f"Mask overlays saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
