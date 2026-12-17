#!/usr/bin/env python
"""Build data manifest from real SEN12MS-CR satellite imagery in data/raw/sen12mscr/."""

import argparse
from pathlib import Path
import sys

from cthru.data.manifest import PairingConfig, scan_and_build_manifest
from cthru.data.splits import split_by_scenes


def main():
    parser = argparse.ArgumentParser(
        description="Scan real SEN12MS-CR satellite patches and generate data/manifest.csv for C-THRU."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/sen12mscr"),
        help="Path to directory containing SEN12MS-CR data (default: data/raw/sen12mscr)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/pairing.yaml"),
        help="Path to pairing configuration yaml (default: configs/pairing.yaml)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/manifest.csv"),
        help="Path for generated manifest CSV (default: data/manifest.csv)",
    )
    parser.add_argument(
        "--splits-output",
        type=Path,
        default=Path("data/splits.json"),
        help="Path for generated splits JSON (default: data/splits.json)",
    )
    args = parser.parse_args()

    print("=" * 65)
    print(" C-THRU: SEN12MS-CR Real Data Intake & Manifest Generator")
    print("=" * 65)
    print(f"Raw SEN12MS-CR directory: {args.raw_dir.resolve()}")
    print(f"Pairing config:           {args.config.resolve()}")
    print(f"Output manifest:          {args.output.resolve()}\n")

    config = PairingConfig.from_yaml(args.config)
    print("Active Pairing Constraints:")
    print(f"  • Min cloud % (cloudy scene):       {config.min_cloud_pct}%")
    print(f"  • Max cloud % (cloudy scene):       {config.max_cloud_pct}%")
    print(f"  • Max cloud % (clear target):       {config.target_max_cloud_pct}%")
    print(f"  • Sentinel-2 Scale Factor:          {config.s2_scale_factor}")
    print(f"  • Sentinel-1 dB Range:              [{config.sar_db_min} dB, {config.sar_db_max} dB]")
    print(f"  • Date Gaps:                        not provided (dataset has no per-patch timestamps)\n")

    df, rejections, scene_counts, dropped_target_cloud = scan_and_build_manifest(
        args.raw_dir, args.output, config
    )

    if rejections:
        print(f"Evaluation Notes & Skipped Items ({len(rejections)}):")
        # Print summary of rejections
        for r in rejections[:20]:
            print(f"  [NOTE] {r}")
        if len(rejections) > 20:
            print(f"  ... and {len(rejections) - 20} more skipped/rejection notes.")
        print()

    print(f"Dropped targets due to target cloud cover > {config.target_max_cloud_pct}%: {dropped_target_cloud}")

    print("=" * 65)
    print(f"Summary: Found {len(df)} valid triplets across common scenes.")
    print("=" * 65)
    print("Valid Patches per Scene:")
    for sc, count in sorted(scene_counts.items()):
        print(f"  • Scene {sc}: {count} valid patch triplets")

    if len(df) == 0:
        print("\n[!] SHORTFALL REPORT: No usable real SEN12MS-CR data pairs found!")
        print(f"    Expected path: {args.raw_dir.resolve()}")
        sys.exit(1)

    # Perform scene-based split
    splits = split_by_scenes(
        args.output,
        args.splits_output,
        train_scenes=config.train_scenes,
        val_scenes=config.val_scenes,
        test_scenes=config.test_scenes,
    )

    print("\nScene-based Splits (Saved to data/splits.json):")
    print(f"  • Train (scenes {splits['scenes']['train']}): {splits['counts']['train']} patches")
    print(f"  • Val   (scenes {splits['scenes']['val']}):   {splits['counts']['val']} patches")
    print(f"  • Test  (scenes {splits['scenes']['test']}):  {splits['counts']['test']} patches")
    print(f"  • Total: {splits['counts']['total']} patches\n")

    print("Sample Valid Triplets (first 3):")
    for idx, row in df.head(3).iterrows():
        print(
            f"  • {row['pair_id']}:\n"
            f"      - Cloudy S2:  {Path(row['cloudy_optical_path']).name} (cloud: {row['cloudy_cloud_pct']}%)\n"
            f"      - Clear S2:   {Path(row['clear_optical_path']).name} (cloud: {row['clear_cloud_pct']}%, MAD: {row['cloudy_clear_mad']})\n"
            f"      - S1 SAR:     {Path(row['sar_vv_path']).name} [VV mean: {row['sar_vv_mean']} dB, VH mean: {row['sar_vh_mean']} dB]\n"
            f"      - Dates:      {row['cloudy_date']} | Gaps: {row['target_day_gap']}\n"
        )

    print(f"Manifest written to: {args.output.resolve()}")
    print(f"Splits written to:   {args.splits_output.resolve()}")


if __name__ == "__main__":
    main()
