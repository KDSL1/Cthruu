#!/usr/bin/env python
"""Verify zero scene leakage across train/val/test splits and disk existence of all modalities."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from cthru.data.splits import verify_splits
from cthru.paths import resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify zero scene leakage and disk integrity for C-THRU SEN12MS-CR splits."
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("data/splits.json"),
        help="Path to splits JSON (default: data/splits.json)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifest.csv"),
        help="Path to manifest CSV (default: data/manifest.csv)",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("."),
        help="Repository / data root for resolving relative paths (default: .)",
    )
    args = parser.parse_args()

    splits_path = resolve_path(args.splits)
    manifest_path = resolve_path(args.manifest)
    data_root = resolve_path(args.data_root)

    report = verify_splits(
        splits_json=splits_path,
        manifest_csv=manifest_path,
        data_root=data_root,
    )

    print("=" * 74)
    print("C-THRU PHASE 2 SPLIT LEAKAGE & INTEGRITY VERIFICATION")
    print("=" * 74)
    print(f"Splits JSON:          {report['splits_json']}")
    print(f"Manifest CSV:         {report['manifest_csv']} ({report['manifest_rows']} rows)")
    print(f"Total split tiles:    {report['total_split_tiles']}")
    print()

    print("--- Counts per Split & per Scene ---")
    for split_name in ("train", "val", "test"):
        scenes_map = report["per_scene_counts"][split_name]
        scene_str = ", ".join(f"Scene {sc}: {cnt}" for sc, cnt in scenes_map.items())
        print(
            f"  {split_name.upper():<5} | total={report['split_counts'][split_name]:>4} "
            f"| scenes={report['per_split_scenes'][split_name]} | {scene_str}"
        )

    print("\n--- Verification Checks ---")
    print(f"  Missing from manifest: {report['missing_from_manifest_count']}")
    print(f"  Missing on disk:       {report['missing_on_disk_count']}")
    print(f"  Modality mismatches:   {report['modality_mismatch_count']}")

    if report["ok"]:
        print("\nRESULT: PASS — Zero scene leakage, zero pair leakage, and all 3 modalities verified on disk.")
        print("=" * 74)
        sys.exit(0)

    print("\nRESULT: FAIL — Split verification errors detected:")
    for err in report["errors"]:
        print(f"  [ERROR] {err}")
    print("=" * 74)
    sys.exit(1)


if __name__ == "__main__":
    main()
