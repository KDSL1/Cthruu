#!/usr/bin/env python
"""Build compact, lossless Colab data pack from ONLY the tiles listed in data/splits.json.

Preserves exact native pixel bytes (NO scaling, NO clipping):
  - sar      : float32 (2, H, W)  -> [VV, VH] from raw S1
  - s2_cloudy: uint16  (4, H, W)  -> [B3_Green(2), B4_Red(3), B8_NIR(7), B10_Cirrus(10)]
  - s2_clear : uint16  (4, H, W)  -> [B3_Green(2), B4_Red(3), B8_NIR(7), B10_Cirrus(10)]
  - transform: float64 (6,)       -> Affine (a, b, c, d, e, f)
  - crs      : str                -> CRS string

Writes:
  - data/processed/colab_pack/tiles/<pair_id>.npz
  - data/processed/colab_pack/meta/{splits.json,manifest.csv,preprocess.yaml}
  - data/processed/colab_pack/pack_manifest.json (SHA-256 of every pack file + size summary)
  - data/processed/colab_pack.zip (single-file upload archive, ZIP_STORED)

Raw data under data/raw/ is strictly read-only and never modified.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional
import zipfile

import numpy as np
import pandas as pd
import rasterio

from cthru.data.preprocess import DEFAULT_PREPROCESS_CONFIG_PATH, load_preprocess_config
from cthru.data.splits import _resolve_manifest_path, verify_splits
from cthru.paths import resolve_path

PACK_S2_BAND_INDICES_0BASED = (2, 3, 7, 10)  # B3 Green, B4 Red, B8 NIR, B10 Cirrus
PACK_S2_BAND_NAMES = ("B3_Green", "B4_Red", "B8_NIR", "B10_Cirrus")
PACK_SAR_BAND_NAMES = ("VV", "VH")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_colab_pack(
    *,
    splits_path: Path | str = "data/splits.json",
    manifest_path: Path | str = "data/manifest.csv",
    preprocess_config_path: Path | str = DEFAULT_PREPROCESS_CONFIG_PATH,
    data_root: Path | str = ".",
    out_dir: Path | str = "data/processed/colab_pack",
    zip_path: Optional[Path | str] = "data/processed/colab_pack.zip",
) -> Dict[str, Any]:
    """Pack only the tiles in splits.json into compressed lossless .npz files + manifest."""
    splits_p = resolve_path(splits_path)
    manifest_p = resolve_path(manifest_path)
    pre_p = resolve_path(preprocess_config_path)
    root_p = resolve_path(data_root)
    out_p = resolve_path(out_dir)

    # Guard: verify zero split leakage and file existence before packing
    split_check = verify_splits(splits_json=splits_p, manifest_csv=manifest_p, data_root=root_p)
    if not split_check["ok"]:
        raise RuntimeError(f"Split verification failed; refusing to build pack: {split_check['errors']}")

    cfg = load_preprocess_config(pre_p)
    splits = json.loads(splits_p.read_text(encoding="utf-8"))
    df = pd.read_csv(manifest_p, dtype={"pair_id": str, "scene_id": str, "patch_id": str})
    df_by_id = df.set_index("pair_id", drop=False)

    tiles_dir = out_p / "tiles"
    meta_dir = out_p / "meta"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    # Copy exact metadata files into pack/meta/
    shutil.copy2(splits_p, meta_dir / "splits.json")
    shutil.copy2(manifest_p, meta_dir / "manifest.csv")
    shutil.copy2(pre_p, meta_dir / "preprocess.yaml")

    files_manifest: Dict[str, Dict[str, Any]] = {}
    for meta_file in sorted(meta_dir.iterdir()):
        rel = meta_file.relative_to(out_p).as_posix()
        files_manifest[rel] = {
            "sha256": _sha256_file(meta_file),
            "size_bytes": meta_file.stat().st_size,
            "category": "meta",
        }

    total_raw_selected_bytes = 0
    total_packed_tile_bytes = 0
    counts_by_split: Dict[str, int] = {}

    s2_1based = [i + 1 for i in PACK_S2_BAND_INDICES_0BASED]  # rasterio 1-based: [3, 4, 8, 11]

    for split_name in ("train", "val", "test"):
        pair_ids: List[str] = [str(pid) for pid in splits.get(split_name, [])]
        counts_by_split[split_name] = len(pair_ids)
        print(f"Packing {split_name.upper()} ({len(pair_ids)} tiles)...", flush=True)

        for idx, pid in enumerate(pair_ids):
            row = df_by_id.loc[pid]
            s1_p = _resolve_manifest_path(str(row["sar_vv_path"]), root_p)
            s2c_p = _resolve_manifest_path(str(row["cloudy_optical_path"]), root_p)
            s2f_p = _resolve_manifest_path(str(row["clear_optical_path"]), root_p)

            total_raw_selected_bytes += s1_p.stat().st_size + s2c_p.stat().st_size + s2f_p.stat().st_size

            with rasterio.open(s1_p) as src_s1:
                sar_arr = src_s1.read([1, 2])  # native dtype (float32), no scaling/clipping
            with rasterio.open(s2c_p) as src_s2c:
                s2c_arr = src_s2c.read(s2_1based)  # native dtype (uint16), no scaling/clipping
                transform_arr = np.array(tuple(src_s2c.transform)[:6], dtype=np.float64)
                crs_str = str(src_s2c.crs) if src_s2c.crs is not None else ""
            with rasterio.open(s2f_p) as src_s2f:
                s2f_arr = src_s2f.read(s2_1based)  # native dtype (uint16), no scaling/clipping

            tile_out = tiles_dir / f"{pid}.npz"
            np.savez_compressed(
                tile_out,
                sar=sar_arr,
                s2_cloudy=s2c_arr,
                s2_clear=s2f_arr,
                transform=transform_arr,
                crs=np.array(crs_str),
                scene_id=np.array(str(row["scene_id"])),
                patch_id=np.array(str(row["patch_id"])),
                pair_id=np.array(pid),
            )

            rel = tile_out.relative_to(out_p).as_posix()
            sz = tile_out.stat().st_size
            total_packed_tile_bytes += sz
            files_manifest[rel] = {
                "sha256": _sha256_file(tile_out),
                "size_bytes": sz,
                "category": "tile",
                "split": split_name,
                "scene_id": str(row["scene_id"]),
                "patch_id": str(row["patch_id"]),
                "sar_dtype": str(sar_arr.dtype),
                "s2_dtype": str(s2c_arr.dtype),
            }

            if (idx + 1) % 200 == 0 or (idx + 1) == len(pair_ids):
                print(f"  {split_name}: {idx + 1}/{len(pair_ids)} tiles packed", flush=True)

    total_meta_bytes = sum(v["size_bytes"] for v in files_manifest.values() if v["category"] == "meta")
    total_pack_bytes = total_packed_tile_bytes + total_meta_bytes

    pack_manifest: Dict[str, Any] = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "lossless_native_dtypes": True,
        "scaling_or_clipping_applied": False,
        "band_spec": {
            "sar_bands": list(PACK_SAR_BAND_NAMES),
            "s2_bands": list(PACK_S2_BAND_NAMES),
            "s2_band_indices_0based": list(PACK_S2_BAND_INDICES_0BASED),
        },
        "splits_sha256": _sha256_file(splits_p),
        "manifest_sha256": _sha256_file(manifest_p),
        "preprocess_config_sha256": cfg.config_sha256,
        "tile_count": sum(counts_by_split.values()),
        "counts_by_split": counts_by_split,
        "per_scene_counts": split_check["per_scene_counts"],
        "size_summary": {
            "raw_selected_bytes": total_raw_selected_bytes,
            "raw_selected_mb": round(total_raw_selected_bytes / (1024 * 1024), 2),
            "packed_tiles_bytes": total_packed_tile_bytes,
            "packed_total_bytes": total_pack_bytes,
            "packed_total_mb": round(total_pack_bytes / (1024 * 1024), 2),
            "compression_ratio": round(
                total_raw_selected_bytes / max(1, total_pack_bytes), 3
            ),
        },
        "files": files_manifest,
    }

    manifest_out = out_p / "pack_manifest.json"
    manifest_out.write_text(json.dumps(pack_manifest, indent=2), encoding="utf-8")
    pack_manifest_sha256 = _sha256_file(manifest_out)

    zip_size_bytes = None
    zip_sha256 = None
    if zip_path is not None:
        zp = resolve_path(zip_path)
        zp.parent.mkdir(parents=True, exist_ok=True)
        # ZIP_STORED because .npz tiles are already zlib-compressed
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_STORED) as zf:
            for fpath in sorted(out_p.rglob("*")):
                if fpath.is_file():
                    arcname = fpath.relative_to(out_p).as_posix()
                    zf.write(fpath, arcname=arcname)
        zip_size_bytes = zp.stat().st_size
        zip_sha256 = _sha256_file(zp)

    print("\n" + "=" * 72)
    print("COLAB PACK BUILD COMPLETE")
    print("=" * 72)
    print(f"Pack directory:          {out_p}")
    print(f"Tiles packed:            {pack_manifest['tile_count']} {counts_by_split}")
    print(f"Raw selected size:       {pack_manifest['size_summary']['raw_selected_mb']:.2f} MB")
    print(f"Packed folder size:      {pack_manifest['size_summary']['packed_total_mb']:.2f} MB "
          f"(ratio {pack_manifest['size_summary']['compression_ratio']:.2f}x)")
    print(f"pack_manifest.json SHA256: {pack_manifest_sha256}")
    if zip_size_bytes is not None:
        print(f"Zip archive:             {resolve_path(zip_path)} ({zip_size_bytes / (1024 * 1024):.2f} MB)")
        print(f"Zip SHA256:              {zip_sha256}")
    print("=" * 72)

    return {
        "pack_dir": str(out_p),
        "pack_manifest_path": str(manifest_out),
        "pack_manifest_sha256": pack_manifest_sha256,
        "zip_path": str(resolve_path(zip_path)) if zip_path is not None else None,
        "zip_size_bytes": zip_size_bytes,
        "zip_sha256": zip_sha256,
        "manifest": pack_manifest,
    }


def verify_colab_pack(pack_dir: Path | str) -> Dict[str, Any]:
    """Verify every file listed in pack_manifest.json exists and matches its SHA-256."""
    p = Path(pack_dir)
    man_p = p / "pack_manifest.json"
    if not man_p.exists():
        raise FileNotFoundError(f"pack_manifest.json missing in {p}")

    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    errors: List[str] = []
    verified_count = 0

    for rel, info in manifest["files"].items():
        fpath = p / rel
        if not fpath.exists():
            errors.append(f"Missing pack file: {rel}")
            continue
        actual_sha = _sha256_file(fpath)
        if actual_sha != info["sha256"]:
            errors.append(f"SHA-256 mismatch for {rel}: expected {info['sha256']}, got {actual_sha}")
            continue
        verified_count += 1

    return {
        "ok": len(errors) == 0,
        "verified_files": verified_count,
        "total_files": len(manifest["files"]),
        "pack_manifest_sha256": _sha256_file(man_p),
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build lossless compact Colab pack from data/splits.json.")
    parser.add_argument("--splits", type=Path, default=Path("data/splits.json"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--preprocess-config", type=Path, default=Path(DEFAULT_PREPROCESS_CONFIG_PATH))
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/colab_pack"))
    parser.add_argument("--zip-path", type=Path, default=Path("data/processed/colab_pack.zip"))
    parser.add_argument("--no-zip", action="store_true", default=False)
    args = parser.parse_args()

    build_colab_pack(
        splits_path=args.splits,
        manifest_path=args.manifest,
        preprocess_config_path=args.preprocess_config,
        data_root=args.data_root,
        out_dir=args.out_dir,
        zip_path=None if args.no_zip else args.zip_path,
    )


if __name__ == "__main__":
    main()
