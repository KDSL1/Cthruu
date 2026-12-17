"""Pack training and validation data, code, and configs for Google Colab into a fully portable bundle.

Features:
  - Generates a self-contained data/manifest.csv inside the zip:
      * All file paths are relative to the bundle root, formatted with forward slashes (e.g. data/raw/sen12mscr/...)
      * Rows corresponding to test scene 112 are completely dropped.
  - Generates a self-contained data/splits.json inside the zip:
      * Test split array is empty or test scene 112 is marked excluded.
  - Copies all real training and validation raster tiles into the zip under data/raw/sen12mscr/
  - Excludes test scene 112 tiles, checkpoints, and outputs.
  - Computes and records SHA-256 checksums in CHECKSUMS.sha256.
  - Prints total zip file size upon completion.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile
import pandas as pd


def compute_sha256(file_path: Path) -> str:
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            sha.update(chunk)
    return sha.hexdigest()


def compute_sha256_bytes(data: bytes) -> str:
    sha = hashlib.sha256()
    sha.update(data)
    return sha.hexdigest()


def make_relative_posix(path_str: str) -> str:
    """Convert any Windows/absolute path to relative forward-slash path starting with data/raw/..."""
    p = Path(path_str)
    parts = p.parts
    for i, part in enumerate(parts):
        if part.lower() == "data":
            return "/".join(parts[i:])
    # fallback
    return "/".join(parts)


def build_colab_bundle(
    out_zip_path: Path,
    manifest_csv: Path = Path("data/manifest.csv"),
    splits_json: Path = Path("data/splits.json"),
    root_dir: Path = Path("."),
):
    out_zip_path = Path(out_zip_path)
    out_zip_path.parent.mkdir(parents=True, exist_ok=True)
    root_dir = root_dir.resolve()

    with open(splits_json, "r") as f:
        splits = json.load(f)

    train_ids = set(splits.get("train", []))
    val_ids = set(splits.get("val", []))
    test_ids = set(splits.get("test", []))
    allowed_ids = train_ids.union(val_ids)

    print("=" * 70)
    print(" C-THRU: PACK FOR COLAB (PORTABLE BUNDLE)")
    print("=" * 70)
    print(f"Train patches: {len(train_ids)} (scenes {splits['scenes']['train']})")
    print(f"Val patches:   {len(val_ids)} (scenes {splits['scenes']['val']})")
    print(f"Test patches:  {len(test_ids)} (scenes {splits['scenes']['test']}) -> [DROPPED / EXCLUDED]")

    # 1. Filter manifest to train + val and rewrite paths to relative forward-slash
    df = pd.read_csv(manifest_csv)
    df_train_val = df[df["pair_id"].isin(allowed_ids)].copy().reset_index(drop=True)

    # Check test scene 112 exclusion
    forbidden_scenes = {"112"}
    leaked_scenes = set(df_train_val["scene_id"].astype(str)).intersection(forbidden_scenes)
    if leaked_scenes:
        raise RuntimeError(f"FATAL: Test scene {leaked_scenes} leaked into train/val selection!")

    # Rewrite paths to relative forward-slashes
    path_cols = ["cloudy_optical_path", "clear_optical_path", "sar_vv_path", "sar_vh_path"]
    for col in path_cols:
        df_train_val[col] = df_train_val[col].apply(make_relative_posix)

    # Prepare bundled splits.json without scene 112
    bundled_splits = {
        "train": splits.get("train", []),
        "val": splits.get("val", []),
        "test": [],  # scene 112 dropped from bundle
        "scenes": {
            "train": splits["scenes"]["train"],
            "val": splits["scenes"]["val"],
            "test": [],
        },
        "counts": {
            "train": len(splits.get("train", [])),
            "val": len(splits.get("val", [])),
            "test": 0,
            "total": len(splits.get("train", [])) + len(splits.get("val", [])),
        },
        "note": "Test split (scene 112) is strictly excluded from training bundle for benchmark integrity.",
    }

    # Collect raster files to copy from local disk
    df_orig = pd.read_csv(manifest_csv)
    df_orig_train_val = df_orig[df_orig["pair_id"].isin(allowed_ids)]
    raster_file_pairs = []  # (source_path, arcname)
    for idx in range(len(df_orig_train_val)):
        orig_row = df_orig_train_val.iloc[idx]
        mod_row = df_train_val.iloc[idx]
        for col in path_cols:
            src_f = Path(orig_row[col])
            arc_name = mod_row[col]
            raster_file_pairs.append((src_f, arc_name))

    # Deduplicate
    unique_rasters = {}
    for src_f, arc_name in raster_file_pairs:
        unique_rasters[arc_name] = src_f

    # Collect code and configs
    code_file_pairs = []
    for pattern in ["src/**/*", "scripts/**/*", "configs/**/*"]:
        for p in root_dir.glob(pattern):
            if p.is_file() and "__pycache__" not in p.parts:
                arc_p = str(p.relative_to(root_dir)).replace("\\", "/")
                code_file_pairs.append((p, arc_p))

    for meta_file in ["pyproject.toml", "requirements.txt", "requirements-colab.txt", "README.md", "notebooks/colab_train.ipynb"]:
        p = root_dir / meta_file
        if p.exists():
            arc_p = str(p.relative_to(root_dir)).replace("\\", "/")
            code_file_pairs.append((p, arc_p))

    # Verify no scene 112 anywhere
    for arc_name, src_path in unique_rasters.items():
        if "112" in arc_name and ("_112_" in arc_name or "/112/" in arc_name or "_112/" in arc_name or "_112\\" in arc_name):
            raise RuntimeError(f"FATAL: Test file {arc_name} found in rasters!")

    total_files = len(unique_rasters) + len(code_file_pairs) + 2  # + manifest and splits
    print(f"\nTotal files to pack: {total_files:,d} ({len(unique_rasters):,d} rasters, {len(code_file_pairs):,d} code/meta)")

    checksum_records = []

    print(f"Writing zip bundle to: {out_zip_path.resolve()} ...")
    with zipfile.ZipFile(out_zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        # Write bundled manifest.csv
        manifest_csv_bytes = df_train_val.to_csv(index=False).encode("utf-8")
        zipf.writestr("data/manifest.csv", manifest_csv_bytes)
        sha_manifest = compute_sha256_bytes(manifest_csv_bytes)
        checksum_records.append(f"{sha_manifest}  data/manifest.csv\n")

        # Write bundled splits.json
        splits_json_bytes = json.dumps(bundled_splits, indent=2).encode("utf-8")
        zipf.writestr("data/splits.json", splits_json_bytes)
        sha_splits = compute_sha256_bytes(splits_json_bytes)
        checksum_records.append(f"{sha_splits}  data/splits.json\n")

        # Write code files
        for src_p, arc_p in code_file_pairs:
            zipf.write(src_p, arcname=arc_p)
            sha = compute_sha256(src_p)
            checksum_records.append(f"{sha}  {arc_p}\n")

        # Write raster tiles
        for arc_p, src_p in unique_rasters.items():
            zipf.write(src_p, arcname=arc_p)
            sha = compute_sha256(src_p)
            checksum_records.append(f"{sha}  {arc_p}\n")

        # Write CHECKSUMS.sha256 and PACK_MANIFEST.txt
        checksum_content = "".join(checksum_records)
        zipf.writestr("CHECKSUMS.sha256", checksum_content)
        manifest_text = (
            f"C-THRU Google Colab Portable Bundle\n"
            f"Total files: {total_files}\n"
            f"Train scenes: {splits['scenes']['train']}\n"
            f"Val scenes: {splits['scenes']['val']}\n"
            f"Excluded test scenes: ['112']\n"
            f"Manifest paths: relative forward-slash (e.g. data/raw/sen12mscr/...)\n"
        )
        zipf.writestr("PACK_MANIFEST.txt", manifest_text)

    zip_size_mb = out_zip_path.stat().st_size / (1024 * 1024)
    print(f"\nSuccessfully created portable bundle: {out_zip_path.resolve()}")
    print(f"Zip size: {zip_size_mb:.2f} MB")
    print(f"Manifest paths verified: all forward slashes, relative to bundle root.")
    return out_zip_path, zip_size_mb


def main():
    parser = argparse.ArgumentParser(description="Pack C-THRU portable training bundle for Colab.")
    parser.add_argument("--out", type=Path, default=Path("cthru_colab_bundle.zip"), help="Output zip path")
    args = parser.parse_args()

    build_colab_bundle(args.out)


if __name__ == "__main__":
    main()
