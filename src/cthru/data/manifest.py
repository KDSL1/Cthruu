"""SEN12MS-CR layout matching and manifest generation for C-THRU."""

from dataclasses import asdict, dataclass
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
import yaml

from cthru.data.raster import (
    extract_raster_metadata,
    extract_s2_bands_and_mask,
    validate_sar_db,
)


@dataclass
class PairingConfig:
    min_cloud_pct: float = 10.0
    max_cloud_pct: float = 95.0
    target_max_cloud_pct: float = 5.0
    min_usable_pairs: int = 1
    # SEN12MS-CR specific
    s2_scale_factor: float = 10000.0
    sar_db_min: float = -25.0
    sar_db_max: float = 0.0
    cloud_brightness_thresh: float = 0.20
    cloud_cirrus_thresh: float = 0.015
    dilation_radius_px: int = 3
    # Scene split
    train_scenes: List[str] = None
    val_scenes: List[str] = None
    test_scenes: List[str] = None

    @classmethod
    def from_yaml(cls, path: Path) -> "PairingConfig":
        if not path.exists():
            return cls()
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        pairing_data = cfg.get("pairing", {})
        s12_data = cfg.get("sen12mscr", {})
        split_data = cfg.get("split", {})
        merged = {**pairing_data, **s12_data, **split_data}
        valid_fields = cls.__dataclass_fields__.keys()
        clean = {k: v for k, v in merged.items() if k in valid_fields}
        return cls(**clean)


@dataclass
class ManifestRecord:
    pair_id: str
    scene_id: str
    patch_id: str
    cloudy_optical_path: str
    cloudy_date: str
    cloudy_cloud_pct: float
    clear_optical_path: str
    clear_date: str
    clear_cloud_pct: float
    target_day_gap: str
    sar_vv_path: str
    sar_vh_path: str
    sar_date: str
    sar_day_gap: str
    sar_vv_min: float
    sar_vv_max: float
    sar_vv_mean: float
    sar_vh_min: float
    sar_vh_max: float
    sar_vh_mean: float
    cloudy_clear_mad: float
    crs: str
    footprint_left: float
    footprint_bottom: float
    footprint_right: float
    footprint_top: float


SEN12MSCR_MODALITIES: Dict[str, Tuple[str, str]] = {
    "s1": ("ROIs2017_winter_s1", "s1_"),
    "s2_cloudy": ("ROIs2017_winter_s2_cloudy", "s2_cloudy_"),
    "s2": ("ROIs2017_winter_s2", "s2_"),
}


def discover_sen12mscr_modalities(raw_dir: Path) -> Dict[str, Any]:
    """Read-only discovery of SEN12MS-CR modality directories, scenes, and patch files.

    Reused by both ``match_sen12mscr_triplets`` and ``cthru.data.audit`` so scene/patch
    discovery logic lives in a single place.
    """
    raw_dir = Path(raw_dir)
    roots: Dict[str, Path] = {}
    missing_roots: List[str] = []
    scene_dirs: Dict[str, Dict[str, Path]] = {}
    scene_patches: Dict[str, Dict[str, Dict[str, Path]]] = {}

    for mod_key, (folder_name, scene_prefix) in SEN12MSCR_MODALITIES.items():
        root = raw_dir / folder_name
        roots[mod_key] = root
        scene_dirs[mod_key] = {}
        scene_patches[mod_key] = {}
        if not root.exists() or not root.is_dir():
            missing_roots.append(folder_name)
            continue

        for d in sorted(root.iterdir(), key=lambda p: p.name):
            if not d.is_dir():
                continue
            scene_id = d.name[len(scene_prefix):] if d.name.startswith(scene_prefix) else d.name
            scene_dirs[mod_key][scene_id] = d
            patches: Dict[str, Path] = {}
            for tif in sorted(d.glob("*.tif"), key=lambda p: p.name):
                patches[extract_patch_num(tif.name)] = tif
            scene_patches[mod_key][scene_id] = patches

    all_scene_sets = [set(scene_dirs[m].keys()) for m in SEN12MSCR_MODALITIES]
    all_scenes = sorted(set().union(*all_scene_sets)) if all_scene_sets else []
    common_scenes = (
        sorted(set.intersection(*all_scene_sets))
        if all_scene_sets and not missing_roots
        else []
    )

    return {
        "raw_dir": raw_dir,
        "roots": roots,
        "missing_roots": missing_roots,
        "scene_dirs": scene_dirs,
        "scene_patches": scene_patches,
        "all_scenes": all_scenes,
        "common_scenes": common_scenes,
    }


def match_sen12mscr_triplets(
    raw_dir: Path, config: PairingConfig
) -> Tuple[List[ManifestRecord], List[str], Dict[str, int], int]:
    """Scan real SEN12MS-CR directory and match triplets strictly by (scene, patch).

    Folder layout:
      ROIs2017_winter_s1/s1_<scene>/ROIs2017_winter_s1_<scene>_p<patch>.tif
      ROIs2017_winter_s2_cloudy/s2_cloudy_<scene>/ROIs2017_winter_s2_cloudy_<scene>_p<patch>.tif
      ROIs2017_winter_s2/s2_<scene>/ROIs2017_winter_s2_<scene>_p<patch>.tif
    """
    records: List[ManifestRecord] = []
    rejections: List[str] = []
    scene_counts: Dict[str, int] = {}
    dropped_target_cloud = 0

    discovery = discover_sen12mscr_modalities(raw_dir)
    if discovery["missing_roots"]:
        rejections.append(
            f"Missing required SEN12MS-CR root folder in {raw_dir}. "
            f"Required: ROIs2017_winter_s1, ROIs2017_winter_s2_cloudy, ROIs2017_winter_s2"
        )
        return records, rejections, scene_counts, dropped_target_cloud

    s1_scene_dirs = discovery["scene_dirs"]["s1"]
    s2c_scene_dirs = discovery["scene_dirs"]["s2_cloudy"]
    s2f_scene_dirs = discovery["scene_dirs"]["s2"]
    all_scenes = discovery["all_scenes"]
    common_scenes = discovery["common_scenes"]

    for s in all_scenes:
        if s not in common_scenes:
            missing = []
            if s not in s1_scene_dirs: missing.append("ROIs2017_winter_s1")
            if s not in s2c_scene_dirs: missing.append("ROIs2017_winter_s2_cloudy")
            if s not in s2f_scene_dirs: missing.append("ROIs2017_winter_s2")
            rejections.append(f"[SKIP INCOMPLETE SCENE] Scene {s} missing modalities: {', '.join(missing)}")

    print(f"Scenes present in all three modalities: {common_scenes}")

    pair_counter = 0

    for scene in common_scenes:
        s1_patches = discovery["scene_patches"]["s1"][scene]
        s2c_patches = discovery["scene_patches"]["s2_cloudy"][scene]
        s2f_patches = discovery["scene_patches"]["s2"][scene]

        common_patches = sorted(list(set(s1_patches.keys()) & set(s2c_patches.keys()) & set(s2f_patches.keys())))
        all_scene_patches = set(s1_patches.keys()) | set(s2c_patches.keys()) | set(s2f_patches.keys())

        incomplete_patches = all_scene_patches - set(common_patches)
        if incomplete_patches:
            rejections.append(
                f"[SCENE {scene}] {len(incomplete_patches)} incomplete patches skipped (e.g. {sorted(list(incomplete_patches))[:5]})"
            )

        scene_valid_count = 0

        for patch_id in common_patches:
            s1_file = s1_patches[patch_id]
            s2c_file = s2c_patches[patch_id]
            s2f_file = s2f_patches[patch_id]

            # 1. Read files and check corruptions
            try:
                with rasterio.open(s1_file) as s1_src:
                    s1_data = s1_src.read()
                    s1_meta = {
                        "crs": str(s1_src.crs),
                        "transform": tuple(s1_src.transform),
                        "bounds": s1_src.bounds,
                        "nodata": s1_src.nodata,
                    }

                with rasterio.open(s2c_file) as s2c_src:
                    s2c_data = s2c_src.read()

                with rasterio.open(s2f_file) as s2f_src:
                    s2f_data = s2f_src.read()
            except Exception as e:
                rejections.append(f"[CORRUPT FILE] Scene {scene} patch {patch_id}: {e}")
                continue

            # 2. Check that cloudy and cloud-free files are NOT identical (loader bug prevention)
            diff = np.abs(s2c_data.astype(np.float32) - s2f_data.astype(np.float32))
            mad = float(np.mean(diff))
            if mad == 0.0:
                rejections.append(
                    f"[IDENTICAL FILES] Scene {scene} patch {patch_id}: Cloudy and Clear files are identical (MAD=0.0). Skipped."
                )
                continue

            # 3. Detect clouds in cloudy scene
            _, _, c_cloud_pct, _ = extract_s2_bands_and_mask(
                s2c_data,
                scale_factor=config.s2_scale_factor,
                brightness_thresh=config.cloud_brightness_thresh,
                cirrus_thresh=config.cloud_cirrus_thresh,
                dilation_radius_px=config.dilation_radius_px,
            )

            if c_cloud_pct < config.min_cloud_pct:
                continue
            if c_cloud_pct > config.max_cloud_pct:
                continue

            # 4. Check cloud-free target (drop if contains clouds)
            _, _, f_cloud_pct, _ = extract_s2_bands_and_mask(
                s2f_data,
                scale_factor=config.s2_scale_factor,
                brightness_thresh=config.cloud_brightness_thresh,
                cirrus_thresh=config.cloud_cirrus_thresh,
                dilation_radius_px=config.dilation_radius_px,
            )

            if f_cloud_pct > config.target_max_cloud_pct:
                dropped_target_cloud += 1
                rejections.append(
                    f"[DROPPED TARGET CLOUD] Scene {scene} patch {patch_id}: Target has {f_cloud_pct:.1f}% cloud > max {config.target_max_cloud_pct}%"
                )
                continue

            # 5. Validate SAR dB
            if s1_data.shape[0] < 2:
                rejections.append(f"[INVALID SAR CHANNELS] Scene {scene} patch {patch_id} has {s1_data.shape[0]} bands.")
                continue

            vv_valid, vv_stats, vv_err = validate_sar_db(s1_data[0], nodata=s1_meta["nodata"])
            vh_valid, vh_stats, vh_err = validate_sar_db(s1_data[1], nodata=s1_meta["nodata"])
            if not vv_valid or not vh_valid:
                rejections.append(f"[SAR INVALID] Scene {scene} patch {patch_id}: {vv_err or vh_err}")
                continue

            pair_counter += 1
            pair_id = f"sen12mscr_{scene}_p{patch_id}"

            rec = ManifestRecord(
                pair_id=pair_id,
                scene_id=str(scene),
                patch_id=str(patch_id),
                cloudy_optical_path=str(s2c_file.resolve()),
                cloudy_date="not provided",
                cloudy_cloud_pct=round(c_cloud_pct, 2),
                clear_optical_path=str(s2f_file.resolve()),
                clear_date="not provided",
                clear_cloud_pct=round(f_cloud_pct, 2),
                target_day_gap="not provided",
                sar_vv_path=str(s1_file.resolve()),
                sar_vh_path=str(s1_file.resolve()),
                sar_date="not provided",
                sar_day_gap="not provided",
                sar_vv_min=round(vv_stats["min"], 2),
                sar_vv_max=round(vv_stats["max"], 2),
                sar_vv_mean=round(vv_stats["mean"], 2),
                sar_vh_min=round(vh_stats["min"], 2),
                sar_vh_max=round(vh_stats["max"], 2),
                sar_vh_mean=round(vh_stats["mean"], 2),
                cloudy_clear_mad=round(mad, 2),
                crs=s1_meta["crs"],
                footprint_left=s1_meta["bounds"].left,
                footprint_bottom=s1_meta["bounds"].bottom,
                footprint_right=s1_meta["bounds"].right,
                footprint_top=s1_meta["bounds"].top,
            )
            records.append(rec)
            scene_valid_count += 1

        scene_counts[scene] = scene_valid_count

    return records, rejections, scene_counts, dropped_target_cloud


def extract_patch_num(name: str) -> str:
    """Extract patch number from filename (e.g. '..._p100.tif' -> '100')."""
    m = re.search(r"_p(\d+)\.tif", name)
    if m:
        return m.group(1)
    m2 = re.search(r"(\d+)", name)
    return m2.group(1) if m2 else name


def scan_and_build_manifest(
    raw_dir: Path, output_csv: Path, config: PairingConfig
) -> Tuple[pd.DataFrame, List[str], Dict[str, int], int]:
    """Scan data/raw/sen12mscr/ and write out data/manifest.csv."""
    raw_dir = Path(raw_dir)
    output_csv = Path(output_csv)

    records, rejections, scene_counts, dropped_target_cloud = match_sen12mscr_triplets(
        raw_dir, config
    )

    if records:
        df = pd.DataFrame([asdict(r) for r in records])
    else:
        df = pd.DataFrame(
            columns=[
                "pair_id", "scene_id", "patch_id",
                "cloudy_optical_path", "cloudy_date", "cloudy_cloud_pct",
                "clear_optical_path", "clear_date", "clear_cloud_pct",
                "target_day_gap", "sar_vv_path", "sar_vh_path", "sar_date",
                "sar_day_gap", "sar_vv_min", "sar_vv_max", "sar_vv_mean",
                "sar_vh_min", "sar_vh_max", "sar_vh_mean", "cloudy_clear_mad",
                "crs", "footprint_left", "footprint_bottom", "footprint_right", "footprint_top"
            ]
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df, rejections, scene_counts, dropped_target_cloud
