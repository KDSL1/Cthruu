"""Evaluate cloud mask quality and cirrus threshold sensitivity on real SEN12MS-CR triplets.

Metrics evaluated:
1. Mean Absolute Difference (MAD) between cloudy input and cloud-free target (Green, Red, NIR)
   INSIDE the mask vs OUTSIDE the mask.
2. Per-scene mean, median, and fraction of patches where inside MAD > 2x outside MAD.
3. Analysis split by fired rule: Brightness rule vs Cirrus rule, and mean mask area per rule alone.
4. Sensitivity of cirrus threshold: 0.015, 0.03, 0.05, 0.08 (mask area & inside/outside MAD ratio).
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import rasterio
import scipy.ndimage


def load_triplets_split(manifest_csv: Path, splits_json: Path, split_names: Tuple[str, ...]):
    df = pd.read_csv(manifest_csv)
    with open(splits_json, "r") as f:
        splits = json.load(f)

    allowed_ids = set()
    for s in split_names:
        allowed_ids.update(splits[s])

    df_filtered = df[df["pair_id"].isin(allowed_ids)].copy()
    return df_filtered


def evaluate_mask_quality(df: pd.DataFrame):
    results = []

    print(f"Evaluating mask quality across {len(df)} triplets (train & val)...")

    for idx, row in df.iterrows():
        cloudy_path = row["cloudy_optical_path"]
        clear_path = row["clear_optical_path"]
        scene_id = str(row["scene_id"])
        pair_id = row["pair_id"]

        with rasterio.open(cloudy_path) as src:
            cloudy_raw = src.read()  # (13, H, W)
        with rasterio.open(clear_path) as src:
            clear_raw = src.read()  # (13, H, W)

        # Scale to reflectance [0, 1]
        cloudy_float = (cloudy_raw.astype(np.float32) / 10000.0).clip(0.0, 1.0)
        clear_float = (clear_raw.astype(np.float32) / 10000.0).clip(0.0, 1.0)

        # Bands: Green (B3=2), Red (B4=3), NIR (B8=7), Cirrus (B10=10)
        c_green = cloudy_float[2]
        c_red = cloudy_float[3]
        c_nir = cloudy_float[7]
        c_cirrus = cloudy_float[10]

        t_green = clear_float[2]
        t_red = clear_float[3]
        t_nir = clear_float[7]

        c_opt = np.stack([c_green, c_red, c_nir], axis=0)
        t_opt = np.stack([t_green, t_red, t_nir], axis=0)

        # Pixel absolute difference on [Green, Red, NIR]
        diff = np.abs(c_opt - t_opt).mean(axis=0)  # (H, W)

        # Valid pixel mask
        valid_mask = np.any(c_opt > 0.0001, axis=0) & np.any(t_opt > 0.0001, axis=0)

        # Rule triggers
        bright = (c_green > 0.20) & (c_red > 0.20) & (c_nir > 0.16) & valid_mask
        cirrus = (c_cirrus > 0.015) & valid_mask

        # Dilate full cloud mask (bright | cirrus)
        struct = scipy.ndimage.generate_binary_structure(2, 1)
        raw_cloud = (bright | cirrus) & valid_mask
        if np.any(raw_cloud):
            mask = scipy.ndimage.binary_dilation(raw_cloud, structure=struct, iterations=3) & valid_mask
        else:
            mask = raw_cloud

        # Masks for rules alone (with dilation)
        if np.any(bright):
            bright_mask = scipy.ndimage.binary_dilation(bright, structure=struct, iterations=3) & valid_mask
        else:
            bright_mask = bright

        if np.any(cirrus):
            cirrus_mask = scipy.ndimage.binary_dilation(cirrus, structure=struct, iterations=3) & valid_mask
        else:
            cirrus_mask = cirrus

        inside_mask = mask & valid_mask
        outside_mask = (~mask) & valid_mask

        n_inside = np.count_nonzero(inside_mask)
        n_outside = np.count_nonzero(outside_mask)
        n_valid = np.count_nonzero(valid_mask)

        mad_inside = float(diff[inside_mask].mean()) if n_inside > 0 else float("nan")
        mad_outside = float(diff[outside_mask].mean()) if n_outside > 0 else float("nan")

        ratio = mad_inside / mad_outside if (n_inside > 0 and n_outside > 0 and mad_outside > 1e-6) else float("nan")

        results.append({
            "pair_id": pair_id,
            "scene_id": scene_id,
            "n_valid": n_valid,
            "n_inside": n_inside,
            "n_outside": n_outside,
            "mad_inside": mad_inside,
            "mad_outside": mad_outside,
            "ratio": ratio,
            "inside_gt_2x": (ratio > 2.0) if not np.isnan(ratio) else False,
            # Rules
            "bright_fired": bool(np.any(bright)),
            "cirrus_fired": bool(np.any(cirrus)),
            "bright_only": bool(np.any(bright) and not np.any(cirrus)),
            "cirrus_only": bool(np.any(cirrus) and not np.any(bright)),
            "both_fired": bool(np.any(bright) and np.any(cirrus)),
            "mask_area_pct": (n_inside / n_valid * 100.0) if n_valid > 0 else 0.0,
            "bright_area_pct": (np.count_nonzero(bright_mask) / n_valid * 100.0) if n_valid > 0 else 0.0,
            "cirrus_area_pct": (np.count_nonzero(cirrus_mask) / n_valid * 100.0) if n_valid > 0 else 0.0,
        })

    res_df = pd.DataFrame(results)
    return res_df


def print_summary(res_df: pd.DataFrame):
    print("\n" + "=" * 70)
    print(" 1. MASK QUALITY CHECK (TRAIN + VAL SPLITS)")
    print("=" * 70)

    # Per-scene stats
    scenes = sorted(res_df["scene_id"].unique())
    print(f"\nPer-Scene Metrics (MAD on [0, 1] reflectance):")
    print(f"{'Scene':<8}{'Count':<8}{'Inside Mean':<14}{'Inside Med':<14}{'Outside Mean':<14}{'Outside Med':<14}{'Mean Ratio':<12}{'Inside > 2x Outside':<20}")
    print("-" * 104)

    for scene in scenes:
        sub = res_df[res_df["scene_id"] == scene]
        in_mean = sub["mad_inside"].mean()
        in_med = sub["mad_inside"].median()
        out_mean = sub["mad_outside"].mean()
        out_med = sub["mad_outside"].median()
        mean_ratio = sub["ratio"].mean()
        frac_2x = (sub["inside_gt_2x"].sum() / len(sub)) * 100.0

        print(
            f"{scene:<8}{len(sub):<8}{in_mean:<14.4f}{in_med:<14.4f}"
            f"{out_mean:<14.4f}{out_med:<14.4f}{mean_ratio:<12.2f}{frac_2x:>6.1f}%"
        )

    # Overall stats
    print("-" * 104)
    tot_in_mean = res_df["mad_inside"].mean()
    tot_in_med = res_df["mad_inside"].median()
    tot_out_mean = res_df["mad_outside"].mean()
    tot_out_med = res_df["mad_outside"].median()
    tot_mean_ratio = res_df["ratio"].mean()
    tot_frac_2x = (res_df["inside_gt_2x"].sum() / len(res_df)) * 100.0

    print(
        f"{'TOTAL':<8}{len(res_df):<8}{tot_in_mean:<14.4f}{tot_in_med:<14.4f}"
        f"{tot_out_mean:<14.4f}{tot_out_med:<14.4f}{tot_mean_ratio:<12.2f}{tot_frac_2x:>6.1f}%\n"
    )

    print("=" * 70)
    print(" RULE BREAKDOWN")
    print("=" * 70)
    print(f"Patches where Brightness rule fired: {res_df['bright_fired'].sum()} / {len(res_df)}")
    print(f"Patches where Cirrus rule fired:     {res_df['cirrus_fired'].sum()} / {len(res_df)}")
    print(f"Patches with BOTH rules:             {res_df['both_fired'].sum()} / {len(res_df)}")
    print(f"Patches Brightness ONLY:             {res_df['bright_only'].sum()} / {len(res_df)}")
    print(f"Patches Cirrus ONLY:                 {res_df['cirrus_only'].sum()} / {len(res_df)}")

    print(f"\nMean Mask Area per Rule:")
    print(f"  - Full combined mask: {res_df['mask_area_pct'].mean():.2f}%")
    print(f"  - Brightness mask:    {res_df['bright_area_pct'].mean():.2f}%")
    print(f"  - Cirrus mask:        {res_df['cirrus_area_pct'].mean():.2f}%")

    # Split MAD metrics by which rule fired
    for name, condition in [
        ("Both rules fired", res_df["both_fired"]),
        ("Brightness only", res_df["bright_only"]),
        ("Cirrus only", res_df["cirrus_only"]),
    ]:
        sub = res_df[condition]
        if len(sub) > 0:
            print(f"\nRule Group: {name} (N={len(sub)})")
            print(f"  Inside MAD:  mean={sub['mad_inside'].mean():.4f}, median={sub['mad_inside'].median():.4f}")
            print(f"  Outside MAD: mean={sub['mad_outside'].mean():.4f}, median={sub['mad_outside'].median():.4f}")
            print(f"  Mean Ratio:  {sub['ratio'].mean():.2f}x (fraction > 2x: {sub['inside_gt_2x'].sum()/len(sub)*100.1:.1f}%)")


def evaluate_cirrus_sensitivity(df: pd.DataFrame, thresholds: List[float] = [0.015, 0.03, 0.05, 0.08]):
    print("\n" + "=" * 70)
    print(" 2. CIRRUS THRESHOLD SENSITIVITY TEST")
    print("=" * 70)
    struct = scipy.ndimage.generate_binary_structure(2, 1)

    for thresh in thresholds:
        areas = []
        ratios = []
        in_mads = []
        out_mads = []

        for idx, row in df.iterrows():
            cloudy_path = row["cloudy_optical_path"]
            clear_path = row["clear_optical_path"]

            with rasterio.open(cloudy_path) as src:
                cloudy_raw = src.read()
            with rasterio.open(clear_path) as src:
                clear_raw = src.read()

            c_float = (cloudy_raw.astype(np.float32) / 10000.0).clip(0.0, 1.0)
            t_float = (clear_raw.astype(np.float32) / 10000.0).clip(0.0, 1.0)

            c_opt = c_float[[2, 3, 7]]
            t_opt = t_float[[2, 3, 7]]
            c_cirrus = c_float[10]

            diff = np.abs(c_opt - t_opt).mean(axis=0)
            valid_mask = np.any(c_opt > 0.0001, axis=0) & np.any(t_opt > 0.0001, axis=0)

            bright = (c_opt[0] > 0.20) & (c_opt[1] > 0.20) & (c_opt[2] > 0.16) & valid_mask
            cirrus = (c_cirrus > thresh) & valid_mask

            raw_cloud = (bright | cirrus) & valid_mask
            if np.any(raw_cloud):
                mask = scipy.ndimage.binary_dilation(raw_cloud, structure=struct, iterations=3) & valid_mask
            else:
                mask = raw_cloud

            inside_mask = mask & valid_mask
            outside_mask = (~mask) & valid_mask

            n_in = np.count_nonzero(inside_mask)
            n_out = np.count_nonzero(outside_mask)
            n_val = np.count_nonzero(valid_mask)

            areas.append((n_in / n_val * 100.0) if n_val > 0 else 0.0)

            if n_in > 0 and n_out > 0:
                in_m = float(diff[inside_mask].mean())
                out_m = float(diff[outside_mask].mean())
                in_mads.append(in_m)
                out_mads.append(out_m)
                if out_m > 1e-6:
                    ratios.append(in_m / out_m)

        mean_area = np.mean(areas)
        mean_ratio = np.mean(ratios)
        mean_in = np.mean(in_mads)
        mean_out = np.mean(out_mads)

        print(
            f"Threshold: {thresh:<6} | Mean Mask Area: {mean_area:>5.2f}% | "
            f"Inside MAD: {mean_in:.4f} | Outside MAD: {mean_out:.4f} | Inside/Outside Ratio: {mean_ratio:.2f}x"
        )


if __name__ == "__main__":
    manifest_path = Path("data/manifest.csv")
    splits_path = Path("data/splits.json")

    df_subset = load_triplets_split(manifest_path, splits_path, ("train", "val"))
    res = evaluate_mask_quality(df_subset)
    print_summary(res)
    evaluate_cirrus_sensitivity(df_subset, [0.015, 0.03, 0.05, 0.08])
