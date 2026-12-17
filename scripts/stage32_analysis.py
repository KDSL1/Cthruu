"""Stage 3.2 Diagnostic Analysis on Real SEN12MS-CR Data.

Tasks:
1. Pixel-weighted ring analysis:
   Steps: 0.015 -> 0.03, 0.03 -> 0.05, 0.05 -> 0.08.
   Pool all pixels across train & val splits.
   Compute total pixel count and mean absolute difference (G, R, NIR) of:
     - Ring pixels (in lower-threshold mask but not higher-threshold mask)
     - Outside ALL masks (outside 0.015 mask)
2. Per-scene x per-rule table (brightness-only, cirrus-only, both):
   Patch count, mean mask area %, and inside/outside ratio.
3. Save grid to outputs/mask_review/:
   12 real patches (4 from scene 107, 4 from 102, 4 from 104).
   Columns: cloudy true/false color | mask@0.015 | mask@0.03 | target.
   Include the 4 lowest-ratio patches from scene 107.
4. Mask-independent comparison on val split (scene 108):
   composite = mask * train_band_mean + (1 - mask) * cloudy
   For mask@0.015 and mask@0.03, compute full-image PSNR, SSIM, SAM, MSE vs target.
5. Record handling of 0% and 100% masks in inside/outside ratio.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import scipy.ndimage
import torch

from cthru.utils.metrics import compute_all_metrics


def get_mask(c_opt, c_cirrus, valid_mask, cirrus_thresh, struct):
    bright = (c_opt[0] > 0.20) & (c_opt[1] > 0.20) & (c_opt[2] > 0.16) & valid_mask
    cirrus = (c_cirrus > cirrus_thresh) & valid_mask
    raw = (bright | cirrus) & valid_mask
    if np.any(raw):
        mask = scipy.ndimage.binary_dilation(raw, structure=struct, iterations=3) & valid_mask
    else:
        mask = raw
    return mask, bright, cirrus


def run_stage_3_2_diagnostics():
    manifest_path = Path("data/manifest.csv")
    splits_path = Path("data/splits.json")

    df = pd.read_csv(manifest_path)
    with open(splits_path, "r") as f:
        splits = json.load(f)

    train_val_ids = set(splits["train"] + splits["val"])
    df_subset = df[df["pair_id"].isin(train_val_ids)].copy().reset_index(drop=True)

    print(f"Total train + val triplets: {len(df_subset)}")

    struct = scipy.ndimage.generate_binary_structure(2, 1)

    # 1. Ring Analysis accumulators (pixel-weighted pooling)
    # Rings:
    # r1: mask@0.015 & ~mask@0.03
    # r2: mask@0.03 & ~mask@0.05
    # r3: mask@0.05 & ~mask@0.08
    # outside_all: ~mask@0.015 & valid_mask
    ring_counts = {"r_015_030": 0, "r_030_050": 0, "r_050_080": 0, "outside_all": 0}
    ring_diff_sums = {"r_015_030": 0.0, "r_030_050": 0.0, "r_050_080": 0.0, "outside_all": 0.0}

    # Data collection for per-scene x per-rule
    records = []

    for idx, row in df_subset.iterrows():
        cloudy_path = row["cloudy_optical_path"]
        clear_path = row["clear_optical_path"]
        scene_id = str(row["scene_id"])
        pair_id = row["pair_id"]

        with rasterio.open(cloudy_path) as src:
            cloudy_raw = src.read()
        with rasterio.open(clear_path) as src:
            clear_raw = src.read()

        c_float = (cloudy_raw.astype(np.float32) / 10000.0).clip(0.0, 1.0)
        t_float = (clear_raw.astype(np.float32) / 10000.0).clip(0.0, 1.0)

        c_opt = c_float[[2, 3, 7]]  # Green, Red, NIR
        t_opt = t_float[[2, 3, 7]]
        c_cirrus = c_float[10]

        diff = np.abs(c_opt - t_opt).mean(axis=0)  # (H, W)
        valid_mask = np.any(c_opt > 0.0001, axis=0) & np.any(t_opt > 0.0001, axis=0)
        n_val = np.count_nonzero(valid_mask)

        # Masks at different cirrus thresholds
        m_015, bright_015, cirrus_015 = get_mask(c_opt, c_cirrus, valid_mask, 0.015, struct)
        m_030, _, _ = get_mask(c_opt, c_cirrus, valid_mask, 0.030, struct)
        m_050, _, _ = get_mask(c_opt, c_cirrus, valid_mask, 0.050, struct)
        m_080, _, _ = get_mask(c_opt, c_cirrus, valid_mask, 0.080, struct)

        # Ring pixels
        r_015_030 = m_015 & (~m_030) & valid_mask
        r_030_050 = m_030 & (~m_050) & valid_mask
        r_050_080 = m_050 & (~m_080) & valid_mask
        out_all = (~m_015) & valid_mask

        ring_counts["r_015_030"] += int(np.count_nonzero(r_015_030))
        ring_diff_sums["r_015_030"] += float(diff[r_015_030].sum())

        ring_counts["r_030_050"] += int(np.count_nonzero(r_030_050))
        ring_diff_sums["r_030_050"] += float(diff[r_030_050].sum())

        ring_counts["r_050_080"] += int(np.count_nonzero(r_050_080))
        ring_diff_sums["r_050_080"] += float(diff[r_050_080].sum())

        ring_counts["outside_all"] += int(np.count_nonzero(out_all))
        ring_diff_sums["outside_all"] += float(diff[out_all].sum())

        # Per-scene x per-rule categorization (at threshold 0.015)
        b_fired = bool(np.any(bright_015))
        c_fired = bool(np.any(cirrus_015))

        if b_fired and c_fired:
            rule_group = "both"
        elif b_fired:
            rule_group = "bright_only"
        elif c_fired:
            rule_group = "cirrus_only"
        else:
            rule_group = "neither"

        in_mask = m_015 & valid_mask
        out_mask = (~m_015) & valid_mask
        n_in = np.count_nonzero(in_mask)
        n_out = np.count_nonzero(out_mask)

        mad_in = float(diff[in_mask].mean()) if n_in > 0 else float("nan")
        mad_out = float(diff[out_mask].mean()) if n_out > 0 else float("nan")

        # Ratio handling: defined only when both n_in > 0 and n_out > 0 and mad_out > 1e-6
        if n_in > 0 and n_out > 0 and mad_out > 1e-6:
            ratio = mad_in / mad_out
        else:
            ratio = float("nan")

        records.append({
            "pair_id": pair_id,
            "scene_id": scene_id,
            "rule_group": rule_group,
            "mask_area_pct": (n_in / n_val * 100.0) if n_val > 0 else 0.0,
            "mad_in": mad_in,
            "mad_out": mad_out,
            "ratio": ratio,
            "cloudy_path": str(cloudy_path),
            "clear_path": str(clear_path),
            "c_opt": c_opt,
            "t_opt": t_opt,
            "m_015": m_015,
            "m_030": m_030,
        })

    rec_df = pd.DataFrame(records)

    # -------------------------------------------------------------
    # Output 1: Pixel-weighted ring analysis
    # -------------------------------------------------------------
    print("=" * 80)
    print(" 1. PIXEL-WEIGHTED RING ANALYSIS (TRAIN + VAL POOLED PIXELS)")
    print("=" * 80)
    print(f"{'Region':<25}{'Pixel Count':<16}{'Mean Abs Diff (G/R/NIR)':<25}")
    print("-" * 80)
    for k, name in [
        ("r_015_030", "Ring 0.015 -> 0.030"),
        ("r_030_050", "Ring 0.030 -> 0.050"),
        ("r_050_080", "Ring 0.050 -> 0.080"),
        ("outside_all", "Outside ALL (outside 0.015)"),
    ]:
        cnt = ring_counts[k]
        mad = (ring_diff_sums[k] / cnt) if cnt > 0 else float("nan")
        print(f"{name:<25}{cnt:<16,d}{mad:<25.4f}")

    # -------------------------------------------------------------
    # Output 2: Per-scene x per-rule table
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print(" 2. PER-SCENE x PER-RULE BREAKDOWN (at cirrus 0.015)")
    print("=" * 80)
    print(f"{'Scene':<8}{'Rule Group':<16}{'Patches':<10}{'Mean Mask Area':<18}{'Mean In/Out Ratio':<20}")
    print("-" * 80)

    scenes = sorted(rec_df["scene_id"].unique())
    for s in scenes:
        df_s = rec_df[rec_df["scene_id"] == s]
        for rg in ["bright_only", "cirrus_only", "both", "neither"]:
            sub = df_s[df_s["rule_group"] == rg]
            if len(sub) == 0:
                continue
            ratios = sub["ratio"].dropna()
            mean_r = ratios.mean() if len(ratios) > 0 else float("nan")
            print(f"{s:<8}{rg:<16}{len(sub):<10}{sub['mask_area_pct'].mean():>6.2f}%{mean_r:>14.2f}x (valid N={len(ratios)})")

    # -------------------------------------------------------------
    # Output 3: Save Grid of 12 real patches
    # -------------------------------------------------------------
    out_dir = Path("outputs/mask_review")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pick 4 lowest ratio from scene 107
    s107 = rec_df[rec_df["scene_id"] == "107"].dropna(subset=["ratio"]).sort_values("ratio")
    selected_107 = s107.head(4)

    # Pick 4 from scene 102 and 4 from 104
    s102 = rec_df[rec_df["scene_id"] == "102"].dropna(subset=["ratio"]).sample(n=4, random_state=42)
    s104 = rec_df[rec_df["scene_id"] == "104"].dropna(subset=["ratio"]).sample(n=4, random_state=42)

    selected = pd.concat([selected_107, s102, s104]).reset_index(drop=True)

    fig, axes = plt.subplots(12, 4, figsize=(16, 40))
    for i, r in selected.iterrows():
        # True color RGB (NIR=2, Red=1, Green=0 -> RGB = Red, Green, Blue but we have G, R, NIR)
        # Display as Red, Green, NIR or False Color (NIR, Red, Green)
        # Let's display False Color: NIR(R), Red(G), Green(B) for clear vegetation/cloud distinction
        c_vis = np.stack([r["c_opt"][2], r["c_opt"][1], r["c_opt"][0]], axis=-1)
        t_vis = np.stack([r["t_opt"][2], r["t_opt"][1], r["t_opt"][0]], axis=-1)

        # Enhance contrast slightly for visualization
        c_vis = np.clip(c_vis * 2.5, 0.0, 1.0)
        t_vis = np.clip(t_vis * 2.5, 0.0, 1.0)

        # Plot cloudy
        axes[i, 0].imshow(c_vis)
        axes[i, 0].set_title(f"[{r['scene_id']}] {r['pair_id']}\nRatio: {r['ratio']:.2f}x ({r['rule_group']})", fontsize=9)
        axes[i, 0].axis("off")

        # Plot mask@0.015
        axes[i, 1].imshow(r["m_015"], cmap="gray", vmin=0, vmax=1)
        axes[i, 1].set_title(f"Mask @ 0.015 ({r['m_015'].mean()*100:.1f}%)", fontsize=9)
        axes[i, 1].axis("off")

        # Plot mask@0.03
        axes[i, 2].imshow(r["m_030"], cmap="gray", vmin=0, vmax=1)
        axes[i, 2].set_title(f"Mask @ 0.030 ({r['m_030'].mean()*100:.1f}%)", fontsize=9)
        axes[i, 2].axis("off")

        # Plot target
        axes[i, 3].imshow(t_vis)
        axes[i, 3].set_title("Clear Target", fontsize=9)
        axes[i, 3].axis("off")

    plt.tight_layout()
    grid_path = out_dir / "mask_comparison_12tiles.png"
    plt.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved 12-tile comparison grid to: {grid_path.resolve()}")

    # -------------------------------------------------------------
    # Output 4: Mask-independent comparison on val split (scene 108)
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print(" 4. MASK-INDEPENDENT COMPOSITE COMPARISON ON VAL SPLIT (SCENE 108)")
    print("=" * 80)

    # Compute training targets mean
    train_ids = set(splits["train"])
    df_train = df[df["pair_id"].isin(train_ids)]
    sum_t = np.zeros(3, dtype=np.float64)
    tot_pixels = 0
    for _, tr_row in df_train.iterrows():
        with rasterio.open(tr_row["clear_optical_path"]) as src:
            arr = src.read()
        fl = (arr.astype(np.float32) / 10000.0).clip(0.0, 1.0)
        opt = fl[[2, 3, 7]]  # G, R, NIR
        sum_t += opt.sum(axis=(1, 2))
        tot_pixels += opt.shape[1] * opt.shape[2]

    train_mean_vec = (sum_t / tot_pixels).astype(np.float32)  # (3,)
    train_mean_tensor = torch.from_numpy(train_mean_vec).view(3, 1, 1).expand(3, 256, 256)
    print(f"Train targets per-band mean: {train_mean_vec.tolist()}")

    val_ids = set(splits["val"])
    df_val = df[df["pair_id"].isin(val_ids)]

    metrics_015 = []
    metrics_030 = []

    val_cloud_pixels_015 = 0
    val_cloud_pixels_030 = 0
    val_total_valid_pixels = 0

    for _, v_row in df_val.iterrows():
        with rasterio.open(v_row["cloudy_optical_path"]) as src:
            c_arr = src.read()
        with rasterio.open(v_row["clear_optical_path"]) as src:
            t_arr = src.read()

        c_fl = (c_arr.astype(np.float32) / 10000.0).clip(0.0, 1.0)
        t_fl = (t_arr.astype(np.float32) / 10000.0).clip(0.0, 1.0)

        c_opt = c_fl[[2, 3, 7]]
        t_opt = t_fl[[2, 3, 7]]
        c_cirrus = c_fl[10]

        valid_mask = np.any(c_opt > 0.0001, axis=0) & np.any(t_opt > 0.0001, axis=0)

        m15, _, _ = get_mask(c_opt, c_cirrus, valid_mask, 0.015, struct)
        m30, _, _ = get_mask(c_opt, c_cirrus, valid_mask, 0.030, struct)

        val_cloud_pixels_015 += int(m15.sum())
        val_cloud_pixels_030 += int(m30.sum())
        val_total_valid_pixels += int(valid_mask.sum())

        # Build composites: composite = mask * train_mean + (1 - mask) * cloudy
        m15_3ch = np.repeat(m15[np.newaxis, :, :], 3, axis=0).astype(np.float32)
        m30_3ch = np.repeat(m30[np.newaxis, :, :], 3, axis=0).astype(np.float32)

        comp15 = m15_3ch * train_mean_vec[:, np.newaxis, np.newaxis] + (1.0 - m15_3ch) * c_opt
        comp30 = m30_3ch * train_mean_vec[:, np.newaxis, np.newaxis] + (1.0 - m30_3ch) * c_opt

        # Evaluate full image metrics vs target using existing metrics code
        t_tensor = torch.from_numpy(t_opt)
        comp15_t = torch.from_numpy(comp15)
        comp30_t = torch.from_numpy(comp30)
        valid_t = torch.from_numpy(valid_mask.astype(np.float32)).unsqueeze(0)
        m15_t = torch.from_numpy(m15.astype(np.float32)).unsqueeze(0)
        m30_t = torch.from_numpy(m30.astype(np.float32)).unsqueeze(0)

        m_res_15 = compute_all_metrics(comp15_t, t_tensor, cloud_mask=m15_t, nodata_mask=valid_t)
        m_res_30 = compute_all_metrics(comp30_t, t_tensor, cloud_mask=m30_t, nodata_mask=valid_t)

        metrics_015.append(m_res_15)
        metrics_030.append(m_res_30)

    def agg(m_list):
        return {
            k: float(np.mean([m[k] for m in m_list if not np.isnan(m[k])]))
            for k in ["psnr_full", "ssim_full", "sam_full", "mse_full"]
        }

    agg15 = agg(metrics_015)
    agg30 = agg(metrics_030)

    print(f"{'Composite Baseline':<25}{'PSNR Full (dB)':<16}{'SSIM Full':<14}{'SAM Full (rad)':<16}{'MSE Full':<12}")
    print("-" * 80)
    print(f"{'Composite @ 0.015':<25}{agg15['psnr_full']:<16.2f}{agg15['ssim_full']:<14.4f}{agg15['sam_full']:<16.4f}{agg15['mse_full']:<12.6f}")
    print(f"{'Composite @ 0.030':<25}{agg30['psnr_full']:<16.2f}{agg30['ssim_full']:<14.4f}{agg30['sam_full']:<16.4f}{agg30['mse_full']:<12.6f}")

    print(f"\nValidation cloud-region pixel counts (Scene 108):")
    print(f"  Total valid pixels:    {val_total_valid_pixels:,d}")
    print(f"  Cloud pixels @ 0.015:  {val_cloud_pixels_015:,d} ({val_cloud_pixels_015/val_total_valid_pixels*100:.2f}%)")
    print(f"  Cloud pixels @ 0.030:  {val_cloud_pixels_030:,d} ({val_cloud_pixels_030/val_total_valid_pixels*100:.2f}%)")


if __name__ == "__main__":
    run_stage_3_2_diagnostics()
