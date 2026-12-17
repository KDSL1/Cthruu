"""Inference script for C-THRU cloud removal using generator-only checkpoint.

Usage:
    python scripts/infer.py --checkpoint experiments/smoke_test/checkpoints/gen_only.pth \
                            --cloudy_path <path_to_cloudy_s2.tif> \
                            --sar_path <path_to_sar_s1.tif> \
                            --out_path <path_to_output.tif>
"""

import argparse
from pathlib import Path
import numpy as np
import torch

from cthru.data.geospatial import read_geotiff, export_geotiff, align_and_resample
from cthru.models.inference import (
    load_any_generator,
    predict_scene_parallel,
    read_checkpoint_metadata,
    validate_checkpoint_config,
)


def main():
    parser = argparse.ArgumentParser(description="C-THRU Cloud Removal Inference")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to gen_only.pth")
    parser.add_argument("--cloudy_path", type=Path, required=True, help="Path to cloudy optical GeoTIFF (13-band or 3-band)")
    parser.add_argument("--sar_path", type=Path, default=None, help="Path to Sentinel-1 SAR GeoTIFF (optional when --sar_off)")
    parser.add_argument("--out_path", type=Path, required=True, help="Path to save predicted GeoTIFF")
    parser.add_argument("--data_root", type=Path, default=Path("."), help="Root path to resolve relative input paths")
    parser.add_argument(
        "--mask_mode",
        type=str,
        default=None,
        choices=["brightness_cirrus", "brightness_only"],
        help="Cloud mask mode (defaults to checkpoint metadata; refuses mismatch unless --force)",
    )
    parser.add_argument(
        "--sar_off",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Zero out SAR channels (defaults to checkpoint metadata; refuses mismatch unless --force)",
    )
    parser.add_argument(
        "--cirrus_threshold",
        type=float,
        default=None,
        help="Override cirrus threshold (defaults to checkpoint metadata; refuses mismatch unless --force)",
    )
    parser.add_argument("--force", action="store_true", default=False, help="Force override checkpoint metadata mismatch")
    parser.add_argument("--composite", action="store_true", help="Save composited image instead of raw prediction")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cuda, cpu)")
    parser.add_argument("--tile-size", type=int, default=256, help="Tile size for scene-scale sliding-window inference")
    parser.add_argument("--overlap", type=int, default=32, help="Tile overlap in pixels for cosine-weighted blending")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for tiled inference")
    parser.add_argument("--workers", type=int, default=1, help="CPU worker processes for parallel tiled inference")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu"
    )

    print(f"Loading generator from: {args.checkpoint.resolve()}")
    ckpt_meta = read_checkpoint_metadata(args.checkpoint)
    eff_mask_mode, eff_sar_off, eff_cirrus_thresh = validate_checkpoint_config(
        ckpt_meta,
        mask_mode=args.mask_mode,
        sar_off=args.sar_off,
        cirrus_threshold=args.cirrus_threshold,
        force=args.force,
    )
    print(f"Inference config: mask_mode={eff_mask_mode}, sar_off={eff_sar_off}, cirrus_threshold={eff_cirrus_thresh}")

    gen, raw_ckpt = load_any_generator(args.checkpoint, device)
    use_sar_model = bool(raw_ckpt.get("use_sar", True))

    cloudy_p = args.cloudy_path if args.cloudy_path.exists() else args.data_root / args.cloudy_path
    s2_data, s2_meta = read_geotiff(cloudy_p)

    if eff_sar_off and args.sar_path is None:
        s1_data = None
    else:
        if args.sar_path is None:
            raise ValueError("--sar_path is required unless the checkpoint or --sar_off disables SAR.")
        sar_p = args.sar_path if args.sar_path.exists() else args.data_root / args.sar_path
        s1_data, _ = read_geotiff(sar_p)
        if s2_data.shape[1:] != s1_data.shape[1:]:
            print("Grids differ. Resampling SAR to optical grid...")
            s1_data, _ = align_and_resample(cloudy_p, sar_p)

    pred, comp, mask = predict_scene_parallel(
        gen,
        s2_data,
        s1_data,
        device,
        checkpoint_path=args.checkpoint,
        cirrus_thresh=eff_cirrus_thresh,
        mask_mode=eff_mask_mode,
        sar_off=eff_sar_off,
        tile_size=args.tile_size,
        overlap=args.overlap,
        batch_size=args.batch_size,
        workers=args.workers,
        use_sar_model=use_sar_model,
    )
    out_arr = comp if args.composite else pred

    band_descs = ("B3_Green", "B4_Red", "B8_NIR")
    ref_descs = s2_meta.get("descriptions")
    if ref_descs and len(ref_descs) == 3 and all(d for d in ref_descs):
        band_descs = tuple(ref_descs)

    export_geotiff(
        args.out_path,
        out_arr,
        reference_meta=s2_meta,
        dtype=np.float32,
        band_descriptions=band_descs,
    )
    print(f"Saved inference output to: {args.out_path.resolve()}")


if __name__ == "__main__":
    main()
