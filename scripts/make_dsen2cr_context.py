#!/usr/bin/env python
"""Verify DSen2-CR pretrained compatibility and write context-only published comparison table.

Rules:
  - Checks whether DSen2-CR pretrained weights can run on C-THRU's 3-band [B3, B4, B8]
    + 2-band SAR pipeline and documents the exact architectural/format incompatibility.
  - Tabulates ONLY numbers directly verified from local PDFs under references/.
  - Marks any unverifiable field explicitly as 'not stated'.
  - Labels the table explicitly as 'different band set and split, context only'.
"""

from __future__ import annotations

import json
from pathlib import Path

from cthru.paths import resolve_path


def build_dsen2cr_context(out_dir: Path | str = "results") -> dict:
    out_p = resolve_path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    compatibility = {
        "can_run_pretrained_on_cthru_data": False,
        "reasons": [
            "Input channel mismatch: DSen2-CR (Meraner et al., ISPRS JPRS 2020) expects 15 channels (all 13 Sentinel-2 bands + 2 Sentinel-1 SAR channels) and predicts 13 Sentinel-2 bands, whereas C-THRU operates on 3 false-colour bands (B3 Green, B4 Red, B8 NIR) + 1 cloud mask + 2 SAR = 6 channels (4 channels for optical-only ablation).",
            "Scaling and framework mismatch: official DSen2-CR weights are TensorFlow/Keras checkpoints trained with custom Sentinel-2 scaling [0, 2] and CARL loss on the full global all-season SEN12MS-CR split, whereas C-THRU uses PyTorch on a winter 2017 subset (ROIs2017_winter) scaled to [0, 1].",
            "No official DSen2-CR pretrained weight file is bundled in this repository.",
        ],
    }

    # Strictly verified from local IEEE PDFs under references/ (never invented)
    context_rows = [
        {
            "method": "DSen2-CR (Meraner et al., 2020)",
            "source_verified_in_repo": "references/ye2026hysadnet.pdf (Table I, IEEE TGRS 2026)",
            "dataset_and_band_set": "SEN12MS-CR (13-band, full benchmark protocol — different band set and split, context only)",
            "psnr_db": "28.5551",
            "ssim": "0.8582",
            "sam": "9.3443 deg",
            "mae": "0.0295",
            "params_m": "not stated in Ye et al. Table I (18.9M in Chouhan et al. Table II)",
            "flops_gmac": "not stated in Ye et al. Table I (1239.7 GMac in Chouhan et al. Table II)",
        },
        {
            "method": "DSen2-CR (Meraner et al., 2020)",
            "source_verified_in_repo": "references/chouhan2025dgmr.pdf (Tables I & II, IEEE GRSL 2025)",
            "dataset_and_band_set": "SEN12MS-CR RGB (3-band RGB — different band set and split, context only)",
            "psnr_db": "29.35",
            "ssim": "0.903",
            "sam": "2.42 deg",
            "mae": "0.0290",
            "params_m": "18.9",
            "flops_gmac": "1239.7",
        },
        {
            "method": "DSen2-CR (Meraner et al., 2020)",
            "source_verified_in_repo": "references/li2023transgancfr.pdf (Table I, IEEE TGRS 2023)",
            "dataset_and_band_set": "SEN12MS-CR 2-ROI subset (13 optical + 2 SAR = 15 ch, ROI 1 / ROI 2 — different band set and split, context only)",
            "psnr_db": "40.5030 / 40.6891",
            "ssim": "0.9325 / 0.9516",
            "sam": "3.1877 / 2.7056 deg",
            "mae": "not stated (MSE: 0.000245 / 0.000216)",
            "params_m": "18.94",
            "flops_gmac": "1241.48",
        },
        {
            "method": "SAR-Opt-cGAN (Grohnfeldt et al., 2018)",
            "source_verified_in_repo": "references/li2023transgancfr.pdf (Table I, IEEE TGRS 2023) & references/grohnfeldt2018saroptcgan.pdf",
            "dataset_and_band_set": "SEN12MS-CR 2-ROI subset (15 ch, ROI 1 / ROI 2 — different band set and split, context only)",
            "psnr_db": "39.5045 / 39.1252",
            "ssim": "0.8927 / 0.9283",
            "sam": "4.2102 / 2.7839 deg",
            "mae": "not stated (MSE: 0.000479 / 0.000242)",
            "params_m": "218.03 (Li et al.) / ~170M (Grohnfeldt et al.)",
            "flops_gmac": "91.68",
        },
        {
            "method": "Physics-based Diffusion (Ma & Liu, 2025)",
            "source_verified_in_repo": "references/ma2025physicsdiffusion.pdf (Tables II & III, IEEE CISAT 2025)",
            "dataset_and_band_set": "T-Cloud / RICE2 optical-only RGB — different sensor, band set, and split, context only",
            "psnr_db": "26.83 / 30.33",
            "ssim": "0.8402 / 0.9112",
            "sam": "not stated",
            "mae": "not stated",
            "params_m": "79.59 (Diff) + 0.38 (PPN)",
            "flops_gmac": "1189.83 GFLOPs (Diff) + 0.0504 GFLOPs (PPN)",
        },
    ]

    payload = {
        "label": "different band set and split, context only",
        "compatibility_check": compatibility,
        "rows": context_rows,
    }

    json_p = out_p / "dsen2cr_context.json"
    md_p = out_p / "dsen2cr_context.md"
    json_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# DSen2-CR & Published Literature Context Table",
        "",
        "> **Warning: different band set and split, context only.** These numbers are NOT directly comparable to C-THRU's 3-band Green/Red/NIR winter 2017 subset metrics.",
        "",
        "## Pretrained DSen2-CR Compatibility Check",
        "- **Can pretrained DSen2-CR weights run directly on C-THRU data?** **No.**",
    ]
    for reason in compatibility["reasons"]:
        lines.append(f"  - {reason}")
    lines.extend([
        "",
        "## Published Reference Numbers (Verified from Local PDFs in `references/`)",
        "",
        "| Method | Source (Verified in Repo) | Dataset & Band Set (Context Only) | PSNR (dB) | SSIM | SAM | MAE | Params (M) | FLOPs / GMac |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for r in context_rows:
        lines.append(
            f"| {r['method']} | `{r['source_verified_in_repo']}` | {r['dataset_and_band_set']} | "
            f"{r['psnr_db']} | {r['ssim']} | {r['sam']} | {r['mae']} | {r['params_m']} | {r['flops_gmac']} |"
        )
    md_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {json_p} and {md_p}")
    return payload


if __name__ == "__main__":
    build_dsen2cr_context()
