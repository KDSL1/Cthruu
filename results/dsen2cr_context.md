# DSen2-CR & Published Literature Context Table

> **Warning: different band set and split, context only.** These numbers are NOT directly comparable to C-THRU's 3-band Green/Red/NIR winter 2017 subset metrics.

## Pretrained DSen2-CR Compatibility Check
- **Can pretrained DSen2-CR weights run directly on C-THRU data?** **No.**
  - Input channel mismatch: DSen2-CR (Meraner et al., ISPRS JPRS 2020) expects 15 channels (all 13 Sentinel-2 bands + 2 Sentinel-1 SAR channels) and predicts 13 Sentinel-2 bands, whereas C-THRU operates on 3 false-colour bands (B3 Green, B4 Red, B8 NIR) + 1 cloud mask + 2 SAR = 6 channels (4 channels for optical-only ablation).
  - Scaling and framework mismatch: official DSen2-CR weights are TensorFlow/Keras checkpoints trained with custom Sentinel-2 scaling [0, 2] and CARL loss on the full global all-season SEN12MS-CR split, whereas C-THRU uses PyTorch on a winter 2017 subset (ROIs2017_winter) scaled to [0, 1].
  - No official DSen2-CR pretrained weight file is bundled in this repository.

## Published Reference Numbers (Verified from Local PDFs in `references/`)

| Method | Source (Verified in Repo) | Dataset & Band Set (Context Only) | PSNR (dB) | SSIM | SAM | MAE | Params (M) | FLOPs / GMac |
|---|---|---|---|---|---|---|---|---|
| DSen2-CR (Meraner et al., 2020) | `references/ye2026hysadnet.pdf (Table I, IEEE TGRS 2026)` | SEN12MS-CR (13-band, full benchmark protocol — different band set and split, context only) | 28.5551 | 0.8582 | 9.3443 deg | 0.0295 | not stated in Ye et al. Table I (18.9M in Chouhan et al. Table II) | not stated in Ye et al. Table I (1239.7 GMac in Chouhan et al. Table II) |
| DSen2-CR (Meraner et al., 2020) | `references/chouhan2025dgmr.pdf (Tables I & II, IEEE GRSL 2025)` | SEN12MS-CR RGB (3-band RGB — different band set and split, context only) | 29.35 | 0.903 | 2.42 deg | 0.0290 | 18.9 | 1239.7 |
| DSen2-CR (Meraner et al., 2020) | `references/li2023transgancfr.pdf (Table I, IEEE TGRS 2023)` | SEN12MS-CR 2-ROI subset (13 optical + 2 SAR = 15 ch, ROI 1 / ROI 2 — different band set and split, context only) | 40.5030 / 40.6891 | 0.9325 / 0.9516 | 3.1877 / 2.7056 deg | not stated (MSE: 0.000245 / 0.000216) | 18.94 | 1241.48 |
| SAR-Opt-cGAN (Grohnfeldt et al., 2018) | `references/li2023transgancfr.pdf (Table I, IEEE TGRS 2023) & references/grohnfeldt2018saroptcgan.pdf` | SEN12MS-CR 2-ROI subset (15 ch, ROI 1 / ROI 2 — different band set and split, context only) | 39.5045 / 39.1252 | 0.8927 / 0.9283 | 4.2102 / 2.7839 deg | not stated (MSE: 0.000479 / 0.000242) | 218.03 (Li et al.) / ~170M (Grohnfeldt et al.) | 91.68 |
| Physics-based Diffusion (Ma & Liu, 2025) | `references/ma2025physicsdiffusion.pdf (Tables II & III, IEEE CISAT 2025)` | T-Cloud / RICE2 optical-only RGB — different sensor, band set, and split, context only | 26.83 / 30.33 | 0.8402 / 0.9112 | not stated | not stated | 79.59 (Diff) + 0.38 (PPN) | 1189.83 GFLOPs (Diff) + 0.0504 GFLOPs (PPN) |
