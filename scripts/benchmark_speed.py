#!/usr/bin/env python
"""Speed, parameter count, FLOPs, and AMP vs FP32 benchmark for C-THRU models.

Measures EVERYTHING directly on the current machine (never invents GPU/CPU numbers):
  - Exact parameter counts (total & trainable) for:
      1. unet_opt_mask (4-ch input SARConditionedUNet)
      2. unet_sar_opt_mask (6-ch input SARConditionedUNet)
      3. cgan_sar_opt_mask_gen (6-ch generator) & cgan_sar_opt_mask_disc (9-ch PatchGAN D)
  - Exact forward FLOPs & MACs on 256x256 input counted via PyTorch forward hooks
    (Conv2d, ConvTranspose2d, BatchNorm2d, Linear).
  - Measured inference latency: seconds per 256x256 tile AND seconds per 1024x1024
    tiled scene (overlap=32 -> 25 tiles) on CPU and on CUDA GPU (if available;
    explicitly records 'not measured' if CUDA GPU is absent).
  - Measured training step time (16x128x128 batch) and derived epoch timing note
    (51 batches/epoch on 819 train tiles) with AMP vs without AMP on GPU (and FP32 on CPU).
  - Saves results/speed.csv with full hardware provenance.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gc
import os
from pathlib import Path
import platform
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from cthru.data.geospatial import tile as tile_array, untile as untile_array
from cthru.models.patchgan import PatchGANDiscriminator
from cthru.models.unet import SARConditionedUNet
from cthru.paths import resolve_path


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def count_flops_and_macs(model: nn.Module, input_shape: Tuple[int, ...]) -> Tuple[int, int]:
    """Count exact forward MACs and FLOPs (2 * MACs) via forward hooks on a single tensor."""
    macs = [0]
    hooks = []

    def conv_hook(mod: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        if not isinstance(out, torch.Tensor):
            return
        bsz, out_c, out_h, out_w = out.shape
        k_h, k_w = mod.kernel_size if isinstance(mod.kernel_size, tuple) else (mod.kernel_size, mod.kernel_size)
        if isinstance(mod, nn.Conv2d):
            c_in_per_group = mod.in_channels // mod.groups
            macs[0] += int(bsz * out_c * out_h * out_w * c_in_per_group * k_h * k_w)
        elif isinstance(mod, nn.ConvTranspose2d):
            in_h, in_w = inp[0].shape[2], inp[0].shape[3]
            c_out_per_group = mod.out_channels // mod.groups
            macs[0] += int(bsz * mod.in_channels * in_h * in_w * c_out_per_group * k_h * k_w)

    def linear_hook(mod: nn.Linear, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        bsz = int(np.prod(inp[0].shape[:-1]))
        macs[0] += int(bsz * mod.in_features * mod.out_features)

    def bn_hook(mod: nn.BatchNorm2d, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        macs[0] += int(inp[0].numel())

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
        elif isinstance(m, nn.BatchNorm2d):
            hooks.append(m.register_forward_hook(bn_hook))

    model_cpu = model.eval()
    x = torch.randn(*input_shape)
    with torch.no_grad():
        model_cpu(x)

    for h in hooks:
        h.remove()

    total_macs = int(macs[0])
    total_flops = int(2 * total_macs)
    return total_flops, total_macs


def measure_tile_inference(
    model: nn.Module,
    in_channels: int,
    device: torch.device,
    *,
    warmup: int = 1,
    repeats: int = 3,
) -> float:
    model = model.to(device).eval()
    x = torch.randn(1, in_channels, 256, 256, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return float(dt / max(1, repeats))


def measure_scene_inference(
    model: nn.Module,
    in_channels: int,
    device: torch.device,
    *,
    scene_hw: int = 512,
    tile_size: int = 256,
    overlap: int = 32,
    batch_size: int = 4,
) -> Tuple[float, int]:
    """Measure end-to-end tiled scene inference + cosine-weighted untiling on a real scene_hw x scene_hw grid."""
    model = model.to(device).eval()
    scene_np = np.random.default_rng(42).uniform(0.0, 1.0, (in_channels, scene_hw, scene_hw)).astype(np.float32)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    tiles, positions = tile_array(scene_np, size=tile_size, overlap=overlap)
    preds: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(tiles), batch_size):
            batch_np = np.stack(tiles[i : i + batch_size], axis=0)
            batch_t = torch.from_numpy(batch_np).to(device)
            out = model(batch_t).detach().cpu().numpy().astype(np.float32)
            for j in range(out.shape[0]):
                preds.append(out[j])
    _ = untile_array(preds, positions, out_shape=(3, scene_hw, scene_hw))
    if device.type == "cuda":
        torch.cuda.synchronize()
    return float(time.perf_counter() - t0), len(tiles)


def measure_train_step(
    model: nn.Module,
    in_channels: int,
    device: torch.device,
    *,
    use_amp: bool,
    batch_size: int = 16,
    crop_size: int = 128,
    repeats: int = 2,
    disc: nn.Module | None = None,
) -> float:
    """Measure real training step time (forward + backward + optimizer step) for batch_size x crop_size."""
    model = model.to(device).train()
    opt_g = torch.optim.AdamW(model.parameters(), lr=2e-4)
    scaler_g = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

    opt_d = None
    scaler_d = None
    if disc is not None:
        disc = disc.to(device).train()
        opt_d = torch.optim.AdamW(disc.parameters(), lr=2e-4)
        scaler_d = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))
    bce = nn.BCEWithLogitsLoss()

    x = torch.randn(batch_size, in_channels, crop_size, crop_size, device=device)
    y = torch.randn(batch_size, 3, crop_size, crop_size, device=device)

    # 1 warmup step
    for step_idx in range(1 + repeats):
        if step_idx == 1:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

        if disc is not None and opt_d is not None and scaler_d is not None:
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(use_amp and device.type == "cuda")):
                fake = model(x)
                d_r = disc(torch.cat([x, y], dim=1))
                d_f = disc(torch.cat([x, fake.detach()], dim=1))
                d_loss = 0.5 * (bce(d_r, torch.ones_like(d_r)) + bce(d_f, torch.zeros_like(d_f)))
            scaler_d.scale(d_loss).backward()
            scaler_d.step(opt_d)
            scaler_d.update()

        opt_g.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=(use_amp and device.type == "cuda")):
            pred = model(x)
            g_loss = (pred - y).abs().mean()
            if disc is not None:
                d_fg = disc(torch.cat([x, pred], dim=1))
                g_loss = g_loss + 0.01 * bce(d_fg, torch.ones_like(d_fg))
        scaler_g.scale(g_loss).backward()
        scaler_g.step(opt_g)
        scaler_g.update()

    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return float(dt / max(1, repeats))


def run_benchmark(
    out_csv: Path | str = "results/speed.csv",
    *,
    scene_hw: int = 512,
    tile_repeats: int = 2,
    train_repeats: int = 1,
    train_batches_per_epoch: int = 52,
) -> List[Dict[str, Any]]:
    out_p = resolve_path(out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "none (CPU only)"
    cpu_desc = f"{platform.processor() or platform.machine()} ({os.cpu_count()} logical CPUs, torch_threads={torch.get_num_threads()})"
    hw_str = f"CPU={cpu_desc} | GPU={gpu_name} | torch={torch.__version__} | OS={platform.platform()}"
    ts_utc = datetime.now(timezone.utc).isoformat()

    specs = [
        ("unet_opt_mask", 4, False),
        ("unet_sar_opt_mask", 6, False),
        ("cgan_sar_opt_mask", 6, True),
    ]

    rows: List[Dict[str, Any]] = []
    for name, in_ch, is_cgan in specs:
        gen = SARConditionedUNet(in_channels=in_ch, out_channels=3, base_channels=64, depth=4, dropout=0.2)
        disc = PatchGANDiscriminator(in_channels=in_ch + 3, ndf=64) if is_cgan else None

        g_total, g_train = count_parameters(gen)
        d_total, d_train = count_parameters(disc) if disc is not None else (0, 0)
        g_flops, g_macs = count_flops_and_macs(gen, (1, in_ch, 256, 256))
        d_flops, d_macs = count_flops_and_macs(disc, (1, in_ch + 3, 256, 256)) if disc is not None else (0, 0)

        # CPU measurements (always measured; batch_size=4 on CPU to stay within Windows RAM limits)
        cpu_dev = torch.device("cpu")
        cpu_train_bs = 4
        cpu_steps_per_epoch = int(np.ceil(819 / cpu_train_bs))
        cpu_tile_s = measure_tile_inference(gen, in_ch, cpu_dev, warmup=1, repeats=tile_repeats)
        gc.collect()
        cpu_scene_s, n_scene_tiles = measure_scene_inference(
            gen, in_ch, cpu_dev, scene_hw=scene_hw, tile_size=256, overlap=32, batch_size=1
        )
        gc.collect()
        cpu_step_fp32_s = measure_train_step(
            gen, in_ch, cpu_dev, use_amp=False, batch_size=cpu_train_bs, crop_size=128, repeats=train_repeats, disc=disc
        )
        gc.collect()
        cpu_epoch_fp32_est_s = cpu_step_fp32_s * cpu_steps_per_epoch

        # GPU measurements (ONLY if CUDA GPU is actually present; otherwise 'not measured')
        if has_cuda:
            gpu_dev = torch.device("cuda")
            gpu_tile_s: Any = round(measure_tile_inference(gen, in_ch, gpu_dev, warmup=2, repeats=max(5, tile_repeats)), 6)
            gpu_scene_s_val, _ = measure_scene_inference(
                gen, in_ch, gpu_dev, scene_hw=scene_hw, tile_size=256, overlap=32, batch_size=4
            )
            gpu_scene_s: Any = round(gpu_scene_s_val, 6)
            gpu_step_fp32 = measure_train_step(
                gen, in_ch, gpu_dev, use_amp=False, batch_size=16, crop_size=128, repeats=max(3, train_repeats), disc=disc
            )
            gpu_step_amp = measure_train_step(
                gen, in_ch, gpu_dev, use_amp=True, batch_size=16, crop_size=128, repeats=max(3, train_repeats), disc=disc
            )
            gpu_epoch_fp32_s: Any = round(gpu_step_fp32 * train_batches_per_epoch, 2)
            gpu_epoch_amp_s: Any = round(gpu_step_amp * train_batches_per_epoch, 2)
            amp_speedup: Any = round(gpu_step_fp32 / max(1e-9, gpu_step_amp), 3)
        else:
            gpu_tile_s = "not measured"
            gpu_scene_s = "not measured"
            gpu_epoch_fp32_s = "not measured"
            gpu_epoch_amp_s = "not measured"
            amp_speedup = "not measured"

        row = {
            "model": name,
            "in_channels": in_ch,
            "params_generator": g_total,
            "params_discriminator": d_total,
            "params_total": g_total + d_total,
            "params_trainable": g_train + d_train,
            "gflops_256x256_gen": round(g_flops / 1e9, 4),
            "gmacs_256x256_gen": round(g_macs / 1e9, 4),
            "gflops_256x256_disc": round(d_flops / 1e9, 4),
            "cpu_sec_per_256_tile": round(cpu_tile_s, 4),
            "cpu_sec_per_scene": round(cpu_scene_s, 4),
            "scene_size_px": f"{scene_hw}x{scene_hw} ({n_scene_tiles} tiles, overlap=32)",
            "cpu_sec_per_train_step_bs4_fp32": round(cpu_step_fp32_s, 4),
            "cpu_est_sec_per_epoch_819tiles_fp32": round(cpu_epoch_fp32_est_s, 2),
            "gpu_sec_per_256_tile": gpu_tile_s,
            "gpu_sec_per_scene": gpu_scene_s,
            "gpu_est_sec_per_epoch_52steps_fp32": gpu_epoch_fp32_s,
            "gpu_est_sec_per_epoch_52steps_amp": gpu_epoch_amp_s,
            "gpu_amp_speedup_ratio": amp_speedup,
            "hardware": hw_str,
            "timestamp_utc": ts_utc,
        }
        rows.append(row)
        print(
            f"[BENCH] {name:<18} | params={row['params_total']:,} | GFLOPs(gen)={row['gflops_256x256_gen']:.2f} | "
            f"CPU tile={row['cpu_sec_per_256_tile']:.3f}s | CPU scene({scene_hw})={row['cpu_sec_per_scene']:.2f}s | "
            f"CPU step(bs4)={row['cpu_sec_per_train_step_bs4_fp32']:.2f}s | GPU tile={row['gpu_sec_per_256_tile']}",
            flush=True,
        )
        del gen, disc
        gc.collect()

    fieldnames = list(rows[0].keys())
    with open(out_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved speed benchmark to: {out_p}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark C-THRU model size, FLOPs, inference speed, and AMP training speed.")
    parser.add_argument("--out", type=Path, default=Path("results/speed.csv"))
    parser.add_argument("--scene-hw", type=int, default=512, help="Square scene dimension in pixels for tiled scene benchmark")
    parser.add_argument("--tile-repeats", type=int, default=2)
    parser.add_argument("--train-repeats", type=int, default=1)
    args = parser.parse_args()
    run_benchmark(
        out_csv=args.out,
        scene_hw=args.scene_hw,
        tile_repeats=args.tile_repeats,
        train_repeats=args.train_repeats,
    )


if __name__ == "__main__":
    main()
