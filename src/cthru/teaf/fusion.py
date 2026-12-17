"""Evidence-preserving satellite image fusion and MC Dropout uncertainty estimation.

Guarantees:
  1. Clear (observed) pixels outside the cloud mask are copied BYTE-IDENTICAL unchanged
     from the cloudy optical input.
  2. Model-estimated pixels are written ONLY inside the cloud mask (cloud_mask > 0.5)
     where evidence is sufficient (uncertainty <= threshold, or threshold not set).
  3. High-uncertainty cloudy pixels (uncertainty > threshold) are marked
     PROVENANCE_INSUFFICIENT (2) and left UNFILLED (NaN in float outputs), never filled
     with a hallucinated estimate.
  4. Output GeoTIFFs preserve exact CRS and Affine transform, include a dedicated
     provenance band (0 = observed, 1 = estimated, 2 = insufficient_evidence), and
     record provenance & band-order metadata in GeoTIFF tags.
  5. MC Dropout checks whether the model actually contains active Dropout layers (p > 0).
     If no active dropout exists, it reports "uncertainty unavailable" instead of faking
     an uncertainty map.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import rasterio
from rasterio.transform import Affine
import torch
import torch.nn as nn
import yaml

from cthru.paths import resolve_path

PROVENANCE_OBSERVED = 0
PROVENANCE_ESTIMATED = 1
PROVENANCE_INSUFFICIENT = 2
PROVENANCE_LEGEND = "0=observed,1=estimated,2=insufficient_evidence"
DEFAULT_UNCERTAINTY_CONFIG_PATH = "configs/uncertainty.yaml"

_DROPOUT_TYPES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)


def load_uncertainty_config(path: Path | str = DEFAULT_UNCERTAINTY_CONFIG_PATH) -> Dict[str, Any]:
    p = resolve_path(path)
    if not p.exists():
        return {
            "mc_dropout": {"n_passes": 10, "seed": 42},
            "calibration": {
                "calibrated": False,
                "calibrated_on_split": None,
                "calibrated_run_id": None,
                "calibrated_checkpoint_sha256": None,
                "calibration_method": "val_cloudy_quantile",
                "target_insufficient_quantile": 0.90,
                "insufficient_evidence_threshold": None,
            },
        }
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def save_calibrated_threshold(
    *,
    threshold: float,
    run_id: str,
    checkpoint_sha256: str,
    split_name: str,
    n_passes: int,
    target_quantile: float,
    config_path: Path | str = DEFAULT_UNCERTAINTY_CONFIG_PATH,
) -> Path:
    """Persist a VAL-calibrated insufficient-evidence threshold to configs/uncertainty.yaml."""
    if split_name != "val":
        raise ValueError(f"Insufficient-evidence threshold MUST be calibrated on 'val' only, got {split_name!r}.")
    p = resolve_path(config_path)
    cfg = load_uncertainty_config(p)
    cfg.setdefault("mc_dropout", {})["n_passes"] = int(n_passes)
    cfg["calibration"] = {
        "calibrated": True,
        "calibrated_on_split": "val",
        "calibrated_run_id": str(run_id),
        "calibrated_checkpoint_sha256": str(checkpoint_sha256),
        "calibration_method": "val_cloudy_quantile",
        "target_insufficient_quantile": float(target_quantile),
        "insufficient_evidence_threshold": float(threshold),
        "notes": f"Calibrated on VAL split only from run {run_id} (quantile={target_quantile:.2f}).",
    }
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return p


def has_active_dropout(model: nn.Module) -> bool:
    """Return True iff the model contains at least one Dropout layer with p > 0."""
    for mod in model.modules():
        if isinstance(mod, _DROPOUT_TYPES) and float(getattr(mod, "p", 0.0)) > 0.0:
            return True
    return False


def _set_dropout_train_only(model: nn.Module) -> int:
    """Put model in eval() (fixing BatchNorm stats) then enable train() ONLY on active Dropout layers."""
    model.eval()
    count = 0
    for mod in model.modules():
        if isinstance(mod, _DROPOUT_TYPES) and float(getattr(mod, "p", 0.0)) > 0.0:
            mod.train()
            count += 1
    return count


@torch.no_grad()
def mc_dropout_predict(
    model: nn.Module,
    x_in: torch.Tensor,
    *,
    n_passes: int = 10,
    seed: Optional[int] = 42,
    device: Optional[torch.device] = None,
    mc_batch_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Run MC Dropout inference returning mean prediction and per-pixel uncertainty.

    Supports batched MC Dropout passes (defaults to all passes in one GPU batch on CUDA,
    or sequential passes on CPU) so GPU hardware is fully utilized.

    If the model has no active Dropout layers (p > 0), returns:
      {"available": False, "status": "uncertainty unavailable", "mean_pred": ..., "uncertainty_map": None}
    instead of faking an uncertainty map.
    """
    dev = device or next(model.parameters()).device
    x_batch = x_in.unsqueeze(0) if x_in.ndim == 3 else x_in
    x_batch = x_batch.to(dev)

    if not has_active_dropout(model):
        model.eval()
        det_pred = model(x_batch).squeeze(0).detach().cpu().clamp(0.0, 1.0).numpy().astype(np.float32)
        return {
            "available": False,
            "status": "uncertainty unavailable",
            "reason": "Checkpoint model has no active Dropout/Dropout2d layers (p > 0).",
            "n_passes": 0,
            "mean_pred": det_pred,
            "uncertainty_map": None,
            "per_band_std": None,
        }

    passes = max(2, int(n_passes))
    if seed is not None:
        torch.manual_seed(int(seed))
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))

    eff_batch = int(mc_batch_size) if (mc_batch_size is not None and int(mc_batch_size) >= 1) else (
        passes if dev.type == "cuda" else 1
    )

    active_layers = _set_dropout_train_only(model)
    pred_chunks = []
    remaining = passes
    try:
        while remaining > 0:
            cur_b = min(eff_batch, remaining)
            x_rep = x_batch.repeat(cur_b, 1, 1, 1)
            out = model(x_rep).detach().cpu().clamp(0.0, 1.0).numpy().astype(np.float32)
            pred_chunks.append(out)
            remaining -= cur_b
    finally:
        model.eval()

    stack = np.concatenate(pred_chunks, axis=0)  # (N, C, H, W)
    mean_pred = np.mean(stack, axis=0).astype(np.float32)
    per_band_std = np.std(stack, axis=0, ddof=1).astype(np.float32)  # (C, H, W)
    uncertainty_map = np.mean(per_band_std, axis=0).astype(np.float32)  # (H, W)

    return {
        "available": True,
        "status": "ok",
        "active_dropout_layers": active_layers,
        "n_passes": passes,
        "mean_pred": mean_pred,
        "uncertainty_map": uncertainty_map,
        "per_band_std": per_band_std,
    }


def fuse_evidence_preserving(
    cloudy_optical: np.ndarray,
    estimated_optical: np.ndarray,
    cloud_mask: np.ndarray,
    *,
    uncertainty_map: Optional[np.ndarray] = None,
    insufficient_threshold: Optional[float] = None,
    unfilled_value: float = np.nan,
) -> Dict[str, Any]:
    """Fuse cloudy optical observations with model estimates while preserving clear pixels byte-identically.

    Args:
        cloudy_optical: (C, H, W) observed cloudy optical array (dtype preserved verbatim for clear pixels).
        estimated_optical: (C, H, W) model-estimated cloud-free optical array.
        cloud_mask: (H, W) or (1, H, W) mask where > 0.5 indicates cloud.
        uncertainty_map: Optional (H, W) MC Dropout uncertainty map.
        insufficient_threshold: Optional calibrated threshold; cloudy pixels with uncertainty > threshold
            are marked PROVENANCE_INSUFFICIENT (2) and left unfilled.
        unfilled_value: Value written to insufficient-evidence pixels (default NaN for float arrays).

    Returns:
        Dict with keys: fused, provenance, counts, fractions.
    """
    if cloudy_optical.ndim != 3:
        raise ValueError(f"cloudy_optical must have shape (C, H, W), got {cloudy_optical.shape}")
    if estimated_optical.shape != cloudy_optical.shape:
        raise ValueError(
            f"estimated_optical shape {estimated_optical.shape} != cloudy_optical shape {cloudy_optical.shape}"
        )

    mask_2d = cloud_mask[0] if (cloud_mask.ndim == 3 and cloud_mask.shape[0] == 1) else cloud_mask
    if mask_2d.ndim != 2 or mask_2d.shape != cloudy_optical.shape[1:]:
        raise ValueError(f"cloud_mask shape {cloud_mask.shape} incompatible with image spatial shape {cloudy_optical.shape[1:]}")

    is_cloud = mask_2d > 0.5
    is_clear = ~is_cloud

    if uncertainty_map is not None and insufficient_threshold is not None:
        if uncertainty_map.shape != is_cloud.shape:
            raise ValueError(f"uncertainty_map shape {uncertainty_map.shape} != spatial shape {is_cloud.shape}")
        is_insufficient = is_cloud & (uncertainty_map > float(insufficient_threshold))
        is_estimated = is_cloud & (~is_insufficient)
    else:
        is_insufficient = np.zeros_like(is_cloud, dtype=bool)
        is_estimated = is_cloud

    # Start with an EXACT byte copy of cloudy_optical so clear pixels are untouched byte-for-byte
    fused = cloudy_optical.copy()
    est_cast = estimated_optical.astype(fused.dtype, copy=False)

    # Write model estimates ONLY inside sufficient-evidence cloudy pixels
    if np.any(is_estimated):
        fused[:, is_estimated] = est_cast[:, is_estimated]

    # Leave insufficient-evidence pixels UNFILLED (never hallucinate)
    if np.any(is_insufficient):
        if np.issubdtype(fused.dtype, np.floating):
            fused[:, is_insufficient] = np.array(unfilled_value, dtype=fused.dtype)
        else:
            fill_int = 0 if (isinstance(unfilled_value, float) and np.isnan(unfilled_value)) else int(unfilled_value)
            fused[:, is_insufficient] = fill_int

    provenance = np.full(is_cloud.shape, PROVENANCE_OBSERVED, dtype=np.uint8)
    provenance[is_estimated] = PROVENANCE_ESTIMATED
    provenance[is_insufficient] = PROVENANCE_INSUFFICIENT

    total_px = int(is_cloud.size)
    n_obs = int(np.sum(is_clear))
    n_est = int(np.sum(is_estimated))
    n_ins = int(np.sum(is_insufficient))

    return {
        "fused": fused,
        "provenance": provenance,
        "counts": {
            "total": total_px,
            "observed": n_obs,
            "estimated": n_est,
            "insufficient": n_ins,
        },
        "fractions": {
            "observed": n_obs / max(1, total_px),
            "estimated": n_est / max(1, total_px),
            "insufficient": n_ins / max(1, total_px),
        },
    }


def write_fused_geotiff(
    out_path: Path | str,
    fused: np.ndarray,
    provenance: np.ndarray,
    *,
    crs: Any,
    transform: Affine | Tuple[float, ...],
    uncertainty_map: Optional[np.ndarray] = None,
    band_names: Tuple[str, ...] = ("B3_Green", "B4_Red", "B8_NIR"),
    extra_tags: Optional[Dict[str, str]] = None,
) -> Path:
    """Write fused optical bands + provenance band (+ optional uncertainty band) to GeoTIFF preserving CRS & transform."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if fused.ndim != 3:
        raise ValueError(f"fused must be (C, H, W), got {fused.shape}")
    c, h, w = fused.shape
    if provenance.shape != (h, w):
        raise ValueError(f"provenance shape {provenance.shape} != {(h, w)}")

    tf = transform if isinstance(transform, Affine) else Affine(*transform[:6])
    out_dtype = "float32"
    bands = [fused[i].astype(np.float32, copy=False) for i in range(c)]
    descriptions = list(band_names[:c]) + [f"Band_{i + 1}" for i in range(len(band_names), c)]

    bands.append(provenance.astype(np.float32))
    descriptions.append("provenance")

    if uncertainty_map is not None:
        if uncertainty_map.shape != (h, w):
            raise ValueError(f"uncertainty_map shape {uncertainty_map.shape} != {(h, w)}")
        bands.append(uncertainty_map.astype(np.float32, copy=False))
        descriptions.append("mc_dropout_uncertainty")

    profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": len(bands),
        "dtype": out_dtype,
        "crs": crs,
        "transform": tf,
        "compress": "deflate",
    }

    with rasterio.open(out_p, "w", **profile) as dst:
        for idx, (arr, desc) in enumerate(zip(bands, descriptions), start=1):
            dst.write(arr, idx)
            dst.set_band_description(idx, desc)
        tags = {
            "PROVENANCE_BAND": str(c + 1),
            "PROVENANCE_LEGEND": PROVENANCE_LEGEND,
            "BAND_ORDER": ",".join(descriptions[:c]),
            "COLOR_MODE": "false_colour_Green_Red_NIR",
            "ESTIMATED_NOTICE": "Cloud-region pixels (provenance=1) are model-estimated, not optical observations.",
            "INSUFFICIENT_NOTICE": "Insufficient-evidence pixels (provenance=2) are left unfilled (NaN).",
        }
        if extra_tags:
            tags.update({str(k): str(v) for k, v in extra_tags.items()})
        dst.update_tags(**tags)

    return out_p


@torch.no_grad()
def diffusion_predict(
    model: nn.Module,
    cond: torch.Tensor,
    *,
    n_samples: int = 4,
    seed: Optional[int] = 42,
    num_steps: Optional[int] = None,
    eta: Optional[float] = None,
    sample_batch_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Thin inference adapter returning mean & per-pixel std from a diffusion sampler.

    Returns the same schema as ``mc_dropout_predict`` so downstream compositing
    and evaluation code can treat both uncertainty sources uniformly.
    """
    if not (hasattr(model, "sample_mean_std") and callable(model.sample_mean_std)):
        raise TypeError("diffusion_predict requires a diffusion model providing sample_mean_std().")

    cond_in = cond[0] if (cond.ndim == 4 and cond.shape[0] == 1) else cond
    if cond_in.ndim != 3:
        raise ValueError(f"diffusion_predict expects a single tile (C, H, W) or (1, C, H, W), got {tuple(cond.shape)}")

    stats = model.sample_mean_std(
        cond_in,
        n_samples=n_samples,
        seed=seed,
        num_steps=num_steps,
        eta=eta,
        sample_batch_size=sample_batch_size,
    )
    samples_np = stats["samples"].detach().cpu().numpy().astype(np.float32)
    mean_np = stats["mean"].detach().cpu().numpy().astype(np.float32)
    per_band_std_np = stats["per_band_std"].detach().cpu().numpy().astype(np.float32)
    unc_np = stats["std"].detach().cpu().numpy().astype(np.float32)
    n_draws = int(samples_np.shape[0])

    return {
        "available": n_draws > 1,
        "status": "ok" if n_draws > 1 else "single_sample_no_std",
        "method": "diffusion_std",
        "n_passes": n_draws,
        "mean_pred": mean_np,
        "uncertainty_map": unc_np if n_draws > 1 else None,
        "per_band_std": per_band_std_np if n_draws > 1 else None,
        "samples": samples_np,
    }


def composite_diffusion_samples(
    cloudy_optical: np.ndarray,
    samples: torch.Tensor | np.ndarray,
    cloud_mask: np.ndarray,
    *,
    insufficient_threshold: Optional[float] = None,
    unfilled_value: float = np.nan,
) -> Dict[str, Any]:
    """Thin dispatch: summarize diffusion sampler draws and route through ``fuse_evidence_preserving``."""
    from cthru.models.diffusion import summarize_diffusion_samples

    samp_t = samples if isinstance(samples, torch.Tensor) else torch.from_numpy(np.asarray(samples))
    if samp_t.ndim == 5 and samp_t.shape[1] == 1:
        samp_t = samp_t[:, 0]

    if samp_t.ndim == 4:
        stats = summarize_diffusion_samples(samp_t.detach().cpu().float())
        mean_np = stats["mean"].numpy().astype(np.float32)
        per_band_std_np = stats["per_band_std"].numpy().astype(np.float32)
        unc_np = stats["std"].numpy().astype(np.float32) if samp_t.shape[0] > 1 else None
    elif samp_t.ndim == 3:
        mean_np = samp_t.detach().cpu().float().numpy().astype(np.float32)
        per_band_std_np = None
        unc_np = None
    else:
        raise ValueError(
            f"samples must have shape (N, C, H, W), (N, 1, C, H, W), or (C, H, W), got {tuple(samp_t.shape)}"
        )

    fused_res = fuse_evidence_preserving(
        cloudy_optical=cloudy_optical,
        estimated_optical=mean_np,
        cloud_mask=cloud_mask,
        uncertainty_map=unc_np,
        insufficient_threshold=insufficient_threshold,
        unfilled_value=unfilled_value,
    )
    fused_res["mean_pred"] = mean_np
    fused_res["uncertainty_map"] = unc_np
    fused_res["per_band_std"] = per_band_std_np
    return fused_res


def fuse_model_prediction(
    model: nn.Module,
    cloudy_optical: np.ndarray,
    x_in: torch.Tensor,
    cloud_mask: np.ndarray,
    *,
    n_passes: int = 10,
    seed: Optional[int] = 42,
    insufficient_threshold: Optional[float] = None,
    unfilled_value: float = np.nan,
    num_steps: Optional[int] = None,
    eta: Optional[float] = None,
    device: Optional[torch.device] = None,
    mc_batch_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Thin dispatcher routing either diffusion or U-Net/cGAN models through ``fuse_evidence_preserving``."""
    if hasattr(model, "sample_mean_std") and callable(model.sample_mean_std):
        pred = diffusion_predict(
            model,
            x_in,
            n_samples=n_passes,
            seed=seed,
            num_steps=num_steps,
            eta=eta,
            sample_batch_size=mc_batch_size,
        )
    else:
        pred = mc_dropout_predict(
            model,
            x_in,
            n_passes=n_passes,
            seed=seed,
            device=device,
            mc_batch_size=mc_batch_size,
        )

    fused_res = fuse_evidence_preserving(
        cloudy_optical=cloudy_optical,
        estimated_optical=pred["mean_pred"],
        cloud_mask=cloud_mask,
        uncertainty_map=pred["uncertainty_map"],
        insufficient_threshold=insufficient_threshold,
        unfilled_value=unfilled_value,
    )
    fused_res["prediction"] = pred
    return fused_res
