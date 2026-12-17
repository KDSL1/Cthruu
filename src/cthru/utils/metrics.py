"""Evaluation metrics for C-THRU: PSNR, SSIM, MAE, RMSE, SAM, MSE on full & cloud regions.

Metric definitions & conventions (Phase 3+):
- **Data range:** ``DATA_RANGE = 1.0`` (Sentinel-2 TOA/surface reflectance normalized to ``[0.0, 1.0]``).
  - PSNR uses ``10 * log10(DATA_RANGE^2 / MSE)`` in decibels (dB).
  - SSIM uses ``c1 = (0.01 * DATA_RANGE)^2`` and ``c2 = (0.03 * DATA_RANGE)^2`` with an
    11x11 Gaussian window (sigma=1.5), computed per channel and averaged over valid pixels.
- **SAM bands:** Spectral Angle Mapper (SAM) is computed in radians over **3 optical bands**
  ``[B3_Green, B4_Red, B8_NIR]`` (false colour), NOT all 13 Sentinel-2 bands.
- **Empty masks & zero vectors:**
  - Zero-norm spectral vectors in SAM are excluded from the denominator so they never
    produce ``0/0`` or ``NaN``/``inf`` when mixed with valid pixels.
  - When a mask is empty or no valid non-zero spectral vectors exist, functions return
    ``empty_value`` (default ``float('nan')`` for legacy compatibility; pass ``empty_value=None``
    or use ``compute_all_metrics_safe`` to strictly avoid ``NaN``/``inf``).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence
import math
import numpy as np
import torch
import torch.nn.functional as F

DATA_RANGE: float = 1.0
SAM_BANDS: tuple[str, str, str] = ("B3_Green", "B4_Red", "B8_NIR")


def _broadcast_valid_mask(
    valid_mask: torch.Tensor, target_shape: torch.Size, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Broadcast a 2D/3D/4D binary mask cleanly to match target_shape (C,H,W) or (B,C,H,W)."""
    m = (valid_mask.to(device=device) > 0.5).to(dtype=dtype)
    if len(target_shape) == 3:
        if m.ndim == 2:
            m = m.unsqueeze(0)
        elif m.ndim == 4:
            m = m.squeeze(0)
        return m.expand(target_shape)
    if len(target_shape) == 4:
        if m.ndim == 2:
            m = m.unsqueeze(0).unsqueeze(0)
        elif m.ndim == 3:
            if m.shape[0] == target_shape[0] and m.shape[0] != target_shape[1]:
                m = m.unsqueeze(1)
            else:
                m = m.unsqueeze(0)
        return m.expand(target_shape)
    return m.expand(target_shape)


def calculate_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    empty_value: Optional[float] = float("nan"),
) -> Optional[float]:
    """Mean Squared Error over valid pixels in ``[0, 1]``."""
    p = pred.to(dtype=torch.float64)
    t = target.to(dtype=torch.float64)
    diff_sq = (p - t) ** 2
    if valid_mask is not None:
        mask = _broadcast_valid_mask(valid_mask, diff_sq.shape, diff_sq.device, diff_sq.dtype)
        denom = float(mask.sum().item())
        if denom == 0.0:
            return empty_value
        return float((diff_sq * mask).sum().item() / denom)
    return float(diff_sq.mean().item())


def calculate_mae(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    empty_value: Optional[float] = float("nan"),
) -> Optional[float]:
    """Mean Absolute Error (L1) over valid pixels in ``[0, 1]``."""
    p = pred.to(dtype=torch.float64)
    t = target.to(dtype=torch.float64)
    abs_err = torch.abs(p - t)
    if valid_mask is not None:
        mask = _broadcast_valid_mask(valid_mask, abs_err.shape, abs_err.device, abs_err.dtype)
        denom = float(mask.sum().item())
        if denom == 0.0:
            return empty_value
        return float((abs_err * mask).sum().item() / denom)
    return float(abs_err.mean().item())


def calculate_rmse(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    empty_value: Optional[float] = float("nan"),
) -> Optional[float]:
    """Root Mean Squared Error over valid pixels in ``[0, 1]``."""
    mse = calculate_mse(pred, target, valid_mask=valid_mask, empty_value=empty_value)
    if mse is None or (isinstance(mse, float) and math.isnan(mse)):
        return empty_value
    return float(math.sqrt(max(0.0, mse)))


def calculate_psnr(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    data_range: float = DATA_RANGE,
    max_val: Optional[float] = None,
    empty_value: Optional[float] = float("nan"),
    zero_mse_value: Optional[float] = float("inf"),
) -> Optional[float]:
    """Peak Signal-to-Noise Ratio in dB with explicit ``data_range`` (default 1.0).

    Args:
        data_range: Dynamic range of the normalized reflectance signal (default ``1.0``).
        max_val: Deprecated alias for ``data_range`` (honoured if explicitly supplied).
        empty_value: Returned when ``valid_mask`` selects 0 pixels.
        zero_mse_value: Returned when ``MSE == 0.0`` (default ``inf``; pass a finite cap or
            ``None`` via ``compute_all_metrics_safe`` to avoid non-finite floats).
    """
    eff_range = float(data_range if max_val is None else max_val)
    mse = calculate_mse(pred, target, valid_mask=valid_mask, empty_value=empty_value)
    if mse is None or (isinstance(mse, float) and math.isnan(mse)):
        return empty_value
    if mse == 0.0:
        return zero_mse_value
    return float(10.0 * math.log10((eff_range ** 2) / mse))


def _gaussian_kernel_1d(kernel_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """1D normalized Gaussian kernel for separable SSIM convolution."""
    coords = torch.arange(kernel_size, dtype=torch.float64) - (kernel_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


def _gaussian_kernel_2d(kernel_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """2D separable Gaussian kernel for SSIM."""
    g = _gaussian_kernel_1d(kernel_size, sigma)
    return g.unsqueeze(1) * g.unsqueeze(0)


def _separable_gaussian_conv(
    x: torch.Tensor, k_h: torch.Tensor, k_w: torch.Tensor, pad: int, groups: int
) -> torch.Tensor:
    """Apply exact float64 separable 2D Gaussian filter (5.5x faster than dense 11x11 conv2d)."""
    h = F.conv2d(x, k_h, padding=(pad, 0), groups=groups)
    return F.conv2d(h, k_w, padding=(0, pad), groups=groups)


def calculate_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    data_range: float = DATA_RANGE,
    window_size: int = 11,
    sigma: float = 1.5,
    c1: Optional[float] = None,
    c2: Optional[float] = None,
    empty_value: Optional[float] = float("nan"),
) -> Optional[float]:
    """Structural Similarity Index (SSIM) on valid pixels with explicit ``data_range`` (default 1.0).

    Uses ``c1 = (0.01 * data_range)^2`` and ``c2 = (0.03 * data_range)^2``.
    """
    eff_c1 = ((0.01 * float(data_range)) ** 2) if c1 is None else float(c1)
    eff_c2 = ((0.03 * float(data_range)) ** 2) if c2 is None else float(c2)

    p = pred.to(dtype=torch.float64)
    t = target.to(dtype=torch.float64)
    m = valid_mask

    if p.ndim == 3:
        p = p.unsqueeze(0)
        t = t.unsqueeze(0)
        if m is not None and m.ndim in (2, 3):
            m = m.unsqueeze(0)

    _, c, _, _ = p.shape
    g1d = _gaussian_kernel_1d(window_size, sigma).to(device=p.device, dtype=torch.float64)
    k_h = g1d.view(1, 1, window_size, 1).repeat(c, 1, 1, 1)
    k_w = g1d.view(1, 1, 1, window_size).repeat(c, 1, 1, 1)

    pad = window_size // 2
    mu1 = _separable_gaussian_conv(p, k_h, k_w, pad, c)
    mu2 = _separable_gaussian_conv(t, k_h, k_w, pad, c)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = torch.clamp(_separable_gaussian_conv(p * p, k_h, k_w, pad, c) - mu1_sq, min=0.0)
    sigma2_sq = torch.clamp(_separable_gaussian_conv(t * t, k_h, k_w, pad, c) - mu2_sq, min=0.0)
    sigma12 = _separable_gaussian_conv(p * t, k_h, k_w, pad, c) - mu1_mu2

    denom_map = (mu1_sq + mu2_sq + eff_c1) * (sigma1_sq + sigma2_sq + eff_c2)
    ssim_map = ((2.0 * mu1_mu2 + eff_c1) * (2.0 * sigma12 + eff_c2)) / denom_map

    if m is not None:
        mask = _broadcast_valid_mask(m, ssim_map.shape, ssim_map.device, ssim_map.dtype)
        denom = float(mask.sum().item())
        if denom == 0.0:
            return empty_value
        return float((ssim_map * mask).sum().item() / denom)

    return float(ssim_map.mean().item())


def calculate_sam(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
    empty_value: Optional[float] = float("nan"),
) -> Optional[float]:
    """Spectral Angle Mapper (SAM) in radians over 3 optical bands [Green, Red, NIR].

    SAM(x, y) = arccos( <x, y> / (||x||_2 * ||y||_2) ).

    Zero-vector handling:
    - Pixels where ``||pred||_2 <= eps`` or ``||target||_2 <= eps`` are excluded so they
      never cause division-by-zero or ``NaN``/``inf``.
    - If no valid non-zero spectral vectors remain inside the mask, returns ``empty_value``
      (never raises and never injects invented angles).
    """
    p = pred.to(dtype=torch.float64)
    t = target.to(dtype=torch.float64)
    m = valid_mask

    if p.ndim == 3:
        p = p.unsqueeze(0)
        t = t.unsqueeze(0)
        if m is not None and m.ndim in (2, 3):
            m = m.unsqueeze(0)

    # (B, C, H, W) -> sum/norm along channel dim=1 -> (B, H, W)
    dot_product = (p * t).sum(dim=1)
    norm_p = torch.linalg.vector_norm(p, ord=2, dim=1)
    norm_t = torch.linalg.vector_norm(t, ord=2, dim=1)

    valid_nonzero = (norm_p > eps) & (norm_t > eps)
    safe_denom = torch.where(valid_nonzero, norm_p * norm_t, torch.ones_like(dot_product))
    cos_theta = torch.clamp(dot_product / safe_denom, min=-1.0, max=1.0)
    sam_map = torch.acos(cos_theta)

    combined_mask = valid_nonzero
    if m is not None:
        if m.ndim == 2:
            m_2d = m.unsqueeze(0)
        elif m.ndim == 4:
            m_2d = m[:, 0, :, :]
        elif m.ndim == 3 and m.shape[0] == p.shape[0]:
            m_2d = m
        else:
            m_2d = m[0:1]
        combined_mask = combined_mask & (m_2d.to(device=p.device) > 0.5)

    valid_pixels = int(combined_mask.sum().item())
    if valid_pixels == 0:
        return empty_value

    return float(sam_map[combined_mask].mean().item())


def compute_all_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    cloud_mask: torch.Tensor,
    nodata_mask: Optional[torch.Tensor] = None,
    *,
    data_range: float = DATA_RANGE,
    empty_value: Optional[float] = float("nan"),
    zero_mse_psnr: Optional[float] = float("inf"),
) -> Dict[str, Optional[float]]:
    """Compute PSNR, SSIM, MAE, RMSE, SAM (3-band), and MSE on full image and cloud region.

    Args:
        pred: ``(C, H, W)`` or ``(B, C, H, W)`` tensor in ``[0, 1]`` (3 bands: Green, Red, NIR).
        target: matching tensor in ``[0, 1]``.
        cloud_mask: binary cloud mask (1 = cloud, 0 = clear) from the cloudy optical image.
        nodata_mask: optional binary valid-data mask (1 = valid, 0 = nodata).
        data_range: explicit signal range for PSNR/SSIM (default ``1.0``).
        empty_value: value returned when a masked region has 0 valid pixels (default ``nan``;
            set ``empty_value=None`` to avoid non-finite floats).
        zero_mse_psnr: value returned for PSNR when ``MSE == 0`` (default ``inf``;
            set ``zero_mse_psnr=None`` or a finite cap to avoid non-finite floats).
    """
    pred = pred.detach().cpu()
    target = target.detach().cpu()
    cloud_mask = cloud_mask.detach().cpu()

    if nodata_mask is not None:
        valid_full = (nodata_mask.detach().cpu() > 0.5).float()
    else:
        valid_full = torch.ones_like(cloud_mask, dtype=torch.float32)

    valid_cloud = ((cloud_mask > 0.5) & (valid_full > 0.5)).float()

    return {
        "psnr_full": calculate_psnr(
            pred, target, valid_full, data_range=data_range, empty_value=empty_value, zero_mse_value=zero_mse_psnr
        ),
        "ssim_full": calculate_ssim(
            pred, target, valid_full, data_range=data_range, empty_value=empty_value
        ),
        "mae_full": calculate_mae(pred, target, valid_full, empty_value=empty_value),
        "rmse_full": calculate_rmse(pred, target, valid_full, empty_value=empty_value),
        "sam_full": calculate_sam(pred, target, valid_full, empty_value=empty_value),
        "mse_full": calculate_mse(pred, target, valid_full, empty_value=empty_value),
        "psnr_cloud": calculate_psnr(
            pred, target, valid_cloud, data_range=data_range, empty_value=empty_value, zero_mse_value=zero_mse_psnr
        ),
        "ssim_cloud": calculate_ssim(
            pred, target, valid_cloud, data_range=data_range, empty_value=empty_value
        ),
        "mae_cloud": calculate_mae(pred, target, valid_cloud, empty_value=empty_value),
        "rmse_cloud": calculate_rmse(pred, target, valid_cloud, empty_value=empty_value),
        "sam_cloud": calculate_sam(pred, target, valid_cloud, empty_value=empty_value),
        "mse_cloud": calculate_mse(pred, target, valid_cloud, empty_value=empty_value),
    }


def compute_all_metrics_safe(
    pred: torch.Tensor,
    target: torch.Tensor,
    cloud_mask: torch.Tensor,
    nodata_mask: Optional[torch.Tensor] = None,
    *,
    data_range: float = DATA_RANGE,
    zero_mse_psnr: Optional[float] = None,
) -> Dict[str, Optional[float]]:
    """Compute all full & cloud metrics returning ``None`` (never ``NaN``/``inf``) on empty/degenerate masks."""
    return compute_all_metrics(
        pred,
        target,
        cloud_mask,
        nodata_mask=nodata_mask,
        data_range=data_range,
        empty_value=None,
        zero_mse_psnr=zero_mse_psnr,
    )


def bootstrap_ci(
    values: Sequence[Optional[float]],
    *,
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
    n_workers: int = 1,
) -> Dict[str, Optional[float]]:
    """Compute mean, std, and percentile bootstrap CI over finite tile values.

    When ``n_workers > 1``, distributes bootstrap resample chunks across worker
    processes via ``multiprocessing`` (``cthru.utils.stats.bootstrap_ci_mean``).

    NOTE: When all tiles in a split originate from a single geographic scene
    (e.g., val Scene 108 or test Scene 112), tiles are spatially correlated;
    tile-level bootstrap CIs capture within-scene variability only and
    understate true cross-scene uncertainty.
    """
    clean = np.array(
        [float(v) for v in values if v is not None and math.isfinite(float(v))],
        dtype=np.float64,
    )
    n = int(clean.size)
    if n == 0:
        return {"mean": None, "std": None, "ci_low": None, "ci_high": None, "n_valid": 0}

    mean_val = float(np.mean(clean))
    std_val = float(np.std(clean, ddof=1)) if n > 1 else 0.0
    if n == 1:
        return {"mean": mean_val, "std": 0.0, "ci_low": mean_val, "ci_high": mean_val, "n_valid": 1}

    if int(n_workers) > 1 and n_resamples >= 500:
        from cthru.utils.stats import bootstrap_ci_mean

        res = bootstrap_ci_mean(
            clean,
            n_resamples=n_resamples,
            seed=seed,
            alpha=1.0 - ci,
            n_workers=int(n_workers),
        )
        return {
            "mean": res["mean"],
            "std": res["std"],
            "ci_low": res["ci95_low"],
            "ci_high": res["ci95_high"],
            "n_valid": int(res["n_valid"]),
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = clean[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    ci_low = float(np.quantile(boot_means, alpha))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha))
    return {
        "mean": mean_val,
        "std": std_val,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_valid": n,
    }


CLOUD_COVERAGE_BINS: tuple[str, str, str] = ("10-30", "30-60", "60-95")


def assign_cloud_bin(cloud_pct: float) -> str:
    """Assign cloud coverage percentage to standard Phase 4 evaluation bins.

    Bins:
      - ``"10-30"``: ``10.0 <= cloud_pct < 30.0``
      - ``"30-60"``: ``30.0 <= cloud_pct < 60.0``
      - ``"60-95"``: ``60.0 <= cloud_pct <= 95.0``
      - ``"<10"`` / ``">95"`` for out-of-filter edge tiles.
    """
    pct = float(cloud_pct)
    if pct < 10.0:
        return "<10"
    if pct < 30.0:
        return "10-30"
    if pct < 60.0:
        return "30-60"
    if pct <= 95.0:
        return "60-95"
    return ">95"


def compute_skill_score_bootstrap(
    mse_model: Sequence[Optional[float]],
    mse_ref: Sequence[Optional[float]],
    *,
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, Optional[float]]:
    """Compute MSE skill score ``1 - mean(MSE_model) / mean(MSE_ref)`` with paired bootstrap CI.

    When ``mse_model == mse_ref`` tile-for-tile (e.g., train-mean baseline against itself),
    skill is identically ``0.0`` with CI ``[0.0, 0.0]``.
    """
    pairs = [
        (float(m), float(r))
        for m, r in zip(mse_model, mse_ref)
        if m is not None and r is not None and math.isfinite(float(m)) and math.isfinite(float(r))
    ]
    n = len(pairs)
    if n == 0:
        return {"skill": None, "ci_low": None, "ci_high": None, "n_valid": 0}

    m_arr = np.array([p[0] for p in pairs], dtype=np.float64)
    r_arr = np.array([p[1] for p in pairs], dtype=np.float64)
    ref_mean = float(np.mean(r_arr))
    if ref_mean <= 0.0:
        return {"skill": None, "ci_low": None, "ci_high": None, "n_valid": n}

    skill_val = float(1.0 - float(np.mean(m_arr)) / ref_mean)
    if n == 1:
        return {"skill": skill_val, "ci_low": skill_val, "ci_high": skill_val, "n_valid": 1}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_m = m_arr[idx].mean(axis=1)
    boot_r = r_arr[idx].mean(axis=1)
    valid_boot = boot_r > 0.0
    if not np.any(valid_boot):
        return {"skill": skill_val, "ci_low": None, "ci_high": None, "n_valid": n}
    boot_skills = 1.0 - (boot_m[valid_boot] / boot_r[valid_boot])
    alpha = (1.0 - ci) / 2.0
    return {
        "skill": skill_val,
        "ci_low": float(np.quantile(boot_skills, alpha)),
        "ci_high": float(np.quantile(boot_skills, 1.0 - alpha)),
        "n_valid": n,
    }


def paired_diff_bootstrap_ci(
    vals_a: Sequence[Optional[float]],
    vals_b: Sequence[Optional[float]],
    *,
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
    n_workers: int = 1,
) -> Dict[str, Optional[float]]:
    """Compute paired mean difference ``mean(a - b)`` with bootstrap 95% CI on matched tiles."""
    diffs = [
        float(a) - float(b)
        for a, b in zip(vals_a, vals_b)
        if a is not None and b is not None and math.isfinite(float(a)) and math.isfinite(float(b))
    ]
    return bootstrap_ci(diffs, n_resamples=n_resamples, ci=ci, seed=seed, n_workers=n_workers)


PAPER_CLOUD_BINS: tuple[str, str, str] = ("<20", "20-50", ">50")


def assign_paper_cloud_bin(cloud_pct: float) -> str:
    """Assign cloud coverage percentage to paper reporting bins: low (<20%), medium (20-50%), high (>50%)."""
    pct = float(cloud_pct)
    if pct < 20.0:
        return "<20"
    if pct <= 50.0:
        return "20-50"
    return ">50"


def compute_ergas(
    pred: np.ndarray,
    target: np.ndarray,
    mask: Optional[np.ndarray] = None,
    *,
    ratio: float = 1.0,
    eps: float = 1e-6,
) -> Optional[float]:
    """Compute ERGAS across bands (C, H, W) over optional boolean/float mask.

    ERGAS = 100 * ratio * sqrt(mean_b(MSE_b / max(mean(target_b), eps)^2)).
    Uses ratio=1.0 for same-resolution cloud-removal reconstruction.
    """
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask)
        if m.ndim == 3:
            m = m[0]
        sel = m > 0.5
    else:
        sel = np.ones(p.shape[1:], dtype=bool)
    if not np.any(sel):
        return None

    rel_terms = []
    for c in range(p.shape[0]):
        pv = p[c][sel]
        tv = t[c][sel]
        finite = np.isfinite(pv) & np.isfinite(tv)
        if not np.any(finite):
            return None
        mse_c = float(np.mean((pv[finite] - tv[finite]) ** 2))
        mu_c = float(np.mean(tv[finite]))
        denom = max(abs(mu_c), eps)
        rel_terms.append(mse_c / (denom * denom))
    return float(100.0 * float(ratio) * math.sqrt(float(np.mean(rel_terms))))


def compute_per_band_mae(
    pred: np.ndarray,
    target: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Compute per-band MAE for [B3_Green, B4_Red, B8_NIR] over optional mask."""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask)
        if m.ndim == 3:
            m = m[0]
        sel = m > 0.5
    else:
        sel = np.ones(p.shape[1:], dtype=bool)
    if not np.any(sel):
        return (None, None, None)

    out: List[Optional[float]] = []
    for c in range(min(3, p.shape[0])):
        pv = p[c][sel]
        tv = t[c][sel]
        finite = np.isfinite(pv) & np.isfinite(tv)
        out.append(float(np.mean(np.abs(pv[finite] - tv[finite]))) if np.any(finite) else None)
    while len(out) < 3:
        out.append(None)
    return (out[0], out[1], out[2])


def compute_ndvi_error(
    pred: np.ndarray,
    target: np.ndarray,
    mask: Optional[np.ndarray] = None,
    *,
    eps: float = 1e-6,
) -> Optional[float]:
    """Compute MAE of NDVI = (NIR - Red) / (NIR + Red + eps) over optional mask.

    Expects band order [B3_Green (0), B4_Red (1), B8_NIR (2)].
    """
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.shape[0] < 3 or t.shape[0] < 3:
        return None
    if mask is not None:
        m = np.asarray(mask)
        if m.ndim == 3:
            m = m[0]
        sel = m > 0.5
    else:
        sel = np.ones(p.shape[1:], dtype=bool)
    if not np.any(sel):
        return None

    ndvi_p = (p[2][sel] - p[1][sel]) / (p[2][sel] + p[1][sel] + eps)
    ndvi_t = (t[2][sel] - t[1][sel]) / (t[2][sel] + t[1][sel] + eps)
    ndvi_p = np.clip(ndvi_p, -1.0, 1.0)
    ndvi_t = np.clip(ndvi_t, -1.0, 1.0)
    finite = np.isfinite(ndvi_p) & np.isfinite(ndvi_t)
    if not np.any(finite):
        return None
    return float(np.mean(np.abs(ndvi_p[finite] - ndvi_t[finite])))


def compute_hallucination_rate(
    pred: np.ndarray,
    target: np.ndarray,
    cloud_mask: np.ndarray,
    tau: float,
    valid_mask: Optional[np.ndarray] = None,
) -> Optional[float]:
    """Fraction of valid cloud-mask pixels whose mean absolute error across bands exceeds tau."""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    m = np.asarray(cloud_mask)
    if m.ndim == 3:
        m = m[0]
    sel = m > 0.5
    if valid_mask is not None:
        vm = np.asarray(valid_mask)
        if vm.ndim == 3:
            vm = vm[0]
        sel = sel & (vm > 0.5)
    if not np.any(sel):
        return None
    pixel_mae = np.mean(np.abs(p - t), axis=0)
    vals = pixel_mae[sel]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None
    return float(np.mean(vals > float(tau)))
