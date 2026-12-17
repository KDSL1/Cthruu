"""Statistical utilities: parallelised bootstrap 95% CIs and paired significance tests.

Guarantees:
- Deterministic per-chunk RNG seeding via numpy.random.SeedSequence so serial and
  multiprocessing bootstrap results are reproducible.
- Supports both Wilcoxon signed-rank test and paired tile-level bootstrap.
- Never invents values when input arrays are empty or degenerate (returns NaN).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import sys
from typing import Any, Dict, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon


def _bootstrap_chunk_means(args: Tuple[np.ndarray, int, int]) -> np.ndarray:
    arr, n_chunk, seed_int = args
    rng = np.random.default_rng(seed_int)
    n = arr.shape[0]
    idx = rng.integers(0, n, size=(n_chunk, n))
    return np.mean(arr[idx], axis=1)


def bootstrap_ci_mean(
    values: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
    n_workers: int = 1,
) -> Dict[str, float]:
    """Compute sample mean, std, and percentile bootstrap (1 - alpha) CI over tiles.

    When n_workers > 1 and n_resamples >= 500, distributes resample chunks across
    worker processes via ProcessPoolExecutor with deterministic SeedSequence seeds.
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "n_valid": 0,
        }
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n == 1:
        return {
            "mean": mean_val,
            "std": 0.0,
            "ci95_low": mean_val,
            "ci95_high": mean_val,
            "n_valid": 1,
        }

    workers = max(1, int(n_workers))
    if workers == 1 or n_resamples < 500:
        rng = np.random.default_rng(int(seed))
        idx = rng.integers(0, n, size=(int(n_resamples), n))
        boot_means = np.mean(arr[idx], axis=1)
    else:
        n_chunks = min(workers, max(2, int(n_resamples) // 250))
        base = int(n_resamples) // n_chunks
        rem = int(n_resamples) % n_chunks
        chunk_sizes = [base + (1 if i < rem else 0) for i in range(n_chunks)]
        ss = np.random.SeedSequence(int(seed))
        child_seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(n_chunks)]
        tasks = [(arr, sz, sd) for sz, sd in zip(chunk_sizes, child_seeds)]
        if sys.platform == "win32":
            # NumPy array indexing releases the GIL; avoids Windows spawn DLL/pagefile overhead on repeated calls
            with ThreadPoolExecutor(max_workers=workers) as ex:
                parts = list(ex.map(_bootstrap_chunk_means, tasks))
        else:
            try:
                with ProcessPoolExecutor(max_workers=workers) as ex:
                    parts = list(ex.map(_bootstrap_chunk_means, tasks))
            except Exception:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    parts = list(ex.map(_bootstrap_chunk_means, tasks))
        boot_means = np.concatenate(parts, axis=0)

    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "mean": mean_val,
        "std": std_val,
        "ci95_low": lo,
        "ci95_high": hi,
        "n_valid": n,
    }


def paired_significance_tests(
    values_a: Sequence[float] | np.ndarray,
    values_b: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    n_workers: int = 1,
) -> Dict[str, Any]:
    """Run paired Wilcoxon signed-rank test and paired bootstrap on (values_a - values_b)."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired arrays must have identical shape, got {a.shape} vs {b.shape}")
    valid = np.isfinite(a) & np.isfinite(b)
    diff = a[valid] - b[valid]
    n = int(diff.size)
    if n == 0:
        return {
            "n_pairs": 0,
            "mean_diff": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "bootstrap_p_value": float("nan"),
            "wilcoxon_stat": float("nan"),
            "wilcoxon_p_value": float("nan"),
        }

    ci = bootstrap_ci_mean(diff, n_resamples=n_resamples, seed=seed, n_workers=n_workers)

    # Two-sided paired bootstrap p-value (shifted null H0: mean(diff) == 0)
    rng = np.random.default_rng(int(seed) + 1)
    centered = diff - np.mean(diff)
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    null_means = np.mean(centered[idx], axis=1)
    obs = abs(float(np.mean(diff)))
    boot_p = float((np.sum(np.abs(null_means) >= obs) + 1.0) / (int(n_resamples) + 1.0))

    # Wilcoxon signed-rank test (requires at least one non-zero difference)
    nonzero = diff[np.abs(diff) > 1e-12]
    if nonzero.size >= 1:
        try:
            w_stat, w_p = wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided")
            w_stat_f, w_p_f = float(w_stat), float(w_p)
        except Exception:
            w_stat_f, w_p_f = float("nan"), float("nan")
    else:
        w_stat_f, w_p_f = 0.0, 1.0

    return {
        "n_pairs": n,
        "mean_diff": ci["mean"],
        "ci95_low": ci["ci95_low"],
        "ci95_high": ci["ci95_high"],
        "bootstrap_p_value": boot_p,
        "wilcoxon_stat": w_stat_f,
        "wilcoxon_p_value": w_p_f,
    }
