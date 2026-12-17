"""SAR-conditioned denoising diffusion model and DDIM sampler for C-THRU.

Architecture & conventions:
  - Denoiser: compact multi-scale U-Net with sinusoidal timestep embeddings and
    FiLM modulation, reusing ``_DoubleConv`` from ``cthru.models.unet``.
  - Conditioning tensor ``cond`` follows the C-THRU pipeline channel order in [0, 1]:
      * ``use_sar=True``  : [B3_Green, B4_Red, B8_NIR, CloudMask, SAR_VV, SAR_VH] (6 ch)
      * ``use_sar=False`` : [B3_Green, B4_Red, B8_NIR, CloudMask] (4 ch; 6-ch inputs
        are automatically sliced to the first 4 optical+mask channels)
  - Denoiser input: concatenation ``[x_t (3 ch), cond (6 or 4 ch)]`` -> 9 or 7 channels.
  - Denoiser output: predicted Gaussian noise ``eps`` (3 ch, unbounded).
  - Target scaling: external targets and sampled outputs remain strictly in the
    existing pipeline's ``[0, 1]`` reflectance range; forward/reverse diffusion
    internally maps ``[0, 1] <-> [-1, 1]`` so ``x_0`` is zero-centered for
    standard Gaussian noise ``N(0, I)``.
  - Noise schedule: cosine (Nichol & Dhariwal 2021, default) or linear (Ho et al.
    2020), ``T = 1000`` training timesteps.
  - Sampler: batched DDIM (Song et al. 2020) with configurable ``num_steps``
    (default 50) and ``eta`` (default 0.0), deterministic under a fixed ``seed``
    on both CPU and CUDA.
"""

from __future__ import annotations

import math
from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cthru.models.unet import _DoubleConv

ScheduleType = Literal["cosine", "linear"]


def count_parameters(model: nn.Module, *, trainable_only: bool = False) -> int:
    """Measure exact parameter count directly from a PyTorch module (never hardcoded)."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def make_beta_schedule(
    timesteps: int = 1000,
    schedule: ScheduleType = "cosine",
    *,
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
    cosine_s: float = 0.008,
) -> torch.Tensor:
    """Build 1-D float32 beta schedule of length ``timesteps``."""
    t_steps = int(timesteps)
    if t_steps < 2:
        raise ValueError(f"timesteps must be >= 2, got {timesteps}")

    if schedule == "linear":
        return torch.linspace(float(beta_start), float(beta_end), t_steps, dtype=torch.float32)

    if schedule == "cosine":
        steps = t_steps + 1
        x = torch.linspace(0, t_steps, steps, dtype=torch.float64)
        alphas_cumprod = torch.cos(((x / t_steps) + cosine_s) / (1.0 + cosine_s) * (math.pi * 0.5)) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return betas.clamp(1e-4, 0.999).to(torch.float32)

    raise ValueError(f"Unknown noise schedule {schedule!r}; expected 'cosine' or 'linear'.")


class SinusoidalTimestepEmbedding(nn.Module):
    """Sinusoidal diffusion timestep embedding followed by a 2-layer SiLU MLP."""

    def __init__(self, embed_dim: int, max_period: int = 10000):
        super().__init__()
        if embed_dim < 4 or embed_dim % 2 != 0:
            raise ValueError(f"embed_dim must be an even integer >= 4, got {embed_dim}")
        self.embed_dim = int(embed_dim)
        self.max_period = int(max_period)
        self.mlp = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.SiLU(),
            nn.Linear(self.embed_dim, self.embed_dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.embed_dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=timesteps.device, dtype=torch.float32)
            / max(1, half)
        )
        args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb)


class _TimeConditionedDoubleConv(nn.Module):
    """Wraps ``cthru.models.unet._DoubleConv`` with FiLM timestep conditioning."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.0):
        super().__init__()
        self.conv = _DoubleConv(in_ch, out_ch, dropout=dropout)
        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_ch * 2),
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        scale, shift = self.time_proj(t_emb).chunk(2, dim=1)
        return h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]


class SARConditionedDiffusionUNet(nn.Module):
    """Compact timestep-conditioned U-Net denoiser predicting Gaussian noise ``eps``.

    Reuses ``_DoubleConv`` blocks from ``cthru.models.unet`` and defaults to
    ``base_channels=48, depth=4`` (~12M parameters, well below 30M) to avoid
    overfitting on the 819-tile training split.
    """

    def __init__(
        self,
        *,
        out_channels: int = 3,
        use_sar: bool = True,
        base_channels: int = 48,
        depth: int = 4,
        time_emb_dim: int = 192,
        dropout: float = 0.1,
    ):
        super().__init__()
        if depth < 2 or depth > 5:
            raise ValueError(f"depth must be in [2, 5], got {depth}")

        self.out_channels = int(out_channels)
        self.use_sar = bool(use_sar)
        self.cond_channels = 6 if self.use_sar else 4
        self.in_channels = self.out_channels + self.cond_channels
        self.base_channels = int(base_channels)
        self.depth = int(depth)
        self.time_emb_dim = int(time_emb_dim)
        self.dropout = float(dropout)

        self.time_embed = SinusoidalTimestepEmbedding(self.time_emb_dim)

        ch_list = [self.base_channels * (2 ** min(i, 3)) for i in range(self.depth)]
        bottleneck_ch = self.base_channels * (2 ** min(self.depth, 3))

        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        prev_ch = self.in_channels
        for ch in ch_list:
            self.encoders.append(_TimeConditionedDoubleConv(prev_ch, ch, self.time_emb_dim, dropout=0.0))
            self.pools.append(nn.MaxPool2d(kernel_size=2, stride=2))
            prev_ch = ch

        self.bottleneck = _TimeConditionedDoubleConv(prev_ch, bottleneck_ch, self.time_emb_dim, dropout=self.dropout)

        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        dec_in_ch = bottleneck_ch
        for idx, skip_ch in enumerate(reversed(ch_list)):
            self.upconvs.append(nn.ConvTranspose2d(dec_in_ch, skip_ch, kernel_size=2, stride=2))
            stage_drop = self.dropout if idx < 2 else 0.0
            self.decoders.append(
                _TimeConditionedDoubleConv(skip_ch * 2, skip_ch, self.time_emb_dim, dropout=stage_drop)
            )
            dec_in_ch = skip_ch

        # Linear noise prediction head (unbounded Gaussian eps)
        self.head = nn.Conv2d(ch_list[0], self.out_channels, kernel_size=1)

    def _prepare_cond(self, cond: torch.Tensor) -> torch.Tensor:
        if cond.ndim != 4:
            raise ValueError(f"cond must be 4D (B, C, H, W), got shape {tuple(cond.shape)}")
        if self.use_sar:
            if cond.shape[1] != 6:
                raise ValueError(
                    f"use_sar=True requires 6 conditioning channels [cloudy(3), mask(1), VV(1), VH(1)], "
                    f"got {cond.shape[1]}"
                )
            return cond
        if cond.shape[1] == 4:
            return cond
        if cond.shape[1] == 6:
            return cond[:, :4]
        raise ValueError(
            f"use_sar=False requires 4 (or 6, sliced to 4) conditioning channels, got {cond.shape[1]}"
        )

    def parameter_count(self, *, trainable_only: bool = False) -> int:
        return count_parameters(self, trainable_only=trainable_only)

    def forward(self, x_t: torch.Tensor, timesteps: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if x_t.ndim != 4 or x_t.shape[1] != self.out_channels:
            raise ValueError(
                f"x_t must have shape (B, {self.out_channels}, H, W), got {tuple(x_t.shape)}"
            )
        cond_eff = self._prepare_cond(cond)
        if cond_eff.shape[0] != x_t.shape[0] or cond_eff.shape[2:] != x_t.shape[2:]:
            raise ValueError(
                f"x_t shape {tuple(x_t.shape)} incompatible with cond shape {tuple(cond_eff.shape)}"
            )

        t_emb = self.time_embed(timesteps.to(device=x_t.device))
        h = torch.cat([x_t, cond_eff], dim=1)

        skips = []
        for enc, pool in zip(self.encoders, self.pools):
            h = enc(h, t_emb)
            skips.append(h)
            h = pool(h)

        h = self.bottleneck(h, t_emb)

        for up, dec, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            h = up(h)
            h = dec(torch.cat([h, skip], dim=1), t_emb)

        return self.head(h)


def summarize_diffusion_samples(samples: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Compute sample mean, per-band std, and band-averaged per-pixel std across draws.

    Args:
        samples: Tensor of shape ``(N, C, H, W)`` or ``(N, B, C, H, W)`` in ``[0, 1]``.

    Returns:
        Dict with keys:
          - ``mean``: ``(C, H, W)`` or ``(B, C, H, W)``
          - ``per_band_std``: ``(C, H, W)`` or ``(B, C, H, W)`` (unbiased when ``N > 1``, else zeros)
          - ``std``: per-pixel std averaged over bands ``(H, W)`` or ``(B, H, W)``
    """
    if samples.ndim not in (4, 5):
        raise ValueError(
            f"samples must be 4D (N, C, H, W) or 5D (N, B, C, H, W), got shape {tuple(samples.shape)}"
        )
    n_samples = samples.shape[0]
    mean = samples.mean(dim=0)
    if n_samples > 1:
        per_band_std = samples.std(dim=0, unbiased=True)
    else:
        per_band_std = torch.zeros_like(mean)
    # Optical band axis is always -3 (either (C, H, W) or (B, C, H, W))
    per_pixel_std = per_band_std.mean(dim=-3)
    return {
        "mean": mean,
        "per_band_std": per_band_std,
        "std": per_pixel_std,
    }


class SARConditionedDiffusion(nn.Module):
    """DDPM forward process, cloud-weighted eps-MSE loss, and batched DDIM sampler."""

    def __init__(
        self,
        denoiser: Optional[SARConditionedDiffusionUNet] = None,
        *,
        timesteps: int = 1000,
        schedule: ScheduleType = "cosine",
        use_sar: bool = True,
        base_channels: int = 48,
        depth: int = 4,
        time_emb_dim: int = 192,
        dropout: float = 0.1,
        default_ddim_steps: int = 50,
        default_eta: float = 0.0,
        cloud_loss_weight: float = 5.0,
        clear_loss_weight: float = 1.0,
    ):
        super().__init__()
        self.denoiser = (
            denoiser
            if denoiser is not None
            else SARConditionedDiffusionUNet(
                out_channels=3,
                use_sar=use_sar,
                base_channels=base_channels,
                depth=depth,
                time_emb_dim=time_emb_dim,
                dropout=dropout,
            )
        )
        self.timesteps = int(timesteps)
        self.schedule: ScheduleType = schedule
        self.use_sar = bool(self.denoiser.use_sar)
        self.default_ddim_steps = int(default_ddim_steps)
        self.default_eta = float(default_eta)
        self.cloud_loss_weight = float(cloud_loss_weight)
        self.clear_loss_weight = float(clear_loss_weight)

        betas = make_beta_schedule(self.timesteps, schedule=schedule)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

    def parameter_count(self, *, trainable_only: bool = False) -> int:
        return count_parameters(self.denoiser, trainable_only=trainable_only)

    @staticmethod
    def _to_diffusion_range(x_01: torch.Tensor) -> torch.Tensor:
        """Map pipeline optical reflectance [0, 1] -> [-1, 1]."""
        return x_01.clamp(0.0, 1.0) * 2.0 - 1.0

    @staticmethod
    def _from_diffusion_range(x_m11: torch.Tensor) -> torch.Tensor:
        """Map diffusion latent [-1, 1] -> pipeline optical reflectance [0, 1]."""
        return (x_m11.clamp(-1.0, 1.0) + 1.0) * 0.5

    @staticmethod
    def _extract(buf: torch.Tensor, timesteps: torch.Tensor, x_shape: Tuple[int, ...]) -> torch.Tensor:
        out = buf.gather(0, timesteps)
        return out.reshape(timesteps.shape[0], *((1,) * (len(x_shape) - 1)))

    def q_sample(
        self,
        x_start_m11: torch.Tensor,
        timesteps: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward diffusion q(x_t | x_0) = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps."""
        eps = torch.randn_like(x_start_m11) if noise is None else noise
        s1 = self._extract(self.sqrt_alphas_cumprod, timesteps, x_start_m11.shape)
        s2 = self._extract(self.sqrt_one_minus_alphas_cumprod, timesteps, x_start_m11.shape)
        return s1 * x_start_m11 + s2 * eps

    def training_loss(
        self,
        target: torch.Tensor,
        cond: torch.Tensor,
        *,
        cloud_mask: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        cloud_weight: Optional[float] = None,
        clear_weight: Optional[float] = None,
    ) -> torch.Tensor:
        """Cloud-weighted eps-prediction MSE loss on pipeline-range [0, 1] targets.

        Args:
            target: Clean optical target ``(B, 3, H, W)`` in ``[0, 1]``.
            cond: Conditioning tensor ``(B, 6, H, W)`` (or ``(B, 4, H, W)`` when
                ``use_sar=False``) in ``[0, 1]`` where channel 3 is ``CloudMask``.
            cloud_mask: Optional explicit mask ``(B, 1, H, W)`` or ``(B, H, W)``;
                defaults to ``cond[:, 3:4]``.
            timesteps: Optional integer timesteps ``(B,)`` in ``[0, T-1]``;
                sampled uniformly if omitted.
            noise: Optional Gaussian noise ``(B, 3, H, W)``; sampled from ``N(0, I)`` if omitted.
            cloud_weight: Weight applied to cloud pixels (``mask > 0.5``);
                defaults to ``self.cloud_loss_weight``.
            clear_weight: Weight applied to clear pixels (``mask <= 0.5``);
                defaults to ``self.clear_loss_weight``.
        """
        if target.ndim != 4 or target.shape[1] != self.denoiser.out_channels:
            raise ValueError(
                f"target must have shape (B, {self.denoiser.out_channels}, H, W), got {tuple(target.shape)}"
            )
        bsz = target.shape[0]
        dev = target.device

        if timesteps is None:
            t = torch.randint(0, self.timesteps, (bsz,), device=dev, dtype=torch.long)
        else:
            t = timesteps.to(device=dev, dtype=torch.long)

        x_0 = self._to_diffusion_range(target)
        eps = torch.randn_like(x_0) if noise is None else noise.to(device=dev, dtype=x_0.dtype)
        x_t = self.q_sample(x_0, t, noise=eps)
        eps_pred = self.denoiser(x_t, t, cond)

        sq_err = (eps_pred - eps).pow(2)  # (B, 3, H, W)

        w_cloud = float(self.cloud_loss_weight if cloud_weight is None else cloud_weight)
        w_clear = float(self.clear_loss_weight if clear_weight is None else clear_weight)
        if w_cloud < 0.0 or w_clear < 0.0 or (w_cloud == 0.0 and w_clear == 0.0):
            raise ValueError(f"Invalid weights: cloud_weight={w_cloud}, clear_weight={w_clear}")

        if cloud_mask is None:
            mask = cond[:, 3:4].to(device=dev, dtype=sq_err.dtype)
        else:
            mask = cloud_mask.to(device=dev, dtype=sq_err.dtype)
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)

        is_cloud = (mask > 0.5).to(dtype=sq_err.dtype)
        weights = w_clear + (w_cloud - w_clear) * is_cloud  # (B, 1, H, W)

        weighted_sq_err = sq_err * weights
        denom = (weights.sum() * sq_err.shape[1]).clamp_min(1e-8)
        return weighted_sq_err.sum() / denom

    def build_ddim_timesteps(self, num_steps: int) -> torch.Tensor:
        """Build strictly descending DDIM timestep schedule from T-1 down to 0."""
        steps = int(num_steps)
        if steps < 1 or steps > self.timesteps:
            raise ValueError(f"num_steps must be in [1, {self.timesteps}], got {num_steps}")
        if steps == 1:
            return torch.tensor([self.timesteps - 1], dtype=torch.long)
        raw = torch.linspace(self.timesteps - 1, 0, steps, dtype=torch.float64).round().to(torch.long)
        # Ensure unique strictly descending integer steps
        unique_desc = torch.unique_consecutive(raw)
        return unique_desc

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        n_samples: int = 1,
        seed: Optional[int] = None,
        *,
        num_steps: Optional[int] = None,
        eta: Optional[float] = None,
        sample_batch_size: Optional[int] = None,
    ) -> torch.Tensor:
        """Generate ``n_samples`` conditional optical predictions via batched DDIM sampling.

        Args:
            cond: Conditioning tensor of shape ``(C_cond, H, W)`` or ``(B, C_cond, H, W)``
                in ``[0, 1]``.
            n_samples: Number of independent stochastic draws per input tile.
            seed: Optional RNG seed (uses an isolated ``torch.Generator`` on the active
                device so fixed seeds yield identical samples on CPU and CUDA).
            num_steps: Number of DDIM reverse steps (defaults to ``self.default_ddim_steps`` = 50).
            eta: DDIM stochasticity parameter (0.0 = deterministic ODE from ``x_T``,
                1.0 = DDPM-like variance; defaults to ``self.default_eta``).
            sample_batch_size: Optional max number of trajectories processed in parallel
                (defaults to all ``n_samples * B`` trajectories in one batch).

        Returns:
            Tensor in ``[0, 1]`` of shape:
              - ``(n_samples, 3, H, W)`` if ``cond`` was 3D ``(C_cond, H, W)``
              - ``(n_samples, B, 3, H, W)`` if ``cond`` was 4D ``(B, C_cond, H, W)``
        """
        n_draws = int(n_samples)
        if n_draws < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")

        squeezed_batch = cond.ndim == 3
        if squeezed_batch:
            cond_4d = cond.unsqueeze(0)
        elif cond.ndim == 4:
            cond_4d = cond
        else:
            raise ValueError(f"cond must be 3D or 4D, got shape {tuple(cond.shape)}")

        dev = next(self.denoiser.parameters()).device
        dtype = next(self.denoiser.parameters()).dtype
        cond_4d = cond_4d.to(device=dev, dtype=dtype)
        # Validate channel count up front
        cond_eff = self.denoiser._prepare_cond(cond_4d)
        bsz, _, h, w = cond_eff.shape

        steps_eff = self.default_ddim_steps if num_steps is None else int(num_steps)
        eta_eff = self.default_eta if eta is None else float(eta)
        if eta_eff < 0.0:
            raise ValueError(f"eta must be >= 0, got {eta_eff}")

        step_seq = self.build_ddim_timesteps(steps_eff).to(device=dev)

        gen: Optional[torch.Generator] = None
        if seed is not None:
            gen = torch.Generator(device=dev)
            gen.manual_seed(int(seed))

        # Tile conditioning across all (n_draws, B) trajectories -> (n_draws * B, C_cond, H, W)
        total_traj = n_draws * bsz
        cond_all = cond_eff.unsqueeze(0).expand(n_draws, bsz, -1, -1, -1).reshape(total_traj, -1, h, w)

        # Draw initial Gaussian noise x_T ~ N(0, I) deterministically in one call
        x_init_all = torch.randn(
            (total_traj, self.denoiser.out_channels, h, w),
            generator=gen,
            device=dev,
            dtype=dtype,
        )

        # Pre-draw step noise when eta > 0 so chunking by sample_batch_size stays bit-identical
        step_noises = None
        if eta_eff > 0.0 and len(step_seq) > 1:
            step_noises = [
                torch.randn(
                    (total_traj, self.denoiser.out_channels, h, w),
                    generator=gen,
                    device=dev,
                    dtype=dtype,
                )
                for _ in range(len(step_seq) - 1)
            ]

        chunk_sz = (
            total_traj
            if (sample_batch_size is None or int(sample_batch_size) <= 0)
            else min(total_traj, int(sample_batch_size))
        )

        was_training = self.denoiser.training
        self.denoiser.eval()
        out_chunks = []
        try:
            for start in range(0, total_traj, chunk_sz):
                end = min(start + chunk_sz, total_traj)
                x_t = x_init_all[start:end]
                c_chunk = cond_all[start:end]
                cur_n = end - start

                for i in range(len(step_seq)):
                    t_val = int(step_seq[i].item())
                    t_batch = torch.full((cur_n,), t_val, device=dev, dtype=torch.long)
                    eps_pred = self.denoiser(x_t, t_batch, c_chunk)

                    alpha_bar_t = self.alphas_cumprod[t_val].to(device=dev, dtype=dtype)
                    sqrt_ab_t = torch.sqrt(alpha_bar_t)
                    sqrt_one_minus_ab_t = torch.sqrt((1.0 - alpha_bar_t).clamp_min(1e-12))

                    x0_pred = ((x_t - sqrt_one_minus_ab_t * eps_pred) / sqrt_ab_t.clamp_min(1e-12)).clamp(-1.0, 1.0)

                    if i == len(step_seq) - 1:
                        x_t = x0_pred
                    else:
                        t_prev = int(step_seq[i + 1].item())
                        alpha_bar_prev = self.alphas_cumprod[t_prev].to(device=dev, dtype=dtype)
                        if eta_eff > 0.0:
                            sigma_sq = (
                                (eta_eff ** 2)
                                * ((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t).clamp_min(1e-12))
                                * (1.0 - (alpha_bar_t / alpha_bar_prev.clamp_min(1e-12)))
                            ).clamp_min(0.0)
                            sigma = torch.sqrt(sigma_sq)
                            dir_xt = torch.sqrt((1.0 - alpha_bar_prev - sigma_sq).clamp_min(0.0)) * eps_pred
                            z = step_noises[i][start:end]  # type: ignore[index]
                            x_t = torch.sqrt(alpha_bar_prev) * x0_pred + dir_xt + sigma * z
                        else:
                            dir_xt = torch.sqrt((1.0 - alpha_bar_prev).clamp_min(0.0)) * eps_pred
                            x_t = torch.sqrt(alpha_bar_prev) * x0_pred + dir_xt

                out_chunks.append(self._from_diffusion_range(x_t))
        finally:
            self.denoiser.train(was_training)

        samples_flat = torch.cat(out_chunks, dim=0)  # (n_draws * B, 3, H, W)
        samples = samples_flat.reshape(n_draws, bsz, self.denoiser.out_channels, h, w)
        if squeezed_batch:
            return samples[:, 0]  # (n_draws, 3, H, W)
        return samples

    @torch.no_grad()
    def sample_mean_std(
        self,
        cond: torch.Tensor,
        n_samples: int = 4,
        seed: Optional[int] = None,
        *,
        num_steps: Optional[int] = None,
        eta: Optional[float] = None,
        sample_batch_size: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run ``sample(...)`` and return ``samples``, ``mean``, ``per_band_std``, and per-pixel ``std``."""
        samples = self.sample(
            cond,
            n_samples=n_samples,
            seed=seed,
            num_steps=num_steps,
            eta=eta,
            sample_batch_size=sample_batch_size,
        )
        stats = summarize_diffusion_samples(samples)
        stats["samples"] = samples
        return stats
