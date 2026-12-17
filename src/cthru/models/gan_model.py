"""Pix2Pix cGAN model trainer: generator, discriminator, and loss step."""

from typing import Dict, Tuple
import torch
import torch.nn as nn

from cthru.models.patchgan import PatchGANDiscriminator
from cthru.models.perceptual import VGGPerceptualLoss
from cthru.models.unet import Pix2PixGenerator


class Pix2PixModel(nn.Module):
    """Complete Pix2Pix cGAN module encapsulating G, D, losses, and optimizers."""

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 3,
        lr: float = 2e-4,
        beta1: float = 0.5,
        beta2: float = 0.999,
        lambda_l1: float = 100.0,
        lambda_perceptual: float = 10.0,
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__()
        self.device = device
        self.lambda_l1 = lambda_l1
        self.lambda_perceptual = lambda_perceptual

        # Generator & Discriminator
        self.net_g = Pix2PixGenerator(in_channels=in_channels, out_channels=out_channels).to(device)
        self.net_d = PatchGANDiscriminator(in_channels=in_channels + out_channels).to(device)

        # Losses
        self.criterion_gan = nn.MSELoss()  # LSGAN formulation for stable training
        self.criterion_l1 = nn.L1Loss()
        self.criterion_perceptual = VGGPerceptualLoss().to(device)

        # Optimizers
        self.optimizer_g = torch.optim.Adam(
            self.net_g.parameters(), lr=lr, betas=(beta1, beta2)
        )
        self.optimizer_d = torch.optim.Adam(
            self.net_d.parameters(), lr=lr, betas=(beta1, beta2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through Generator."""
        return self.net_g(x)

    def train_step(
        self, x: torch.Tensor, y: torch.Tensor, scaler=None
    ) -> Dict[str, float]:
        """Perform one training step for both D and G, returning all loss components."""
        x = x.to(self.device)
        y = y.to(self.device)

        use_amp = scaler is not None and self.device.type == "cuda"

        # -----------------------------------------------------------
        # 1. Update Discriminator: D(X, Y) vs D(X, G(X))
        # -----------------------------------------------------------
        self.optimizer_d.zero_grad()

        with torch.amp.autocast("cuda", enabled=use_amp):
            # Generate fake image (detached for D training)
            fake_y = self.net_g(x)

            # Real pair (X, Y)
            real_pair = torch.cat([x, y], dim=1)
            pred_real = self.net_d(real_pair)
            loss_d_real = self.criterion_gan(pred_real, torch.ones_like(pred_real))

            # Fake pair (X, fake_y.detach())
            fake_pair = torch.cat([x, fake_y.detach()], dim=1)
            pred_fake = self.net_d(fake_pair)
            loss_d_fake = self.criterion_gan(pred_fake, torch.zeros_like(pred_fake))

            loss_d = (loss_d_real + loss_d_fake) * 0.5

        if use_amp:
            scaler.scale(loss_d).backward()
            scaler.step(self.optimizer_d)
        else:
            loss_d.backward()
            self.optimizer_d.step()

        # -----------------------------------------------------------
        # 2. Update Generator: L_adv + 100*L1 + 10*VGG
        # -----------------------------------------------------------
        self.optimizer_g.zero_grad()

        with torch.amp.autocast("cuda", enabled=use_amp):
            # Adversarial loss: D should classify fake_y as real (1.0)
            fake_pair_for_g = torch.cat([x, fake_y], dim=1)
            pred_fake_for_g = self.net_d(fake_pair_for_g)
            loss_g_adv = self.criterion_gan(pred_fake_for_g, torch.ones_like(pred_fake_for_g))

            # L1 reconstruction loss
            loss_g_l1 = self.criterion_l1(fake_y, y) * self.lambda_l1

            # VGG perceptual loss
            loss_g_perceptual = self.criterion_perceptual(fake_y, y) * self.lambda_perceptual

            # Total Generator loss
            loss_g_total = loss_g_adv + loss_g_l1 + loss_g_perceptual

        if use_amp:
            scaler.scale(loss_g_total).backward()
            scaler.step(self.optimizer_g)
            scaler.update()
        else:
            loss_g_total.backward()
            self.optimizer_g.step()

        return {
            "loss_d": float(loss_d.item()),
            "loss_d_real": float(loss_d_real.item()),
            "loss_d_fake": float(loss_d_fake.item()),
            "loss_g_total": float(loss_g_total.item()),
            "loss_g_adv": float(loss_g_adv.item()),
            "loss_g_l1": float(loss_g_l1.item()),
            "loss_g_perceptual": float(loss_g_perceptual.item()),
        }
