"""70x70 PatchGAN Discriminator for 9-channel input (X 6ch + image 3ch)."""

import torch
import torch.nn as nn


class PatchGANDiscriminator(nn.Module):
    """70x70 PatchGAN Discriminator:

    Input: Concatenation of conditioned input X (6ch) and target/pred (3ch) = 9 channels.
    Architecture:
      C64:  Conv 4x4 s2 p1 (no norm) -> LeakyReLU(0.2)
      C128: Conv 4x4 s2 p1 -> BatchNorm -> LeakyReLU(0.2)
      C256: Conv 4x4 s2 p1 -> BatchNorm -> LeakyReLU(0.2)
      C512: Conv 4x4 s1 p1 -> BatchNorm -> LeakyReLU(0.2)
      Out:  Conv 4x4 s1 p1 (1 channel output map)
    """

    def __init__(self, in_channels: int = 9, ndf: int = 64):
        super().__init__()

        # Layer 1: k=4, s=2, p=1 (receptive field jump: 1 + (4-1)*1 = 4)
        l1 = [
            nn.Conv2d(in_channels, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, True),
        ]
        # Layer 2: k=4, s=2, p=1 (jump: 4 + (4-1)*2 = 10)
        l2 = [
            nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, True),
        ]
        # Layer 3: k=4, s=2, p=1 (jump: 10 + (4-1)*4 = 22)
        l3 = [
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, True),
        ]
        # Layer 4: k=4, s=1, p=1 (jump: 22 + (4-1)*8 = 46)
        l4 = [
            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, True),
        ]
        # Layer 5: k=4, s=1, p=1 (jump: 46 + (4-1)*8 = 70)
        l5 = [
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=1),
        ]

        self.model = nn.Sequential(*(l1 + l2 + l3 + l4 + l5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def compute_patchgan_receptive_field() -> int:
    """Compute and verify the exact theoretical receptive field of the PatchGAN discriminator.

    Formula:
      r_0 = 1, jump_0 = 1
      For layer l with kernel k_l and stride s_l:
        r_l = r_{l-1} + (k_l - 1) * jump_{l-1}
        jump_l = jump_{l-1} * s_l
    """
    layers = [
        {"k": 4, "s": 2},  # L1
        {"k": 4, "s": 2},  # L2
        {"k": 4, "s": 2},  # L3
        {"k": 4, "s": 1},  # L4
        {"k": 4, "s": 1},  # L5
    ]
    r = 1
    jump = 1
    for layer in layers:
        r = r + (layer["k"] - 1) * jump
        jump = jump * layer["s"]
    return r
