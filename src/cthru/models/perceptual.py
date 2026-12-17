"""VGG16 Perceptual Loss (relu2_2, relu3_3) with ImageNet normalization.

Optical bands (Green, Red, NIR) are mapped as 3 channels into VGG16.
Note: This is a false-colour approximation of standard RGB expected by ImageNet-trained VGG16,
leveraging deep multiscale spatial feature representations for perceptual realism.
"""

from typing import List, Tuple
import torch
import torch.nn as nn
from torchvision.models import VGG16_Weights, vgg16


class VGGPerceptualLoss(nn.Module):
    """Frozen VGG16 perceptual loss extracting features at relu2_2 (slice 2) and relu3_3 (slice 3)."""

    def __init__(self):
        super().__init__()
        # Load official ImageNet pretrained weights
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features

        # VGG16 architecture breakdown:
        # relu1_2 is index 3
        # relu2_2 is index 8
        # relu3_3 is index 15
        self.slice1 = nn.Sequential()  # up to relu1_2
        self.slice2 = nn.Sequential()  # relu1_2 to relu2_2
        self.slice3 = nn.Sequential()  # relu2_2 to relu3_3

        for x in range(4):
            self.slice1.add_module(str(x), vgg[x])
        for x in range(4, 9):
            self.slice2.add_module(str(x), vgg[x])
        for x in range(9, 16):
            self.slice3.add_module(str(x), vgg[x])

        # Freeze all weights
        for param in self.parameters():
            param.requires_grad = False

        self.eval()

        # ImageNet normalization constants (3 channels)
        # Register as buffers so they move with .to(device)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

        self.l1 = nn.L1Loss()

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ImageNet mean and std normalization to [0, 1] inputs."""
        return (x - self.mean) / self.std

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute L1 perceptual distance at relu2_2 and relu3_3."""
        pred_norm = self._normalize(pred)
        target_norm = self._normalize(target)

        # Slice 1 (to relu1_2)
        h_pred = self.slice1(pred_norm)
        h_target = self.slice1(target_norm)

        # Slice 2 (to relu2_2)
        h_pred = self.slice2(h_pred)
        h_target = self.slice2(h_target)
        loss_relu2_2 = self.l1(h_pred, h_target)

        # Slice 3 (to relu3_3)
        h_pred = self.slice3(h_pred)
        h_target = self.slice3(h_target)
        loss_relu3_3 = self.l1(h_pred, h_target)

        return loss_relu2_2 + loss_relu3_3
