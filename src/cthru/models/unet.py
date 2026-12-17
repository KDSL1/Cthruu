"""Pix2Pix 8-level U-Net Generator for 256x256 satellite imagery."""

import torch
import torch.nn as nn


class Pix2PixGenerator(nn.Module):
    """8-level U-Net Generator for 256x256 input.

    Architecture specification:
      - Encoder: Conv4x4 s2 -> BatchNorm -> LeakyReLU(0.2) (no norm on first layer)
        Levels:
          e1: 256 -> 128 (in_channels -> ngf)
          e2: 128 -> 64  (ngf -> ngf*2)
          e3: 64  -> 32  (ngf*2 -> ngf*4)
          e4: 32  -> 16  (ngf*4 -> ngf*8)
          e5: 16  -> 8   (ngf*8 -> ngf*8)
          e6: 8   -> 4   (ngf*8 -> ngf*8)
          e7: 4   -> 2   (ngf*8 -> ngf*8)
          e8: 2   -> 1   (ngf*8 -> ngf*8)
      - Decoder: ConvTranspose4x4 s2 -> BatchNorm -> Dropout(0.5 on first 3) -> ReLU with skip concat
        Levels:
          d8: 1   -> 2   (ngf*8 -> ngf*8) + dropout
          d7: 2   -> 4   (ngf*16 -> ngf*8) + dropout
          d6: 4   -> 8   (ngf*16 -> ngf*8) + dropout
          d5: 8   -> 16  (ngf*16 -> ngf*8)
          d4: 16  -> 32  (ngf*16 -> ngf*4)
          d3: 32  -> 64  (ngf*8 -> ngf*2)
          d2: 64  -> 128 (ngf*4 -> ngf)
          d1: 128 -> 256 (ngf*2 -> out_channels) with Sigmoid -> [0, 1]
    """

    def __init__(self, in_channels: int = 6, out_channels: int = 3, ngf: int = 64):
        super().__init__()

        # Encoder blocks
        # e1: no BatchNorm
        self.e1 = nn.Conv2d(in_channels, ngf, kernel_size=4, stride=2, padding=1, bias=False)
        self.e2 = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ngf, ngf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 2),
        )
        self.e3 = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ngf * 2, ngf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 4),
        )
        self.e4 = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ngf * 4, ngf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 8),
        )
        self.e5 = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ngf * 8, ngf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 8),
        )
        self.e6 = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ngf * 8, ngf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 8),
        )
        self.e7 = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ngf * 8, ngf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 8),
        )
        self.e8 = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ngf * 8, ngf * 8, kernel_size=4, stride=2, padding=1, bias=False),
        )

        # Decoder blocks (skip concatenation doubles input channels for d7..d1)
        # d8: bottleneck upsample (with Dropout 0.5)
        self.d8 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(ngf * 8, ngf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.Dropout(0.5),
        )
        # d7: input is cat(d8_out, e7) -> ngf*8 + ngf*8 = ngf*16 (with Dropout 0.5)
        self.d7 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(ngf * 16, ngf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.Dropout(0.5),
        )
        # d6: input is cat(d7_out, e6) -> ngf*16 (with Dropout 0.5)
        self.d6 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(ngf * 16, ngf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.Dropout(0.5),
        )
        # d5: input is cat(d6_out, e5) -> ngf*16
        self.d5 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(ngf * 16, ngf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 8),
        )
        # d4: input is cat(d5_out, e4) -> ngf*16
        self.d4 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(ngf * 16, ngf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 4),
        )
        # d3: input is cat(d4_out, e3) -> ngf*4 + ngf*4 = ngf*8
        self.d3 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(ngf * 8, ngf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 2),
        )
        # d2: input is cat(d3_out, e2) -> ngf*2 + ngf*2 = ngf*4
        self.d2 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(ngf * 4, ngf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf),
        )
        # d1: input is cat(d2_out, e1) -> ngf + ngf = ngf*2 -> out_channels with Sigmoid
        self.d1 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(ngf * 2, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        e5 = self.e5(e4)
        e6 = self.e6(e5)
        e7 = self.e7(e6)
        e8 = self.e8(e7)

        d8 = self.d8(e8)
        d7 = self.d7(torch.cat([d8, e7], dim=1))
        d6 = self.d6(torch.cat([d7, e6], dim=1))
        d5 = self.d5(torch.cat([d6, e5], dim=1))
        d4 = self.d4(torch.cat([d5, e4], dim=1))
        d3 = self.d3(torch.cat([d4, e3], dim=1))
        d2 = self.d2(torch.cat([d3, e2], dim=1))
        d1 = self.d1(torch.cat([d2, e1], dim=1))

        return d1


class _DoubleConv(nn.Module):
    """Two 3x3 Conv-BatchNorm-ReLU blocks with optional Dropout2d."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SARConditionedUNet(nn.Module):
    """Flexible multi-scale U-Net for Phase 4+ SAR-conditioned cloud removal.

    Supports any spatial input size divisible by ``2**depth`` (e.g., 128x128 random
    crops during training and full 256x256 tiles during validation/inference), both
    optical+mask (``in_channels=4``) and SAR+optical+mask (``in_channels=6``)
    ablations, and Dropout2d layers in the bottleneck & deepest decoder blocks
    (ready for Phase 6 MC Dropout uncertainty estimation).
    """

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 3,
        base_channels: int = 64,
        depth: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        if depth < 2 or depth > 5:
            raise ValueError(f"depth must be in [2, 5], got {depth}")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.base_channels = int(base_channels)
        self.depth = int(depth)
        self.dropout = float(dropout)

        ch_list = [base_channels * (2 ** min(i, 3)) for i in range(depth)]
        bottleneck_ch = base_channels * (2 ** min(depth, 3))

        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        prev_ch = in_channels
        for ch in ch_list:
            self.encoders.append(_DoubleConv(prev_ch, ch, dropout=0.0))
            self.pools.append(nn.MaxPool2d(kernel_size=2, stride=2))
            prev_ch = ch

        self.bottleneck = _DoubleConv(prev_ch, bottleneck_ch, dropout=dropout)

        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        dec_in_ch = bottleneck_ch
        for idx, skip_ch in enumerate(reversed(ch_list)):
            self.upconvs.append(
                nn.ConvTranspose2d(dec_in_ch, skip_ch, kernel_size=2, stride=2)
            )
            # Apply dropout in deepest two decoder stages for regularization & Phase 6 MC Dropout
            stage_drop = dropout if idx < 2 else 0.0
            self.decoders.append(_DoubleConv(skip_ch * 2, skip_ch, dropout=stage_drop))
            dec_in_ch = skip_ch

        self.head = nn.Sequential(
            nn.Conv2d(ch_list[0], out_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        h = x
        for enc, pool in zip(self.encoders, self.pools):
            h = enc(h)
            skips.append(h)
            h = pool(h)

        h = self.bottleneck(h)

        for up, dec, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            h = up(h)
            h = dec(torch.cat([h, skip], dim=1))

        return self.head(h)
