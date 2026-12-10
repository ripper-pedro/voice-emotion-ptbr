"""Model 3: Dilated CNN along the time axis without temporal pooling.

Follows Lecture Slides 15, 16, and 19:
- Dilated kernels along time with rates 1-2-4-8-16-32
- Temporal receptive field = 1 + 2*(1+2+4+8+16+32) = 127 frames (~1.27 s of prosodic context)
- Zero temporal pooling so full frame resolution (301 frames) is preserved
- Light frequency-only pooling to retain pitch position cues (Slide 16)
"""

from __future__ import annotations

import torch
from torch import nn


class DilatedResBlock(nn.Module):
    """Residual 2D CNN block with dilation along the temporal dimension."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dilation: int,
        dropout2d: float = 0.1,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(3, 3),
            padding=(1, time_dilation),
            dilation=(1, time_dilation),
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout2d(p=dropout2d)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=(3, 1),
            padding=(1, 0),
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class DilatedCNN(nn.Module):
    """Pure CNN with exponential temporal dilations (1, 2, 4, 8, 16, 32)."""

    DILATION_RATES = (1, 2, 4, 8, 16, 32)

    def __init__(self, num_classes: int, dropout: float = 0.35) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
        )

        self.block1 = DilatedResBlock(32, 48, time_dilation=1)
        self.block2 = DilatedResBlock(48, 64, time_dilation=2)
        self.freq_pool1 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))

        self.block3 = DilatedResBlock(64, 96, time_dilation=4)
        self.block4 = DilatedResBlock(96, 128, time_dilation=8)
        self.freq_pool2 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))

        self.block5 = DilatedResBlock(128, 160, time_dilation=16)
        self.block6 = DilatedResBlock(160, 192, time_dilation=32)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.gmp = nn.AdaptiveMaxPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(192 * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.freq_pool1(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.freq_pool2(x)
        x = self.block5(x)
        x = self.block6(x)
        pooled = torch.cat([self.gap(x), self.gmp(x)], dim=1)
        return self.classifier(pooled)
