"""Model 2: Transfer Learning CNN using ImageNet-pretrained ResNet-18.

Follows Lecture Slide 18 with partial fine-tuning to bridge the vision-to-audio domain gap:
- ResNet-18 pretrained on ImageNet (~11.18M parameters)
- 1-channel log-mel spectrogram replicated into 3 RGB-like channels
- Early visual layers (stem + layer1..3) stay frozen; layer4 + FC head are fine-tuned
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class TransferResNet18(nn.Module):
    """Pretrained ResNet-18 adapted for 1-channel log-mel spectrograms."""

    def __init__(
        self,
        num_classes: int,
        dropout: float = 0.4,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        self.backbone = backbone

        # Freeze stem + layer1..3; fine-tune high-level layer4 + classification head
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone.layer4.parameters():
            param.requires_grad = True
        for param in self.backbone.fc.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x3 = x.repeat(1, 3, 1, 1)
        x3 = torch.sigmoid(x3)
        x3 = (x3 - self.mean) / self.std
        return self.backbone(x3)
