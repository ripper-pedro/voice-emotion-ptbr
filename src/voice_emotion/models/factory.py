"""Model factory, metadata descriptions, and CNN-only compliance checks."""

from __future__ import annotations

from torch import nn

from voice_emotion.models.dilated_cnn import DilatedCNN
from voice_emotion.models.scratch_cnn import ScratchCNN
from voice_emotion.models.transfer_cnn import TransferResNet18

MODEL_METADATA: dict[str, dict[str, str]] = {
    "scratch_cnn": {
        "display_name": "Scratch CNN",
        "subtitle": "4-block 2D CNN trained from scratch (32→64→128→256)",
        "family": "CNN from scratch",
        "description": (
            "Course Model 1 architecture: 4 blocks of [2× Conv 3×3 + BN + ReLU + MaxPool 2×2], "
            "Global Average Pooling, Dropout, and linear classifier (~1.17M parameters)."
        ),
    },
    "transfer_resnet18": {
        "display_name": "ResNet-18 (Transfer)",
        "subtitle": "ImageNet-pretrained ResNet-18 (3-channel spectrogram, layer4 + FC fine-tuned)",
        "family": "Transfer learning CNN",
        "description": (
            "Course Model 2 architecture: ResNet-18 pretrained on ImageNet (11.18M parameters) "
            "with frozen early blocks (stem + layer1–3) and fine-tuned layer4 + classifier head."
        ),
    },
    "dilated_cnn": {
        "display_name": "Dilated CNN",
        "subtitle": "Time-dilated convolutions 1-2-4-8-16-32 (~1.27 s context, no temporal pooling)",
        "family": "Dilated CNN",
        "description": (
            "Course Model 3 architecture: 6 residual blocks with temporal dilation rates 1-2-4-8-16-32 "
            "reaching a 127-frame (~1.27 s) receptive field without shrinking temporal resolution."
        ),
    },
}

FORBIDDEN_LAYER_TYPES = (
    nn.RNNBase,
    nn.Transformer,
    nn.TransformerEncoder,
    nn.TransformerDecoder,
    nn.TransformerEncoderLayer,
    nn.TransformerDecoderLayer,
    nn.MultiheadAttention,
)


def assert_cnn_only(model: nn.Module) -> None:
    """Verify the assignment rule: CNNs only (no Transformers or RNNs)."""
    has_conv = False
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            has_conv = True
        if isinstance(module, FORBIDDEN_LAYER_TYPES):
            raise AssertionError(
                f"Assignment rule violation ('CNNs only'): found {type(module).__name__} at '{name}'."
            )
    if not has_conv:
        raise AssertionError("Model must contain convolutional layers.")


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def build_model(
    model_name: str,
    num_classes: int,
    dropout: float = 0.35,
    pretrained: bool = True,
) -> nn.Module:
    """Instantiate one of the pure-CNN models by registry key."""
    key = model_name.lower()
    if key == "scratch_cnn":
        model: nn.Module = ScratchCNN(num_classes=num_classes, dropout=dropout)
    elif key == "transfer_resnet18":
        model = TransferResNet18(
            num_classes=num_classes,
            dropout=dropout,
            pretrained=pretrained,
        )
    elif key == "dilated_cnn":
        model = DilatedCNN(num_classes=num_classes, dropout=dropout)
    else:
        raise ValueError(f"Unknown model_name='{model_name}'. Available: {list(MODEL_METADATA)}")

    assert_cnn_only(model)
    return model
