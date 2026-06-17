"""CNN model definition and loading (transfer learning with EfficientNet)."""

import json
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
from torchvision import models

from src.config import BACKBONE, CLASS_NAMES, CLASS_NAMES_PATH, IMAGE_SIZE, MODEL_PATH


def build_model(num_classes: int = 3, backbone: str = BACKBONE, pretrained: bool = True) -> nn.Module:
    """Build EfficientNet-B0 with a replaced classification head."""
    if backbone == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif backbone == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    return model


def freeze_backbone(model: nn.Module, backbone: str = BACKBONE) -> None:
    """Freeze all layers except the classifier head."""
    for param in model.parameters():
        param.requires_grad = False
    if backbone == "efficientnet_b0":
        for param in model.classifier.parameters():
            param.requires_grad = True
    elif backbone == "mobilenet_v3_small":
        for param in model.classifier.parameters():
            param.requires_grad = True


def unfreeze_last_blocks(model: nn.Module, backbone: str = BACKBONE) -> None:
    """Unfreeze last feature blocks for fine-tuning."""
    if backbone == "efficientnet_b0":
        for param in model.features[-3:].parameters():
            param.requires_grad = True
        for param in model.classifier.parameters():
            param.requires_grad = True
    elif backbone == "mobilenet_v3_small":
        for param in model.features[-2:].parameters():
            param.requires_grad = True
        for param in model.classifier.parameters():
            param.requires_grad = True


def save_class_names(class_names: List[str], path: Path = CLASS_NAMES_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)


def load_class_names(path: Path = CLASS_NAMES_PATH) -> List[str]:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return CLASS_NAMES.copy()


def load_model(
    model_path: Path = MODEL_PATH,
    device: Optional[torch.device] = None,
    backbone: str = BACKBONE,
) -> tuple:
    """Load trained model weights for inference."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class_names = load_class_names()
    model = build_model(num_classes=len(class_names), backbone=backbone, pretrained=False)

    if model_path.exists():
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
    else:
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run training first: python train.py"
        )

    model.to(device)
    model.eval()
    return model, class_names, device
