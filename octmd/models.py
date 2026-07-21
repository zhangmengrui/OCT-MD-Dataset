"""Reproducible model construction and checkpoint loading."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision import models, transforms

from .constants import CLASS_NAMES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def create_torch_model(
    model_name: str,
    num_classes: int = len(CLASS_NAMES),
    pretrained: bool = False,
) -> nn.Module:
    """Create one of the three native PyTorch classifiers.

    YOLOv8 is constructed through Ultralytics in the training/evaluation modules.
    """
    if model_name == "convnext":
        import timm

        return timm.create_model(
            "convnext_tiny", pretrained=pretrained, num_classes=num_classes
        )

    if model_name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if model_name == "swin":
        weights = models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.swin_t(weights=weights)
        model.head = nn.Linear(model.head.in_features, num_classes)
        return model

    raise ValueError(f"Not a native PyTorch model: {model_name}")


def classifier_module(model_name: str, model: nn.Module) -> nn.Module:
    """Return the final classifier so its input can be exported for t-SNE."""
    if model_name == "convnext":
        return model.get_submodule("head.fc")
    if model_name == "resnet50":
        return model.fc
    if model_name == "swin":
        return model.head
    raise ValueError(f"No native classifier module for: {model_name}")


def _load_checkpoint(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # PyTorch versions before weights_only was introduced
        state = torch.load(path, map_location=device)

    if not isinstance(state, dict):
        raise TypeError(f"Expected a dictionary checkpoint, got {type(state).__name__}")
    for key in ("model_state", "state_dict", "model"):
        if key in state and isinstance(state[key], dict):
            state = state[key]
            break

    cleaned = {}
    for key, value in state.items():
        name = key.removeprefix("module.").removeprefix("model.")
        cleaned[name] = value
    return cleaned


def load_torch_model(
    model_name: str,
    checkpoint: Path,
    device: torch.device,
) -> nn.Module:
    model = create_torch_model(model_name, pretrained=False)
    model.load_state_dict(_load_checkpoint(checkpoint, device), strict=True)
    return model.to(device).eval()


def build_transform(image_size: int, training: bool, augmentation: dict | None = None):
    """Build the preprocessing reported in the manuscript."""
    operations = [transforms.Resize((image_size, image_size))]
    if training:
        augmentation = augmentation or {}
        operations.extend(
            [
                transforms.RandomHorizontalFlip(
                    p=float(augmentation.get("flip_probability", 0.5))
                ),
                transforms.RandomRotation(
                    degrees=float(augmentation.get("rotation_degrees", 10.0))
                ),
                transforms.ColorJitter(
                    brightness=float(augmentation.get("jitter_brightness", 0.2)),
                    contrast=float(augmentation.get("jitter_contrast", 0.2)),
                    saturation=float(augmentation.get("jitter_saturation", 0.2)),
                    hue=float(augmentation.get("jitter_hue", 0.1)),
                ),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transforms.Compose(operations)
