"""3-channel RGB MobileNetV3-Large classifier for DeepWeeds (Track B)."""

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large


def build_model(num_classes: int = 9, pretrained: bool = True) -> nn.Module:
    """Build ImageNet-pretrained MobileNetV3-Large for 3-channel RGB weed classification."""
    weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    net = mobilenet_v3_large(weights=weights)
    in_features = net.classifier[-1].in_features
    net.classifier[-1] = nn.Linear(in_features, num_classes)
    return net


def load_checkpoint(
    path: str,
    device: torch.device | str = "cpu",
    num_classes: int = 9,
) -> nn.Module:
    """Build MobileNetV3-Large and load checkpoint weights in eval mode."""
    model = build_model(num_classes=num_classes, pretrained=False)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt
    cleaned = OrderedDict((k.replace("module.", "", 1), v) for k, v in state.items())
    model.load_state_dict(cleaned, strict=True)
    return model.to(device).eval()


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
