from __future__ import annotations
import torch
from torch import nn
from torchvision import models

MODEL_NAMES = ("resnet18", "efficientnet_b0", "convnext_tiny", "dinov2_vits14")


class DinoClassifier(nn.Module):
    def __init__(self, pretrained: bool, num_classes: int):
        super().__init__()
        try:
            self.backbone = torch.hub.load(
                "facebookresearch/dinov2", "dinov2_vits14", pretrained=pretrained
            )
        except Exception as exc:
            raise RuntimeError(
                "Не удалось загрузить DINOv2 через Torch Hub. Нужен интернет при первом запуске "
                "или предварительно закэшированные веса. Подробности: " + str(exc)
            ) from exc
        self.head = nn.Linear(384, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        return self.head(features)


def create_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    name = name.lower()
    if name not in MODEL_NAMES:
        raise ValueError(f"Неизвестная модель {name}. Доступно: {MODEL_NAMES}")
    if name == "dinov2_vits14":
        return DinoClassifier(pretrained=pretrained, num_classes=num_classes)
    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=weights)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    return model
