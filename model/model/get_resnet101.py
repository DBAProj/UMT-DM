# model.py

import torch.nn as nn
from torchvision import models

def get_model(pretrained=True, freeze_backbone=True):
    """
    Returns a ResNet-101 model adapted for binary classification.
    - Loads ImageNet-pretrained weights (optional).
    - Freezes backbone layers (optional).
    - Replaces final FC layer with a single-logit output.

    Args:
        pretrained (bool): Load ImageNet weights if True.
        freeze_backbone (bool): Freeze all layers except the classifier if True.

    Returns:
        nn.Module: Modified ResNet-101
    """
    weights = models.ResNet101_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet101(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace classifier to output a single logit for BCEWithLogitsLoss
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 1)

    return model
