"""Logit Grad-CAM at the output of ResNet layer4."""

import cv2
import numpy as np
import torch

from .model import preprocess


@torch.enable_grad()
def gradcam(model, image, target=None):
    device = next(model.parameters()).device
    x = preprocess(image, device).requires_grad_(True)
    features = model.features(x)
    logits = model.classify(features)
    chosen = int(logits[0].argmax().item()) if target is None else int(target)
    gradients, = torch.autograd.grad(logits[0, chosen], features)
    weights = gradients.mean((2, 3), keepdim=True)
    heatmap = (weights * features).sum(1)[0].relu().detach().cpu().numpy()
    heatmap -= heatmap.min()
    extent = heatmap.max()
    if extent > 0:
        heatmap /= extent
    return heatmap, logits.detach().softmax(1)[0].cpu().numpy(), chosen


def overlay(image, heatmap, opacity=0.53):
    height, width = image.shape[:2]
    values = cv2.resize(heatmap, (width, height), interpolation=cv2.INTER_LINEAR)
    color = cv2.applyColorMap(np.rint(values * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    return cv2.addWeighted(image, 1 - opacity, cv2.cvtColor(color, cv2.COLOR_BGR2RGB), opacity, 0)
