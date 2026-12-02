"""CIFAR-10 ResNet-18 and checkpoint/inference utilities."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models.resnet import BasicBlock, conv1x1

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog",
           "horse", "ship", "truck")
# Fixed CIFAR-10 training-set channel statistics, in RGB order.
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


class CifarResNet18(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.conv1 = nn.Conv2d(3, width, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.relu = nn.ReLU(inplace=True)
        stages = []
        channels = width
        for i in range(4):
            output = width * 2**i
            stride = 1 if i == 0 else 2
            downsample = None
            if stride != 1 or channels != output:
                downsample = nn.Sequential(conv1x1(channels, output, stride), nn.BatchNorm2d(output))
            stages.append(nn.Sequential(BasicBlock(channels, output, stride, downsample),
                                        BasicBlock(output, output)))
            channels = output
        self.layer1, self.layer2, self.layer3, self.layer4 = stages
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(channels, len(CLASSES))
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def features(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))

    def classify(self, features):
        return self.fc(self.avgpool(features).flatten(1))

    def forward(self, x):
        return self.classify(self.features(x))


def preprocess(images, device="cpu"):
    images = np.asarray(images)
    if images.ndim == 3:
        images = images[None]
    pixels = np.require(images, dtype=np.uint8, requirements=["C", "W"])
    x = torch.as_tensor(pixels, device=device).to(torch.float32).div_(255)
    x.sub_(x.new_tensor(MEAN)).div_(x.new_tensor(STD))
    return x.permute(0, 3, 1, 2)


def load_model(path, device="cpu"):
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = CifarResNet18(checkpoint["config"]["width"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device=device, memory_format=torch.channels_last).eval(), checkpoint


@torch.inference_mode()
def probabilities(model, images, device="cpu"):
    return model(preprocess(images, device)).softmax(dim=1).cpu().numpy()
