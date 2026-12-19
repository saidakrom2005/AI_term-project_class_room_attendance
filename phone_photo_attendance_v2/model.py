"""Small face embedding network initialized from random weights, plus an ArcFace head."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class ConvBNPReLU(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel: int, stride: int, groups: int = 1):
        padding = kernel // 2
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.PReLU(out_channels),
        )


class DepthwiseResidual(nn.Module):
    """Compact residual block built from ordinary PyTorch layers; no pretrained weights."""

    def __init__(self, channels: int, out_channels: int, stride: int):
        super().__init__()
        hidden = channels * 2
        self.body = nn.Sequential(
            ConvBNPReLU(channels, hidden, 1, 1),
            ConvBNPReLU(hidden, hidden, 3, stride, groups=hidden),
            nn.Conv2d(hidden, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip = nn.Identity() if stride == 1 and channels == out_channels else None
        self.activation = nn.PReLU(out_channels)

    def forward(self, x: Tensor) -> Tensor:
        residual = x if self.skip is not None else None
        y = self.body(x)
        if residual is not None:
            y = y + residual
        return self.activation(y)


class FaceEmbeddingNet(nn.Module):
    """A compact 112x112 RGB face encoder trained from random initialization."""

    def __init__(self, embedding_dim: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            ConvBNPReLU(3, 32, 3, 2),
            DepthwiseResidual(32, 64, 2),
            DepthwiseResidual(64, 64, 1),
            DepthwiseResidual(64, 128, 2),
            DepthwiseResidual(128, 128, 1),
            DepthwiseResidual(128, 192, 2),
            DepthwiseResidual(192, 192, 1),
            DepthwiseResidual(192, 256, 2),
            nn.Conv2d(256, 512, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.PReLU(512),
            nn.AdaptiveAvgPool2d(1),
        )
        self.embedding = nn.Linear(512, embedding_dim, bias=False)
        self.embedding_bn = nn.BatchNorm1d(embedding_dim)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module):
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
        elif isinstance(module, nn.BatchNorm2d) or isinstance(module, nn.BatchNorm1d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, images: Tensor) -> Tensor:
        features = self.features(images).flatten(1)
        return F.normalize(self.embedding_bn(self.embedding(features)), p=2, dim=1)


class ArcFaceHead(nn.Module):
    """ArcFace angular-margin classifier; its class weights also form class prototypes."""

    def __init__(self, embedding_dim: int, num_classes: int, scale: float = 32.0, margin: float = 0.5):
        super().__init__()
        if num_classes < 2:
            raise ValueError("ArcFace needs at least two identity classes.")
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.margin = margin
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.threshold = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, embeddings: Tensor, labels: Tensor | None = None) -> Tensor:
        cosine = F.linear(F.normalize(embeddings), F.normalize(self.weight))
        if labels is None:
            return cosine * self.scale
        sine = torch.sqrt(torch.clamp(1.0 - cosine.square(), min=1e-7))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.threshold, phi, cosine - self.mm)
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        return (one_hot * phi + (1.0 - one_hot) * cosine) * self.scale


class ScratchArcFace(nn.Module):
    """Recognizer from random initialization. Input crops must already contain one face."""

    def __init__(self, num_classes: int, embedding_dim: int = 128, scale: float = 32.0, margin: float = 0.5):
        super().__init__()
        self.encoder = FaceEmbeddingNet(embedding_dim)
        self.arcface = ArcFaceHead(embedding_dim, num_classes, scale, margin)

    def forward(self, images: Tensor, labels: Tensor | None = None) -> tuple[Tensor, Tensor]:
        embeddings = self.encoder(images)
        logits = self.arcface(embeddings, labels)
        return embeddings, logits
