"""基础 CNN-DANN：共享 CNN、梯度反转层和域判别器。"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.autograd import Function

from models.cnn import CNN1DBackbone


class _GradientReversalFunction(Function):
    """实现梯度反转的底层自动求导函数。"""

    @staticmethod
    def forward(ctx, x: torch.Tensor, coefficient: float) -> torch.Tensor:
        # 前向传播保持特征完全不变。
        ctx.coefficient = float(coefficient)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        # 反向传播把梯度乘以负的 GRL 系数。
        return -ctx.coefficient * grad_output, None


class GradientReversal(nn.Module):
    """训练过程中可以动态调整系数的梯度反转层。"""

    def __init__(self, coefficient: float = 0.0):
        super().__init__()
        self.coefficient = float(coefficient)

    def set_coefficient(self, coefficient: float) -> None:
        self.coefficient = float(coefficient)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradientReversalFunction.apply(x, self.coefficient)


def grl_schedule(progress: float) -> float:
    """根据训练进度计算标准 DANN 梯度反转系数。"""

    progress = min(max(float(progress), 0.0), 1.0)
    return 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0


class CNNDANN(nn.Module):
    """由共享 CNN、气体分类头和二分类域判别头组成的 DANN。"""

    def __init__(
        self,
        num_features: int = 8,
        num_classes: int = 6,
        feature_dim: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.backbone = CNN1DBackbone(num_features, feature_dim, dropout)
        self.class_classifier = nn.Linear(feature_dim, num_classes)
        self.grl = GradientReversal(0.0)
        self.domain_classifier = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def set_grl_coefficient(self, coefficient: float) -> None:
        """设置当前训练步骤的梯度反转系数。"""

        self.grl.set_coefficient(coefficient)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.extract_features(x)
        class_logits = self.class_classifier(features)
        domain_logits = self.domain_classifier(self.grl(features))
        if return_features:
            return class_logits, domain_logits, features
        return class_logits, domain_logits


# 保留简短别名，便于论文和代码中继续使用常见名称 DANN。
DANN = CNNDANN
