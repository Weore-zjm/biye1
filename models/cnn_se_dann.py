"""以带 SELayer 的 CNN 为共享骨干的基础 DANN。"""

from __future__ import annotations

import torch
from torch import nn

from models.cnn_dann import GradientReversal, grl_schedule
from models.cnn_se import CNNSEBackbone


class CNNSEDANN(nn.Module):
    """由 CNN+SELayer、气体分类头、GRL 和域判别头组成的 DANN。"""

    def __init__(
        self,
        num_features: int = 8,
        num_classes: int = 6,
        feature_dim: int = 64,
        dropout: float = 0.3,
        se_reduction: int = 8,
    ):
        super().__init__()
        self.backbone = CNNSEBackbone(
            num_features=num_features,
            feature_dim=feature_dim,
            dropout=dropout,
            se_reduction=se_reduction,
        )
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
        """提取加入通道注意力后的64维特征。"""

        return self.backbone(x)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.extract_features(x)
        class_logits = self.class_classifier(features)
        domain_logits = self.domain_classifier(self.grl(features))
        if return_features:
            return class_logits, domain_logits, features
        return class_logits, domain_logits


# 保留简短别名，便于训练代码和论文图表中使用。
SE_DANN = CNNSEDANN

__all__ = ["CNNSEDANN", "SE_DANN", "grl_schedule"]
