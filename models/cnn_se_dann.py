"""以带 SELayer 的 CNN 为共享骨干的基础 DANN。"""

from __future__ import annotations

import torch
from torch import nn

from models.cnn import use_source_batch_norm
from models.cnn_dann import GradientReversal, grl_schedule
from models.cnn_se import CNNSEBackbone


class CNNSEDANN(nn.Module):
    """由 CNN+SELayer、气体分类头、GRL 和域判别头组成的 DANN。"""

    def __init__(
        self,
        num_features: int = 8,
        num_classes: int = 6,
        feature_dim: int = 128,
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
        # 两层 FC 分类头与其他模型一致，隐藏层使用 BN。
        self.class_classifier = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
        self.grl = GradientReversal(0.0)
        self.domain_classifier = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 2),
        )

    def set_grl_coefficient(self, coefficient: float) -> None:
        """设置当前训练步骤的梯度反转系数。"""

        self.grl.set_coefficient(coefficient)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """提取加入通道注意力后的128维共享特征。"""

        return self.backbone(x)

    def forward_domains(self, source_x: torch.Tensor, target_x: torch.Tensor):
        """SE 骨干统计只由源域更新，两域共同经过一次域头。"""

        source_features = self.extract_features(source_x)
        # 目标域训练和推理都使用源域运行统计，SE 和 Dropout 模式保持不变。
        with use_source_batch_norm(self.backbone):
            target_features = self.extract_features(target_x)
        source_class_logits = self.class_classifier(source_features)
        mixed_features = torch.cat([source_features, target_features], dim=0)
        mixed_domain_logits = self.domain_classifier(self.grl(mixed_features))
        source_domain_logits, target_domain_logits = torch.split(
            mixed_domain_logits, [len(source_x), len(target_x)], dim=0
        )
        return source_class_logits, source_domain_logits, target_domain_logits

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
