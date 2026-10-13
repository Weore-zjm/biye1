"""基础 CNN-CDAN：使用类别预测与特征的多线性条件映射。"""

from __future__ import annotations

import torch
from torch import nn

from models.cnn import CNN1DBackbone, use_source_batch_norm
from models.cnn_dann import GradientReversal, grl_schedule


class MultiLinearMap(nn.Module):
    """计算类别概率与深度特征的外积条件表示。"""

    def forward(
        self,
        features: torch.Tensor,
        class_probabilities: torch.Tensor,
    ) -> torch.Tensor:
        """输出形状为 `[批次, 类别数 × 特征维度]`。"""

        if features.ndim != 2 or class_probabilities.ndim != 2:
            raise ValueError("特征和类别概率都应为二维张量")
        if features.shape[0] != class_probabilities.shape[0]:
            raise ValueError("特征和类别概率的批次大小必须一致")

        batch_size = features.shape[0]
        outer_product = torch.bmm(
            class_probabilities.unsqueeze(2),
            features.unsqueeze(1),
        )
        return outer_product.reshape(batch_size, -1)


class CNNCDAN(nn.Module):
    """由共享 CNN、气体分类头和条件域判别器组成的基础 CDAN。"""

    def __init__(
        self,
        num_features: int = 8,
        num_classes: int = 6,
        feature_dim: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.backbone = CNN1DBackbone(num_features, feature_dim, dropout)
        # 分类头使用两层 FC 和一层 BN，保持类别概率接口不变。
        self.class_classifier = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
        self.multilinear_map = MultiLinearMap()
        self.grl = GradientReversal(0.0)

        # 基础 CDAN 的域判别输入是“类别概率 × 深度特征”的外积。
        conditional_dim = num_classes * feature_dim
        self.domain_classifier = nn.Sequential(
            nn.Linear(conditional_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 2),
        )

    def set_grl_coefficient(self, coefficient: float) -> None:
        """设置当前训练步骤的梯度反转系数。"""

        self.grl.set_coefficient(coefficient)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """提取与 CNN、DANN 相同的128维共享特征。"""

        return self.backbone(x)

    def conditional_features(
        self,
        features: torch.Tensor,
        class_logits: torch.Tensor,
    ) -> torch.Tensor:
        """构造原始 CDAN 使用的多线性条件表示。"""

        # 按作者实现，条件映射使用停止梯度后的类别概率。
        class_probabilities = torch.softmax(class_logits, dim=1).detach()
        return self.multilinear_map(features, class_probabilities)

    def forward_domains(self, source_x: torch.Tensor, target_x: torch.Tensor):
        """骨干统计只由源域更新，两域条件表示共同经过一次域头。"""

        source_features = self.extract_features(source_x)
        # 目标域前向保留梯度，只禁止更新骨干 BN 的运行统计。
        with use_source_batch_norm(self.backbone):
            target_features = self.extract_features(target_x)
        source_class_logits = self.class_classifier(source_features)
        # 目标分类复用源域统计，避免新分类头 BN 再次混入目标域统计。
        with use_source_batch_norm(self.class_classifier):
            target_class_logits = self.class_classifier(target_features)
        source_conditioned = self.conditional_features(source_features, source_class_logits)
        target_conditioned = self.conditional_features(target_features, target_class_logits)
        mixed_conditioned = torch.cat([source_conditioned, target_conditioned], dim=0)
        mixed_domain_logits = self.domain_classifier(self.grl(mixed_conditioned))
        source_domain_logits, target_domain_logits = torch.split(
            mixed_domain_logits, [len(source_x), len(target_x)], dim=0
        )
        return source_class_logits, source_domain_logits, target_domain_logits

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.extract_features(x)
        class_logits = self.class_classifier(features)
        conditioned = self.conditional_features(features, class_logits)
        domain_logits = self.domain_classifier(self.grl(conditioned))
        if return_features:
            return class_logits, domain_logits, features
        return class_logits, domain_logits


# 保留简短别名，便于论文和代码中使用常见名称 CDAN。
CDAN = CNNCDAN


__all__ = ["CDAN", "CNNCDAN", "MultiLinearMap", "grl_schedule"]
