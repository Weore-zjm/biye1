"""使用 RCCA+RSP 候选损失训练的 CNN+SELayer+DANN 网络结构。"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from models.cnn_cdan import MultiLinearMap
from models.cnn_dann import GradientReversal, grl_schedule
from models.cnn_se import CNNSEBackbone


class CNNSEDANNRCCARSP(nn.Module):
    """为 RCCA 与 RSP 提供分类、几何和条件域判别接口。"""

    def __init__(
        self,
        num_features: int = 8,
        num_classes: int = 6,
        feature_dim: int = 128,
        dropout: float = 0.3,
        se_reduction: int = 8,
        feature_norm_epsilon: float = 1e-8,
    ):
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes 必须大于等于2")
        if feature_norm_epsilon <= 0:
            raise ValueError("feature_norm_epsilon 必须大于0")

        self.num_classes = int(num_classes)
        self.feature_dim = int(feature_dim)
        self.feature_norm_epsilon = float(feature_norm_epsilon)
        self.backbone = CNNSEBackbone(
            num_features=num_features,
            feature_dim=feature_dim,
            dropout=dropout,
            se_reduction=se_reduction,
        )
        # 分类头使用原始特征，经两层 FC 和一层 BN 输出类别 logit。
        self.class_classifier = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
        self.multilinear_map = MultiLinearMap()
        self.grl = GradientReversal(0.0)

        # 全局和条件分支都映射为“类别数×特征维数”，因此共用同一个域头。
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
        """提取供分类器使用的原始128维共享特征。"""

        return self.backbone(x)

    def normalize_features(self, features: torch.Tensor) -> torch.Tensor:
        """将特征归一化到单位球面，供 RCCA 和 RSP 使用。"""

        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError(
                f"特征应为[批次, {self.feature_dim}]，实际形状为{tuple(features.shape)}"
            )
        return F.normalize(features, p=2, dim=1, eps=self.feature_norm_epsilon)

    def classify_features(self, features: torch.Tensor) -> torch.Tensor:
        """使用未归一化特征计算气体类别 logit。"""

        return self.class_classifier(features)

    def domain_features(
        self,
        normalized_features: torch.Tensor,
        reference_probabilities: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """构造全局域表示和类别条件域表示。"""

        if reference_probabilities.ndim != 2:
            raise ValueError("参考类别概率必须为二维张量")
        if reference_probabilities.shape != (
            normalized_features.shape[0],
            self.num_classes,
        ):
            raise ValueError(
                "参考类别概率形状必须与批次大小和类别数一致，"
                f"实际为{tuple(reference_probabilities.shape)}"
            )

        # 两个域都使用相同定义的概率向量，避免标签形式产生域识别捷径。
        probabilities = reference_probabilities.detach()
        uniform = torch.full_like(probabilities, 1.0 / self.num_classes)
        global_features = self.multilinear_map(normalized_features, uniform)
        conditional_features = self.multilinear_map(normalized_features, probabilities)
        return global_features, conditional_features

    def discriminate(self, domain_features: torch.Tensor) -> torch.Tensor:
        """经 GRL 和共享域判别器输出源域/目标域两个 logits。"""

        return self.domain_classifier(self.grl(domain_features))

    def forward(self, x: torch.Tensor, return_features: bool = False):
        """保持与现有评估、预测和特征导出工具兼容。"""

        features = self.extract_features(x)
        class_logits = self.classify_features(features)
        normalized = self.normalize_features(features)
        probabilities = torch.softmax(class_logits, dim=1).detach()
        _, conditional = self.domain_features(normalized, probabilities)
        domain_logits = self.discriminate(conditional)
        if return_features:
            return class_logits, domain_logits, features
        return class_logits, domain_logits


__all__ = ["CNNSEDANNRCCARSP", "grl_schedule"]
