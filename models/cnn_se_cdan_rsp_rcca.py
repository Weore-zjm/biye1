"""完全自包含的 CNN+SE+CDAN+RCCA+RSP 网络结构。"""

from __future__ import annotations

from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.autograd import Function
from torch.nn import functional as F


@contextmanager
def use_source_batch_norm(module: nn.Module):
    """临时让目标域前向复用源域 BN 运行统计，同时保留梯度。"""

    states = [
        (child, child.training)
        for child in module.modules()
        if isinstance(child, nn.modules.batchnorm._BatchNorm)
    ]
    try:
        for child, _ in states:
            child.eval()
        yield
    finally:
        for child, training in states:
            child.train(training)


class _GradientReversalFunction(Function):
    """前向保持特征不变，反向按系数反转梯度。"""

    @staticmethod
    def forward(ctx, x: torch.Tensor, coefficient: float) -> torch.Tensor:
        ctx.coefficient = float(coefficient)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.coefficient * grad_output, None


class GradientReversal(nn.Module):
    """训练过程中可动态调整系数的梯度反转层。"""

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


class SELayer(nn.Module):
    """为一维卷积特征图计算0到1之间的通道权重。"""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        if channels < 1:
            raise ValueError("channels 必须大于等于1")
        if reduction < 1:
            raise ValueError("reduction 必须大于等于1")
        self.channels = int(channels)
        self.reduction = int(reduction)
        hidden_channels = max(self.channels // self.reduction, 1)
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(self.channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, self.channels),
            nn.Sigmoid(),
        )

    def channel_weights(self, x: torch.Tensor) -> torch.Tensor:
        """返回形状为[批次, 通道数, 1]的通道权重。"""

        if x.ndim != 3:
            raise ValueError(f"SELayer 输入应为三维张量，实际形状为{tuple(x.shape)}")
        if x.shape[1] != self.channels:
            raise ValueError(
                f"SELayer 应接收{self.channels}个通道，实际为{x.shape[1]}个"
            )
        squeezed = self.squeeze(x).squeeze(-1)
        return self.excitation(squeezed).unsqueeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.channel_weights(x)


class CNNSEBackbone(nn.Module):
    """三层一维 CNN 与三个 SELayer 组成的128维共享特征骨干。"""

    def __init__(
        self,
        num_features: int = 8,
        feature_dim: int = 128,
        dropout: float = 0.3,
        se_reduction: int = 8,
    ):
        super().__init__()
        self.num_features = int(num_features)
        self.feature_dim = int(feature_dim)
        self.se_reduction = int(se_reduction)
        self.features = nn.Sequential(
            nn.Conv1d(num_features, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            SELayer(32, se_reduction),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            SELayer(64, se_reduction),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            SELayer(128, se_reduction),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入形状为[批次, 传感器数量, 8项特征]。"""

        if x.ndim != 3:
            raise ValueError(f"输入应为三维张量，实际形状为{tuple(x.shape)}")
        if x.shape[-1] != self.num_features:
            raise ValueError(
                f"每个传感器应有{self.num_features}项特征，实际为{x.shape[-1]}项"
            )
        return self.projection(self.features(x.transpose(1, 2)))


class MultiLinearMap(nn.Module):
    """计算类别概率与共享特征的逐样本外积。"""

    def forward(
        self,
        features: torch.Tensor,
        class_probabilities: torch.Tensor,
    ) -> torch.Tensor:
        if features.ndim != 2 or class_probabilities.ndim != 2:
            raise ValueError("特征和类别概率都必须是二维张量")
        if features.shape[0] != class_probabilities.shape[0]:
            raise ValueError("特征和类别概率的批次大小必须一致")
        outer_product = torch.bmm(
            class_probabilities.unsqueeze(2),
            features.unsqueeze(1),
        )
        return outer_product.reshape(len(features), -1)


class CNNSECDANRSPRCCA(nn.Module):
    """为源域分类、RCCA条件对齐和RSP结构保护提供独立接口。"""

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
        self.class_classifier = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
        self.multilinear_map = MultiLinearMap()
        self.grl = GradientReversal(0.0)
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
        self.grl.set_coefficient(coefficient)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def normalize_features(self, features: torch.Tensor) -> torch.Tensor:
        """RCCA和RSP使用单位化特征，分类器仍使用原始128维特征。"""

        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError(
                f"特征应为[批次, {self.feature_dim}]，实际形状为{tuple(features.shape)}"
            )
        return F.normalize(features, p=2, dim=1, eps=self.feature_norm_epsilon)

    def classify_features(self, features: torch.Tensor) -> torch.Tensor:
        return self.class_classifier(features)

    def domain_features(
        self,
        normalized_features: torch.Tensor,
        reference_probabilities: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """构造均匀类别全局表示和参考概率条件表示。"""

        expected = (len(normalized_features), self.num_classes)
        if reference_probabilities.ndim != 2 or reference_probabilities.shape != expected:
            raise ValueError(
                f"参考类别概率应为{expected}，实际为{tuple(reference_probabilities.shape)}"
            )
        probabilities = reference_probabilities.detach()
        uniform = torch.full_like(probabilities, 1.0 / self.num_classes)
        global_features = self.multilinear_map(normalized_features, uniform)
        conditional_features = self.multilinear_map(normalized_features, probabilities)
        return global_features, conditional_features

    def discriminate(self, domain_features: torch.Tensor) -> torch.Tensor:
        return self.domain_classifier(self.grl(domain_features))

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.extract_features(x)
        class_logits = self.classify_features(features)
        normalized = self.normalize_features(features)
        probabilities = torch.softmax(class_logits, dim=1).detach()
        _, conditional = self.domain_features(normalized, probabilities)
        domain_logits = self.discriminate(conditional)
        if return_features:
            return class_logits, domain_logits, features
        return class_logits, domain_logits


__all__ = [
    "CNNSEBackbone",
    "CNNSECDANRSPRCCA",
    "GradientReversal",
    "MultiLinearMap",
    "SELayer",
    "grl_schedule",
    "use_source_batch_norm",
]
