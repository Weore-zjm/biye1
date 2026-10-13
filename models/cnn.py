"""基础一维卷积网络，不包含任何注意力或其他改进模块。"""

from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn


@contextmanager
def use_source_batch_norm(backbone: nn.Module):
    """目标域使用源域运行统计，保留梯度，并在退出时恢复各 BN 的模式。"""

    # 仅切换传入骨干或分类头的 BN，其余模块（包括 Dropout）保持原模式。
    states = [
        (module, module.training)
        for module in backbone.modules()
        if isinstance(module, nn.modules.batchnorm._BatchNorm)
    ]
    try:
        for module, _ in states:
            module.eval()
        yield
    finally:
        for module, training in states:
            module.train(training)


class CNN1DBackbone(nn.Module):
    """把电子鼻输入转换为128维共享深度特征。"""

    def __init__(self, num_features: int = 8, feature_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.num_features = num_features
        self.feature_dim = feature_dim

        # 输入转置后为 [批次, 8项特征, 传感器数量]。
        self.features = nn.Sequential(
            nn.Conv1d(num_features, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1),
        )

        # 全局池化得到128维向量，再投影为可替换骨干统一输出的共享特征。
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入形状为 [批次, 传感器数量, 8项特征]。"""

        if x.ndim != 3:
            raise ValueError(f"输入应为三维张量，实际形状为 {tuple(x.shape)}")
        if x.shape[-1] != self.num_features:
            raise ValueError(f"每个传感器应有 {self.num_features} 项特征，实际为 {x.shape[-1]} 项")
        x = x.transpose(1, 2)
        return self.projection(self.features(x))


class CNN1D(nn.Module):
    """使用源域有标签数据训练的普通 CNN 分类模型。"""

    def __init__(
        self,
        num_features: int = 8,
        num_classes: int = 6,
        feature_dim: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.backbone = CNN1DBackbone(num_features, feature_dim, dropout)
        # 分类头使用两层 FC，只在隐藏层后加入 BN，不改变输出 logit。
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """提取128维共享特征，供可视化或后续研究使用。"""

        return self.backbone(x)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.extract_features(x)
        class_logits = self.classifier(features)
        if return_features:
            return class_logits, features
        return class_logits
