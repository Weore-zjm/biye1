"""加入一维 SE 通道注意力的 CNN 分类模型。"""

from __future__ import annotations

import torch
from torch import nn


class SELayer(nn.Module):
    """通过压缩和激励为一维特征图的每个通道计算权重。"""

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
        """返回形状为 [批次, 通道数, 1] 的通道权重。"""

        if x.ndim != 3:
            raise ValueError(f"SELayer 输入应为三维张量，实际形状为 {tuple(x.shape)}")
        if x.shape[1] != self.channels:
            raise ValueError(
                f"SELayer 应接收 {self.channels} 个通道，实际为 {x.shape[1]} 个"
            )
        squeezed = self.squeeze(x).squeeze(-1)
        return self.excitation(squeezed).unsqueeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """使用直接乘法重新标定通道，不添加残差连接。"""

        return x * self.channel_weights(x)


class CNNSEBackbone(nn.Module):
    """在三个卷积模块中加入 SELayer，并输出128维共享特征。"""

    def __init__(
        self,
        num_features: int = 8,
        feature_dim: int = 128,
        dropout: float = 0.3,
        se_reduction: int = 8,
    ):
        super().__init__()
        self.num_features = num_features
        self.feature_dim = feature_dim
        self.se_reduction = se_reduction

        # 每个 SE 层都位于 BatchNorm 之后、ReLU 之前，并采用直接加权。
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
        """输入形状为 [批次, 传感器数量, 8项特征]。"""

        if x.ndim != 3:
            raise ValueError(f"输入应为三维张量，实际形状为 {tuple(x.shape)}")
        if x.shape[-1] != self.num_features:
            raise ValueError(
                f"每个传感器应有 {self.num_features} 项特征，实际为 {x.shape[-1]} 项"
            )
        x = x.transpose(1, 2)
        return self.projection(self.features(x))


class CNNSE(nn.Module):
    """以加入 SELayer 的 CNN 骨干完成气体分类。"""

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
        # 分类头与普通 CNN 保持一致，便于公平比较 SE 的作用。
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
