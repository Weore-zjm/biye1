"""共享传感器底座、响应/关系双分支以及 DANN+CDAN 域对齐模型。"""

from __future__ import annotations

from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.autograd import Function


@contextmanager
def use_source_batch_norm(module: nn.Module):
    """目标域前向复用源域 BN 运行统计，并在退出后恢复原训练模式。"""

    states = [
        (submodule, submodule.training)
        for submodule in module.modules()
        if isinstance(submodule, nn.modules.batchnorm._BatchNorm)
    ]
    try:
        for submodule, _ in states:
            submodule.eval()
        yield
    finally:
        for submodule, training in states:
            submodule.train(training)


class _GradientReversalFunction(Function):
    """梯度反转层的底层自动求导实现。"""

    @staticmethod
    def forward(ctx, x: torch.Tensor, coefficient: float) -> torch.Tensor:
        ctx.coefficient = float(coefficient)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.coefficient * grad_output, None


class GradientReversal(nn.Module):
    """前向保持不变、反向乘以负系数的梯度反转模块。"""

    def __init__(self, coefficient: float = 0.0):
        super().__init__()
        self.coefficient = float(coefficient)

    def set_coefficient(self, coefficient: float) -> None:
        self.coefficient = float(coefficient)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradientReversalFunction.apply(x, self.coefficient)


def grl_schedule(progress: float) -> float:
    """按照标准 DANN 公式把训练进度映射为 GRL 系数。"""

    progress = min(max(float(progress), 0.0), 1.0)
    return 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0


class SELayer(nn.Module):
    """沿有效传感器汇聚，对共享MLP的特征通道进行直接加权。"""

    def __init__(self, channels: int = 64, reduction: int = 8):
        super().__init__()
        if channels < 1 or reduction < 1:
            raise ValueError("通道数和SE缩减率必须大于等于1")
        self.channels = int(channels)
        self.reduction = int(reduction)
        self.excitation = nn.Sequential(
            nn.Linear(self.channels, max(self.channels // self.reduction, 1)),
            nn.ReLU(),
            nn.Linear(max(self.channels // self.reduction, 1), self.channels),
            nn.Sigmoid(),
        )

    def channel_weights(
        self,
        x: torch.Tensor,
        sensor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """输入为[B,S,C]，返回与公共绘图兼容的[B,C,1]权重。"""

        if x.ndim != 3 or x.shape[-1] != self.channels or x.shape[1] < 1:
            raise ValueError(f"SE输入应为[批次, 非空传感器数, {self.channels}]")
        if sensor_mask is None:
            mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        else:
            if sensor_mask.shape != x.shape[:2]:
                raise ValueError("SE传感器掩码形状与输入不匹配")
            mask = sensor_mask.to(device=x.device, dtype=torch.bool)
        if torch.any(mask.sum(dim=1) == 0):
            raise ValueError("每个样本至少需要一个有效传感器")
        valid_tokens = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        denominator = mask.sum(dim=1, keepdim=True).to(dtype=x.dtype)
        squeezed = valid_tokens.sum(dim=1) / denominator
        return self.excitation(squeezed).unsqueeze(-1)

    def forward(
        self,
        x: torch.Tensor,
        sensor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weights = self.channel_weights(x, sensor_mask).transpose(1, 2)
        output = x * weights
        if sensor_mask is not None:
            mask = sensor_mask.to(device=x.device, dtype=torch.bool)
            output = output.masked_fill(~mask.unsqueeze(-1), 0.0)
        return output


class SensorAttentionBlock(nn.Module):
    """在传感器 token 之间建模关系的轻量后归一化注意力块。"""

    def __init__(
        self,
        embedding_dim: int = 64,
        num_heads: int = 2,
        feed_forward_dim: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(
            embedding_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(embedding_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, feed_forward_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(feed_forward_dim, embedding_dim),
        )
        self.feed_forward_dropout = nn.Dropout(dropout)
        self.feed_forward_norm = nn.LayerNorm(embedding_dim)

    def forward(self, x: torch.Tensor, sensor_mask: torch.Tensor) -> torch.Tensor:
        """仅让有效传感器作为注意力的键和值。"""

        attention_output, _ = self.self_attention(
            x,
            x,
            x,
            key_padding_mask=~sensor_mask,
            need_weights=False,
        )
        x = self.attention_norm(x + self.attention_dropout(attention_output))
        feed_forward_output = self.feed_forward(x)
        x = self.feed_forward_norm(x + self.feed_forward_dropout(feed_forward_output))
        return x.masked_fill(~sensor_mask.unsqueeze(-1), 0.0)


class MultiLinearMap(nn.Module):
    """计算关系特征与停止梯度类别概率的外积条件表示。"""

    def forward(
        self,
        features: torch.Tensor,
        class_probabilities: torch.Tensor,
    ) -> torch.Tensor:
        if features.ndim != 2 or class_probabilities.ndim != 2:
            raise ValueError("关系特征和类别概率都必须为二维张量")
        if features.shape[0] != class_probabilities.shape[0]:
            raise ValueError("关系特征和类别概率的批次大小必须一致")
        batch_size = features.shape[0]
        outer_product = torch.bmm(
            class_probabilities.unsqueeze(2),
            features.unsqueeze(1),
        )
        return outer_product.reshape(batch_size, -1)


class SharedDualBranchDANNCDAN(nn.Module):
    """共享逐传感器底座并同时执行全局与条件域对齐的双分支模型。"""

    def __init__(
        self,
        num_features: int = 8,
        num_classes: int = 6,
        dropout: float = 0.3,
        se_reduction: int = 8,
    ):
        super().__init__()
        self.num_features = int(num_features)
        self.num_classes = int(num_classes)
        self.sensor_feature_dim = 64
        self.feature_dim = 128
        self.se_reduction = int(se_reduction)

        # 每个传感器共享同一个 MLP，不使用 BN，也不加入传感器身份编码。
        self.sensor_encoder = nn.Sequential(
            nn.Linear(self.num_features, 32),
            nn.ReLU(),
            nn.Linear(32, self.sensor_feature_dim),
            nn.ReLU(),
        )
        # 共享底座只加入一次SE，响应和关系分支读取相同的加权token。
        self.shared_se = SELayer(self.sensor_feature_dim, self.se_reduction)
        self.relationship_blocks = nn.ModuleList(
            [
                SensorAttentionBlock(
                    embedding_dim=self.sensor_feature_dim,
                    num_heads=2,
                    feed_forward_dim=128,
                    dropout=dropout,
                )
                for _ in range(2)
            ]
        )

        self.class_classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, self.num_classes),
        )

        # 全局域头仅在首个64维隐藏层后使用一层BN。
        self.global_domain_classifier = nn.Sequential(
            nn.Linear(self.sensor_feature_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 2),
        )

        conditional_dim = self.sensor_feature_dim * self.num_classes
        self.conditional_domain_classifier = nn.Sequential(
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
        self.multilinear_map = MultiLinearMap()
        self.grl = GradientReversal(0.0)

    def set_grl_coefficient(self, coefficient: float) -> None:
        """同步设置全局和条件域支路共用的 GRL 系数。"""

        self.grl.set_coefficient(coefficient)

    def _validated_mask(
        self,
        x: torch.Tensor,
        sensor_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """检查输入与可选传感器掩码，并返回布尔有效掩码。"""

        if x.ndim != 3:
            raise ValueError(f"输入应为三维张量，实际形状为 {tuple(x.shape)}")
        if x.shape[-1] != self.num_features:
            raise ValueError(
                f"每个传感器应有 {self.num_features} 项特征，实际为 {x.shape[-1]} 项"
            )
        if x.shape[1] < 1:
            raise ValueError("每个样本至少需要一个传感器")
        if sensor_mask is None:
            return torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        if sensor_mask.shape != x.shape[:2]:
            raise ValueError(
                "sensor_mask 应为 [批次, 传感器数量]，"
                f"实际形状为 {tuple(sensor_mask.shape)}"
            )
        mask = sensor_mask.to(device=x.device, dtype=torch.bool)
        if torch.any(mask.sum(dim=1) == 0):
            raise ValueError("每个样本至少需要一个有效传感器")
        return mask

    @staticmethod
    def _valid_mean_pool(x: torch.Tensor, sensor_mask: torch.Tensor) -> torch.Tensor:
        """只对有效传感器求均值，避免填充位置影响表示。"""

        weights = sensor_mask.unsqueeze(-1).to(dtype=x.dtype)
        denominator = weights.sum(dim=1).clamp_min(1.0)
        return (x * weights).sum(dim=1) / denominator

    def extract_branch_features(
        self,
        x: torch.Tensor,
        sensor_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回共享 token、响应表示、关系表示和128维融合特征。"""

        mask = self._validated_mask(x, sensor_mask)
        shared_tokens = self.sensor_encoder(x)
        shared_tokens = shared_tokens.masked_fill(~mask.unsqueeze(-1), 0.0)
        shared_tokens = self.shared_se(shared_tokens, mask)
        response_features = self._valid_mean_pool(shared_tokens, mask)

        relationship_tokens = shared_tokens
        for block in self.relationship_blocks:
            relationship_tokens = block(relationship_tokens, mask)
        relationship_features = self._valid_mean_pool(relationship_tokens, mask)
        fused_features = torch.cat([response_features, relationship_features], dim=1)
        return shared_tokens, response_features, relationship_features, fused_features

    def extract_features(
        self,
        x: torch.Tensor,
        sensor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """提取供分类、评估和可视化使用的128维融合特征。"""

        return self.extract_branch_features(x, sensor_mask)[-1]

    def conditional_features(
        self,
        relationship_features: torch.Tensor,
        class_logits: torch.Tensor,
    ) -> torch.Tensor:
        """构造 `关系表示 × 停止梯度类别概率` 的条件域表示。"""

        class_probabilities = torch.softmax(class_logits, dim=1).detach()
        return self.multilinear_map(relationship_features, class_probabilities)

    def forward_domains(
        self,
        source_x: torch.Tensor,
        target_x: torch.Tensor,
        source_mask: torch.Tensor | None = None,
        target_mask: torch.Tensor | None = None,
    ):
        """完成一次源/目标双域前向，并让每个域头只执行一次混合批前向。"""

        _, source_response, source_relationship, source_features = self.extract_branch_features(
            source_x,
            source_mask,
        )
        _, target_response, target_relationship, target_features = self.extract_branch_features(
            target_x,
            target_mask,
        )

        source_class_logits = self.class_classifier(source_features)
        # 目标域需要类别概率构造条件表示，但不得更新分类头的 BN 运行统计。
        with use_source_batch_norm(self.class_classifier):
            target_class_logits = self.class_classifier(target_features)

        mixed_response = torch.cat([source_response, target_response], dim=0)
        mixed_global_logits = self.global_domain_classifier(self.grl(mixed_response))
        source_global_logits, target_global_logits = torch.split(
            mixed_global_logits,
            [len(source_x), len(target_x)],
            dim=0,
        )

        source_conditioned = self.conditional_features(
            source_relationship,
            source_class_logits,
        )
        target_conditioned = self.conditional_features(
            target_relationship,
            target_class_logits,
        )
        mixed_conditioned = torch.cat([source_conditioned, target_conditioned], dim=0)
        mixed_conditional_logits = self.conditional_domain_classifier(
            self.grl(mixed_conditioned)
        )
        source_conditional_logits, target_conditional_logits = torch.split(
            mixed_conditional_logits,
            [len(source_x), len(target_x)],
            dim=0,
        )
        return (
            source_class_logits,
            source_global_logits,
            target_global_logits,
            source_conditional_logits,
            target_conditional_logits,
        )

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
        sensor_mask: torch.Tensor | None = None,
    ):
        features = self.extract_features(x, sensor_mask)
        class_logits = self.class_classifier(features)
        if return_features:
            return class_logits, features
        return class_logits


__all__ = [
    "GradientReversal",
    "MultiLinearMap",
    "SELayer",
    "SensorAttentionBlock",
    "SharedDualBranchDANNCDAN",
    "grl_schedule",
    "use_source_batch_norm",
]
