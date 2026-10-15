"""独立多尺度残差CNN-SE与传感器注意力编码器的分层对抗模型。"""

from __future__ import annotations

from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.autograd import Function


@contextmanager
def use_source_batch_norm(module: nn.Module):
    """目标域仅使用源域运行统计，退出时恢复各BN模式并保留梯度。"""

    states = [(layer, layer.training) for layer in module.modules()
              if isinstance(layer, nn.modules.batchnorm._BatchNorm)]
    try:
        for layer, _ in states:
            layer.eval()
        yield
    finally:
        for layer, training in states:
            layer.train(training)


class _GradientReversalFunction(Function):
    """前向恒等，反向仅对特征梯度取负并缩放。"""

    @staticmethod
    def forward(ctx, x: torch.Tensor, coefficient: float) -> torch.Tensor:
        ctx.coefficient = float(coefficient)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.coefficient * grad_output, None


class GradientReversal(nn.Module):
    """独立实现的可调梯度反转层。"""

    def __init__(self, coefficient: float = 0.0):
        super().__init__()
        self.coefficient = float(coefficient)

    def set_coefficient(self, coefficient: float) -> None:
        self.coefficient = float(coefficient)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradientReversalFunction.apply(x, self.coefficient)


def grl_schedule(progress: float) -> float:
    """按标准DANN公式在0到1之间调度GRL系数。"""

    progress = min(max(float(progress), 0.0), 1.0)
    return 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0


class SELayer(nn.Module):
    """仅供CNN分支使用的通道直接加权模块。"""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        if channels < 1 or reduction < 1:
            raise ValueError("通道数和SE缩减率必须大于等于1")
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
        """输入[B,C,S]，返回公共绘图接口需要的[B,C,1]权重。"""

        if x.ndim != 3 or x.shape[1] != self.channels:
            raise ValueError(f"SE输入应为[批次, {self.channels}, 传感器位置]")
        squeezed = self.squeeze(x).squeeze(-1)
        return self.excitation(squeezed).unsqueeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.channel_weights(x)


class MultiScaleResidualBlock(nn.Module):
    """沿传感器位置进行1/3/5多尺度卷积、SE重标定及残差融合。"""

    def __init__(
        self,
        in_channels: int,
        branch_channels: int,
        out_channels: int,
        se_reduction: int = 8,
    ):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv1d(in_channels, branch_channels, kernel_size=kernel, padding=kernel // 2)
            for kernel in (1, 3, 5)
        ])
        self.fusion = nn.Conv1d(branch_channels * 3, out_channels, kernel_size=1)
        self.batch_norm = nn.BatchNorm1d(out_channels)
        self.se = SELayer(out_channels, se_reduction)
        self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.activation = nn.ReLU()
        self.pool = nn.MaxPool1d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mixed = torch.cat([branch(x) for branch in self.branches], dim=1)
        transformed = self.se(self.batch_norm(self.fusion(mixed)))
        return self.pool(self.activation(transformed + self.shortcut(x)))


class CNNSEEncoder(nn.Module):
    """两个轻量多尺度残差块，输出128维CNN表示。"""

    def __init__(self, num_features: int = 8, dropout: float = 0.3, se_reduction: int = 8):
        super().__init__()
        self.blocks = nn.Sequential(
            MultiScaleResidualBlock(num_features, 16, 32, se_reduction),
            MultiScaleResidualBlock(32, 32, 64, se_reduction),
        )
        self.projection = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 卷积长度是传感器位置，并非原始采样时间。
        return self.projection(self.blocks(x.transpose(1, 2)))


class SensorAttentionBlock(nn.Module):
    """两个头的传感器自注意力及后归一化残差前馈结构。"""

    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(64, 2, dropout=dropout, batch_first=True)
        self.attention_dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(64)
        self.feed_forward = nn.Sequential(
            nn.Linear(64, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 64),
        )
        self.feed_forward_dropout = nn.Dropout(dropout)
        self.feed_forward_norm = nn.LayerNorm(64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention, _ = self.self_attention(x, x, x, need_weights=False)
        x = self.attention_norm(x + self.attention_dropout(attention))
        return self.feed_forward_norm(x + self.feed_forward_dropout(self.feed_forward(x)))


class SensorAttentionEncoder(nn.Module):
    """独立的逐传感器MLP与两层注意力编码器，不包含SE和BN。"""

    def __init__(self, num_features: int = 8, dropout: float = 0.3):
        super().__init__()
        self.sensor_encoder = nn.Sequential(
            nn.Linear(num_features, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU(),
        )
        self.blocks = nn.Sequential(SensorAttentionBlock(dropout), SensorAttentionBlock(dropout))
        self.projection = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.blocks(self.sensor_encoder(x))
        return self.projection(tokens.mean(dim=1))


class MultiLinearMap(nn.Module):
    """按类别分块展开概率与128维注意力表示的外积。"""

    def forward(self, features: torch.Tensor, probabilities: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or probabilities.ndim != 2:
            raise ValueError("注意力特征和类别概率应为二维张量")
        if len(features) != len(probabilities):
            raise ValueError("注意力特征和类别概率的批次大小必须一致")
        return torch.bmm(probabilities.unsqueeze(2), features.unsqueeze(1)).flatten(1)


class IndependentDualEncoderDANNCDAN(nn.Module):
    """CNN-SE和注意力独立编码、融合分类并分支执行全局与条件对齐。"""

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
        self.feature_dim = 128
        self.se_reduction = int(se_reduction)
        self.cnn_encoder = CNNSEEncoder(self.num_features, dropout, self.se_reduction)
        self.attention_encoder = SensorAttentionEncoder(self.num_features, dropout)
        self.fusion = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout))
        self.class_classifier = nn.Sequential(
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, self.num_classes),
        )
        self.global_domain_classifier = nn.Sequential(
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 2),
        )
        self.conditional_domain_classifier = nn.Sequential(
            nn.Linear(128 * self.num_classes, 128), nn.BatchNorm1d(128),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 2),
        )
        self.multilinear_map = MultiLinearMap()
        self.grl = GradientReversal()

    def set_grl_coefficient(self, coefficient: float) -> None:
        self.grl.set_coefficient(coefficient)

    def extract_branch_features(
        self, x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回CNN、注意力及融合表示；第一版仅处理固定完整传感器阵列。"""

        if x.ndim != 3 or x.shape[-1] != self.num_features:
            raise ValueError(f"输入应为[批次, 传感器数, {self.num_features}]")
        if x.shape[1] < 4:
            raise ValueError("两个最大池化块要求传感器数量至少为4")
        cnn_features = self.cnn_encoder(x)
        attention_features = self.attention_encoder(x)
        fused_features = self.fusion(torch.cat([cnn_features, attention_features], dim=1))
        return cnn_features, attention_features, fused_features

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.extract_branch_features(x)[-1]

    def conditional_features(
        self, attention_features: torch.Tensor, class_logits: torch.Tensor,
    ) -> torch.Tensor:
        """停止概率梯度，只让条件域梯度沿注意力表示反传。"""

        probabilities = class_logits.softmax(dim=1).detach()
        return self.multilinear_map(attention_features, probabilities)

    def forward_domains(self, source_x: torch.Tensor, target_x: torch.Tensor):
        """源域更新骨干BN，目标域复用运行统计，各域头仅前向一次。"""

        source_cnn, source_attention, source_features = self.extract_branch_features(source_x)
        with use_source_batch_norm(self.cnn_encoder):
            target_cnn, target_attention, target_features = self.extract_branch_features(target_x)
        source_class_logits = self.class_classifier(source_features)
        with use_source_batch_norm(self.class_classifier):
            target_class_logits = self.class_classifier(target_features)
        sizes = [len(source_x), len(target_x)]
        global_logits = self.global_domain_classifier(
            self.grl(torch.cat([source_cnn, target_cnn], dim=0))
        )
        source_global, target_global = torch.split(global_logits, sizes, dim=0)
        conditional = torch.cat([
            self.conditional_features(source_attention, source_class_logits),
            self.conditional_features(target_attention, target_class_logits),
        ], dim=0)
        conditional_logits = self.conditional_domain_classifier(self.grl(conditional))
        source_conditional, target_conditional = torch.split(conditional_logits, sizes, dim=0)
        return (source_class_logits, source_global, target_global,
                source_conditional, target_conditional)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.extract_features(x)
        logits = self.class_classifier(features)
        return (logits, features) if return_features else logits

    def parameter_counts(self) -> dict[str, int]:
        """记录容量用于比较，不据此推断性能收益。"""

        return {
            "total": sum(parameter.numel() for parameter in self.parameters()),
            "cnn_encoder": sum(parameter.numel() for parameter in self.cnn_encoder.parameters()),
            "attention_encoder": sum(
                parameter.numel() for parameter in self.attention_encoder.parameters()
            ),
        }
