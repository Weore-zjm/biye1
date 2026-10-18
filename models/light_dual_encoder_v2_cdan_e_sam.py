"""带分支尺度归一化的轻量双编码器V2 CDAN+E模型。"""

from __future__ import annotations

from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.autograd import Function


@contextmanager
def use_source_batch_norm(module: nn.Module):
    """目标域前向复用源域BN运行统计，同时保留参数梯度。"""

    states = [
        (layer, layer.training)
        for layer in module.modules()
        if isinstance(layer, nn.modules.batchnorm._BatchNorm)
    ]
    try:
        for layer, _ in states:
            layer.eval()
        yield
    finally:
        for layer, training in states:
            layer.train(training)


class _GradientReversalFunction(Function):
    """前向保持输入不变，反向对梯度取反并缩放。"""

    @staticmethod
    def forward(ctx, x: torch.Tensor, coefficient: float) -> torch.Tensor:
        ctx.coefficient = float(coefficient)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.coefficient * grad_output, None


class GradientReversal(nn.Module):
    """支持动态系数的梯度反转层。"""

    def __init__(self, coefficient: float = 0.0):
        super().__init__()
        self.coefficient = float(coefficient)

    def set_coefficient(self, coefficient: float) -> None:
        self.coefficient = float(coefficient)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradientReversalFunction.apply(x, self.coefficient)


def grl_schedule(progress: float) -> float:
    """按照标准DANN公式把对抗系数从0平滑增加到1。"""

    progress = min(max(float(progress), 0.0), 1.0)
    return 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0


class MultiScaleResidualBlock(nn.Module):
    """使用1、3、5卷积核提取不同范围的传感器响应组合。"""

    def __init__(self, in_channels: int, branch_channels: int, out_channels: int):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Conv1d(
                in_channels,
                branch_channels,
                kernel_size=kernel,
                padding=kernel // 2,
            )
            for kernel in (1, 3, 5)
        )
        self.fusion = nn.Conv1d(branch_channels * 3, out_channels, kernel_size=1)
        self.batch_norm = nn.BatchNorm1d(out_channels)
        self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.activation = nn.ReLU()
        self.pool = nn.MaxPool1d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mixed = torch.cat([branch(x) for branch in self.branches], dim=1)
        transformed = self.batch_norm(self.fusion(mixed))
        return self.pool(self.activation(transformed + self.shortcut(x)))


class MultiScaleCNNEncoder(nn.Module):
    """不含SE的两层轻量多尺度残差卷积编码器。"""

    def __init__(self, num_features: int = 8, dropout: float = 0.3):
        super().__init__()
        self.blocks = nn.Sequential(
            MultiScaleResidualBlock(num_features, 16, 32),
            MultiScaleResidualBlock(32, 32, 64),
        )
        self.projection = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 卷积长度轴表示传感器位置，不是原始采样时间。
        return self.projection(self.blocks(x.transpose(1, 2)))


class SensorAttentionBlock(nn.Module):
    """单层双头传感器自注意力及残差前馈模块。"""

    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(
            embed_dim=64,
            num_heads=2,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(64)
        self.feed_forward = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
        )
        self.feed_forward_dropout = nn.Dropout(dropout)
        self.feed_forward_norm = nn.LayerNorm(64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention, _ = self.self_attention(x, x, x, need_weights=False)
        x = self.attention_norm(x + self.attention_dropout(attention))
        return self.feed_forward_norm(x + self.feed_forward_dropout(self.feed_forward(x)))


class SensorIdentityAttentionEncoder(nn.Module):
    """利用传感器位置嵌入区分阵列中的不同器件位置。"""

    def __init__(
        self,
        num_sensors: int,
        num_features: int = 8,
        dropout: float = 0.3,
    ):
        super().__init__()
        if num_sensors < 1:
            raise ValueError("传感器数量必须大于等于1")
        self.num_sensors = int(num_sensors)
        self.sensor_encoder = nn.Sequential(
            nn.Linear(num_features, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
        )
        self.sensor_identity = nn.Embedding(self.num_sensors, 64)
        self.attention_block = SensorAttentionBlock(dropout)
        self.projection = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != self.num_sensors:
            raise ValueError(
                f"模型需要{self.num_sensors}个传感器，实际输入为{x.shape[1]}个"
            )
        positions = torch.arange(self.num_sensors, device=x.device)
        tokens = self.sensor_encoder(x) + self.sensor_identity(positions).unsqueeze(0)
        tokens = self.attention_block(tokens)
        return self.projection(tokens.mean(dim=1))


class ScaleAlignedGatedFusion(nn.Module):
    """先统一两分支尺度，再进行逐维门控融合。"""

    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.cnn_normalization = nn.LayerNorm(128)
        self.attention_normalization = nn.LayerNorm(128)
        self.gate = nn.Sequential(nn.Linear(256, 128), nn.Sigmoid())
        self.output_normalization = nn.LayerNorm(128)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        cnn_features: torch.Tensor,
        attention_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cnn_aligned = self.cnn_normalization(cnn_features)
        attention_aligned = self.attention_normalization(attention_features)
        gate = self.gate(torch.cat([cnn_aligned, attention_aligned], dim=1))
        fused = gate * cnn_aligned + (1.0 - gate) * attention_aligned
        fused = self.dropout(self.output_normalization(fused))
        return cnn_aligned, attention_aligned, fused, gate


class MultiLinearMap(nn.Module):
    """计算128维融合特征与类别概率的外积条件表示。"""

    def forward(self, features: torch.Tensor, probabilities: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or probabilities.ndim != 2:
            raise ValueError("融合特征与类别概率都必须是二维张量")
        if len(features) != len(probabilities):
            raise ValueError("融合特征与类别概率的批次大小必须一致")
        return torch.bmm(probabilities.unsqueeze(2), features.unsqueeze(1)).flatten(1)


class LightDualEncoderV2CDANESAM(nn.Module):
    """分支尺度对齐、门控融合及紧凑CDAN+E域头。"""

    def __init__(
        self,
        num_features: int = 8,
        num_classes: int = 6,
        num_sensors: int = 16,
        dropout: float = 0.3,
        entropy_epsilon: float = 1e-5,
    ):
        super().__init__()
        if num_features < 1 or num_classes < 2:
            raise ValueError("特征数量必须为正数，类别数量必须大于等于2")
        if entropy_epsilon <= 0.0:
            raise ValueError("熵计算epsilon必须大于0")
        self.num_features = int(num_features)
        self.num_classes = int(num_classes)
        self.num_sensors = int(num_sensors)
        self.feature_dim = 128
        self.entropy_epsilon = float(entropy_epsilon)

        self.cnn_encoder = MultiScaleCNNEncoder(self.num_features, dropout)
        self.attention_encoder = SensorIdentityAttentionEncoder(
            self.num_sensors,
            self.num_features,
            dropout,
        )
        self.fusion = ScaleAlignedGatedFusion(dropout)
        self.class_classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, self.num_classes),
        )
        self.multilinear_map = MultiLinearMap()
        self.grl = GradientReversal()
        conditional_dim = self.feature_dim * self.num_classes
        self.domain_classifier = nn.Sequential(
            nn.Linear(conditional_dim, 64),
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

    def feature_parameters(self):
        """返回SAM优化的编码器、融合层和分类器参数。"""

        modules = (
            self.cnn_encoder,
            self.attention_encoder,
            self.fusion,
            self.class_classifier,
        )
        for module in modules:
            yield from module.parameters()

    def extract_branch_features(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回尺度对齐后的两路特征、融合特征和门控权重。"""

        if x.ndim != 3 or x.shape[-1] != self.num_features:
            raise ValueError(
                f"输入应为[批次, 传感器数, {self.num_features}]，实际为{tuple(x.shape)}"
            )
        if x.shape[1] != self.num_sensors:
            raise ValueError(
                f"模型需要{self.num_sensors}个传感器，实际输入为{x.shape[1]}个"
            )
        if self.num_sensors < 4:
            raise ValueError("两次最大池化要求传感器数量至少为4")
        cnn_features = self.cnn_encoder(x)
        attention_features = self.attention_encoder(x)
        return self.fusion(cnn_features, attention_features)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.extract_branch_features(x)[2]

    def conditional_features(
        self,
        features: torch.Tensor,
        class_logits: torch.Tensor,
    ) -> torch.Tensor:
        """停止条件概率梯度，使域条件映射只更新融合特征。"""

        probabilities = class_logits.softmax(dim=1).detach()
        return self.multilinear_map(features, probabilities)

    def entropy_weights(self, class_logits: torch.Tensor) -> torch.Tensor:
        """计算CDAN+E权重，并按当前GRL系数反转熵分支梯度。"""

        probabilities = class_logits.softmax(dim=1)
        entropy = -(
            probabilities * torch.log(probabilities.clamp_min(self.entropy_epsilon))
        ).sum(dim=1)
        reversed_entropy = _GradientReversalFunction.apply(
            entropy,
            self.grl.coefficient,
        )
        return 1.0 + torch.exp(-reversed_entropy)

    def forward_domains(
        self,
        source_x: torch.Tensor,
        target_x: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """源域更新分类统计，目标域复用统计，两域合并通过一次域头。"""

        source_cnn, source_attention, source_features, source_gate = (
            self.extract_branch_features(source_x)
        )
        with use_source_batch_norm(self.cnn_encoder):
            target_cnn, target_attention, target_features, target_gate = (
                self.extract_branch_features(target_x)
            )
        source_class_logits = self.class_classifier(source_features)
        with use_source_batch_norm(self.class_classifier):
            target_class_logits = self.class_classifier(target_features)

        source_conditioned = self.conditional_features(
            source_features,
            source_class_logits,
        )
        target_conditioned = self.conditional_features(
            target_features,
            target_class_logits,
        )
        sizes = [len(source_x), len(target_x)]
        domain_logits = self.domain_classifier(
            self.grl(torch.cat([source_conditioned, target_conditioned], dim=0))
        )
        source_domain_logits, target_domain_logits = torch.split(
            domain_logits,
            sizes,
            dim=0,
        )
        return {
            "source_class_logits": source_class_logits,
            "target_class_logits": target_class_logits,
            "source_domain_logits": source_domain_logits,
            "target_domain_logits": target_domain_logits,
            "source_entropy_weights": self.entropy_weights(source_class_logits),
            "target_entropy_weights": self.entropy_weights(target_class_logits),
            "source_features": source_features,
            "target_features": target_features,
            "source_gate": source_gate,
            "target_gate": target_gate,
            "source_cnn_features": source_cnn,
            "target_cnn_features": target_cnn,
            "source_attention_features": source_attention,
            "target_attention_features": target_attention,
        }

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.extract_features(x)
        class_logits = self.class_classifier(features)
        return (class_logits, features) if return_features else class_logits

    def parameter_counts(self) -> dict[str, int]:
        """返回各组成部分的参数量，供容量审查使用。"""

        return {
            "total": sum(parameter.numel() for parameter in self.parameters()),
            "cnn_encoder": sum(
                parameter.numel() for parameter in self.cnn_encoder.parameters()
            ),
            "attention_encoder": sum(
                parameter.numel() for parameter in self.attention_encoder.parameters()
            ),
            "fusion": sum(parameter.numel() for parameter in self.fusion.parameters()),
            "domain_classifier": sum(
                parameter.numel() for parameter in self.domain_classifier.parameters()
            ),
        }


__all__ = [
    "GradientReversal",
    "LightDualEncoderV2CDANESAM",
    "MultiLinearMap",
    "MultiScaleResidualBlock",
    "ScaleAlignedGatedFusion",
    "SensorAttentionBlock",
    "SensorIdentityAttentionEncoder",
    "grl_schedule",
    "use_source_batch_norm",
]
