"""自包含的传感器图注意力与条件域对抗网络，不依赖其他模型。"""

from __future__ import annotations

from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.autograd import Function


def grl_schedule(progress: float) -> float:
    """在对抗阶段将梯度反转系数从0平滑增加至接近1。"""

    progress = min(max(float(progress), 0.0), 1.0)
    return 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0


class _GradientReversalFunction(Function):
    """前向恒等，反向乘以负系数。"""

    @staticmethod
    def forward(ctx, x: torch.Tensor, coefficient: float) -> torch.Tensor:
        ctx.coefficient = coefficient
        return x.view_as(x)

    @staticmethod
    def backward(ctx, gradient: torch.Tensor):
        return -ctx.coefficient * gradient, None


class GradientReversal(nn.Module):
    """供训练过程动态设置系数的GRL。"""

    def __init__(self, coefficient: float = 1.0):
        super().__init__()
        self.coefficient = float(coefficient)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradientReversalFunction.apply(x, self.coefficient)


@contextmanager
def use_source_batch_norm(module: nn.Module):
    """目标前向只读取源域BN运行统计，退出或异常时恢复原模式。"""

    modules = [item for item in module.modules() if isinstance(item, nn.modules.batchnorm._BatchNorm)]
    modes = [item.training for item in modules]
    try:
        for item in modules:
            item.eval()
        yield
    finally:
        for item, mode in zip(modules, modes):
            item.train(mode)


def build_source_graph(
    source_train_x: torch.Tensor,
    neighbors: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """只接收源域训练子集，输出绝对相关均值和固定布尔邻接矩阵。"""

    x = torch.as_tensor(source_train_x, dtype=torch.float64).detach()
    if x.ndim != 3 or x.shape[0] < 2 or x.shape[1] < 2 or x.shape[2] != 8:
        raise ValueError("构图输入必须为至少2个源域训练样本的 [N,S,8] 数组")
    if isinstance(neighbors, bool) or not isinstance(neighbors, int) or neighbors < 1:
        raise ValueError("graph_neighbors 必须为正整数")
    if not torch.isfinite(x).all():
        raise ValueError("构图输入包含非有限数值")
    sensors = x.shape[1]
    # 每一项特征分别沿样本维计算相关，避免混合不同物理含义的特征。
    centered = x - x.mean(dim=0, keepdim=True)
    norms = centered.square().sum(dim=0).sqrt()
    products = torch.einsum("nsf,ntf->stf", centered, centered)
    denominator = norms[:, None, :] * norms[None, :, :]
    correlations = torch.where(
        denominator > 0.0,
        products / denominator.clamp_min(torch.finfo(x.dtype).tiny),
        torch.zeros_like(products),
    ).clamp(-1.0, 1.0)
    similarity = correlations.abs().mean(dim=-1)
    adjacency = torch.eye(sensors, dtype=torch.bool, device=x.device)
    scores = similarity.cpu().tolist()
    for receiver in range(sensors):
        candidates = [node for node in range(sensors) if node != receiver and scores[receiver][node] > 0.0]
        # 同分时显式按节点编号排序，不依赖设备上的topk并列顺序。
        candidates.sort(key=lambda node: (-scores[receiver][node], node))
        for sender in candidates[:min(neighbors, sensors - 1)]:
            adjacency[receiver, sender] = True
    adjacency = adjacency | adjacency.T
    return similarity.to(dtype=torch.float32), adjacency


class GraphAttentionBlock(nn.Module):
    """两个32维头的加性GAT，接残差、LayerNorm和ELU。"""

    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.num_heads = 2
        self.head_dim = 32
        self.projection = nn.Linear(64, 64, bias=False)
        self.receiver_attention = nn.Parameter(torch.empty(2, 32))
        self.sender_attention = nn.Parameter(torch.empty(2, 32))
        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(64)
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.xavier_uniform_(self.receiver_attention)
        nn.init.xavier_uniform_(self.sender_attention)

    def forward(
        self, x: torch.Tensor, adjacency: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """返回更新后的节点及Dropout前的邻居归一化注意力。"""

        batch, sensors, _ = x.shape
        values = self.projection(x).reshape(batch, sensors, 2, 32).transpose(1, 2)
        receiver = (values * self.receiver_attention[None, :, None, :]).sum(dim=-1)
        sender = (values * self.sender_attention[None, :, None, :]).sum(dim=-1)
        scores = nn.functional.leaky_relu(receiver.unsqueeze(-1) + sender.unsqueeze(-2), 0.2)
        scores = scores.masked_fill(~adjacency[None, None, :, :], float("-inf"))
        attention = scores.softmax(dim=-1)
        messages = torch.matmul(self.attention_dropout(attention), values)
        messages = messages.transpose(1, 2).contiguous().reshape(batch, sensors, 64)
        output = nn.functional.elu(self.norm(x + self.output_dropout(messages)))
        return output, attention


class SensorGATCDAN(nn.Module):
    """每个样本一张传感器图，输出128维表示并进行条件域对抗。"""

    def __init__(self, num_classes: int = 6, dropout: float = 0.3, num_sensors: int = 16):
        super().__init__()
        if num_sensors < 2 or num_classes < 2:
            raise ValueError("传感器和类别数量均必须至少为2")
        self.num_sensors = int(num_sensors)
        self.num_classes = int(num_classes)
        self.register_buffer("adjacency", torch.eye(num_sensors, dtype=torch.bool))
        self.register_buffer("graph_ready", torch.tensor(False))
        self.node_encoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU())
        self.graph_blocks = nn.ModuleList([GraphAttentionBlock(dropout), GraphAttentionBlock(dropout)])
        self.feature_projection = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Dropout(dropout))
        self.class_classifier = nn.Sequential(
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
        self.domain_classifier = nn.Sequential(
            nn.Linear(128 * num_classes, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 2),
        )
        self.grl = GradientReversal()

    def set_graph(self, adjacency: torch.Tensor) -> None:
        """安装包含自环、无向且与节点数一致的固定图。"""

        adjacency = torch.as_tensor(adjacency, device=self.adjacency.device)
        if adjacency.dtype != torch.bool or adjacency.shape != self.adjacency.shape:
            raise ValueError("邻接矩阵必须为与传感器数量一致的布尔方阵")
        if not torch.equal(adjacency, adjacency.T) or not adjacency.diag().all():
            raise ValueError("邻接矩阵必须无向且包含全部自环")
        self.adjacency.copy_(adjacency)
        self.graph_ready.fill_(True)

    def set_grl_coefficient(self, coefficient: float) -> None:
        """设置当前步骤的梯度反转系数。"""

        self.grl.coefficient = float(coefficient)

    def _encode(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """按固定图编码，禁止使用尚未拟合的默认占位图。"""

        if x.ndim != 3 or x.shape[1:] != (self.num_sensors, 8) or len(x) == 0:
            raise ValueError(f"输入必须为非空的 [B,{self.num_sensors},8]")
        if not self.graph_ready.item():
            raise RuntimeError("尚未安装源域训练图，请先set_graph或严格加载检查点")
        nodes = self.node_encoder(x)
        weights = []
        for block in self.graph_blocks:
            nodes, attention = block(nodes, self.adjacency)
            weights.append(attention)
        return self.feature_projection(nodes.mean(dim=1)), weights

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """返回与统一导出工具兼容的128维特征。"""

        return self._encode(x)[0]

    def extract_attention_weights(self, x: torch.Tensor) -> list[torch.Tensor]:
        """返回两层的 [B,2,S,S] 注意力，绘图调用前应切换到eval。"""

        return self._encode(x)[1]

    @staticmethod
    def conditional_representation(features: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """类别概率停止梯度，外积中仅特征接收域对抗梯度。"""

        probabilities = logits.softmax(dim=1).detach()
        return torch.bmm(probabilities.unsqueeze(2), features.unsqueeze(1)).flatten(start_dim=1)

    def forward_domains(self, source_x: torch.Tensor, target_x: torch.Tensor):
        """源域更新分类BN，拼接双域条件表示后只调用一次域头。"""

        source_features = self.extract_features(source_x)
        target_features = self.extract_features(target_x)
        source_logits = self.class_classifier(source_features)
        with use_source_batch_norm(self.class_classifier):
            target_logits = self.class_classifier(target_features)
        source_conditional = self.conditional_representation(source_features, source_logits)
        target_conditional = self.conditional_representation(target_features, target_logits)
        mixed = torch.cat([source_conditional, target_conditional], dim=0)
        domains = self.domain_classifier(self.grl(mixed))
        return source_logits, domains[:len(source_x)], domains[len(source_x):]

    def forward(self, x: torch.Tensor, return_features: bool = False):
        """默认返回分类结果，可同时返回128维表示。"""

        features = self.extract_features(x)
        logits = self.class_classifier(features)
        return (logits, features) if return_features else logits
