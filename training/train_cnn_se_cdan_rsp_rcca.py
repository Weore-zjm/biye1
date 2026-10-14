"""CNN+SE+CDAN+RCCA+RSP 的独立训练与评估流程。"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import math
import os
import sys
from pathlib import Path
from typing import Iterator

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


# 支持直接运行 `python training/train_cnn_se_cdan_rsp_rcca.py`。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.cnn_se_cdan_rsp_rcca import (
    CNNSECDANRSPRCCA,
    grl_schedule,
    use_source_batch_norm,
)
from utils.common import (
    CACHE_PATHS,
    experiment_directories,
    learning_rate_factor,
    load_config,
    load_prepared,
    make_loader,
    parse_domain,
    portable_project_path,
    resolve_device,
    save_json,
    save_yaml,
    select_domains,
    set_seed,
    split_source_data,
    upsert_protocol_summary,
    validate_domain_split,
)
from utils.metrics import classification_metrics, predict_loader, validate_source
from utils.scaler import fit_source_scaler
from utils.visualization import plot_confusion, plot_history, plot_rcca_rsp_diagnostics


@dataclass(frozen=True)
class RCCARSPSettings:
    """集中保存RCCA/RSP的损失和数值稳定参数。"""

    domain_weight: float = 0.3
    rsp_weight: float = 0.1
    warmup_ratio: float = 0.1
    ema_decay: float = 0.99
    confidence_temperature: float = 1.0
    js_temperature: float = 0.1
    radius_temperature: float = 2.0
    drift_boost_kappa: float = 0.5
    prototype_quantile: float = 0.90
    reliability_minimum: float = 0.1
    reliable_min_count: int = 2
    effective_count_scale: float = 4.0
    margin_scale: float = 0.1
    margin_maximum: float = 0.2
    margin_weight: float = 1.0
    huber_delta: float = 0.2
    target_rsp_max_weight: float = 0.25
    epsilon: float = 1e-8
    radius_floor: float = 1e-4

    @classmethod
    def from_config(cls, config: dict) -> "RCCARSPSettings":
        """从 YAML 配置构造参数并检查基本取值范围。"""

        settings = cls(
            domain_weight=float(config.get("domain_loss_weight", 0.3)),
            rsp_weight=float(config.get("rsp_loss_weight", 0.1)),
            warmup_ratio=float(config.get("loss_warmup_ratio", 0.1)),
            ema_decay=float(config.get("ema_decay", 0.99)),
            confidence_temperature=float(config.get("confidence_temperature", 1.0)),
            js_temperature=float(config.get("reliability_js_temperature", 0.1)),
            radius_temperature=float(config.get("reliability_radius_temperature", 2.0)),
            drift_boost_kappa=float(config.get("drift_boost_kappa", 0.5)),
            prototype_quantile=float(config.get("prototype_quantile", 0.90)),
            reliability_minimum=float(config.get("reliability_minimum", 0.1)),
            reliable_min_count=int(config.get("reliable_min_count", 2)),
            effective_count_scale=float(config.get("effective_count_scale", 4.0)),
            margin_scale=float(config.get("rsp_margin_scale", 0.1)),
            margin_maximum=float(config.get("rsp_margin_maximum", 0.2)),
            margin_weight=float(config.get("rsp_margin_weight", 1.0)),
            huber_delta=float(config.get("rsp_huber_delta", 0.2)),
            target_rsp_max_weight=float(config.get("target_rsp_max_weight", 0.25)),
            epsilon=float(config.get("feature_norm_epsilon", 1e-8)),
            radius_floor=float(config.get("prototype_radius_floor", 1e-4)),
        )
        if settings.domain_weight < 0 or settings.rsp_weight < 0:
            raise ValueError("损失权重不能为负数")
        nonnegative_values = (
            settings.drift_boost_kappa,
            settings.margin_scale,
            settings.margin_maximum,
            settings.margin_weight,
            settings.target_rsp_max_weight,
        )
        if any(value < 0 for value in nonnegative_values):
            raise ValueError("增强、间隔和目标结构权重不能为负数")
        if not 0.0 <= settings.warmup_ratio < 1.0:
            raise ValueError("loss_warmup_ratio 必须位于[0, 1)范围")
        if not 0.0 <= settings.ema_decay < 1.0:
            raise ValueError("ema_decay 必须位于[0, 1)范围")
        if not 0.0 <= settings.reliability_minimum <= 1.0:
            raise ValueError("reliability_minimum 必须位于[0, 1]范围")
        if not 0.0 < settings.prototype_quantile <= 1.0:
            raise ValueError("prototype_quantile 必须位于(0, 1]范围")
        positive_values = (
            settings.confidence_temperature,
            settings.js_temperature,
            settings.radius_temperature,
            settings.effective_count_scale,
            settings.huber_delta,
            settings.epsilon,
            settings.radius_floor,
        )
        if any(value <= 0 for value in positive_values):
            raise ValueError("温度、尺度、Huber阈值和数值稳定参数必须大于0")
        if settings.reliable_min_count < 1:
            raise ValueError("reliable_min_count 必须大于等于1")
        return settings


@dataclass
class ReferenceStatistics:
    """源域训练子集产生的类别原型、半径和有效类别标记。"""

    prototypes: torch.Tensor
    radii: torch.Tensor
    active_classes: torch.Tensor


@dataclass
class RCCARSPTrainingState:
    """保存跨 epoch 使用的 EMA 参考模型和来源统计。"""

    reference_model: CNNSECDANRSPRCCA
    initialized: bool = False
    statistics: ReferenceStatistics | None = None
    global_step: int = 0


def _infinite(loader) -> Iterator:
    """循环读取数据，使源域与目标域加载器能够逐步配对。"""

    while True:
        yield from loader


def create_reference_model(model: CNNSECDANRSPRCCA) -> CNNSECDANRSPRCCA:
    """创建不参与反向传播的 EMA 参考模型。"""

    reference = deepcopy(model)
    reference.requires_grad_(False)
    reference.eval()
    return reference


@torch.no_grad()
def initialize_reference_model(
    model: CNNSECDANRSPRCCA,
    reference_model: CNNSECDANRSPRCCA,
) -> None:
    """在热身结束时用当前学生模型初始化 EMA 参考模型。"""

    reference_model.load_state_dict(model.state_dict())
    reference_model.requires_grad_(False)
    reference_model.eval()


@torch.no_grad()
def update_ema_reference(
    model: CNNSECDANRSPRCCA,
    reference_model: CNNSECDANRSPRCCA,
    decay: float,
) -> None:
    """只对参数做 EMA 更新，BN 缓冲在每个 epoch 单独同步。"""

    reference_parameters = dict(reference_model.named_parameters())
    for name, parameter in model.named_parameters():
        reference_parameter = reference_parameters[name]
        reference_parameter.mul_(decay).add_(parameter.detach(), alpha=1.0 - decay)
    reference_model.eval()


@torch.no_grad()
def sync_batch_norm_buffers(
    model: CNNSECDANRSPRCCA,
    reference_model: CNNSECDANRSPRCCA,
) -> None:
    """把学生模型的 BN 运行统计复制给参考模型。"""

    reference_modules = dict(reference_model.named_modules())
    for name, module in model.named_modules():
        if not isinstance(module, nn.modules.batchnorm._BatchNorm):
            continue
        reference_module = reference_modules[name]
        if module.running_mean is not None:
            reference_module.running_mean.copy_(module.running_mean)
        if module.running_var is not None:
            reference_module.running_var.copy_(module.running_var)
        if module.num_batches_tracked is not None:
            reference_module.num_batches_tracked.copy_(module.num_batches_tracked)


@torch.no_grad()
def build_source_reference_statistics(
    reference_model: CNNSECDANRSPRCCA,
    source_loader,
    device: torch.device,
    settings: RCCARSPSettings,
) -> ReferenceStatistics:
    """只用源域训练子集建立类别原型和类内半径。"""

    reference_model.eval()
    features_all: list[torch.Tensor] = []
    labels_all: list[torch.Tensor] = []
    for source_x, source_y in source_loader:
        features = reference_model.extract_features(source_x.to(device))
        normalized = reference_model.normalize_features(features)
        features_all.append(normalized)
        labels_all.append(source_y.to(device))

    normalized_features = torch.cat(features_all, dim=0)
    labels = torch.cat(labels_all, dim=0)
    prototypes = torch.zeros(
        reference_model.num_classes,
        reference_model.feature_dim,
        device=device,
    )
    radii = torch.full(
        (reference_model.num_classes,),
        settings.radius_floor,
        device=device,
    )
    active_classes = torch.zeros(
        reference_model.num_classes,
        dtype=torch.bool,
        device=device,
    )

    for class_index in range(reference_model.num_classes):
        class_features = normalized_features[labels == class_index]
        # 单样本无法稳定估计类内半径，因此不激活该类别的几何约束。
        if len(class_features) < 2:
            continue
        mean_feature = class_features.mean(dim=0, keepdim=True)
        prototype = F.normalize(mean_feature, dim=1, eps=settings.epsilon).squeeze(0)
        distances = ((class_features - prototype) ** 2).sum(dim=1)
        radius = torch.quantile(distances, settings.prototype_quantile)
        prototypes[class_index] = prototype
        radii[class_index] = radius.clamp_min(settings.radius_floor)
        active_classes[class_index] = True

    if not bool(active_classes.any()):
        raise RuntimeError("源域训练子集没有可建立原型的类别")
    return ReferenceStatistics(prototypes, radii, active_classes)


def post_warmup_ramp(progress: float, warmup_ratio: float) -> float:
    """把热身后的训练进度线性映射到0至1。"""

    if progress <= warmup_ratio:
        return 0.0
    return min((float(progress) - warmup_ratio) / (1.0 - warmup_ratio), 1.0)


def _jensen_shannon_divergence(
    first: torch.Tensor,
    second: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """逐样本计算两个离散概率分布的 Jensen-Shannon 散度。"""

    first = first.clamp_min(epsilon)
    second = second.clamp_min(epsilon)
    middle = 0.5 * (first + second)
    return 0.5 * (
        (first * (first.log() - middle.log())).sum(dim=1)
        + (second * (second.log() - middle.log())).sum(dim=1)
    )


def compute_reliability(
    student_probabilities: torch.Tensor,
    reference_probabilities: torch.Tensor,
    reference_features: torch.Tensor,
    statistics: ReferenceStatistics,
    settings: RCCARSPSettings,
) -> dict[str, torch.Tensor]:
    """计算目标样本可靠性、偏移增强和逐类覆盖因子。"""

    student_probabilities = student_probabilities.detach()
    reference_probabilities = reference_probabilities.detach()
    reference_features = reference_features.detach()
    predicted_classes = reference_probabilities.argmax(dim=1)

    all_distances = torch.cdist(
        reference_features,
        statistics.prototypes,
        p=2,
    ).square()
    inactive = ~statistics.active_classes
    geometry_distances = all_distances.masked_fill(inactive.unsqueeze(0), float("inf"))
    geometry_classes = geometry_distances.argmin(dim=1)

    row_indices = torch.arange(len(predicted_classes), device=predicted_classes.device)
    predicted_distances = all_distances[row_indices, predicted_classes]
    predicted_radii = statistics.radii[predicted_classes]
    relative_offset = F.relu(predicted_distances - predicted_radii) / (
        predicted_radii + settings.epsilon
    )

    entropy = -(
        reference_probabilities.clamp_min(settings.epsilon)
        * reference_probabilities.clamp_min(settings.epsilon).log()
    ).sum(dim=1)
    confidence = F.relu(1.0 - entropy / math.log(reference_probabilities.shape[1]))
    js_divergence = _jensen_shannon_divergence(
        student_probabilities,
        reference_probabilities,
        settings.epsilon,
    )
    stability = torch.exp(-js_divergence / settings.js_temperature)
    source_support = torch.exp(-relative_offset / settings.radius_temperature)
    geometry_agreement = predicted_classes == geometry_classes
    prediction_is_active = statistics.active_classes[predicted_classes]
    reliability = (
        confidence * stability * source_support * geometry_agreement * prediction_is_active
    ).detach().clamp(0.0, 1.0)

    enhancement = relative_offset * torch.exp(1.0 - relative_offset)
    drift_boost = (1.0 + settings.drift_boost_kappa * enhancement).detach()
    drift_boost = drift_boost.clamp(1.0, 1.0 + settings.drift_boost_kappa)

    class_count = reference_probabilities.shape[1]
    class_mask = F.one_hot(predicted_classes, num_classes=class_count).to(
        reference_probabilities.dtype
    )
    target_weights = (
        reliability.unsqueeze(1)
        * drift_boost.unsqueeze(1)
        * reference_probabilities
        * class_mask
    ).detach()
    structure_weights = (
        reliability.unsqueeze(1) * reference_probabilities * class_mask
    ).detach()

    coverage = torch.zeros(class_count, device=reference_probabilities.device)
    effective_counts = torch.zeros_like(coverage)
    for class_index in range(class_count):
        class_members = predicted_classes == class_index
        class_weights = target_weights[:, class_index]
        weight_sum = class_weights.sum()
        effective_count = weight_sum.square() / (
            class_weights.square().sum() + settings.epsilon
        )
        effective_counts[class_index] = effective_count
        reliable_count = (
            class_members & (reliability >= settings.reliability_minimum)
        ).sum()
        is_active = (
            bool(statistics.active_classes[class_index])
            and int(reliable_count.item()) >= settings.reliable_min_count
            and float(effective_count.item()) >= settings.reliable_min_count
        )
        if not is_active:
            continue
        mean_reliability = reliability[class_members].mean()
        coverage[class_index] = mean_reliability * torch.clamp(
            effective_count / settings.effective_count_scale,
            max=1.0,
        )

    return {
        "predicted_classes": predicted_classes.detach(),
        "relative_offset": relative_offset.detach(),
        "reliability": reliability.detach(),
        "drift_boost": drift_boost.detach(),
        "target_weights": target_weights.detach(),
        "structure_weights": structure_weights.detach(),
        "coverage": coverage.detach(),
        "effective_counts": effective_counts.detach(),
    }


def _balanced_domain_loss(
    source_logits: torch.Tensor,
    target_logits: torch.Tensor,
) -> torch.Tensor:
    """对源域和目标域分别求均值后各占一半。"""

    source_loss = F.cross_entropy(
        source_logits,
        torch.zeros(len(source_logits), dtype=torch.long, device=source_logits.device),
    )
    target_loss = F.cross_entropy(
        target_logits,
        torch.ones(len(target_logits), dtype=torch.long, device=target_logits.device),
    )
    return 0.5 * (source_loss + target_loss)


def compute_rcca_loss(
    model: CNNSECDANRSPRCCA,
    source_features: torch.Tensor,
    target_features: torch.Tensor,
    source_labels: torch.Tensor,
    source_reference_probabilities: torch.Tensor,
    target_reference_probabilities: torch.Tensor,
    reliability: dict[str, torch.Tensor],
    statistics: ReferenceStatistics,
    ramp: float,
    settings: RCCARSPSettings,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """计算共享域头上的全局与可靠条件域对齐损失。"""

    source_global, source_local = model.domain_features(
        source_features,
        source_reference_probabilities,
    )
    target_global, target_local = model.domain_features(
        target_features,
        target_reference_probabilities,
    )
    sizes = [len(source_global), len(target_global), len(source_local), len(target_local)]

    # 四种表示合并为一次域头前向，避免 BatchNorm 使用四套独立批统计。
    all_domain_features = torch.cat(
        [source_global, target_global, source_local, target_local],
        dim=0,
    )
    all_domain_logits = model.discriminate(all_domain_features)
    source_global_logits, target_global_logits, source_local_logits, target_local_logits = (
        torch.split(all_domain_logits, sizes, dim=0)
    )

    global_loss = _balanced_domain_loss(source_global_logits, target_global_logits)
    source_local_losses = F.cross_entropy(
        source_local_logits,
        torch.zeros(
            len(source_local_logits), dtype=torch.long, device=source_local_logits.device
        ),
        reduction="none",
    )
    target_local_losses = F.cross_entropy(
        target_local_logits,
        torch.ones(
            len(target_local_logits), dtype=torch.long, device=target_local_logits.device
        ),
        reduction="none",
    )

    active_count = statistics.active_classes.sum().clamp_min(1).to(source_features.dtype)
    local_loss = source_features.new_zeros(())
    target_weights = reliability["target_weights"]
    coverage = reliability["coverage"]
    for class_index in range(model.num_classes):
        if not bool(statistics.active_classes[class_index]):
            continue
        source_mask = source_labels == class_index
        class_target_weights = target_weights[:, class_index]
        if not bool(source_mask.any()) or float(class_target_weights.sum().item()) <= 0.0:
            continue
        source_part = source_local_losses[source_mask].mean()
        target_part = (
            class_target_weights * target_local_losses
        ).sum() / class_target_weights.sum().clamp_min(settings.epsilon)
        local_loss = local_loss + 0.5 * coverage[class_index] * (
            source_part + target_part
        )
    local_loss = local_loss / active_count

    mean_reliability = reliability["reliability"].mean()
    eta = (float(ramp) * mean_reliability).detach().clamp(0.0, 1.0)
    rcca_loss = (1.0 - eta) * global_loss + eta * local_loss

    source_domain_accuracy = (
        source_global_logits.argmax(dim=1) == 0
    ).float().mean()
    target_domain_accuracy = (
        target_global_logits.argmax(dim=1) == 1
    ).float().mean()
    # 两个域各占一半，避免不等量批次把普通准确率的机会水平推离50%。
    domain_accuracy = 0.5 * (source_domain_accuracy + target_domain_accuracy)
    return rcca_loss, {
        "global_loss": global_loss,
        "local_loss": local_loss,
        "eta": eta,
        "mean_reliability": mean_reliability.detach(),
        "mean_coverage": coverage.mean().detach(),
        "active_coverage_classes": (coverage > 0).sum().detach(),
        "domain_accuracy": domain_accuracy.detach(),
    }


def _huber_nonnegative(values: torch.Tensor, delta: float) -> torch.Tensor:
    """对非负残差应用逐元素 Huber 处罚。"""

    return torch.where(
        values <= delta,
        0.5 * values.square(),
        delta * (values - 0.5 * delta),
    )


def _prototype_margins(
    statistics: ReferenceStatistics,
    settings: RCCARSPSettings,
) -> torch.Tensor:
    """根据来源原型间距计算每个类别的有界间隔。"""

    class_count = len(statistics.radii)
    margins = torch.zeros(class_count, device=statistics.prototypes.device)
    if int(statistics.active_classes.sum().item()) < 2:
        return margins
    distances = torch.cdist(
        statistics.prototypes,
        statistics.prototypes,
        p=2,
    ).square()
    valid_pairs = statistics.active_classes.unsqueeze(0) & statistics.active_classes.unsqueeze(1)
    valid_pairs.fill_diagonal_(False)
    distances = distances.masked_fill(~valid_pairs, float("inf"))
    nearest = distances.min(dim=1).values
    margins[statistics.active_classes] = torch.clamp(
        settings.margin_scale * nearest[statistics.active_classes],
        max=settings.margin_maximum,
    )
    return margins.detach()


def _structure_penalties(
    normalized_features: torch.Tensor,
    assigned_classes: torch.Tensor,
    statistics: ReferenceStatistics,
    settings: RCCARSPSettings,
) -> torch.Tensor:
    """计算每个样本的半径越界与最近异类间隔处罚。"""

    all_distances = torch.cdist(
        normalized_features,
        statistics.prototypes,
        p=2,
    ).square()
    rows = torch.arange(len(assigned_classes), device=assigned_classes.device)
    assigned_distances = all_distances[rows, assigned_classes]
    excess = F.relu(assigned_distances - statistics.radii[assigned_classes])

    other_distances = all_distances.clone()
    other_distances[:, ~statistics.active_classes] = float("inf")
    other_distances[rows, assigned_classes] = float("inf")
    nearest_other = other_distances.min(dim=1).values
    margins = _prototype_margins(statistics, settings)
    violation = torch.where(
        torch.isfinite(nearest_other),
        F.relu(margins[assigned_classes] + assigned_distances - nearest_other),
        torch.zeros_like(assigned_distances),
    )
    return _huber_nonnegative(excess, settings.huber_delta) + settings.margin_weight * (
        _huber_nonnegative(violation, settings.huber_delta)
    )


def compute_rsp_loss(
    source_features: torch.Tensor,
    source_labels: torch.Tensor,
    target_features: torch.Tensor,
    reliability: dict[str, torch.Tensor],
    statistics: ReferenceStatistics,
    ramp: float,
    settings: RCCARSPSettings,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算来源真标签和可靠目标伪类别的 RSP 结构损失。"""

    active_count = statistics.active_classes.sum().clamp_min(1).to(source_features.dtype)
    source_loss = source_features.new_zeros(())
    for class_index in range(len(statistics.radii)):
        if not bool(statistics.active_classes[class_index]):
            continue
        source_mask = source_labels == class_index
        if not bool(source_mask.any()):
            continue
        assigned = torch.full(
            (int(source_mask.sum().item()),),
            class_index,
            dtype=torch.long,
            device=source_labels.device,
        )
        source_loss = source_loss + _structure_penalties(
            source_features[source_mask],
            assigned,
            statistics,
            settings,
        ).mean()
    source_loss = source_loss / active_count

    predicted_classes = reliability["predicted_classes"]
    target_penalties = _structure_penalties(
        target_features,
        predicted_classes,
        statistics,
        settings,
    )
    target_loss = target_features.new_zeros(())
    for class_index in range(len(statistics.radii)):
        if not bool(statistics.active_classes[class_index]):
            continue
        class_weights = reliability["structure_weights"][:, class_index]
        weight_sum = class_weights.sum()
        if float(weight_sum.item()) <= 0.0:
            continue
        weighted_mean = (class_weights * target_penalties).sum() / weight_sum.clamp_min(
            settings.epsilon
        )
        target_loss = target_loss + reliability["coverage"][class_index] * weighted_mean
    target_loss = target_loss / active_count

    target_weight = target_features.new_tensor(settings.target_rsp_max_weight * float(ramp))
    rsp_loss = source_loss + target_weight * target_loss
    return rsp_loss, source_loss, target_loss, target_weight


def compute_rcca_rsp_loss(
    model: CNNSECDANRSPRCCA,
    reference_model: CNNSECDANRSPRCCA,
    source_x: torch.Tensor,
    source_labels: torch.Tensor,
    target_x: torch.Tensor,
    statistics: ReferenceStatistics,
    progress: float,
    settings: RCCARSPSettings,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """计算 CE、RCCA 和 RSP；接口不接收目标域气体标签。"""

    source_raw = model.extract_features(source_x)
    # 目标域使用源域运行统计且保留梯度，避免把极端目标特征写入学生 BN。
    with use_source_batch_norm(model.backbone):
        target_raw = model.extract_features(target_x)
    source_logits = model.classify_features(source_raw)
    # 学生目标分类只复用源域统计；EMA 已处于评估模式，不更新任何 BN。
    with use_source_batch_norm(model.class_classifier):
        target_logits = model.classify_features(target_raw)
    source_features = model.normalize_features(source_raw)
    target_features = model.normalize_features(target_raw)

    with torch.no_grad():
        source_reference_raw = reference_model.extract_features(source_x)
        target_reference_raw = reference_model.extract_features(target_x)
        source_reference_logits = reference_model.classify_features(source_reference_raw)
        target_reference_logits = reference_model.classify_features(target_reference_raw)
        source_reference_probabilities = torch.softmax(
            source_reference_logits / settings.confidence_temperature,
            dim=1,
        )
        target_reference_probabilities = torch.softmax(
            target_reference_logits / settings.confidence_temperature,
            dim=1,
        )
        target_reference_features = reference_model.normalize_features(target_reference_raw)

    student_target_probabilities = torch.softmax(
        target_logits.detach() / settings.confidence_temperature,
        dim=1,
    )
    reliability = compute_reliability(
        student_target_probabilities,
        target_reference_probabilities,
        target_reference_features,
        statistics,
        settings,
    )
    ramp = post_warmup_ramp(progress, settings.warmup_ratio)
    rcca_loss, rcca_stats = compute_rcca_loss(
        model,
        source_features,
        target_features,
        source_labels,
        source_reference_probabilities,
        target_reference_probabilities,
        reliability,
        statistics,
        ramp,
        settings,
    )
    rsp_loss, rsp_source, rsp_target, target_rsp_weight = compute_rsp_loss(
        source_features,
        source_labels,
        target_features,
        reliability,
        statistics,
        ramp,
        settings,
    )
    class_loss = F.cross_entropy(source_logits, source_labels)
    weighted_rcca = settings.domain_weight * rcca_loss
    weighted_rsp = settings.rsp_weight * rsp_loss
    total_loss = class_loss + weighted_rcca + weighted_rsp
    return total_loss, {
        "source_logits": source_logits,
        "class_loss": class_loss,
        "rcca_loss": rcca_loss,
        "rcca_global_loss": rcca_stats["global_loss"],
        "rcca_local_loss": rcca_stats["local_loss"],
        "rsp_loss": rsp_loss,
        "rsp_source_loss": rsp_source,
        "rsp_target_loss": rsp_target,
        "weighted_rcca": weighted_rcca,
        "weighted_rsp": weighted_rsp,
        "target_rsp_weight": target_rsp_weight,
        "eta": rcca_stats["eta"],
        "mean_reliability": rcca_stats["mean_reliability"],
        "mean_coverage": rcca_stats["mean_coverage"],
        "active_coverage_classes": rcca_stats["active_coverage_classes"],
        "domain_accuracy": rcca_stats["domain_accuracy"],
    }


def train_one_epoch(
    model: CNNSECDANRSPRCCA,
    state: RCCARSPTrainingState,
    source_loader,
    source_reference_loader,
    target_loader,
    optimizer,
    scheduler,
    device: torch.device,
    total_steps: int,
    warmup_steps: int,
    settings: RCCARSPSettings,
) -> dict:
    """完成一轮热身或完整RCCA/RSP训练。"""

    model.train()
    source_iterator = _infinite(source_loader)
    target_iterator = _infinite(target_loader)
    steps = max(len(source_loader), len(target_loader))
    tracked_names = [
        "loss",
        "class_loss",
        "rcca_loss",
        "rcca_global_loss",
        "rcca_local_loss",
        "rsp_loss",
        "rsp_source_loss",
        "rsp_target_loss",
        "weighted_rcca",
        "weighted_rsp",
        "target_rsp_weight",
        "eta",
        "mean_reliability",
        "mean_coverage",
        "active_coverage_classes",
        "domain_accuracy",
    ]
    totals = {name: 0.0 for name in tracked_names}
    source_correct = 0
    source_count = 0

    for _ in range(steps):
        progress = state.global_step / max(total_steps - 1, 1)
        source_x, source_y = next(source_iterator)
        # 目标域标签被明确丢弃，训练只读取目标输入。
        target_x, _ = next(target_iterator)
        source_x = source_x.to(device)
        source_y = source_y.to(device)
        target_x = target_x.to(device)

        if state.global_step >= warmup_steps and not state.initialized:
            initialize_reference_model(model, state.reference_model)
            state.statistics = build_source_reference_statistics(
                state.reference_model,
                source_reference_loader,
                device,
                settings,
            )
            state.initialized = True

        optimizer.zero_grad(set_to_none=True)
        if not state.initialized:
            model.set_grl_coefficient(0.0)
            source_features = model.extract_features(source_x)
            source_logits = model.classify_features(source_features)
            total_loss = F.cross_entropy(source_logits, source_y)
            step_stats = {name: source_logits.new_zeros(()) for name in tracked_names}
            step_stats["loss"] = total_loss
            step_stats["class_loss"] = total_loss
            step_stats["source_logits"] = source_logits
        else:
            coefficient = grl_schedule(progress)
            model.set_grl_coefficient(coefficient)
            if state.statistics is None:
                raise RuntimeError("EMA 已初始化但来源原型尚未建立")
            total_loss, step_stats = compute_rcca_rsp_loss(
                model,
                state.reference_model,
                source_x,
                source_y,
                target_x,
                state.statistics,
                progress,
                settings,
            )
            step_stats["loss"] = total_loss

        total_loss.backward()
        optimizer.step()
        scheduler.step()
        if state.initialized:
            update_ema_reference(model, state.reference_model, settings.ema_decay)

        for name in tracked_names:
            totals[name] += float(step_stats[name].detach().item())
        source_logits = step_stats["source_logits"]
        source_correct += (source_logits.argmax(dim=1) == source_y).sum().item()
        source_count += len(source_y)
        state.global_step += 1

    return {
        **{name: value / steps for name, value in totals.items()},
        "accuracy": source_correct / source_count,
        "grl_coefficient": model.grl.coefficient,
        "effective_adversarial_strength": (
            settings.domain_weight * model.grl.coefficient
        ),
        "warmup_complete": state.initialized,
    }


def _checkpoint_reference_payload(
    state: RCCARSPTrainingState,
    source_reference_loader,
    device: torch.device,
    settings: RCCARSPSettings,
) -> dict:
    """在 EMA 副本上重建参照量，使保存的参数和几何统计一致。"""

    if not state.initialized:
        raise RuntimeError("RCCA/RSP尚未启用，不能保存最终最佳权重")
    # 不同步或修改在线 EMA；副本的参数与 BN 缓冲就是本次快照的坐标系。
    snapshot_reference = create_reference_model(state.reference_model)
    cuda_devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    # 加载器迭代也可能消耗随机数，保存快照不能改变后续训练的随机序列。
    with torch.random.fork_rng(devices=cuda_devices):
        statistics = build_source_reference_statistics(
            snapshot_reference, source_reference_loader, device, settings
        )
    return {
        "reference_initialized": True,
        "reference_statistics_global_step": state.global_step,
        "reference_model_state": {
            name: value.detach().cpu().clone()
            for name, value in snapshot_reference.state_dict().items()
        },
        "source_prototypes": statistics.prototypes.detach().cpu().clone(),
        "source_radii": statistics.radii.detach().cpu().clone(),
        "active_source_classes": statistics.active_classes.detach().cpu().clone(),
    }


def run_cnn_se_cdan_rsp_rcca(config: dict) -> dict:
    """运行一组源域到目标域的RCCA/RSP漂移补偿实验。"""

    config = dict(config)
    settings = RCCARSPSettings.from_config(config)
    dataset_name = str(config["dataset"])
    source_domains = [int(value) for value in config["source_domains"]]
    target_domain = int(config["target_domain"])
    validate_domain_split(source_domains, target_domain)
    seed = int(config.get("seed", 42))
    epochs = int(config.get("epochs", 50))
    if epochs < 1:
        raise ValueError("epochs 必须大于等于1")
    set_seed(seed)

    data = load_prepared(CACHE_PATHS[dataset_name])
    source_train_idx, source_val_idx = split_source_data(
        data,
        source_domains,
        float(config.get("val_size", 0.2)),
        seed,
    )
    target_idx = select_domains(data, [target_domain])
    x_scaled, scaler = fit_source_scaler(data.x, source_train_idx)

    checkpoint_dir, result_dir, run_name = experiment_directories(
        dataset_name,
        "cnn_se_cdan_rsp_rcca",
        source_domains,
        target_domain,
    )
    checkpoint_path = checkpoint_dir / "best.pt"
    batch_size = int(config.get("batch_size", 128))
    workers = int(config.get("num_workers", 0))
    source_train_loader = make_loader(
        x_scaled, data.y, source_train_idx, batch_size, True, workers, seed
    )
    source_reference_loader = make_loader(
        x_scaled, data.y, source_train_idx, batch_size, False, workers, seed
    )
    source_val_loader = make_loader(
        x_scaled, data.y, source_val_idx, batch_size, False, workers, seed
    )
    # 训练加载器使用占位标签，目标真实气体标签只保留给最终评估加载器。
    target_placeholder_labels = np.zeros_like(data.y)
    target_train_loader = make_loader(
        x_scaled,
        target_placeholder_labels,
        target_idx,
        batch_size,
        True,
        workers,
        seed + 1,
    )
    target_eval_loader = make_loader(
        x_scaled, data.y, target_idx, batch_size, False, workers, seed
    )

    device = resolve_device(str(config.get("device", "auto")))
    model = CNNSECDANRSPRCCA(
        num_classes=data.num_classes,
        dropout=float(config.get("dropout", 0.3)),
        se_reduction=int(config.get("se_reduction", 8)),
        feature_norm_epsilon=settings.epsilon,
    ).to(device)
    reference_model = create_reference_model(model).to(device)
    state = RCCARSPTrainingState(reference_model=reference_model)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(config.get("learning_rate", 0.01)),
        momentum=float(config.get("momentum", 0.9)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )
    steps_per_epoch = max(len(source_train_loader), len(target_train_loader))
    total_steps = max(epochs * steps_per_epoch, 1)
    warmup_steps = min(int(math.ceil(total_steps * settings.warmup_ratio)), total_steps - 1)
    lr_gamma = float(config.get("lr_decay_gamma", 10.0))
    lr_power = float(config.get("lr_decay_power", 0.75))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: learning_rate_factor(
            step / max(total_steps - 1, 1),
            lr_gamma,
            lr_power,
        ),
    )

    patience = int(config.get("patience", 12))
    best_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    history: list[dict] = []

    print(f"CNN+SE+CDAN+RCCA+RSP实验：{dataset_name} {run_name}")
    print(
        f"设备：{device}；源域训练/验证：{len(source_train_idx)}/{len(source_val_idx)}；"
        f"目标域：{len(target_idx)}；热身步骤：{warmup_steps}/{total_steps}"
    )
    for epoch in range(epochs):
        if state.initialized:
            sync_batch_norm_buffers(model, state.reference_model)
            state.statistics = build_source_reference_statistics(
                state.reference_model,
                source_reference_loader,
                device,
                settings,
            )
        train_stats = train_one_epoch(
            model,
            state,
            source_train_loader,
            source_reference_loader,
            target_train_loader,
            optimizer,
            scheduler,
            device,
            total_steps,
            warmup_steps,
            settings,
        )
        val_stats = validate_source(model, source_val_loader, device)
        row = {
            "epoch": epoch + 1,
            "train_loss": train_stats["loss"],
            "class_loss": train_stats["class_loss"],
            "rcca_loss": train_stats["rcca_loss"],
            "rcca_global_loss": train_stats["rcca_global_loss"],
            "rcca_local_loss": train_stats["rcca_local_loss"],
            "rsp_loss": train_stats["rsp_loss"],
            "rsp_source_loss": train_stats["rsp_source_loss"],
            "rsp_target_loss": train_stats["rsp_target_loss"],
            "weighted_rcca": train_stats["weighted_rcca"],
            "weighted_rsp": train_stats["weighted_rsp"],
            "target_rsp_weight": train_stats["target_rsp_weight"],
            "train_accuracy": train_stats["accuracy"],
            "domain_accuracy": train_stats["domain_accuracy"],
            "eta": train_stats["eta"],
            "mean_reliability": train_stats["mean_reliability"],
            "mean_coverage": train_stats["mean_coverage"],
            "active_coverage_classes": train_stats["active_coverage_classes"],
            "grl_coefficient": train_stats["grl_coefficient"],
            "effective_adversarial_strength": train_stats[
                "effective_adversarial_strength"
            ],
            "warmup_complete": train_stats["warmup_complete"],
            "val_loss": val_stats["loss"],
            "val_accuracy": val_stats["accuracy"],
            "val_macro_f1": val_stats["macro_f1"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"轮次 {epoch + 1:03d}/{epochs:03d} "
            f"总损失={row['train_loss']:.4f} "
            f"CE={row['class_loss']:.4f} "
            f"RCCA={row['rcca_loss']:.4f} "
            f"RSP={row['rsp_loss']:.4f} "
            f"可靠率={row['mean_reliability']:.4f} "
            f"验证F1={row['val_macro_f1']:.4f} "
            f"学习率={row['learning_rate']:.6f}"
        )

        # 纯 CE 热身轮次只记录指标，不选择最佳权重，也不累计早停次数。
        # 混合轮次只要已实际执行RCCA/RSP损失的优化步骤，就允许参与选择。
        if not train_stats["warmup_complete"]:
            continue
        if val_stats["macro_f1"] > best_f1:
            best_f1 = val_stats["macro_f1"]
            best_epoch = epoch + 1
            stale_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_type": "cnn_se_cdan_rsp_rcca",
                    "num_classes": data.num_classes,
                    "label_names": data.label_names,
                    "best_epoch": best_epoch,
                    "best_source_val_macro_f1": best_f1,
                    "global_step": state.global_step,
                    "reference_snapshot_from_best_student": False,
                    "selection_phase": "rcca_rsp",
                    **_checkpoint_reference_payload(
                        state, source_reference_loader, device, settings
                    ),
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
            if patience > 0 and stale_epochs >= patience:
                print(f"源域验证F1连续{patience}轮没有提升，提前停止")
                break

    if best_epoch == 0:
        # 不读取目录中上次运行遗留的 best.pt，也不退回纯 CE 权重。
        raise RuntimeError("本次训练没有选出RCCA/RSP启用后的有效最佳权重")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    y_true, y_pred, features = predict_loader(model, target_eval_loader, device)
    target_metrics = classification_metrics(y_true, y_pred, data.label_names)

    resolved_config = {
        **config,
        "model": "cnn_se_cdan_rsp_rcca",
        "source_domains": source_domains,
        "target_domain": target_domain,
        "device_used": str(device),
        "checkpoint_dir": portable_project_path(checkpoint_dir),
        "result_dir": portable_project_path(result_dir),
    }
    joblib.dump(scaler, checkpoint_dir / "scaler.joblib")
    save_yaml(resolved_config, checkpoint_dir / "config.yaml")
    save_yaml(resolved_config, result_dir / "config.yaml")
    save_json(history, result_dir / "history.json")
    np.savez_compressed(
        result_dir / "split_indices.npz",
        source_train=source_train_idx,
        source_val=source_val_idx,
        target=target_idx,
    )
    np.savez_compressed(
        result_dir / "target_features.npz",
        features=features.astype(np.float32),
        y_true=y_true,
        y_pred=y_pred,
        sample_ids=data.sample_ids[target_idx],
    )
    pd.DataFrame(
        {
            "sample_id": data.sample_ids[target_idx],
            "domain": data.domains[target_idx],
            "true_index": y_true,
            "true_label": [data.label_names[index] for index in y_true],
            "predicted_index": y_pred,
            "predicted_label": [data.label_names[index] for index in y_pred],
        }
    ).to_csv(result_dir / "predictions.csv", index=False, encoding="utf-8-sig")

    result = {
        "dataset": dataset_name,
        "model": "cnn_se_cdan_rsp_rcca",
        "source_domains": source_domains,
        "target_domain": target_domain,
        "best_epoch": best_epoch,
        "best_source_val_macro_f1": best_f1,
        "target_metrics": target_metrics,
    }
    save_json(result, result_dir / "metrics.json")
    plot_history(history, result_dir / "training_curve.png")
    plot_rcca_rsp_diagnostics(history, result_dir / "loss_diagnostics.png")
    plot_confusion(
        target_metrics["confusion_matrix"],
        data.label_names,
        result_dir / "confusion_matrix.png",
    )
    print(
        f"目标域准确率={target_metrics['accuracy']:.4f}，"
        f"宏平均F1={target_metrics['macro_f1']:.4f}"
    )
    print(f"模型权重：{checkpoint_dir}")
    print(f"实验结果：{result_dir}")
    # 单次训练自动补齐论文图；批量协议会设置环境变量并统一控制绘图与重试。
    skip_figures = os.environ.get("GRADUATION_SKIP_AUTO_FIGURES") == "1"
    defer_figures = os.environ.get("GRADUATION_DEFER_FIGURES") == "1"
    if not skip_figures and not defer_figures:
        try:
            from scripts.generate_figures import generate_run_figures

            generate_run_figures(
                result_dir,
                device_name=str(config.get("device", "auto")),
            )
        except Exception as error:
            # 绘图失败不能抹掉已经完成的训练、权重和指标。
            print(f"警告：自动补图失败，可稍后使用 generate_figures.py 重试：{error}")
    return result


def _apply_optional_overrides(config: dict, args: argparse.Namespace) -> dict:
    """使用命令行参数覆盖少量常用配置。"""

    for value, key in (
        (args.epochs, "epochs"),
        (args.batch_size, "batch_size"),
        (args.learning_rate, "learning_rate"),
        (args.seed, "seed"),
        (args.device, "device"),
    ):
        if value is not None:
            config[key] = value
    return config


def main() -> None:
    """解析命令行参数并开始一组RCCA/RSP实验。"""

    parser = argparse.ArgumentParser(
        description="训练 CNN+SE+CDAN+RCCA+RSP漂移补偿模型"
    )
    parser.add_argument("--config", required=True, help="例如 configs/uci_setting1.yaml")
    parser.add_argument("--source", nargs="+", required=True, help="例如 B1；可填写多个")
    parser.add_argument("--target", required=True, help="例如 B2")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    args = parser.parse_args()

    config = load_config(args.config)
    config["source_domains"] = [parse_domain(value) for value in args.source]
    config["target_domain"] = parse_domain(args.target)
    config = _apply_optional_overrides(config, args)
    result = run_cnn_se_cdan_rsp_rcca(config)
    upsert_protocol_summary(config, result)


if __name__ == "__main__":
    main()
