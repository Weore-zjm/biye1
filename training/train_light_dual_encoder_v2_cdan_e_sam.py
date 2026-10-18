"""轻量双编码器 CDAN+E+SAM 的独立训练、评估与保存流程。"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import math
import sys
from pathlib import Path
from typing import Iterator

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn


# 支持直接运行 `python training/train_light_dual_encoder_v2_cdan_e_sam.py`。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.light_dual_encoder_v2_cdan_e_sam import (
    LightDualEncoderV2CDANESAM,
    grl_schedule,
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
from utils.visualization import (
    plot_confusion,
    plot_history,
    plot_light_dual_diagnostics,
)


MODEL_FULL = "light_dual_encoder_v2_cdan_e_sam"
ALLOWED_DOMAIN_WEIGHTS = {0.1, 0.2, 0.3}


def _infinite(loader) -> Iterator:
    """循环读取训练批次，保证每个优化步骤都能获得数据。"""

    while True:
        yield from loader


@contextmanager
def suspend_batch_norm_updates(*modules: nn.Module):
    """保持训练批统计参与归一化，但暂时禁止重复更新运行统计。"""

    states = []
    for module in modules:
        for layer in module.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                states.append((layer, layer.track_running_stats))
                # 关闭运行统计跟踪后，训练前向仍使用当前批统计，但不会更新
                # running_mean、running_var或num_batches_tracked。
                layer.track_running_stats = False
    try:
        yield
    finally:
        for layer, track_running_stats in states:
            layer.track_running_stats = track_running_stats


class SAMClassificationPerturbation:
    """只根据源域分类风险构造SAM参数扰动，不负责最终优化步骤。"""

    def __init__(self, parameters, rho: float = 0.05, epsilon: float = 1e-12):
        self.parameters = [parameter for parameter in parameters if parameter.requires_grad]
        self.rho = float(rho)
        self.epsilon = float(epsilon)
        self.perturbations: dict[torch.nn.Parameter, torch.Tensor] = {}
        if self.rho < 0.0:
            raise ValueError("SAM rho不能为负数")

    def gradient_norm(self) -> torch.Tensor:
        """计算全部SAM参数分类梯度的L2范数。"""

        norms = [
            parameter.grad.norm(p=2)
            for parameter in self.parameters
            if parameter.grad is not None
        ]
        if not norms:
            raise RuntimeError("构造SAM扰动前没有可用的分类梯度")
        return torch.stack(norms).norm(p=2)

    @torch.no_grad()
    def perturb(self) -> float:
        """沿分类梯度方向移动到rho邻域边界。"""

        gradient_norm = self.gradient_norm()
        scale = self.rho / (gradient_norm + self.epsilon)
        self.perturbations.clear()
        for parameter in self.parameters:
            if parameter.grad is None:
                continue
            perturbation = parameter.grad * scale.to(parameter)
            parameter.add_(perturbation)
            self.perturbations[parameter] = perturbation
        return float(gradient_norm.detach().cpu())

    @torch.no_grad()
    def restore(self) -> None:
        """精确撤销临时扰动，恢复到未扰动参数。"""

        for parameter, perturbation in self.perturbations.items():
            parameter.sub_(perturbation)
        self.perturbations.clear()


class UniformStateAverager:
    """在CPU上对epoch末模型状态执行在线等权平均。"""

    def __init__(self):
        self.state: dict[str, torch.Tensor] = {}
        self.count = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        current = model.state_dict()
        self.count += 1
        for name, value in current.items():
            value_cpu = value.detach().cpu()
            if name not in self.state:
                self.state[name] = value_cpu.clone()
            elif torch.is_floating_point(value_cpu):
                self.state[name].add_((value_cpu - self.state[name]) / self.count)
            else:
                # 整数型BN计数器不能求平均，保留最后一次状态。
                self.state[name] = value_cpu.clone()

    def state_dict(self) -> dict[str, torch.Tensor]:
        if self.count == 0:
            raise RuntimeError("权重平均器尚未接收任何模型快照")
        return {name: value.clone() for name, value in self.state.items()}


def entropy_balanced_domain_cross_entropy(
    source_logits: torch.Tensor,
    target_logits: torch.Tensor,
    source_weights: torch.Tensor,
    target_weights: torch.Tensor,
) -> torch.Tensor:
    """分别归一化源/目标熵权重，使两个域各占域损失的一半。"""

    if source_logits.ndim != 2 or source_logits.shape[1] != 2:
        raise ValueError("源域判别结果应为[批次, 2]")
    if target_logits.ndim != 2 or target_logits.shape[1] != 2:
        raise ValueError("目标域判别结果应为[批次, 2]")
    if len(source_logits) == 0 or len(target_logits) == 0:
        raise ValueError("源域和目标域批次不能为空")
    if source_weights.shape != (len(source_logits),):
        raise ValueError("源域熵权重形状与源域批次不一致")
    if target_weights.shape != (len(target_logits),):
        raise ValueError("目标域熵权重形状与目标域批次不一致")

    source_labels = torch.zeros(
        len(source_logits), dtype=torch.long, device=source_logits.device
    )
    target_labels = torch.ones(
        len(target_logits), dtype=torch.long, device=target_logits.device
    )
    source_values = nn.functional.cross_entropy(
        source_logits, source_labels, reduction="none"
    )
    target_values = nn.functional.cross_entropy(
        target_logits, target_labels, reduction="none"
    )
    source_loss = (source_values * source_weights).sum() / source_weights.sum().clamp_min(1e-12)
    target_loss = (target_values * target_weights).sum() / target_weights.sum().clamp_min(1e-12)
    return 0.5 * source_loss + 0.5 * target_loss


def _balanced_domain_accuracy(
    source_logits: torch.Tensor,
    target_logits: torch.Tensor,
) -> float:
    """按源域和目标域各占一半计算域判别准确率。"""

    source_accuracy = (source_logits.argmax(dim=1) == 0).float().mean()
    target_accuracy = (target_logits.argmax(dim=1) == 1).float().mean()
    return float((0.5 * source_accuracy + 0.5 * target_accuracy).detach().cpu())


def compute_source_class_weights(
    labels: np.ndarray,
    source_train_indices: np.ndarray,
    num_classes: int,
    balance_power: float,
) -> tuple[np.ndarray, np.ndarray]:
    """仅用源域训练子集计算温和的逆频率类别权重。"""

    if not 0.0 <= float(balance_power) <= 1.0:
        raise ValueError("类别平衡指数必须位于[0,1]区间")
    counts = np.bincount(
        np.asarray(labels)[np.asarray(source_train_indices)],
        minlength=int(num_classes),
    )
    if np.any(counts == 0):
        missing = np.flatnonzero(counts == 0).tolist()
        raise ValueError(f"源域训练子集缺少类别：{missing}")
    weights = counts.astype(np.float64) ** (-float(balance_power))
    weights /= weights.mean()
    return counts.astype(np.int64), weights.astype(np.float32)


def _clone_parameter_gradients(parameters) -> dict[torch.nn.Parameter, torch.Tensor]:
    """复制扰动点上的分类梯度，供恢复参数后合并。"""

    return {
        parameter: parameter.grad.detach().clone()
        for parameter in parameters
        if parameter.grad is not None
    }


def _add_parameter_gradients(
    gradients: dict[torch.nn.Parameter, torch.Tensor],
) -> None:
    """把SAM分类梯度加入未扰动参数处的域对抗梯度。"""

    for parameter, gradient in gradients.items():
        if parameter.grad is None:
            parameter.grad = gradient
        else:
            parameter.grad.add_(gradient)


def train_one_epoch(
    model: LightDualEncoderV2CDANESAM,
    source_loader,
    target_loader,
    feature_optimizer,
    domain_optimizer,
    sam: SAMClassificationPerturbation,
    device: torch.device,
    global_step: int,
    total_steps: int,
    warmup_steps: int,
    domain_weight: float,
    class_weights: torch.Tensor,
    feature_scheduler=None,
    domain_scheduler=None,
) -> tuple[dict, int]:
    """完成一轮分类SAM与未平滑CDAN+E域对抗训练。"""

    model.train()
    source_iterator = _infinite(source_loader)
    target_iterator = _infinite(target_loader)
    # 以源域批次数固定每轮优化预算，源域对照和对抗版本完全一致。
    steps = len(source_loader)
    adversarial_total_steps = max(total_steps - warmup_steps, 1)

    totals = {
        "loss": 0.0,
        "class_loss": 0.0,
        "domain_loss": 0.0,
        "weighted_domain": 0.0,
        "sam_gradient_norm": 0.0,
        "grl": 0.0,
        "effective": 0.0,
        "domain_accuracy": 0.0,
        "source_entropy_weight": 0.0,
        "target_entropy_weight": 0.0,
        "source_gate": 0.0,
        "target_gate": 0.0,
    }
    source_correct = 0
    source_count = 0
    adversarial_steps = 0

    feature_parameters = list(model.feature_parameters())
    for _ in range(steps):
        source_x, source_y = next(source_iterator)
        source_x = source_x.to(device)
        source_y = source_y.to(device)
        domain_enabled = global_step >= warmup_steps

        # 第一次源域前向负责更新一次特征器与分类器BN，并构造SAM扰动方向。
        feature_optimizer.zero_grad(set_to_none=True)
        domain_optimizer.zero_grad(set_to_none=True)
        clean_logits = model(source_x)
        clean_class_loss = nn.functional.cross_entropy(
            clean_logits,
            source_y,
            weight=class_weights,
        )
        clean_class_loss.backward()
        gradient_norm = sam.perturb()

        # 第二次前向只计算扰动点分类梯度，不重复更新BN运行统计。
        try:
            feature_optimizer.zero_grad(set_to_none=True)
            with suspend_batch_norm_updates(model.cnn_encoder, model.class_classifier):
                perturbed_logits = model(source_x)
                sharp_class_loss = nn.functional.cross_entropy(
                    perturbed_logits,
                    source_y,
                    weight=class_weights,
                )
                sharp_class_loss.backward()
            sharp_gradients = _clone_parameter_gradients(feature_parameters)
        finally:
            # 即使扰动点前向异常，也不能把临时参数留在模型中。
            sam.restore()

        feature_optimizer.zero_grad(set_to_none=True)
        domain_optimizer.zero_grad(set_to_none=True)
        domain_loss = sharp_class_loss.new_zeros(())
        weighted_domain = sharp_class_loss.new_zeros(())
        grl_coefficient = 0.0
        domain_accuracy = None
        source_entropy_mean = None
        target_entropy_mean = None
        source_gate_mean = None
        target_gate_mean = None

        if domain_enabled:
            target_x, _ = next(target_iterator)
            target_x = target_x.to(device)
            adversarial_progress = (
                global_step - warmup_steps
            ) / max(adversarial_total_steps - 1, 1)
            grl_coefficient = grl_schedule(adversarial_progress)
            model.set_grl_coefficient(grl_coefficient)
            # 域差异在恢复后的参数上计算；特征/分类BN不在第三次前向重复更新。
            with suspend_batch_norm_updates(model.cnn_encoder, model.class_classifier):
                outputs = model.forward_domains(source_x, target_x)
            domain_loss = entropy_balanced_domain_cross_entropy(
                outputs["source_domain_logits"],
                outputs["target_domain_logits"],
                outputs["source_entropy_weights"],
                outputs["target_entropy_weights"],
            )
            weighted_domain = float(domain_weight) * domain_loss
            weighted_domain.backward()
            domain_accuracy = _balanced_domain_accuracy(
                outputs["source_domain_logits"],
                outputs["target_domain_logits"],
            )
            source_entropy_mean = float(outputs["source_entropy_weights"].mean().cpu())
            target_entropy_mean = float(outputs["target_entropy_weights"].mean().cpu())
            source_gate_mean = float(outputs["source_gate"].detach().mean().cpu())
            target_gate_mean = float(outputs["target_gate"].detach().mean().cpu())
            adversarial_steps += 1

        _add_parameter_gradients(sharp_gradients)
        feature_optimizer.step()
        if domain_enabled:
            domain_optimizer.step()
            if domain_scheduler is not None:
                domain_scheduler.step()
        if feature_scheduler is not None:
            feature_scheduler.step()

        total_loss = sharp_class_loss.detach() + weighted_domain.detach()
        totals["loss"] += float(total_loss.cpu())
        totals["class_loss"] += float(sharp_class_loss.detach().cpu())
        totals["domain_loss"] += float(domain_loss.detach().cpu())
        totals["weighted_domain"] += float(weighted_domain.detach().cpu())
        totals["sam_gradient_norm"] += gradient_norm
        totals["grl"] += grl_coefficient
        totals["effective"] += float(domain_weight) * grl_coefficient
        source_correct += (clean_logits.argmax(dim=1) == source_y).sum().item()
        source_count += len(source_y)
        if domain_accuracy is not None:
            totals["domain_accuracy"] += domain_accuracy
            totals["source_entropy_weight"] += source_entropy_mean
            totals["target_entropy_weight"] += target_entropy_mean
            totals["source_gate"] += source_gate_mean
            totals["target_gate"] += target_gate_mean
        global_step += 1

    domain_denominator = max(adversarial_steps, 1)
    return {
        "loss": totals["loss"] / steps,
        "class_loss": totals["class_loss"] / steps,
        "domain_loss": (
            totals["domain_loss"] / domain_denominator if adversarial_steps else None
        ),
        "weighted_domain": totals["weighted_domain"] / steps,
        "accuracy": source_correct / source_count,
        "sam_gradient_norm": totals["sam_gradient_norm"] / steps,
        "domain_accuracy": (
            totals["domain_accuracy"] / domain_denominator if adversarial_steps else None
        ),
        "source_entropy_weight": (
            totals["source_entropy_weight"] / domain_denominator if adversarial_steps else None
        ),
        "target_entropy_weight": (
            totals["target_entropy_weight"] / domain_denominator if adversarial_steps else None
        ),
        "source_gate_mean": (
            totals["source_gate"] / domain_denominator if adversarial_steps else None
        ),
        "target_gate_mean": (
            totals["target_gate"] / domain_denominator if adversarial_steps else None
        ),
        "grl_coefficient": totals["grl"] / steps,
        "effective_adversarial_strength": totals["effective"] / steps,
        "adversarial_steps": adversarial_steps,
    }, global_step


@torch.no_grad()
def recalibrate_source_batch_norm(
    model: LightDualEncoderV2CDANESAM,
    source_loader,
    device: torch.device,
) -> None:
    """只用源域训练数据重新估计特征器和分类器BN运行统计。"""

    modules = (model.cnn_encoder, model.class_classifier)
    batch_norms = [
        layer
        for module in modules
        for layer in module.modules()
        if isinstance(layer, nn.modules.batchnorm._BatchNorm)
    ]
    if not batch_norms:
        return
    original_momenta = {layer: layer.momentum for layer in batch_norms}
    model.eval()
    for layer in batch_norms:
        layer.reset_running_stats()
        layer.momentum = None
        layer.train()
    for x, _ in source_loader:
        model(x.to(device))
    for layer, momentum in original_momenta.items():
        layer.momentum = momentum
    model.eval()


def _cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """复制CPU状态，避免保存时保留CUDA张量引用。"""

    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def _validate_settings(config: dict) -> dict:
    """解析并验证该模型专用配置，避免不同目标批次隐式改变规则。"""

    settings = {
        "warmup_ratio": float(config.get("light_dual_v2_warmup_ratio", 0.2)),
        "domain_weight": float(
            config.get("light_dual_v2_domain_loss_weight", 0.1)
        ),
        "sam_rho": float(config.get("light_dual_v2_sam_rho", 0.01)),
        "sam_learning_rate": float(
            config.get("light_dual_v2_sam_learning_rate", 0.003)
        ),
        "domain_learning_rate": float(
            config.get("light_dual_v2_domain_learning_rate", 0.01)
        ),
        "average_ratio": float(config.get("light_dual_v2_average_ratio", 0.2)),
        "class_balance_power": float(
            config.get("light_dual_v2_class_balance_power", 0.5)
        ),
    }
    if not 0.0 <= settings["warmup_ratio"] < 1.0:
        raise ValueError("light_dual_v2_warmup_ratio必须位于[0,1)区间")
    if settings["domain_weight"] not in ALLOWED_DOMAIN_WEIGHTS:
        raise ValueError("light_dual_v2_domain_loss_weight只允许0.1、0.2或0.3")
    if settings["sam_rho"] < 0.0:
        raise ValueError("light_dual_v2_sam_rho不能为负数")
    if settings["sam_learning_rate"] <= 0.0 or settings["domain_learning_rate"] <= 0.0:
        raise ValueError("两个学习率都必须大于0")
    if not 0.0 < settings["average_ratio"] <= 1.0:
        raise ValueError("light_dual_v2_average_ratio必须位于(0,1]区间")
    if not 0.0 <= settings["class_balance_power"] <= 1.0:
        raise ValueError("light_dual_v2_class_balance_power必须位于[0,1]区间")
    return settings


def run_light_dual_encoder_v2_cdan_e_sam(config: dict) -> dict:
    """运行分支尺度对齐、类别平衡和紧凑域头的V2实验。"""

    config = dict(config)
    settings = _validate_settings(config)
    dataset_name = str(config["dataset"])
    source_domains = [int(value) for value in config["source_domains"]]
    target_domain = int(config["target_domain"])
    validate_domain_split(source_domains, target_domain)
    seed = int(config.get("seed", 42))
    epochs = int(config.get("epochs", 200))
    if epochs < 1:
        raise ValueError("epochs必须大于等于1")
    set_seed(seed)

    data = load_prepared(CACHE_PATHS[dataset_name])
    source_train_idx, source_val_idx = split_source_data(
        data,
        source_domains,
        float(config.get("val_size", 0.2)),
        seed,
    )
    class_counts, class_weight_values = compute_source_class_weights(
        data.y,
        source_train_idx,
        data.num_classes,
        settings["class_balance_power"],
    )
    target_idx = select_domains(data, [target_domain])
    x_scaled, scaler = fit_source_scaler(data.x, source_train_idx)
    experiment_model = MODEL_FULL
    checkpoint_dir, result_dir, run_name = experiment_directories(
        dataset_name,
        experiment_model,
        source_domains,
        target_domain,
    )

    batch_size = int(config.get("batch_size", 128))
    workers = int(config.get("num_workers", 0))
    source_train_loader = make_loader(
        x_scaled, data.y, source_train_idx, batch_size, True, workers, seed
    )
    source_val_loader = make_loader(
        x_scaled, data.y, source_val_idx, batch_size, False, workers, seed
    )
    # 目标训练标签全部替换为占位值，避免训练流程误用真实类别。
    target_train_loader = make_loader(
        x_scaled,
        np.zeros_like(data.y),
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
    class_weights = torch.as_tensor(
        class_weight_values,
        dtype=torch.float32,
        device=device,
    )
    model = LightDualEncoderV2CDANESAM(
        num_classes=data.num_classes,
        num_sensors=data.x.shape[1],
        dropout=float(config.get("dropout", 0.3)),
    ).to(device)
    feature_parameters = list(model.feature_parameters())
    feature_optimizer = torch.optim.SGD(
        feature_parameters,
        lr=settings["sam_learning_rate"],
        momentum=float(config.get("momentum", 0.9)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )
    domain_optimizer = torch.optim.SGD(
        model.domain_classifier.parameters(),
        lr=settings["domain_learning_rate"],
        momentum=float(config.get("momentum", 0.9)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )
    sam = SAMClassificationPerturbation(feature_parameters, settings["sam_rho"])

    steps_per_epoch = len(source_train_loader)
    total_steps = max(epochs * steps_per_epoch, 1)
    warmup_steps = min(
        int(math.ceil(total_steps * settings["warmup_ratio"])),
        max(total_steps - 1, 0),
    )
    adversarial_steps = max(total_steps - warmup_steps, 1)
    lr_gamma = float(config.get("lr_decay_gamma", 10.0))
    lr_power = float(config.get("lr_decay_power", 0.75))
    feature_scheduler = torch.optim.lr_scheduler.LambdaLR(
        feature_optimizer,
        lr_lambda=lambda step: learning_rate_factor(
            step / max(total_steps - 1, 1), lr_gamma, lr_power
        ),
    )
    domain_scheduler = torch.optim.lr_scheduler.LambdaLR(
        domain_optimizer,
        lr_lambda=lambda step: learning_rate_factor(
            step / max(adversarial_steps - 1, 1), lr_gamma, lr_power
        ),
    )

    average_epochs = max(int(math.ceil(epochs * settings["average_ratio"])), 1)
    averaging_start_epoch = epochs - average_epochs + 1
    averager = UniformStateAverager()
    history: list[dict] = []
    global_step = 0
    diagnostic_best_f1 = -1.0
    diagnostic_best_epoch = 0

    print(f"轻量双编码器V2实验：{experiment_model} {dataset_name} {run_name}")
    print(
        f"设备：{device}；源域训练/验证：{len(source_train_idx)}/{len(source_val_idx)}；"
        f"目标域：{len(target_idx)}；固定训练轮数：{epochs}"
    )
    print(
        f"SAM学习率/域头学习率：{settings['sam_learning_rate']}/"
        f"{settings['domain_learning_rate']}；热身步骤：{warmup_steps}/{total_steps}；"
        f"权重平均轮次：{averaging_start_epoch}～{epochs}"
    )
    print(
        f"源域训练类别计数：{class_counts.tolist()}；"
        f"类别权重：{np.round(class_weight_values, 4).tolist()}"
    )

    for epoch in range(1, epochs + 1):
        train_stats, global_step = train_one_epoch(
            model,
            source_train_loader,
            target_train_loader,
            feature_optimizer,
            domain_optimizer,
            sam,
            device,
            global_step,
            total_steps,
            warmup_steps,
            settings["domain_weight"],
            class_weights,
            feature_scheduler,
            domain_scheduler,
        )
        val_stats = validate_source(model, source_val_loader, device)
        if val_stats["macro_f1"] > diagnostic_best_f1:
            diagnostic_best_f1 = val_stats["macro_f1"]
            diagnostic_best_epoch = epoch
        row = {
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "class_loss": train_stats["class_loss"],
            "domain_loss": train_stats["domain_loss"],
            "weighted_domain": train_stats["weighted_domain"],
            "train_accuracy": train_stats["accuracy"],
            "domain_accuracy": train_stats["domain_accuracy"],
            "source_entropy_weight": train_stats["source_entropy_weight"],
            "target_entropy_weight": train_stats["target_entropy_weight"],
            "source_gate_mean": train_stats["source_gate_mean"],
            "target_gate_mean": train_stats["target_gate_mean"],
            "sam_gradient_norm": train_stats["sam_gradient_norm"],
            "grl_coefficient": train_stats["grl_coefficient"],
            "effective_adversarial_strength": train_stats[
                "effective_adversarial_strength"
            ],
            "adversarial_steps": train_stats["adversarial_steps"],
            "val_loss": val_stats["loss"],
            "val_accuracy": val_stats["accuracy"],
            "val_macro_f1": val_stats["macro_f1"],
            "learning_rate": feature_optimizer.param_groups[0]["lr"],
            "feature_learning_rate": feature_optimizer.param_groups[0]["lr"],
            "domain_learning_rate": domain_optimizer.param_groups[0]["lr"],
            "averaging_snapshot": epoch >= averaging_start_epoch,
        }
        history.append(row)
        if epoch >= averaging_start_epoch:
            averager.update(model)
        domain_text = "--" if row["domain_loss"] is None else f"{row['domain_loss']:.4f}"
        print(
            f"轮次 {epoch:03d}/{epochs:03d} 总损失={row['train_loss']:.4f} "
            f"分类损失={row['class_loss']:.4f} 条件域损失={domain_text} "
            f"验证F1={row['val_macro_f1']:.4f} "
            f"特征学习率={row['feature_learning_rate']:.6f}"
        )

    last_checkpoint = {
        "model_state": _cpu_state_dict(model),
        "model_type": MODEL_FULL,
        "experiment_model": experiment_model,
        "training_mode": "cdan_e_sam",
        "num_classes": data.num_classes,
        "num_sensors": int(data.x.shape[1]),
        "label_names": data.label_names,
        "epoch": epochs,
        "selection_method": "last_epoch",
        "parameter_counts": model.parameter_counts(),
    }
    torch.save(last_checkpoint, checkpoint_dir / "last.pt")

    model.load_state_dict(averager.state_dict())
    recalibrate_source_batch_norm(model, source_train_loader, device)
    averaged_checkpoint = {
        "model_state": _cpu_state_dict(model),
        "model_type": MODEL_FULL,
        "experiment_model": experiment_model,
        "training_mode": "cdan_e_sam",
        "num_classes": data.num_classes,
        "num_sensors": int(data.x.shape[1]),
        "label_names": data.label_names,
        "best_epoch": epochs,
        "best_source_val_macro_f1": diagnostic_best_f1,
        "diagnostic_best_source_epoch": diagnostic_best_epoch,
        "selection_method": (
            f"last_{int(round(settings['average_ratio'] * 100))}_percent_"
            "uniform_weight_average"
        ),
        "averaging_start_epoch": averaging_start_epoch,
        "averaging_snapshot_count": averager.count,
        "source_bn_recalibrated": True,
        "parameter_counts": model.parameter_counts(),
    }
    torch.save(averaged_checkpoint, checkpoint_dir / "best.pt")

    y_true, y_pred, features = predict_loader(model, target_eval_loader, device)
    target_metrics = classification_metrics(y_true, y_pred, data.label_names)
    resolved_config = {
        **config,
        "model": experiment_model,
        "model_type": MODEL_FULL,
        "training_mode": "cdan_e_sam",
        "source_domains": source_domains,
        "target_domain": target_domain,
        "device_used": str(device),
        "checkpoint_dir": portable_project_path(checkpoint_dir),
        "result_dir": portable_project_path(result_dir),
        "patience": 0,
        "light_dual_v2_warmup_ratio": settings["warmup_ratio"],
        "light_dual_v2_domain_loss_weight": settings["domain_weight"],
        "light_dual_v2_sam_rho": settings["sam_rho"],
        "light_dual_v2_sam_learning_rate": settings["sam_learning_rate"],
        "light_dual_v2_domain_learning_rate": settings["domain_learning_rate"],
        "light_dual_v2_average_ratio": settings["average_ratio"],
        "light_dual_v2_class_balance_power": settings["class_balance_power"],
        "source_train_class_counts": class_counts.tolist(),
        "source_class_weights": class_weight_values.tolist(),
        "warmup_steps": warmup_steps,
        "training_steps_per_epoch": steps_per_epoch,
        "selection_method": averaged_checkpoint["selection_method"],
        "averaging_start_epoch": averaging_start_epoch,
        "averaging_snapshot_count": averager.count,
        "sensor_identity_encoding": True,
        "sensor_identity_meaning": "传感器位置编号，不表示器件类型",
        "attention_blocks": 1,
        "attention_heads": 2,
        "cnn_multi_scale_kernels": [1, 3, 5],
        "se_layers": 0,
        "global_domain_heads": 0,
        "conditional_probability_stop_gradient": True,
        "entropy_conditioning": True,
        "branch_scale_alignment": "separate_layer_norm",
        "conditional_domain_head": "128K_to_64_to_32_to_2",
        "parameter_counts": model.parameter_counts(),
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
        "model": experiment_model,
        "source_domains": source_domains,
        "target_domain": target_domain,
        "best_epoch": epochs,
        "best_source_val_macro_f1": diagnostic_best_f1,
        "diagnostic_best_source_epoch": diagnostic_best_epoch,
        "selection_method": averaged_checkpoint["selection_method"],
        "target_metrics": target_metrics,
        "parameter_counts": model.parameter_counts(),
    }
    save_json(result, result_dir / "metrics.json")
    plot_history(history, result_dir / "training_curve.png")
    plot_light_dual_diagnostics(history, result_dir / "cdan_e_sam_diagnostics.png")
    plot_confusion(
        target_metrics["confusion_matrix"],
        data.label_names,
        result_dir / "confusion_matrix.png",
    )
    print(
        f"目标域准确率={target_metrics['accuracy']:.4f}，"
        f"宏平均F1={target_metrics['macro_f1']:.4f}"
    )
    print(f"平均模型权重：{checkpoint_dir / 'best.pt'}")
    print(f"最终原始权重：{checkpoint_dir / 'last.pt'}")
    print(f"实验结果：{result_dir}")
    return result


def _apply_optional_overrides(config: dict, args: argparse.Namespace) -> dict:
    """使用命令行参数覆盖新模型的预注册配置。"""

    for value, key in (
        (args.epochs, "epochs"),
        (args.batch_size, "batch_size"),
        (args.seed, "seed"),
        (args.device, "device"),
        (args.warmup_ratio, "light_dual_v2_warmup_ratio"),
        (args.domain_loss_weight, "light_dual_v2_domain_loss_weight"),
        (args.sam_rho, "light_dual_v2_sam_rho"),
        (args.sam_learning_rate, "light_dual_v2_sam_learning_rate"),
        (args.domain_learning_rate, "light_dual_v2_domain_learning_rate"),
        (args.average_ratio, "light_dual_v2_average_ratio"),
        (args.class_balance_power, "light_dual_v2_class_balance_power"),
    ):
        if value is not None:
            config[key] = value
    return config


def main() -> None:
    """解析命令行并运行轻量双编码器V2。"""

    parser = argparse.ArgumentParser(
        description="训练轻量双编码器V2 CDAN+E+SAM模型。"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--source", nargs="+", required=True, help="源域，例如B1")
    parser.add_argument("--target", required=True, help="目标域，例如B2")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--warmup-ratio", type=float)
    parser.add_argument(
        "--domain-loss-weight",
        type=float,
        choices=sorted(ALLOWED_DOMAIN_WEIGHTS),
    )
    parser.add_argument("--sam-rho", type=float)
    parser.add_argument("--sam-learning-rate", type=float)
    parser.add_argument("--domain-learning-rate", type=float)
    parser.add_argument("--average-ratio", type=float)
    parser.add_argument("--class-balance-power", type=float)
    args = parser.parse_args()

    config = load_config(args.config)
    config["source_domains"] = [parse_domain(value) for value in args.source]
    config["target_domain"] = parse_domain(args.target)
    config = _apply_optional_overrides(config, args)
    result = run_light_dual_encoder_v2_cdan_e_sam(config)
    upsert_protocol_summary(config, result)


if __name__ == "__main__":
    main()


