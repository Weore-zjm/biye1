"""独立独立双编码器 DANN+CDAN 的训练、验证、测试和结果保存流程。"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Iterator

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn


# 支持直接运行 `python training/train_independent_dual_encoder_dann_cdan.py`。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.independent_dual_encoder_dann_cdan import (
    IndependentDualEncoderDANNCDAN,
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
    plot_dual_branch_diagnostics,
    plot_history,
)


def _infinite(loader) -> Iterator:
    """循环读取数据，使样本量不同的源域和目标域能够逐步配对。"""

    while True:
        yield from loader


def balanced_domain_cross_entropy(
    source_domain_logits: torch.Tensor,
    target_domain_logits: torch.Tensor,
) -> torch.Tensor:
    """让源域和目标域交叉熵各占域损失的一半。"""

    if source_domain_logits.ndim != 2 or source_domain_logits.shape[1] != 2:
        raise ValueError("源域判别结果应为 [批次, 2]")
    if target_domain_logits.ndim != 2 or target_domain_logits.shape[1] != 2:
        raise ValueError("目标域判别结果应为 [批次, 2]")
    if len(source_domain_logits) == 0 or len(target_domain_logits) == 0:
        raise ValueError("源域和目标域批次都不能为空")
    source_labels = torch.zeros(
        len(source_domain_logits),
        dtype=torch.long,
        device=source_domain_logits.device,
    )
    target_labels = torch.ones(
        len(target_domain_logits),
        dtype=torch.long,
        device=target_domain_logits.device,
    )
    source_loss = nn.functional.cross_entropy(source_domain_logits, source_labels)
    target_loss = nn.functional.cross_entropy(target_domain_logits, target_labels)
    return 0.5 * source_loss + 0.5 * target_loss


def compute_independent_dual_encoder_loss(
    source_class_logits: torch.Tensor,
    source_labels: torch.Tensor,
    source_global_logits: torch.Tensor | None = None,
    target_global_logits: torch.Tensor | None = None,
    source_conditional_logits: torch.Tensor | None = None,
    target_conditional_logits: torch.Tensor | None = None,
    global_domain_weight: float = 0.1,
    conditional_domain_weight: float = 0.3,
    domain_enabled: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算源域分类损失与两种域损失；接口不接收目标气体标签。"""

    class_loss = nn.functional.cross_entropy(source_class_logits, source_labels)
    if not domain_enabled:
        zero = class_loss.new_zeros(())
        return class_loss, class_loss, zero, zero
    domain_tensors = (
        source_global_logits,
        target_global_logits,
        source_conditional_logits,
        target_conditional_logits,
    )
    if any(value is None for value in domain_tensors):
        raise ValueError("启用域对齐时必须提供全局和条件域的源/目标结果")
    global_domain_loss = balanced_domain_cross_entropy(
        source_global_logits,
        target_global_logits,
    )
    conditional_domain_loss = balanced_domain_cross_entropy(
        source_conditional_logits,
        target_conditional_logits,
    )
    total_loss = (
        class_loss
        + float(global_domain_weight) * global_domain_loss
        + float(conditional_domain_weight) * conditional_domain_loss
    )
    return total_loss, class_loss, global_domain_loss, conditional_domain_loss


def _domain_correct_counts(
    source_logits: torch.Tensor,
    target_logits: torch.Tensor,
) -> tuple[int, int, int, int]:
    """分别统计源域和目标域的域分类正确数与样本数。"""

    source_correct = (source_logits.argmax(dim=1) == 0).sum().item()
    target_correct = (target_logits.argmax(dim=1) == 1).sum().item()
    return source_correct, len(source_logits), target_correct, len(target_logits)


def _balanced_accuracy(
    source_correct: int,
    source_count: int,
    target_correct: int,
    target_count: int,
) -> float | None:
    """计算源域和目标域各占一半的域判别准确率。"""

    if source_count == 0 or target_count == 0:
        return None
    return 0.5 * source_correct / source_count + 0.5 * target_correct / target_count


def train_one_epoch(
    model: IndependentDualEncoderDANNCDAN,
    source_loader,
    target_loader,
    optimizer,
    device: torch.device,
    global_step: int,
    total_steps: int,
    warmup_steps: int,
    global_domain_weight: float,
    conditional_domain_weight: float,
    scheduler=None,
) -> tuple[dict, int]:
    """训练一轮，并在固定热身之后逐步启用两个域对抗分支。"""

    model.train()
    source_iterator = _infinite(source_loader)
    target_iterator = _infinite(target_loader)
    steps = max(len(source_loader), len(target_loader))
    adversarial_total_steps = max(total_steps - warmup_steps, 1)

    loss_sum = 0.0
    class_loss_sum = 0.0
    global_loss_sum = 0.0
    conditional_loss_sum = 0.0
    global_contribution_sum = 0.0
    conditional_contribution_sum = 0.0
    grl_sum = 0.0
    effective_global_sum = 0.0
    effective_conditional_sum = 0.0
    adversarial_steps = 0
    source_correct = 0
    source_count = 0
    global_source_correct = 0
    global_source_count = 0
    global_target_correct = 0
    global_target_count = 0
    conditional_source_correct = 0
    conditional_source_count = 0
    conditional_target_correct = 0
    conditional_target_count = 0

    for _ in range(steps):
        source_x, source_y = next(source_iterator)
        source_x = source_x.to(device)
        source_y = source_y.to(device)
        domain_enabled = global_step >= warmup_steps

        optimizer.zero_grad(set_to_none=True)
        if domain_enabled:
            target_x, _ = next(target_iterator)
            target_x = target_x.to(device)
            # 多步对抗阶段严格从0渐增到1；仅剩一步时直接使用1，保证冒烟训练
            # 也会向共享表示提供实际对抗梯度。
            if adversarial_total_steps == 1:
                adversarial_progress = 1.0
            else:
                adversarial_progress = (
                    global_step - warmup_steps
                ) / (adversarial_total_steps - 1)
            grl_coefficient = grl_schedule(adversarial_progress)
            model.set_grl_coefficient(grl_coefficient)
            outputs = model.forward_domains(source_x, target_x)
            (
                source_class_logits,
                source_global_logits,
                target_global_logits,
                source_conditional_logits,
                target_conditional_logits,
            ) = outputs
            loss, class_loss, global_loss, conditional_loss = compute_independent_dual_encoder_loss(
                source_class_logits,
                source_y,
                source_global_logits,
                target_global_logits,
                source_conditional_logits,
                target_conditional_logits,
                global_domain_weight,
                conditional_domain_weight,
                domain_enabled=True,
            )
            global_counts = _domain_correct_counts(
                source_global_logits,
                target_global_logits,
            )
            conditional_counts = _domain_correct_counts(
                source_conditional_logits,
                target_conditional_logits,
            )
            global_source_correct += global_counts[0]
            global_source_count += global_counts[1]
            global_target_correct += global_counts[2]
            global_target_count += global_counts[3]
            conditional_source_correct += conditional_counts[0]
            conditional_source_count += conditional_counts[1]
            conditional_target_correct += conditional_counts[2]
            conditional_target_count += conditional_counts[3]
            adversarial_steps += 1
            global_loss_sum += global_loss.item()
            conditional_loss_sum += conditional_loss.item()
            global_contribution_sum += float(global_domain_weight) * global_loss.item()
            conditional_contribution_sum += (
                float(conditional_domain_weight) * conditional_loss.item()
            )
            grl_sum += grl_coefficient
            effective_global_sum += float(global_domain_weight) * grl_coefficient
            effective_conditional_sum += (
                float(conditional_domain_weight) * grl_coefficient
            )
        else:
            model.set_grl_coefficient(0.0)
            source_class_logits = model(source_x)
            loss, class_loss, _, _ = compute_independent_dual_encoder_loss(
                source_class_logits,
                source_y,
                domain_enabled=False,
            )

        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        loss_sum += loss.item()
        class_loss_sum += class_loss.item()
        source_correct += (source_class_logits.argmax(dim=1) == source_y).sum().item()
        source_count += len(source_y)
        global_step += 1

    domain_denominator = adversarial_steps if adversarial_steps > 0 else 1
    return {
        "loss": loss_sum / steps,
        "class_loss": class_loss_sum / steps,
        "global_domain_loss": (
            global_loss_sum / domain_denominator if adversarial_steps else None
        ),
        "conditional_domain_loss": (
            conditional_loss_sum / domain_denominator if adversarial_steps else None
        ),
        "weighted_global_domain": (
            global_contribution_sum / steps if adversarial_steps else None
        ),
        "weighted_conditional_domain": (
            conditional_contribution_sum / steps if adversarial_steps else None
        ),
        "accuracy": source_correct / source_count,
        "global_domain_accuracy": _balanced_accuracy(
            global_source_correct,
            global_source_count,
            global_target_correct,
            global_target_count,
        ),
        "conditional_domain_accuracy": _balanced_accuracy(
            conditional_source_correct,
            conditional_source_count,
            conditional_target_correct,
            conditional_target_count,
        ),
        "adversarial_steps": adversarial_steps,
        "grl_coefficient": grl_sum / steps,
        "global_effective_adversarial_strength": effective_global_sum / steps,
        "conditional_effective_adversarial_strength": effective_conditional_sum / steps,
    }, global_step


def run_independent_dual_encoder_dann_cdan(config: dict) -> dict:
    """运行一组独立双编码器 DANN+CDAN 漂移补偿实验。"""

    config = dict(config)
    dataset_name = str(config["dataset"])
    source_domains = [int(value) for value in config["source_domains"]]
    target_domain = int(config["target_domain"])
    validate_domain_split(source_domains, target_domain)
    seed = int(config.get("seed", 42))
    epochs = int(config.get("epochs", 100))
    if epochs < 1:
        raise ValueError("epochs 必须大于等于1")
    warmup_ratio = float(config.get("dual_branch_warmup_ratio", 0.1))
    if not 0.0 <= warmup_ratio < 1.0:
        raise ValueError("dual_branch_warmup_ratio 必须位于 [0, 1) 区间")
    global_domain_weight = float(
        config.get("dual_branch_global_domain_weight", 0.1)
    )
    conditional_domain_weight = float(
        config.get("dual_branch_conditional_domain_weight", 0.3)
    )
    if global_domain_weight < 0.0 or conditional_domain_weight < 0.0:
        raise ValueError("两个域损失权重都不能为负数")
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
        "independent_dual_encoder_dann_cdan",
        source_domains,
        target_domain,
    )
    checkpoint_path = checkpoint_dir / "best.pt"
    batch_size = int(config.get("batch_size", 128))
    workers = int(config.get("num_workers", 0))
    source_train_loader = make_loader(
        x_scaled,
        data.y,
        source_train_idx,
        batch_size,
        True,
        workers,
        seed,
    )
    source_val_loader = make_loader(
        x_scaled,
        data.y,
        source_val_idx,
        batch_size,
        False,
        workers,
        seed,
    )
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
        x_scaled,
        data.y,
        target_idx,
        batch_size,
        False,
        workers,
        seed,
    )

    device = resolve_device(str(config.get("device", "auto")))
    model = IndependentDualEncoderDANNCDAN(
        num_classes=data.num_classes,
        dropout=float(config.get("dropout", 0.3)),
        se_reduction=int(config.get("se_reduction", 8)),
    ).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(config.get("learning_rate", 0.01)),
        momentum=float(config.get("momentum", 0.9)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )
    steps_per_epoch = max(len(source_train_loader), len(target_train_loader))
    total_steps = max(epochs * steps_per_epoch, 1)
    # 即使只训练一个步骤，也保留至少一个启用域对齐的步骤用于冒烟验证。
    warmup_steps = min(
        int(math.ceil(total_steps * warmup_ratio)),
        max(total_steps - 1, 0),
    )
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

    patience = int(config.get("patience", 0))
    best_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    global_step = 0
    history: list[dict] = []

    print(f"独立双编码器 DANN+CDAN 实验：{dataset_name} {run_name}")
    print(
        f"设备：{device}；源域训练/验证："
        f"{len(source_train_idx)}/{len(source_val_idx)}；目标域：{len(target_idx)}"
    )
    print(
        f"热身步骤：{warmup_steps}/{total_steps}；"
        f"全局/条件域权重：{global_domain_weight}/{conditional_domain_weight}"
    )
    for epoch in range(epochs):
        train_stats, global_step = train_one_epoch(
            model,
            source_train_loader,
            target_train_loader,
            optimizer,
            device,
            global_step,
            total_steps,
            warmup_steps,
            global_domain_weight,
            conditional_domain_weight,
            scheduler,
        )
        val_stats = validate_source(model, source_val_loader, device)
        row = {
            "epoch": epoch + 1,
            "train_loss": train_stats["loss"],
            "class_loss": train_stats["class_loss"],
            "global_domain_loss": train_stats["global_domain_loss"],
            "conditional_domain_loss": train_stats["conditional_domain_loss"],
            "weighted_global_domain": train_stats["weighted_global_domain"],
            "weighted_conditional_domain": train_stats["weighted_conditional_domain"],
            "train_accuracy": train_stats["accuracy"],
            "global_domain_accuracy": train_stats["global_domain_accuracy"],
            "conditional_domain_accuracy": train_stats["conditional_domain_accuracy"],
            "adversarial_steps": train_stats["adversarial_steps"],
            "grl_coefficient": train_stats["grl_coefficient"],
            "global_domain_weight": global_domain_weight,
            "conditional_domain_weight": conditional_domain_weight,
            "global_effective_adversarial_strength": train_stats[
                "global_effective_adversarial_strength"
            ],
            "conditional_effective_adversarial_strength": train_stats[
                "conditional_effective_adversarial_strength"
            ],
            "val_loss": val_stats["loss"],
            "val_accuracy": val_stats["accuracy"],
            "val_macro_f1": val_stats["macro_f1"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        global_loss_text = (
            "未启用"
            if row["global_domain_loss"] is None
            else f"{row['global_domain_loss']:.4f}"
        )
        conditional_loss_text = (
            "未启用"
            if row["conditional_domain_loss"] is None
            else f"{row['conditional_domain_loss']:.4f}"
        )
        print(
            f"轮次 {epoch + 1:03d}/{epochs:03d} "
            f"总损失={row['train_loss']:.4f} "
            f"分类损失={row['class_loss']:.4f} "
            f"全局域损失={global_loss_text} "
            f"条件域损失={conditional_loss_text} "
            f"验证F1={row['val_macro_f1']:.4f} "
            f"学习率={row['learning_rate']:.6f}"
        )

        # 纯 CE 热身不参与最佳权重和早停；跨过边界的轮次可以参与。
        if train_stats["adversarial_steps"] == 0:
            continue
        if val_stats["macro_f1"] > best_f1:
            best_f1 = val_stats["macro_f1"]
            best_epoch = epoch + 1
            stale_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_type": "independent_dual_encoder_dann_cdan",
                    "num_classes": data.num_classes,
                    "label_names": data.label_names,
                    "best_epoch": best_epoch,
                    "best_source_val_macro_f1": best_f1,
                    "warmup_steps": warmup_steps,
                    "global_domain_weight": global_domain_weight,
                    "conditional_domain_weight": conditional_domain_weight,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
            if patience > 0 and stale_epochs >= patience:
                print(f"对抗阶段源域验证F1连续{patience}轮没有提升，提前停止")
                break

    if best_epoch == 0 or not checkpoint_path.exists():
        raise RuntimeError("训练未产生任何包含域对齐步骤的可选检查点")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    y_true, y_pred, features = predict_loader(model, target_eval_loader, device)
    target_metrics = classification_metrics(y_true, y_pred, data.label_names)

    resolved_config = {
        **config,
        "model": "independent_dual_encoder_dann_cdan",
        "source_domains": source_domains,
        "target_domain": target_domain,
        "device_used": str(device),
        "checkpoint_dir": portable_project_path(checkpoint_dir),
        "result_dir": portable_project_path(result_dir),
        "dual_branch_global_domain_weight": global_domain_weight,
        "dual_branch_conditional_domain_weight": conditional_domain_weight,
        "dual_branch_warmup_ratio": warmup_ratio,
        "warmup_steps": warmup_steps,
        "attention_blocks": 2,
        "attention_heads": 2,
        "attention_feed_forward_dim": 128,
        "sensor_identity_encoding": False,
        "se_reduction": model.se_reduction,
        "cnn_multi_scale_kernels": [1, 3, 5],
        "parameter_counts": model.parameter_counts(),
        "global_domain_bn_layers": 1,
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
        "model": "independent_dual_encoder_dann_cdan",
        "source_domains": source_domains,
        "target_domain": target_domain,
        "best_epoch": best_epoch,
        "best_source_val_macro_f1": best_f1,
        "target_metrics": target_metrics,
        "parameter_counts": model.parameter_counts(),
    }
    save_json(result, result_dir / "metrics.json")
    plot_history(history, result_dir / "training_curve.png")
    plot_dual_branch_diagnostics(history, result_dir / "dual_domain_diagnostics.png")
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
    return result


def _apply_optional_overrides(config: dict, args: argparse.Namespace) -> dict:
    """使用命令行参数覆盖常用训练参数和双域损失参数。"""

    for value, key in (
        (args.epochs, "epochs"),
        (args.batch_size, "batch_size"),
        (args.learning_rate, "learning_rate"),
        (args.seed, "seed"),
        (args.device, "device"),
        (args.global_domain_weight, "dual_branch_global_domain_weight"),
        (args.conditional_domain_weight, "dual_branch_conditional_domain_weight"),
        (args.warmup_ratio, "dual_branch_warmup_ratio"),
    ):
        if value is not None:
            config[key] = value
    return config


def main() -> None:
    """解析命令行参数并训练一组独立双编码器 DANN+CDAN 实验。"""

    parser = argparse.ArgumentParser(
        description="训练独立独立双编码器 DANN+CDAN 漂移补偿模型。"
    )
    parser.add_argument(
        "--config",
        required=True,
        help="实验配置文件，例如 configs/uci_setting1.yaml",
    )
    parser.add_argument("--source", nargs="+", required=True, help="源域，例如 B1；可填写多个")
    parser.add_argument("--target", required=True, help="目标域，例如 B2")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--global-domain-weight", type=float)
    parser.add_argument("--conditional-domain-weight", type=float)
    parser.add_argument("--warmup-ratio", type=float)
    args = parser.parse_args()

    config = load_config(args.config)
    config["source_domains"] = [parse_domain(value) for value in args.source]
    config["target_domain"] = parse_domain(args.target)
    config = _apply_optional_overrides(config, args)
    result = run_independent_dual_encoder_dann_cdan(config)
    upsert_protocol_summary(config, result)


if __name__ == "__main__":
    main()


