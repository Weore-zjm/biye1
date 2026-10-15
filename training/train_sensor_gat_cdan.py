"""传感器图注意力与CDAN独立训练流程，不调用其他训练入口。"""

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


# 支持在VS Code终端直接运行本文件。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.sensor_gat_cdan import SensorGATCDAN, build_source_graph, grl_schedule
from utils.common import (
    CACHE_PATHS, experiment_directories, learning_rate_factor, load_config,
    load_prepared, make_loader, parse_domain, portable_project_path, resolve_device,
    save_json, save_yaml, select_domains, set_seed, split_source_data,
    upsert_protocol_summary, validate_domain_split,
)
from utils.metrics import classification_metrics, predict_loader, validate_source
from utils.scaler import fit_source_scaler
from utils.visualization import plot_confusion, plot_graph_domain_diagnostics, plot_history


def _infinite(loader) -> Iterator:
    """循环读取，避免两域样本量不同导致提前结束一轮。"""

    while True:
        yield from loader


def balanced_domain_cross_entropy(
    source_domain_logits: torch.Tensor, target_domain_logits: torch.Tensor,
) -> torch.Tensor:
    """源域为0、目标域为1，两个域各占总域损失的一半。"""

    for logits in (source_domain_logits, target_domain_logits):
        if logits.ndim != 2 or logits.shape[1] != 2 or len(logits) == 0:
            raise ValueError("域logits必须为非空的 [B,2]")
    source_labels = torch.zeros(
        len(source_domain_logits), dtype=torch.long, device=source_domain_logits.device,
    )
    target_labels = torch.ones(
        len(target_domain_logits), dtype=torch.long, device=target_domain_logits.device,
    )
    source_loss = nn.functional.cross_entropy(source_domain_logits, source_labels)
    target_loss = nn.functional.cross_entropy(target_domain_logits, target_labels)
    return 0.5 * source_loss + 0.5 * target_loss


def compute_sensor_gat_cdan_loss(
    source_class_logits: torch.Tensor,
    source_labels: torch.Tensor,
    source_domain_logits: torch.Tensor | None = None,
    target_domain_logits: torch.Tensor | None = None,
    domain_weight: float = 0.3,
    domain_enabled: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """损失接口只接收源域气体标签，不接收目标真实类别。"""

    classification = nn.functional.cross_entropy(source_class_logits, source_labels)
    if not domain_enabled:
        return classification, classification, classification.new_zeros(())
    if source_domain_logits is None or target_domain_logits is None:
        raise ValueError("启用条件域对抗时必须提供两个域的判别结果")
    domain = balanced_domain_cross_entropy(source_domain_logits, target_domain_logits)
    return classification + domain_weight * domain, classification, domain


def train_one_epoch(
    model: SensorGATCDAN,
    source_loader,
    target_loader,
    optimizer,
    device: torch.device,
    global_step: int,
    total_steps: int,
    warmup_steps: int,
    domain_weight: float,
    scheduler=None,
) -> tuple[dict, int]:
    """固定步数热身后启用CDAN，记录真实使用的学习率与加权贡献。"""

    model.train()
    source_iterator, target_iterator = _infinite(source_loader), _infinite(target_loader)
    steps = max(len(source_loader), len(target_loader))
    adversarial_total = max(total_steps - warmup_steps, 1)
    totals = {
        "loss": 0.0,
        "class_loss": 0.0,
        "domain_loss": 0.0,
        "weighted_domain": 0.0,
        "grl_coefficient": 0.0,
        "effective_adversarial_strength": 0.0,
        "learning_rate": 0.0,
    }
    source_correct = source_count = adversarial_steps = 0
    domain_source_correct = domain_source_count = domain_target_correct = domain_target_count = 0
    for _ in range(steps):
        source_x, source_y = next(source_iterator)
        source_x, source_y = source_x.to(device), source_y.to(device)
        optimizer.zero_grad(set_to_none=True)
        totals["learning_rate"] += optimizer.param_groups[0]["lr"]
        if global_step >= warmup_steps:
            target_x, _ = next(target_iterator)
            target_x = target_x.to(device)
            progress = (
                1.0 if adversarial_total == 1
                else (global_step - warmup_steps) / (adversarial_total - 1)
            )
            coefficient = grl_schedule(progress)
            model.set_grl_coefficient(coefficient)
            class_logits, source_domain, target_domain = model.forward_domains(source_x, target_x)
            loss, classification, domain = compute_sensor_gat_cdan_loss(
                class_logits, source_y, source_domain, target_domain, domain_weight,
            )
            domain_source_correct += (source_domain.argmax(dim=1) == 0).sum().item()
            domain_target_correct += (target_domain.argmax(dim=1) == 1).sum().item()
            domain_source_count += len(source_domain)
            domain_target_count += len(target_domain)
            adversarial_steps += 1
            totals["domain_loss"] += domain.item()
            totals["weighted_domain"] += domain_weight * domain.item()
            totals["grl_coefficient"] += coefficient
            totals["effective_adversarial_strength"] += domain_weight * coefficient
        else:
            model.set_grl_coefficient(0.0)
            class_logits = model(source_x)
            loss, classification, _ = compute_sensor_gat_cdan_loss(
                class_logits, source_y, domain_enabled=False,
            )
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        totals["loss"] += loss.item()
        totals["class_loss"] += classification.item()
        source_correct += (class_logits.argmax(dim=1) == source_y).sum().item()
        source_count += len(source_y)
        global_step += 1
    stats = {key: value / steps for key, value in totals.items()}
    # 原始域损失仅对实际启用域头的步骤求均值，其余贡献按整轮求均值。
    stats["domain_loss"] = totals["domain_loss"] / adversarial_steps if adversarial_steps else None
    stats["domain_accuracy"] = (
        0.5 * domain_source_correct / domain_source_count
        + 0.5 * domain_target_correct / domain_target_count
        if adversarial_steps else None
    )
    stats["accuracy"] = source_correct / source_count
    stats["adversarial_steps"] = adversarial_steps
    return stats, global_step


def run_sensor_gat_cdan(config: dict) -> dict:
    """独立完成划分、构图、训练、检查点选择与最终目标域评估。"""

    config = dict(config)
    dataset_name = str(config["dataset"])
    source_domains = [int(value) for value in config["source_domains"]]
    target_domain = int(config["target_domain"])
    validate_domain_split(source_domains, target_domain)
    seed = int(config.get("seed", 42))
    epochs = int(config.get("epochs", 200))
    neighbors = config.get("graph_neighbors", 3)
    warmup_ratio = float(config.get("graph_warmup_ratio", 0.1))
    domain_weight = float(config.get("graph_domain_loss_weight", 0.3))
    if epochs < 1 or not 0.0 <= warmup_ratio < 1.0:
        raise ValueError("epochs必须至少为1，graph_warmup_ratio必须位于[0,1)")
    if not math.isfinite(domain_weight) or domain_weight < 0:
        raise ValueError("graph_domain_loss_weight必须为有限非负数")
    set_seed(seed)
    data = load_prepared(CACHE_PATHS[dataset_name])
    source_train_idx, source_val_idx = split_source_data(
        data, source_domains, float(config.get("val_size", 0.2)), seed,
    )
    target_idx = select_domains(data, [target_domain])
    x_scaled, scaler = fit_source_scaler(data.x, source_train_idx)
    # 接口只传入源域训练切片，验证集和目标数据不可能参与相关性估计。
    similarity, adjacency = build_source_graph(torch.from_numpy(x_scaled[source_train_idx]), neighbors)
    device = resolve_device(str(config.get("device", "auto")))
    model = SensorGATCDAN(
        num_classes=data.num_classes,
        dropout=float(config.get("dropout", 0.3)),
        num_sensors=data.x.shape[1],
    ).to(device)
    model.set_graph(adjacency)
    checkpoint_dir, result_dir, run_name = experiment_directories(
        dataset_name, "sensor_gat_cdan", source_domains, target_domain,
    )
    checkpoint_path = checkpoint_dir / "best.pt"
    batch_size, workers = int(config.get("batch_size", 128)), int(config.get("num_workers", 0))
    source_train_loader = make_loader(
        x_scaled, data.y, source_train_idx, batch_size, True, workers, seed,
    )
    source_val_loader = make_loader(
        x_scaled, data.y, source_val_idx, batch_size, False, workers, seed,
    )
    # 目标训练只含占位类别，真实类别仅在训练完成后的评估加载器中使用。
    target_train_loader = make_loader(
        x_scaled, np.zeros(len(data.x), dtype=np.int64), target_idx,
        batch_size, True, workers, seed + 1,
    )
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(config.get("learning_rate", 0.01)),
        momentum=float(config.get("momentum", 0.9)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )
    total_steps = epochs * max(len(source_train_loader), len(target_train_loader))
    warmup_steps = min(int(math.ceil(total_steps * warmup_ratio)), max(total_steps - 1, 0))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: learning_rate_factor(
            step / max(total_steps - 1, 1),
            float(config.get("lr_decay_gamma", 10.0)),
            float(config.get("lr_decay_power", 0.75)),
        ),
    )
    resolved_config = {
        **config,
        "model": "sensor_gat_cdan",
        "source_domains": source_domains,
        "target_domain": target_domain,
        "num_sensors": model.num_sensors,
        "device_used": str(device),
        "checkpoint_dir": portable_project_path(checkpoint_dir),
        "result_dir": portable_project_path(result_dir),
        "graph_neighbors": neighbors,
        "graph_warmup_ratio": warmup_ratio,
        "graph_domain_loss_weight": domain_weight,
        "graph_similarity": "mean_absolute_per_feature_source_train_pearson",
        "warmup_steps": warmup_steps,
        "graph_attention_heads": 2,
        "graph_attention_blocks": 2,
        "graph_fixed": True,
        "learning_rate_history": "mean_of_actual_step_learning_rates",
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
    }
    joblib.dump(scaler, checkpoint_dir / "scaler.joblib")
    save_yaml(resolved_config, checkpoint_dir / "config.yaml")
    save_yaml(resolved_config, result_dir / "config.yaml")
    np.savez_compressed(
        result_dir / "graph_structure.npz",
        similarity=similarity.numpy(), adjacency=adjacency.numpy(), source_train=source_train_idx,
    )
    np.savez_compressed(
        result_dir / "split_indices.npz",
        source_train=source_train_idx, source_val=source_val_idx, target=target_idx,
    )
    print(f"传感器GAT+CDAN实验：{dataset_name} {run_name}；设备：{device}")
    print(f"源域训练/验证：{len(source_train_idx)}/{len(source_val_idx)}；目标域：{len(target_idx)}")
    print(
        f"固定源域图：{model.num_sensors}节点，近邻数{neighbors}；"
        f"热身{warmup_steps}/{total_steps}步；域权重{domain_weight}"
    )
    patience = int(config.get("patience", 0))
    best_f1, best_epoch, stale_epochs, global_step = -1.0, 0, 0, 0
    history: list[dict] = []
    for epoch in range(epochs):
        stats, global_step = train_one_epoch(
            model, source_train_loader, target_train_loader, optimizer, device,
            global_step, total_steps, warmup_steps, domain_weight, scheduler,
        )
        val = validate_source(model, source_val_loader, device)
        row = {
            "epoch": epoch + 1,
            "train_loss": stats["loss"],
            "class_loss": stats["class_loss"],
            "conditional_domain_loss": stats["domain_loss"],
            "weighted_conditional_domain": stats["weighted_domain"],
            "conditional_domain_accuracy": stats["domain_accuracy"],
            "train_accuracy": stats["accuracy"],
            "adversarial_steps": stats["adversarial_steps"],
            "grl_coefficient": stats["grl_coefficient"],
            "conditional_domain_weight": domain_weight,
            "conditional_effective_adversarial_strength": stats["effective_adversarial_strength"],
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
            "learning_rate": stats["learning_rate"],
        }
        history.append(row)
        save_json(history, result_dir / "history.json")
        domain_text = "未启用" if stats["domain_loss"] is None else f"{stats['domain_loss']:.4f}"
        print(
            f"轮次 {epoch + 1:03d}/{epochs:03d} 总损失={stats['loss']:.4f} "
            f"CE={stats['class_loss']:.4f} 条件域损失={domain_text} "
            f"验证F1={val['macro_f1']:.4f} 学习率={stats['learning_rate']:.6f}"
        )
        # 完全处于纯CE热身的轮次不参与权重选择，也不增加早停计数。
        if stats["adversarial_steps"] == 0:
            continue
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch, stale_epochs = val["macro_f1"], epoch + 1, 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_type": "sensor_gat_cdan",
                    "num_classes": data.num_classes,
                    "num_sensors": model.num_sensors,
                    "label_names": data.label_names,
                    "best_epoch": best_epoch,
                    "best_source_val_macro_f1": best_f1,
                    "config": resolved_config,
                    "warmup_steps": warmup_steps,
                    "graph_similarity": similarity,
                    "source_train_indices": source_train_idx,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
            if patience > 0 and stale_epochs >= patience:
                print(f"对抗阶段源域验证F1连续{patience}轮未提升，提前停止")
                break
    if best_epoch == 0:
        raise RuntimeError("没有包含对抗步骤的可选检查点")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    target_eval_loader = make_loader(x_scaled, data.y, target_idx, batch_size, False, workers, seed)
    y_true, y_pred, features = predict_loader(model, target_eval_loader, device)
    metrics = classification_metrics(y_true, y_pred, data.label_names)
    np.savez_compressed(
        result_dir / "target_features.npz", features=features.astype(np.float32),
        y_true=y_true, y_pred=y_pred, sample_ids=data.sample_ids[target_idx],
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
        "model": "sensor_gat_cdan",
        "source_domains": source_domains,
        "target_domain": target_domain,
        "best_epoch": best_epoch,
        "best_source_val_macro_f1": best_f1,
        "target_metrics": metrics,
        "parameter_count": resolved_config["parameter_count"],
    }
    save_json(result, result_dir / "metrics.json")
    plot_history(history, result_dir / "training_curve.png")
    plot_graph_domain_diagnostics(history, result_dir / "conditional_domain_diagnostics.png")
    plot_confusion(metrics["confusion_matrix"], data.label_names, result_dir / "confusion_matrix.png")
    print(f"目标域准确率={metrics['accuracy']:.4f}，宏平均F1={metrics['macro_f1']:.4f}")
    print(f"模型权重：{checkpoint_dir}\n实验结果：{result_dir}")
    return result


def main() -> None:
    """单组训练入口，结束后按已有唯一键更新协议CSV。"""

    parser = argparse.ArgumentParser(description="训练独立传感器图注意力+CDAN漂移补偿模型")
    parser.add_argument("--config", required=True)
    parser.add_argument("--source", nargs="+", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--graph-neighbors", type=int)
    parser.add_argument("--warmup-ratio", type=float)
    parser.add_argument("--domain-loss-weight", type=float)
    args = parser.parse_args()
    config = load_config(args.config)
    config["source_domains"] = [parse_domain(value) for value in args.source]
    config["target_domain"] = parse_domain(args.target)
    for name, key in (
        ("epochs", "epochs"), ("batch_size", "batch_size"), ("learning_rate", "learning_rate"),
        ("seed", "seed"), ("device", "device"), ("graph_neighbors", "graph_neighbors"),
        ("warmup_ratio", "graph_warmup_ratio"), ("domain_loss_weight", "graph_domain_loss_weight"),
    ):
        if getattr(args, name) is not None:
            config[key] = getattr(args, name)
    result = run_sensor_gat_cdan(config)
    upsert_protocol_summary(config, result)


if __name__ == "__main__":
    main()
