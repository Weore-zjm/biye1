"""基础 CNN-CDAN 的完整训练、验证、测试和结果保存流程。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterator

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn


# 支持直接运行 `python training/train_cdan.py`。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.cnn_cdan import CNNCDAN, grl_schedule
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
from utils.visualization import plot_confusion, plot_history


def _infinite(loader) -> Iterator:
    """循环读取数据，使不同大小的源域和目标域能够配对训练。"""

    while True:
        yield from loader


def compute_cdan_loss(
    source_class_logits: torch.Tensor,
    source_labels: torch.Tensor,
    source_domain_logits: torch.Tensor,
    target_domain_logits: torch.Tensor,
    domain_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算基础 CDAN 损失；不接收目标域气体标签。"""

    class_loss = nn.functional.cross_entropy(source_class_logits, source_labels)
    domain_logits = torch.cat(
        [source_domain_logits, target_domain_logits],
        dim=0,
    )
    domain_labels = torch.cat(
        [
            torch.zeros(len(source_domain_logits), dtype=torch.long, device=domain_logits.device),
            torch.ones(len(target_domain_logits), dtype=torch.long, device=domain_logits.device),
        ],
        dim=0,
    )
    domain_loss = nn.functional.cross_entropy(domain_logits, domain_labels)
    total_loss = class_loss + float(domain_weight) * domain_loss
    return total_loss, class_loss, domain_loss


def train_one_epoch(
    model,
    source_loader,
    target_loader,
    optimizer,
    device: torch.device,
    epoch_index: int,
    total_epochs: int,
    domain_weight: float,
    scheduler=None,
) -> dict:
    """完成一轮源域分类和条件域对抗训练。"""

    model.train()
    source_iterator = _infinite(source_loader)
    target_iterator = _infinite(target_loader)
    steps = max(len(source_loader), len(target_loader))
    loss_sum = 0.0
    class_loss_sum = 0.0
    domain_loss_sum = 0.0
    source_correct = 0
    source_count = 0
    domain_correct = 0
    domain_count = 0

    for step in range(steps):
        progress = (epoch_index * steps + step) / max(total_epochs * steps - 1, 1)
        model.set_grl_coefficient(grl_schedule(progress))
        source_x, source_y = next(source_iterator)
        # 目标域类别标签不参与 CDAN 训练，只使用目标域输入。
        target_x, _ = next(target_iterator)
        source_x = source_x.to(device)
        source_y = source_y.to(device)
        target_x = target_x.to(device)

        optimizer.zero_grad(set_to_none=True)
        source_class_logits, source_domain_logits, target_domain_logits = model.forward_domains(
            source_x, target_x
        )
        loss, class_loss, domain_loss = compute_cdan_loss(
            source_class_logits,
            source_y,
            source_domain_logits,
            target_domain_logits,
            domain_weight,
        )
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        loss_sum += loss.item()
        class_loss_sum += class_loss.item()
        domain_loss_sum += domain_loss.item()
        source_correct += (source_class_logits.argmax(dim=1) == source_y).sum().item()
        source_count += len(source_y)
        combined_logits = torch.cat(
            [source_domain_logits, target_domain_logits]
        )
        combined_labels = torch.cat(
            [
                torch.zeros(len(source_domain_logits), dtype=torch.long, device=device),
                torch.ones(len(target_domain_logits), dtype=torch.long, device=device),
            ]
        )
        domain_correct += (combined_logits.argmax(dim=1) == combined_labels).sum().item()
        domain_count += len(combined_labels)

    return {
        "loss": loss_sum / steps,
        "class_loss": class_loss_sum / steps,
        "domain_loss": domain_loss_sum / steps,
        "accuracy": source_correct / source_count,
        "domain_accuracy": domain_correct / domain_count,
        "grl_coefficient": model.grl.coefficient,
    }


def run_cdan(config: dict) -> dict:
    """运行一组源域到目标域的基础 CNN-CDAN 实验。"""

    config = dict(config)
    dataset_name = str(config["dataset"])
    source_domains = [int(value) for value in config["source_domains"]]
    target_domain = int(config["target_domain"])
    validate_domain_split(source_domains, target_domain)
    seed = int(config.get("seed", 42))
    epochs = int(config.get("epochs", 100))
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
        "cdan",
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
        data.y,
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
    model = CNNCDAN(
        num_classes=data.num_classes,
        dropout=float(config.get("dropout", 0.3)),
    ).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(config.get("learning_rate", 0.01)),
        momentum=float(config.get("momentum", 0.9)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )
    steps_per_epoch = max(len(source_train_loader), len(target_train_loader))
    total_steps = max(epochs * steps_per_epoch, 1)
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
    history: list[dict] = []

    print(f"CDAN 实验：{dataset_name} {run_name}")
    print(
        f"设备：{device}；源域训练/验证："
        f"{len(source_train_idx)}/{len(source_val_idx)}；目标域：{len(target_idx)}"
    )
    for epoch in range(epochs):
        train_stats = train_one_epoch(
            model,
            source_train_loader,
            target_train_loader,
            optimizer,
            device,
            epoch,
            epochs,
            float(config.get("domain_loss_weight", 1.0)),
            scheduler,
        )
        val_stats = validate_source(model, source_val_loader, device)
        row = {
            "epoch": epoch + 1,
            "train_loss": train_stats["loss"],
            "class_loss": train_stats["class_loss"],
            "domain_loss": train_stats["domain_loss"],
            "train_accuracy": train_stats["accuracy"],
            "domain_accuracy": train_stats["domain_accuracy"],
            "grl_coefficient": train_stats["grl_coefficient"],
            "val_loss": val_stats["loss"],
            "val_accuracy": val_stats["accuracy"],
            "val_macro_f1": val_stats["macro_f1"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"轮次 {epoch + 1:03d}/{epochs:03d} "
            f"总损失={row['train_loss']:.4f} "
            f"分类损失={row['class_loss']:.4f} "
            f"条件域损失={row['domain_loss']:.4f} "
            f"验证F1={row['val_macro_f1']:.4f} "
            f"学习率={row['learning_rate']:.6f}"
        )

        if val_stats["macro_f1"] > best_f1:
            best_f1 = val_stats["macro_f1"]
            best_epoch = epoch + 1
            stale_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_type": "cdan",
                    "num_classes": data.num_classes,
                    "label_names": data.label_names,
                    "best_epoch": best_epoch,
                    "best_source_val_macro_f1": best_f1,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
            if patience > 0 and stale_epochs >= patience:
                print(f"源域验证F1连续{patience}轮没有提升，提前停止")
                break

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    y_true, y_pred, features = predict_loader(model, target_eval_loader, device)
    target_metrics = classification_metrics(y_true, y_pred, data.label_names)

    resolved_config = {
        **config,
        "model": "cdan",
        "source_domains": source_domains,
        "target_domain": target_domain,
        "device_used": str(device),
        "checkpoint_dir": portable_project_path(checkpoint_dir),
        "result_dir": portable_project_path(result_dir),
        "entropy_conditioning": False,
        "randomized_multilinear_map": False,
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
        "model": "cdan",
        "source_domains": source_domains,
        "target_domain": target_domain,
        "best_epoch": best_epoch,
        "best_source_val_macro_f1": best_f1,
        "target_metrics": target_metrics,
    }
    save_json(result, result_dir / "metrics.json")
    plot_history(history, result_dir / "training_curve.png")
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
    """使用命令行参数覆盖配置文件中的少量常用参数。"""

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
    """解析命令行参数并开始一组基础 CDAN 训练。"""

    parser = argparse.ArgumentParser(description="训练基础 CNN-CDAN 漂移补偿模型。")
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
    args = parser.parse_args()

    config = load_config(args.config)
    config["source_domains"] = [parse_domain(value) for value in args.source]
    config["target_domain"] = parse_domain(args.target)
    config = _apply_optional_overrides(config, args)
    result = run_cdan(config)
    upsert_protocol_summary(config, result)


if __name__ == "__main__":
    main()
