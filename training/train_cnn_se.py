"""CNN+SELayer 的完整训练、验证、测试和结果保存流程。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn


# 支持直接运行 `python training/train_cnn_se.py`。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.cnn_se import CNNSE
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


def train_one_epoch(model, loader, optimizer, device: torch.device, scheduler=None) -> dict:
    """使用源域有标签样本完成一轮 CNN+SELayer 训练。"""

    model.train()
    loss_sum = 0.0
    sample_count = 0
    correct_count = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        class_logits = model(x)
        loss = nn.functional.cross_entropy(class_logits, y)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        loss_sum += loss.item() * len(y)
        sample_count += len(y)
        correct_count += (class_logits.argmax(dim=1) == y).sum().item()
    return {
        "loss": loss_sum / sample_count,
        "accuracy": correct_count / sample_count,
    }


def run_cnn_se(config: dict) -> dict:
    """运行一组源域到目标域的 CNN+SELayer 实验。"""

    config = dict(config)
    dataset_name = str(config["dataset"])
    source_domains = [int(value) for value in config["source_domains"]]
    target_domain = int(config["target_domain"])
    validate_domain_split(source_domains, target_domain)
    seed = int(config.get("seed", 42))
    epochs = int(config.get("epochs", 50))
    if epochs < 1:
        raise ValueError("epochs 必须大于等于1")
    set_seed(seed)

    # 目标域标签不参与划分、标准化拟合或模型选择。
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
        "cnn_se",
        source_domains,
        target_domain,
    )
    checkpoint_path = checkpoint_dir / "best.pt"
    batch_size = int(config.get("batch_size", 128))
    workers = int(config.get("num_workers", 0))
    source_train_loader = make_loader(
        x_scaled, data.y, source_train_idx, batch_size, True, workers, seed
    )
    source_val_loader = make_loader(
        x_scaled, data.y, source_val_idx, batch_size, False, workers, seed
    )
    target_loader = make_loader(
        x_scaled, data.y, target_idx, batch_size, False, workers, seed
    )

    device = resolve_device(str(config.get("device", "auto")))
    model = CNNSE(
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
    total_steps = max(epochs * len(source_train_loader), 1)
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

    print(f"CNN+SELayer 实验：{dataset_name} {run_name}")
    print(f"设备：{device}；源域训练/验证：{len(source_train_idx)}/{len(source_val_idx)}；目标域：{len(target_idx)}")
    for epoch in range(epochs):
        train_stats = train_one_epoch(
            model,
            source_train_loader,
            optimizer,
            device,
            scheduler,
        )
        val_stats = validate_source(model, source_val_loader, device)
        row = {
            "epoch": epoch + 1,
            "train_loss": train_stats["loss"],
            "train_accuracy": train_stats["accuracy"],
            "val_loss": val_stats["loss"],
            "val_accuracy": val_stats["accuracy"],
            "val_macro_f1": val_stats["macro_f1"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"轮次 {epoch + 1:03d}/{epochs:03d} "
            f"训练损失={row['train_loss']:.4f} "
            f"验证损失={row['val_loss']:.4f} "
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
                    "model_type": "cnn_se",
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

    # 只在训练完成并选好最佳模型后，才使用目标域标签计算最终指标。
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    y_true, y_pred, features = predict_loader(model, target_loader, device)
    target_metrics = classification_metrics(y_true, y_pred, data.label_names)

    resolved_config = {
        **config,
        "model": "cnn_se",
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
        "model": "cnn_se",
        "source_domains": source_domains,
        "target_domain": target_domain,
        "best_epoch": best_epoch,
        "best_source_val_macro_f1": best_f1,
        "target_metrics": target_metrics,
    }
    save_json(result, result_dir / "metrics.json")
    plot_history(history, result_dir / "training_curve.png")
    plot_confusion(target_metrics["confusion_matrix"], data.label_names, result_dir / "confusion_matrix.png")
    print(f"目标域准确率={target_metrics['accuracy']:.4f}，宏平均F1={target_metrics['macro_f1']:.4f}")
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
    """解析命令行参数并开始一组 CNN+SELayer 训练。"""

    parser = argparse.ArgumentParser(description="训练 CNN+SELayer 气体分类基线。")
    parser.add_argument("--config", required=True, help="实验配置文件，例如 configs/uci_setting1.yaml")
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
    result = run_cnn_se(config)
    upsert_protocol_summary(config, result)


if __name__ == "__main__":
    main()
