"""分类指标、验证和批量预测工具。"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn


@torch.no_grad()
def validate_source(model, loader, device: torch.device) -> dict:
    """只使用源域验证集选择最佳模型。"""

    model.eval()
    total_loss = 0.0
    sample_count = 0
    truths: list[int] = []
    predictions: list[int] = []
    for x, y in loader:
        x, y_device = x.to(device), y.to(device)
        output = model(x)
        logits = output[0] if isinstance(output, tuple) else output
        loss = nn.functional.cross_entropy(logits, y_device)
        total_loss += loss.item() * len(y)
        sample_count += len(y)
        truths.extend(y.numpy().tolist())
        predictions.extend(logits.argmax(dim=1).cpu().numpy().tolist())
    return {
        "loss": total_loss / sample_count,
        "accuracy": float(accuracy_score(truths, predictions)),
        "macro_f1": float(f1_score(truths, predictions, average="macro", zero_division=0)),
    }


@torch.no_grad()
def predict_loader(model, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回真实标签、预测标签和模型提取的128维共享特征。"""

    model.eval()
    truths = []
    predictions = []
    features_all = []
    for x, y in loader:
        output = model(x.to(device), return_features=True)
        if len(output) == 3:
            class_logits, _, features = output
        else:
            class_logits, features = output
        truths.append(y.numpy())
        predictions.append(class_logits.argmax(dim=1).cpu().numpy())
        features_all.append(features.cpu().numpy())
    return np.concatenate(truths), np.concatenate(predictions), np.concatenate(features_all)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, label_names: list[str]) -> dict:
    """计算准确率、宏平均 Precision/Recall/F1 和混淆矩阵。"""

    labels = list(range(len(label_names)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=label_names,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
