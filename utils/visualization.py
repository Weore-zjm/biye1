"""训练曲线和混淆矩阵绘图工具。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import seaborn as sns


def _configure_chinese_font() -> None:
    """优先选择系统中能够显示中文的字体。"""

    candidates = [
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    ]
    for font_path in candidates:
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))
            font_name = font_manager.FontProperties(fname=str(font_path)).get_name()
            plt.rcParams["font.sans-serif"] = [font_name]
            plt.rcParams["axes.unicode_minus"] = False
            return


_configure_chinese_font()


def plot_confusion(matrix: list[list[int]], label_names: list[str], output_path: str | Path) -> None:
    """保存目标域混淆矩阵。"""

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        np.asarray(matrix),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_names,
        yticklabels=label_names,
        ax=ax,
    )
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title("目标域混淆矩阵")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_history(history: list[dict], output_path: str | Path) -> None:
    """保存训练损失、源域验证 F1 和域判别准确率曲线。"""

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="训练集")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="源域验证集")
    axes[0].set_title("损失")
    axes[0].set_xlabel("训练轮次")
    axes[0].legend()
    axes[1].plot(epochs, [row["val_macro_f1"] for row in history], label="源域验证宏平均F1")
    if history and "domain_accuracy" in history[0]:
        axes[1].plot(epochs, [row["domain_accuracy"] for row in history], label="域判别准确率")

    axes[1].set_ylim(0, 1)
    axes[1].set_title("训练诊断")
    axes[1].set_xlabel("训练轮次")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
