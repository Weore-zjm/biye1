"""训练诊断、特征分布和协议结果的公共绘图工具。"""

from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns


# 颜色之外同时使用点形和线型，确保黑白打印时仍能区分不同模型或数据域。
ACCESSIBLE_COLORS = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#F0E442",
    "#000000",
]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "*"]
LINE_STYLES = ["-", "--", "-.", ":"]
MODEL_DISPLAY_NAMES = {
    "cnn": "CNN",
    "dann": "CNN+DANN",
    "cdan": "CNN+CDAN",
    "cnn_se": "CNN+SELayer",
    "cnn_se_dann": "CNN+SELayer+DANN",
    "cnn_se_dann_rcca_rsp": "CNN+SELayer+DANN+RCCA+RSP 候选损失",
    "cnn_se_cdan_rsp_rcca": "CNN+SE+CDAN+RCCA+RSP",
    "shared_dual_branch_dann_cdan": "共享双分支 DANN+CDAN",
    "independent_dual_encoder_dann_cdan": "独立CNN-SE/注意力 DANN+CDAN",
    "sensor_gat_cdan": "传感器图注意力+CDAN",
    "light_dual_encoder_cdan_e_sam": "轻量双编码器 CDAN+E+SAM",
    "light_dual_encoder_ce_sam": "轻量双编码器 CE+SAM",
    "light_dual_encoder_v2_cdan_e_sam": "轻量双编码器 V2 CDAN+E+SAM",
}


def _configure_chinese_font() -> None:
    """优先选择系统中能够正确显示中文的字体。"""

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


def _save_figure(fig: plt.Figure, output_path: str | Path) -> None:
    """以不透明白底保存图片，并统一创建输出目录。"""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, facecolor="white")
    plt.close(fig)


def _figures_deferred() -> bool:
    """批量协议训练阶段延后绘图，避免绘图异常中断后续模型。"""

    return os.environ.get("GRADUATION_DEFER_FIGURES") == "1"


_configure_chinese_font()


def normalize_confusion_matrix(matrix: Sequence[Sequence[int | float]]) -> np.ndarray:
    """按真实类别逐行归一化混淆矩阵，零样本行保持为零。"""

    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("混淆矩阵必须是方阵")
    row_sums = values.sum(axis=1, keepdims=True)
    return np.divide(values, row_sums, out=np.zeros_like(values), where=row_sums != 0)


def plot_confusion(
    matrix: list[list[int]],
    label_names: list[str],
    output_path: str | Path,
    auto_complete: bool = True,
) -> None:
    """保存计数型混淆矩阵，并在同目录自动保存逐行归一化版本。"""

    if _figures_deferred():
        return
    output_path = Path(output_path)
    values = np.asarray(matrix, dtype=np.int64)
    with plt.rc_context({"axes.grid": False}):
        fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
        sns.heatmap(
            values,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=label_names,
            yticklabels=label_names,
            cbar_kws={"label": "样本数"},
            ax=ax,
        )
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
        ax.set_title("目标域混淆矩阵（样本数）")
        _save_figure(fig, output_path)

        normalized = normalize_confusion_matrix(values)
        normalized_path = output_path.with_name(f"{output_path.stem}_normalized{output_path.suffix}")
        fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
        sns.heatmap(
            normalized,
            annot=True,
            fmt=".1%",
            vmin=0.0,
            vmax=1.0,
            cmap="Blues",
            xticklabels=label_names,
            yticklabels=label_names,
            cbar_kws={"label": "占真实类别的比例"},
            ax=ax,
        )
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
        ax.set_title("目标域归一化混淆矩阵（按真实类别）")
        _save_figure(fig, normalized_path)

    # 所有训练入口都在保存完权重和结果后调用本函数，因此可在不改训练文件的
    # 前提下自动补齐 PCA、t-SNE 和适用的 SELayer 热力图。
    result_dir = output_path.parent
    required_files = ("config.yaml", "history.json", "metrics.json")
    auto_disabled = os.environ.get("GRADUATION_SKIP_AUTO_FIGURES") == "1"
    if (
        auto_complete
        and not auto_disabled
        and output_path.stem == "confusion_matrix"
        and all((result_dir / name).exists() for name in required_files)
    ):
        from scripts.generate_figures import generate_supplementary_figures

        generated = generate_supplementary_figures(result_dir)
        print(f"已自动生成特征与 SE 可视化：{', '.join(generated)}")


def plot_history(history: list[dict], output_path: str | Path) -> None:
    """保存损失、源域验证 Macro-F1 和真实学习率三联图。"""

    if _figures_deferred():
        return
    if not history:
        raise ValueError("训练历史为空，无法绘制训练曲线")
    required = {"epoch", "train_loss", "val_loss", "val_macro_f1", "learning_rate"}
    missing = required.difference(history[0])
    if missing:
        raise KeyError(f"训练历史缺少字段：{sorted(missing)}")

    epochs = [row["epoch"] for row in history]
    monitor_label = str(history[0].get("monitor_label", "源域验证"))
    with plt.rc_context({"axes.grid": True, "grid.alpha": 0.25}):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
        axes[0].plot(
            epochs,
            [row["train_loss"] for row in history],
            color=ACCESSIBLE_COLORS[0],
            marker="o",
            markevery=max(len(epochs) // 12, 1),
            label="训练损失",
        )
        axes[0].plot(
            epochs,
            [row["val_loss"] for row in history],
            color=ACCESSIBLE_COLORS[1],
            linestyle="--",
            marker="s",
            markevery=max(len(epochs) // 12, 1),
            label=f"{monitor_label}损失",
        )
        axes[0].set(title="损失曲线", xlabel="训练轮次", ylabel="交叉熵/总损失")
        axes[0].legend()

        axes[1].plot(
            epochs,
            [row["val_macro_f1"] for row in history],
            color=ACCESSIBLE_COLORS[2],
            marker="^",
            markevery=max(len(epochs) // 12, 1),
            label=f"{monitor_label} Macro-F1",
        )
        if "domain_accuracy" in history[0]:
            axes[1].plot(
                epochs,
                [row["domain_accuracy"] for row in history],
                color=ACCESSIBLE_COLORS[3],
                linestyle="--",
                label="域判别准确率",
            )
        axes[1].set(
            title="验证指标",
            xlabel="训练轮次",
            ylabel="指标值",
            ylim=(0.0, 1.0),
        )
        axes[1].legend()

        axes[2].plot(
            epochs,
            [row["learning_rate"] for row in history],
            color=ACCESSIBLE_COLORS[4],
            marker="D",
            markevery=max(len(epochs) // 12, 1),
            label="学习率",
        )
        axes[2].set(title="学习率衰减", xlabel="训练轮次", ylabel="学习率")
        axes[2].legend()
        _save_figure(fig, output_path)


def plot_rcca_rsp_diagnostics(history: list[dict], output_path: str | Path) -> None:
    """绘制 RCCA+RSP 候选损失的原始损失、加权贡献和可靠覆盖诊断图。"""

    if _figures_deferred():
        return
    if not history:
        raise ValueError("训练历史为空，无法绘制RCCA+RSP 候选损失诊断图")
    required = {
        "epoch",
        "class_loss",
        "rcca_global_loss",
        "rcca_local_loss",
        "rsp_source_loss",
        "rsp_target_loss",
        "weighted_rcca",
        "weighted_rsp",
        "mean_reliability",
        "mean_coverage",
        "eta",
        "effective_adversarial_strength",
    }
    missing = required.difference(history[0])
    if missing:
        raise KeyError(f"RCCA+RSP 候选损失训练历史缺少字段：{sorted(missing)}")

    epochs = [row["epoch"] for row in history]
    mark_every = max(len(epochs) // 12, 1)
    with plt.rc_context({"axes.grid": True, "grid.alpha": 0.25}):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")

        raw_series = [
            ("class_loss", "源域 CE", ACCESSIBLE_COLORS[0], "o", "-"),
            ("rcca_global_loss", "RCCA 全局项", ACCESSIBLE_COLORS[1], "s", "--"),
            ("rcca_local_loss", "RCCA 条件项", ACCESSIBLE_COLORS[2], "^", "-."),
            ("rsp_source_loss", "RSP 来源项", ACCESSIBLE_COLORS[3], "D", ":"),
            ("rsp_target_loss", "RSP 目标项", ACCESSIBLE_COLORS[4], "v", "--"),
        ]
        for key, label, color, marker, line_style in raw_series:
            axes[0].plot(
                epochs,
                [row[key] for row in history],
                color=color,
                marker=marker,
                linestyle=line_style,
                markevery=mark_every,
                label=label,
            )
        axes[0].set(title="RCCA+RSP 候选损失原始损失", xlabel="训练轮次", ylabel="损失值")
        axes[0].legend(fontsize=8)

        contribution_series = [
            ("class_loss", "CE贡献", ACCESSIBLE_COLORS[0], "o", "-"),
            ("weighted_rcca", "加权RCCA贡献", ACCESSIBLE_COLORS[1], "s", "--"),
            ("weighted_rsp", "加权RSP贡献", ACCESSIBLE_COLORS[3], "^", "-."),
        ]
        for key, label, color, marker, line_style in contribution_series:
            axes[1].plot(
                epochs,
                [row[key] for row in history],
                color=color,
                marker=marker,
                linestyle=line_style,
                markevery=mark_every,
                label=label,
            )
        axes[1].set(title="总目标中的实际贡献", xlabel="训练轮次", ylabel="加权损失")
        axes[1].legend(fontsize=8)

        diagnostic_series = [
            ("mean_reliability", "目标平均可靠性", ACCESSIBLE_COLORS[2], "o", "-"),
            ("mean_coverage", "类别平均覆盖", ACCESSIBLE_COLORS[3], "s", "--"),
            ("eta", "全局/条件混合系数", ACCESSIBLE_COLORS[4], "^", "-."),
            (
                "effective_adversarial_strength",
                "实际对抗强度",
                ACCESSIBLE_COLORS[5],
                "D",
                ":",
            ),
        ]
        for key, label, color, marker, line_style in diagnostic_series:
            axes[2].plot(
                epochs,
                [row[key] for row in history],
                color=color,
                marker=marker,
                linestyle=line_style,
                markevery=mark_every,
                label=label,
            )
        axes[2].set(
            title="可靠覆盖与对抗强度",
            xlabel="训练轮次",
            ylabel="系数",
            ylim=(0.0, 1.0),
        )
        axes[2].legend(fontsize=8)
        _save_figure(fig, output_path)


def plot_dual_branch_diagnostics(history: list[dict], output_path: str | Path) -> None:
    """绘制双分支模型的域损失、域准确率和实际对抗强度。"""

    if _figures_deferred():
        return
    if not history:
        raise ValueError("训练历史为空，无法绘制双分支域对齐诊断图")
    required = {
        "epoch",
        "class_loss",
        "global_domain_loss",
        "conditional_domain_loss",
        "global_domain_accuracy",
        "conditional_domain_accuracy",
        "grl_coefficient",
        "global_effective_adversarial_strength",
        "conditional_effective_adversarial_strength",
    }
    missing = required.difference(history[0])
    if missing:
        raise KeyError(f"双分支训练历史缺少字段：{sorted(missing)}")

    def values(key: str) -> np.ndarray:
        """把热身阶段的空值保留为 NaN，使曲线显示为缺失而不是零。"""

        return np.asarray(
            [np.nan if row.get(key) is None else float(row[key]) for row in history],
            dtype=np.float64,
        )

    epochs = values("epoch")
    mark_every = max(len(epochs) // 12, 1)
    with plt.rc_context({"axes.grid": True, "grid.alpha": 0.25}):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")

        for key, label, color, marker, line_style in (
            ("class_loss", "源域分类 CE", ACCESSIBLE_COLORS[0], "o", "-"),
            ("global_domain_loss", "全局域损失", ACCESSIBLE_COLORS[1], "s", "--"),
            ("conditional_domain_loss", "条件域损失", ACCESSIBLE_COLORS[2], "^", "-."),
        ):
            axes[0].plot(
                epochs,
                values(key),
                color=color,
                marker=marker,
                linestyle=line_style,
                markevery=mark_every,
                label=label,
            )
        axes[0].set(title="分类与域损失", xlabel="训练轮次", ylabel="损失值")
        axes[0].legend(fontsize=8)

        axes[1].plot(
            epochs,
            values("global_domain_accuracy"),
            color=ACCESSIBLE_COLORS[1],
            marker="s",
            linestyle="--",
            markevery=mark_every,
            label="全局域准确率",
        )
        axes[1].plot(
            epochs,
            values("conditional_domain_accuracy"),
            color=ACCESSIBLE_COLORS[2],
            marker="^",
            linestyle="-.",
            markevery=mark_every,
            label="条件域准确率",
        )
        axes[1].axhline(
            0.5,
            color="#666666",
            linewidth=1.0,
            linestyle=":",
            label="二分类随机水平",
        )
        axes[1].set(
            title="平衡域判别准确率",
            xlabel="训练轮次",
            ylabel="准确率",
            ylim=(0.0, 1.0),
        )
        axes[1].legend(fontsize=8)

        for key, label, color, marker, line_style in (
            ("grl_coefficient", "GRL系数", ACCESSIBLE_COLORS[4], "D", "-"),
            (
                "global_effective_adversarial_strength",
                "全局实际对抗强度",
                ACCESSIBLE_COLORS[1],
                "s",
                "--",
            ),
            (
                "conditional_effective_adversarial_strength",
                "条件实际对抗强度",
                ACCESSIBLE_COLORS[2],
                "^",
                "-.",
            ),
        ):
            axes[2].plot(
                epochs,
                values(key),
                color=color,
                marker=marker,
                linestyle=line_style,
                markevery=mark_every,
                label=label,
            )
        axes[2].set(
            title="对抗强度调度",
            xlabel="训练轮次",
            ylabel="系数",
            ylim=(0.0, 1.0),
        )
        axes[2].legend(fontsize=8)
        _save_figure(fig, output_path)


def plot_light_dual_diagnostics(history: list[dict], output_path: str | Path) -> None:
    """绘制轻量双编码器的CDAN+E、SAM、门控和双学习率诊断。"""

    if _figures_deferred():
        return
    if not history:
        raise ValueError("训练历史为空，无法绘制轻量双编码器诊断图")
    required = {
        "epoch",
        "class_loss",
        "domain_loss",
        "domain_accuracy",
        "source_entropy_weight",
        "target_entropy_weight",
        "source_gate_mean",
        "target_gate_mean",
        "grl_coefficient",
        "effective_adversarial_strength",
        "sam_gradient_norm",
        "feature_learning_rate",
        "domain_learning_rate",
    }
    missing = required.difference(history[0])
    if missing:
        raise KeyError(f"轻量双编码器训练历史缺少字段：{sorted(missing)}")

    def values(key: str) -> np.ndarray:
        return np.asarray(
            [np.nan if row.get(key) is None else float(row[key]) for row in history],
            dtype=np.float64,
        )

    epochs = values("epoch")
    mark_every = max(len(epochs) // 12, 1)
    with plt.rc_context({"axes.grid": True, "grid.alpha": 0.25}):
        fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
        axes = axes.ravel()

        axes[0].plot(epochs, values("class_loss"), label="源域分类CE")
        axes[0].plot(epochs, values("domain_loss"), label="CDAN+E域损失")
        axes[0].set(title="分类与条件域损失", xlabel="训练轮次", ylabel="损失值")
        axes[0].legend(fontsize=8)

        axes[1].plot(
            epochs,
            values("domain_accuracy"),
            marker="o",
            markevery=mark_every,
            label="平衡域准确率",
        )
        axes[1].axhline(0.5, color="#666666", linestyle=":", label="随机水平")
        axes[1].set(
            title="条件域判别准确率",
            xlabel="训练轮次",
            ylabel="准确率",
            ylim=(0.0, 1.0),
        )
        axes[1].legend(fontsize=8)

        axes[2].plot(epochs, values("grl_coefficient"), label="GRL系数")
        axes[2].plot(
            epochs,
            values("effective_adversarial_strength"),
            label="实际对抗强度",
        )
        axes[2].set(
            title="对抗强度调度",
            xlabel="训练轮次",
            ylabel="系数",
            ylim=(0.0, 1.0),
        )
        axes[2].legend(fontsize=8)

        axes[3].plot(epochs, values("source_entropy_weight"), label="源域熵权重")
        axes[3].plot(epochs, values("target_entropy_weight"), label="目标域熵权重")
        axes[3].set(title="CDAN+E平均权重", xlabel="训练轮次", ylabel="平均权重")
        axes[3].legend(fontsize=8)

        axes[4].plot(epochs, values("source_gate_mean"), label="源域门控均值")
        axes[4].plot(epochs, values("target_gate_mean"), label="目标域门控均值")
        axes[4].set(
            title="门控融合比例",
            xlabel="训练轮次",
            ylabel="CNN分支权重",
            ylim=(0.0, 1.0),
        )
        axes[4].legend(fontsize=8)

        axes[5].plot(epochs, values("feature_learning_rate"), label="SAM基础学习率")
        axes[5].plot(epochs, values("domain_learning_rate"), label="域头学习率")
        axes[5].plot(
            epochs,
            values("sam_gradient_norm"),
            linestyle=":",
            label="SAM分类梯度范数",
        )
        axes[5].set(title="优化器诊断", xlabel="训练轮次", ylabel="数值")
        axes[5].legend(fontsize=8)
        _save_figure(fig, output_path)


def plot_embedding(
    coordinates: np.ndarray,
    labels: np.ndarray,
    domains: np.ndarray,
    label_names: Sequence[str],
    source_domains: Sequence[int],
    target_domain: int,
    method_name: str,
    output_path: str | Path,
) -> None:
    """绘制类别视角和批次视角的二维特征分布双面板图。"""

    coordinates = np.asarray(coordinates)
    labels = np.asarray(labels)
    domains = np.asarray(domains)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("降维坐标必须是 [样本数, 2] 数组")
    if not (len(coordinates) == len(labels) == len(domains)):
        raise ValueError("坐标、类别和域编号的样本数必须相同")

    source_set = {int(value) for value in source_domains}
    group_names = np.where(np.isin(domains, list(source_set)), "源域", "目标域")
    group_markers = {"源域": "o", "目标域": "^"}
    classes = sorted(np.unique(labels).astype(int).tolist())
    unique_domains = sorted(np.unique(domains).astype(int).tolist())

    with plt.rc_context({"axes.grid": True, "grid.alpha": 0.18}):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), layout="constrained")
        for class_index in classes:
            color = ACCESSIBLE_COLORS[class_index % len(ACCESSIBLE_COLORS)]
            for group_name, marker in group_markers.items():
                mask = (labels == class_index) & (group_names == group_name)
                if np.any(mask):
                    axes[0].scatter(
                        coordinates[mask, 0],
                        coordinates[mask, 1],
                        s=18,
                        alpha=0.7,
                        color=color,
                        marker=marker,
                        linewidths=0.25,
                        edgecolors="white",
                    )
        class_handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                color=ACCESSIBLE_COLORS[index % len(ACCESSIBLE_COLORS)],
                label=label_names[index],
                markersize=7,
            )
            for index in classes
        ]
        domain_handles = [
            Line2D(
                [0],
                [0],
                marker=marker,
                linestyle="none",
                color="#555555",
                label=group_name,
                markersize=7,
            )
            for group_name, marker in group_markers.items()
        ]
        axes[0].legend(
            handles=[*class_handles, *domain_handles],
            title="颜色=气体类别，形状=域类型",
            loc="best",
            ncols=2 if len(class_handles) > 4 else 1,
        )
        axes[0].set_title(f"{method_name}：按气体类别与域类型")

        domain_colors = plt.get_cmap("tab20", max(len(unique_domains), 1))
        for index, domain in enumerate(unique_domains):
            mask = domains == domain
            axes[1].scatter(
                coordinates[mask, 0],
                coordinates[mask, 1],
                s=18,
                alpha=0.7,
                color=domain_colors(index),
                marker=MARKERS[index % len(MARKERS)],
                linewidths=0.25,
                edgecolors="white",
                label=f"B{domain}" + ("（目标）" if domain == int(target_domain) else ""),
            )
        axes[1].legend(title="数据批次", loc="best", ncols=2 if len(unique_domains) > 6 else 1)
        axes[1].set_title(f"{method_name}：按数据批次")

        finite_coordinates = coordinates[np.isfinite(coordinates).all(axis=1)]
        if len(finite_coordinates) == 0:
            raise ValueError("降维坐标不包含有限数值")
        coordinate_min = finite_coordinates.min(axis=0)
        coordinate_max = finite_coordinates.max(axis=0)
        span = np.maximum(coordinate_max - coordinate_min, 1e-6)
        lower = coordinate_min - 0.05 * span
        upper = coordinate_max + 0.05 * span
        for ax in axes:
            ax.set_xlabel(f"{method_name} 维度1")
            ax.set_ylabel(f"{method_name} 维度2")
            ax.set_xlim(lower[0], upper[0])
            ax.set_ylim(lower[1], upper[1])
            ax.set_aspect("equal", adjustable="box")
        _save_figure(fig, output_path)


def plot_se_channel_weights(
    layer_matrices: Mapping[str, np.ndarray],
    row_labels: Sequence[str],
    output_path: str | Path,
) -> None:
    """绘制任意数量SE层的学习特征通道权重热力图。"""

    if not layer_matrices:
        raise ValueError("没有可绘制的 SELayer 通道权重")
    layer_count = len(layer_matrices)
    height = max(3.0 * layer_count, 7.5)
    with plt.rc_context({"axes.grid": False}):
        fig, axes = plt.subplots(
            layer_count,
            1,
            figsize=(16, height),
            layout="constrained",
            squeeze=False,
        )
        for index, (layer_name, matrix) in enumerate(layer_matrices.items()):
            ax = axes[index, 0]
            values = np.asarray(matrix, dtype=np.float64)
            channel_count = values.shape[1]
            tick_step = max(channel_count // 16, 1)
            channel_labels = [
                f"C{channel + 1}" if channel % tick_step == 0 else ""
                for channel in range(channel_count)
            ]
            sns.heatmap(
                values,
                vmin=0.0,
                vmax=1.0,
                cmap="viridis",
                xticklabels=channel_labels,
                yticklabels=row_labels,
                cbar=index == layer_count - 1,
                cbar_kws={"label": "平均 SE 权重"},
                ax=ax,
            )
            ax.set_title(f"{layer_name}（{channel_count}个学习特征通道）")
            ax.set_xlabel("学习特征通道（不是原始传感器）")
            ax.set_ylabel("域类型与气体类别")
        fig.suptitle("SELayer 通道权重热力图", fontsize=14)
        _save_figure(fig, output_path)


def _target_sort_key(value) -> tuple[int, str]:
    """将目标批次按数字顺序排序，无法解析时放在最后。"""

    text = str(value).strip()
    if text.lower().startswith("b"):
        text = text[1:]
    try:
        return int(float(text)), str(value)
    except ValueError:
        return 10**9, str(value)


def prepare_protocol_series(
    summary: pd.DataFrame,
    metric: str,
    protocol: str | None = None,
    target_domains: Sequence[int] | None = None,
) -> tuple[list, OrderedDict[str, list[float]]]:
    """整理协议折线数据，并使用 NaN 明确保留缺失目标批次。"""

    required = {"model", "target_domain", metric}
    missing = required.difference(summary.columns)
    if missing:
        raise KeyError(f"协议汇总表缺少字段：{sorted(missing)}")
    table = summary.copy()
    if protocol is not None and "protocol" in table.columns:
        table = table[table["protocol"].astype(str) == str(protocol)]
    if table.empty:
        raise ValueError("协议汇总表没有可绘制的数据")

    ambiguous_pairs = []
    if "source_domains" in table.columns:
        for (model_name, target_domain), group in table.groupby(
            ["model", "target_domain"],
            dropna=False,
        ):
            if group["source_domains"].astype(str).nunique(dropna=False) > 1:
                ambiguous_pairs.append(f"{model_name}→B{target_domain}")
    if ambiguous_pairs:
        raise ValueError(
            "同一协议中存在模型和目标批次相同、但源域组合不同的多条记录："
            f"{ambiguous_pairs}。请先筛选要比较的实验，避免静默覆盖。"
        )
    table = table.drop_duplicates(subset=["model", "target_domain"], keep="last")
    observed_targets = table["target_domain"].dropna().unique().tolist()
    # 官方协议提供完整批次轴；所有模型都没有某批次结果时也保留空位。
    targets = sorted(
        set(observed_targets).union(target_domains if target_domains is not None else []),
        key=_target_sort_key,
    )
    models = table["model"].astype(str).drop_duplicates().tolist()
    series: OrderedDict[str, list[float]] = OrderedDict()
    for model_name in models:
        model_rows = table[table["model"].astype(str) == model_name]
        values_by_target = {
            row["target_domain"]: float(row[metric])
            for _, row in model_rows.iterrows()
            if pd.notna(row[metric])
        }
        series[model_name] = [values_by_target.get(target, np.nan) for target in targets]
    return targets, series


def plot_protocol_comparisons(
    summary: pd.DataFrame,
    output_dir: str | Path,
    protocol: str | None = None,
    target_domains: Sequence[int] | None = None,
) -> tuple[Path, Path]:
    """根据协议汇总表绘制 Accuracy 和 Macro-F1 跨目标批次折线图。"""

    required = {"model", "target_domain", "accuracy", "macro_f1"}
    missing = required.difference(summary.columns)
    if missing:
        raise KeyError(f"协议汇总表缺少字段：{sorted(missing)}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs = []
    for metric, title, filename in (
        ("accuracy", "各目标批次 Accuracy 对比", "accuracy_comparison.png"),
        ("macro_f1", "各目标批次 Macro-F1 对比", "macro_f1_comparison.png"),
    ):
        targets, series = prepare_protocol_series(summary, metric, protocol, target_domains)
        with plt.rc_context({"axes.grid": True, "grid.alpha": 0.25}):
            fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
            for model_index, (model_name, values) in enumerate(series.items()):
                ax.plot(
                    range(len(targets)),
                    values,
                    color=ACCESSIBLE_COLORS[model_index % len(ACCESSIBLE_COLORS)],
                    marker=MARKERS[model_index % len(MARKERS)],
                    linestyle=LINE_STYLES[model_index % len(LINE_STYLES)],
                    linewidth=1.8,
                    markersize=6,
                    label=MODEL_DISPLAY_NAMES.get(model_name, model_name),
                )
            ax.set_xticks(range(len(targets)), [f"B{int(float(value))}" for value in targets])
            ax.set_ylim(0.0, 1.0)
            ax.set_xlabel("目标批次")
            ax.set_ylabel("Accuracy" if metric == "accuracy" else "Macro-F1")
            ax.set_title(title)
            ax.legend(title="模型", ncols=2 if len(series) > 3 else 1)
            output_path = output_dir / filename
            _save_figure(fig, output_path)
            outputs.append(output_path)
    return outputs[0], outputs[1]


def plot_graph_domain_diagnostics(history: list[dict], output_path: str | Path) -> None:
    """单条件域头诊断，热身无域观测时保留空缺而不是伪造0。"""

    if _figures_deferred():
        return
    epochs = [row["epoch"] for row in history]
    with plt.rc_context({"axes.grid": True, "grid.alpha": 0.25}):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
        for axis, key, title in zip(axes, (
            "conditional_domain_loss", "conditional_domain_accuracy", "conditional_effective_adversarial_strength",
        ), ("条件域损失（仅对抗步骤）", "域平衡准确率", "实际对抗强度（整轮均值）")):
            values = [np.nan if row.get(key) is None else row[key] for row in history]
            axis.plot(epochs, values, marker="o", color=ACCESSIBLE_COLORS[0])
            axis.set(title=title, xlabel="训练轮次")
        axes[1].axhline(0.5, color="gray", linestyle="--", label="平衡随机水平")
        axes[1].set_ylim(0.0, 1.0)
        axes[1].legend()
        axes[2].set_ylabel("域损失权重 × GRL系数")
        _save_figure(fig, output_path)


def plot_sensor_graph(
    similarity: np.ndarray, adjacency: np.ndarray, attention: np.ndarray,
    output_dir: str | Path,
) -> None:
    """绘制统计关联和图注意力，无边位置灰显且不解释为因果重要性。"""

    if _figures_deferred():
        return
    output_dir = Path(output_dir)
    sensors = len(adjacency)
    labels = [f"S{index + 1}" for index in range(sensors)]
    with plt.rc_context({"axes.grid": False}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), layout="constrained")
        for axis, values, title, color_label in zip(axes, (similarity, adjacency.astype(float)), (
            "源域训练集统计相似度", "固定邻接矩阵（包含自环）",
        ), ("8项特征绝对Pearson相关均值", "0：无连接；1：有连接")):
            sns.heatmap(values, vmin=0, vmax=1, cmap="Blues", square=True,
                        xticklabels=labels, yticklabels=labels, ax=axis, cbar_kws={"label": color_label})
            axis.set(title=title, xlabel="邻居传感器", ylabel="接收传感器")
        _save_figure(fig, output_dir / "sensor_graph.png")
        fig, axes = plt.subplots(2, 2, figsize=(12, 11), layout="constrained")
        # 数组维度为域、层、接收节点、发送节点；已对样本和注意力头求均值。
        cmap = plt.get_cmap("Blues").copy()
        cmap.set_bad("#bdbdbd")
        for domain_index, domain_name in enumerate(("源域", "目标域")):
            for layer in range(2):
                axis = axes[domain_index, layer]
                values = np.ma.masked_where(~adjacency, attention[domain_index, layer])
                artist = axis.imshow(values, vmin=0, vmax=1, cmap=cmap, interpolation="nearest")
                axis.set_xticks(range(sensors), labels, rotation=90)
                axis.set_yticks(range(sensors), labels)
                axis.set(title=f"{domain_name} 第{layer + 1}层平均图注意力", xlabel="邻居传感器", ylabel="接收传感器")
                fig.colorbar(artist, ax=axis, label="邻居聚合权重（灰色：无连接）")
        fig.suptitle("学习的邻居聚合权重，不代表传感器重要性或因果贡献")
        _save_figure(fig, output_dir / "graph_attention.png")


__all__ = [
    "normalize_confusion_matrix",
    "plot_confusion",
    "plot_embedding",
    "plot_history",
    "plot_graph_domain_diagnostics",
    "plot_sensor_graph",
    "plot_protocol_comparisons",
    "plot_se_channel_weights",
    "prepare_protocol_series",
]
