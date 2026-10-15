"""论文实验图的数据处理和文件输出测试。"""

from collections import OrderedDict

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from models.cnn_se import CNNSE
import scripts.generate_figures as figure_script
from scripts.generate_figures import (
    aggregate_se_weights,
    collect_se_channel_weights,
    compute_embeddings,
    stratified_subsample_indices,
)
from utils.visualization import (
    normalize_confusion_matrix,
    plot_confusion,
    plot_dual_branch_diagnostics,
    plot_history,
    plot_protocol_comparisons,
    plot_rcca_rsp_diagnostics,
    plot_se_channel_weights,
    prepare_protocol_series,
)


def test_history_and_both_confusion_figures_are_saved(tmp_path):
    """训练三联图以及计数、归一化混淆矩阵都应生成。"""

    history = [
        {
            "epoch": epoch,
            "train_loss": 1.0 / epoch,
            "val_loss": 1.2 / epoch,
            "val_macro_f1": 0.4 + epoch * 0.1,
            "learning_rate": 0.01 / epoch,
        }
        for epoch in range(1, 4)
    ]
    plot_history(history, tmp_path / "training_curve.png")
    plot_confusion([[8, 2], [1, 9]], ["A", "B"], tmp_path / "confusion_matrix.png")

    assert (tmp_path / "training_curve.png").stat().st_size > 0
    assert (tmp_path / "confusion_matrix.png").stat().st_size > 0
    assert (tmp_path / "confusion_matrix_normalized.png").stat().st_size > 0


def test_confusion_normalization_handles_zero_rows():
    """非空行之和应为1，零样本类别行必须安全保留为零。"""

    normalized = normalize_confusion_matrix([[8, 2], [0, 0]])
    assert np.allclose(normalized[0].sum(), 1.0)
    assert np.allclose(normalized[1], 0.0)


def test_rcca_rsp_diagnostic_figure_is_saved(tmp_path):
    """RCCA+RSP 候选损失的损失贡献和可靠覆盖诊断图应能够独立生成。"""

    history = []
    for epoch in range(1, 4):
        history.append(
            {
                "epoch": epoch,
                "class_loss": 1.0 / epoch,
                "rcca_global_loss": 0.7 / epoch,
                "rcca_local_loss": 0.5 / epoch,
                "rsp_source_loss": 0.2 / epoch,
                "rsp_target_loss": 0.1 / epoch,
                "weighted_rcca": 0.3 / epoch,
                "weighted_rsp": 0.05 / epoch,
                "mean_reliability": 0.2 * epoch,
                "mean_coverage": 0.1 * epoch,
                "eta": 0.15 * epoch,
                "effective_adversarial_strength": 0.1 * epoch,
            }
        )
    output_path = tmp_path / "loss_diagnostics.png"
    plot_rcca_rsp_diagnostics(history, output_path)
    assert output_path.stat().st_size > 0


def test_dual_branch_diagnostic_figure_keeps_warmup_as_missing(tmp_path):
    """双域诊断图应支持热身阶段的空域指标，并生成非空图片。"""

    history = [
        {
            "epoch": 1,
            "class_loss": 1.0,
            "global_domain_loss": None,
            "conditional_domain_loss": None,
            "global_domain_accuracy": None,
            "conditional_domain_accuracy": None,
            "grl_coefficient": 0.0,
            "global_effective_adversarial_strength": 0.0,
            "conditional_effective_adversarial_strength": 0.0,
        },
        {
            "epoch": 2,
            "class_loss": 0.8,
            "global_domain_loss": 0.7,
            "conditional_domain_loss": 0.6,
            "global_domain_accuracy": 0.55,
            "conditional_domain_accuracy": 0.52,
            "grl_coefficient": 0.5,
            "global_effective_adversarial_strength": 0.05,
            "conditional_effective_adversarial_strength": 0.15,
        },
    ]
    output_path = tmp_path / "dual_domain_diagnostics.png"
    plot_dual_branch_diagnostics(history, output_path)
    assert output_path.stat().st_size > 0


def test_confusion_plot_triggers_automatic_supplementary_figures(tmp_path, monkeypatch):
    """训练入口调用混淆矩阵后，应自动触发 PCA、t-SNE 和适用的 SE 图。"""

    for filename in ("config.yaml", "history.json", "metrics.json"):
        (tmp_path / filename).write_text("{}", encoding="utf-8")
    called = []

    def fake_generate(result_dir):
        called.append(result_dir)
        return {"pca": result_dir / "pca.png"}

    monkeypatch.setattr(figure_script, "generate_supplementary_figures", fake_generate)
    plot_confusion([[1, 0], [0, 1]], ["A", "B"], tmp_path / "confusion_matrix.png")
    assert called == [tmp_path]


def test_stratified_subsample_is_reproducible_and_keeps_every_group():
    """分层抽样应可复现，并保留每个已有的批次类别组合。"""

    labels = np.tile(np.arange(3), 20)
    domains = np.repeat([1, 2], 30)
    first = stratified_subsample_indices(labels, domains, max_samples=24, seed=42)
    second = stratified_subsample_indices(labels, domains, max_samples=24, seed=42)

    assert np.array_equal(first, second)
    assert len(first) == 24
    original_groups = set(zip(domains.tolist(), labels.tolist()))
    sampled_groups = set(zip(domains[first].tolist(), labels[first].tolist()))
    assert sampled_groups == original_groups


def test_pca_and_tsne_use_the_same_reproducible_samples():
    """PCA、t-SNE 均应返回相同样本数，固定 seed 后 t-SNE 可复现。"""

    rng = np.random.default_rng(7)
    features = rng.normal(size=(18, 8)).astype(np.float32)
    pca_first, tsne_first = compute_embeddings(features, seed=42)
    pca_second, tsne_second = compute_embeddings(features, seed=42)

    assert pca_first.shape == tsne_first.shape == (18, 2)
    assert np.allclose(pca_first, pca_second)
    assert np.allclose(tsne_first, tsne_second)


def test_protocol_series_orders_targets_and_keeps_missing_gap(tmp_path):
    """目标批次按数字排序，缺失结果必须保留为 NaN 而不是插值。"""

    summary = pd.DataFrame(
        [
            {"protocol": "demo", "model": "cnn", "target_domain": 2, "accuracy": 0.8, "macro_f1": 0.7},
            {"protocol": "demo", "model": "cnn", "target_domain": 10, "accuracy": 0.6, "macro_f1": 0.5},
            {"protocol": "demo", "model": "dann", "target_domain": 2, "accuracy": 0.9, "macro_f1": 0.8},
            {"protocol": "demo", "model": "dann", "target_domain": 3, "accuracy": 0.85, "macro_f1": 0.75},
        ]
    )
    targets, series = prepare_protocol_series(summary, "accuracy", "demo")

    assert targets == [2, 3, 10]
    assert np.isnan(series["cnn"][1])
    assert np.isnan(series["dann"][2])
    outputs = plot_protocol_comparisons(summary, tmp_path, "demo")
    assert all(path.stat().st_size > 0 for path in outputs)


def test_protocol_series_rejects_ambiguous_source_variants():
    """同一模型、目标批次存在多套源域时不得静默挑选其中一条。"""

    summary = pd.DataFrame(
        [
            {
                "protocol": "demo",
                "model": "cnn",
                "source_domains": "[1]",
                "target_domain": 3,
                "accuracy": 0.8,
            },
            {
                "protocol": "demo",
                "model": "cnn",
                "source_domains": "[1, 2]",
                "target_domain": 3,
                "accuracy": 0.9,
            },
        ]
    )
    with pytest.raises(ValueError, match="源域组合不同"):
        prepare_protocol_series(summary, "accuracy", "demo")


@pytest.mark.parametrize(
    "protocol,expected_targets",
    [
        ("uci_setting1", list(range(2, 11))),
        ("uci_setting2", list(range(3, 11))),
        ("twin_setting3", list(range(2, 6))),
    ],
)
def test_official_protocol_figures_fill_completely_missing_targets(
    protocol, expected_targets, monkeypatch, tmp_path
):
    """官方入口读取完整协议轴，所有模型都缺失的中间批次也要断线。"""

    observed_targets = [expected_targets[0], expected_targets[2]]
    summary = pd.DataFrame(
        [{"protocol": protocol, "model": "cnn", "target_domain": target,
          "accuracy": 0.6, "macro_f1": 0.5} for target in observed_targets]
    )
    csv_path = tmp_path / f"{protocol}.csv"
    summary.to_csv(csv_path, index=False)
    captured = []

    def capture_plot(table, output_dir, protocol_name, target_domains=None):
        """保留官方配置读取路径，只检查最终传给绘图的数据。"""

        targets, series = prepare_protocol_series(table, "accuracy", protocol_name, target_domains)
        captured.append((targets, series))
        return output_dir / "accuracy.png", output_dir / "f1.png"

    monkeypatch.setattr(figure_script, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(figure_script, "plot_protocol_comparisons", capture_plot)
    figure_script.generate_protocol_figures(csv_path)
    targets, series = captured[0]
    assert targets == expected_targets
    assert np.isnan(series["cnn"][1])
    assert series["cnn"][0] == pytest.approx(0.6)
    assert series["cnn"][2] == pytest.approx(0.6)


def test_protocol_axis_keeps_extra_targets_and_draws_nan_gap(monkeypatch, tmp_path):
    """补齐完整轴不丢弃额外记录，绘出的线本身包含缺失 NaN。"""

    import utils.visualization as visualization

    summary = pd.DataFrame(
        [{"model": "cnn", "target_domain": target, "accuracy": 0.6, "macro_f1": 0.5}
         for target in [2, 4, 10]]
    )
    targets, series = prepare_protocol_series(summary, "accuracy", target_domains=[2, 3, 4])
    assert targets == [2, 3, 4, 10]
    assert np.isnan(series["cnn"][1])
    rendered_lines = []
    original_save = visualization._save_figure

    def capture_save(fig, output_path):
        """同时核对实际 Matplotlib 曲线与输出文件。"""

        rendered_lines.append(fig.axes[0].lines[0].get_ydata().copy())
        original_save(fig, output_path)

    monkeypatch.setattr(visualization, "_save_figure", capture_save)
    outputs = plot_protocol_comparisons(summary, tmp_path, target_domains=[2, 3, 4])
    assert len(rendered_lines) == 2
    assert all(np.isnan(values[1]) for values in rendered_lines)
    assert all(path.stat().st_size > 0 for path in outputs)


def test_se_weights_are_detected_aggregated_and_plotted(tmp_path):
    """三个 SELayer 应被动态发现，并输出32、64、128维的有效权重。"""

    model = CNNSE(num_classes=2, se_reduction=8).eval()
    x = torch.randn(12, 8, 8)
    y = torch.tensor([0, 1] * 6)
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
    sample_weights = collect_se_channel_weights(model, loader, torch.device("cpu"))

    assert [values.shape for values in sample_weights.values()] == [
        (12, 32),
        (12, 64),
        (12, 128),
    ]
    assert all(np.all((values >= 0.0) & (values <= 1.0)) for values in sample_weights.values())

    labels = y.numpy()
    domains = np.asarray([1] * 6 + [2] * 6)
    aggregated, row_labels = aggregate_se_weights(
        sample_weights,
        labels,
        domains,
        ["A", "B"],
        [1],
        2,
    )
    assert row_labels == ["源域-A", "源域-B", "目标域-A", "目标域-B"]
    assert [values.shape for values in aggregated.values()] == [(4, 32), (4, 64), (4, 128)]

    plot_se_channel_weights(
        OrderedDict(aggregated),
        row_labels,
        tmp_path / "se_channel_weights.png",
    )
    assert (tmp_path / "se_channel_weights.png").stat().st_size > 0
