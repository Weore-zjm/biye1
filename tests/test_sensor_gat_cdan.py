"""固定源域图、独立GAT及无标签条件对抗的回归测试。"""

from __future__ import annotations

import ast
from copy import deepcopy
import importlib
import inspect
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.sensor_gat_cdan import SensorGATCDAN, GradientReversal, build_source_graph
import training.train_sensor_gat_cdan as training
from utils.common import CACHE_PATHS, PreparedData, build_model, load_config, load_json, load_prepared, load_saved_run, upsert_protocol_summary
from utils.scaler import fit_source_scaler


@pytest.fixture(autouse=True)
def _single_thread():
    """小图使用单线程，避免线程开销；结束时恢复外部设置。"""

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _model(sensors=16, classes=6):
    """为单元测试安装仅包含自环的合法固定图。"""

    model = SensorGATCDAN(classes, dropout=0.0, num_sensors=sensors)
    model.set_graph(torch.eye(sensors, dtype=torch.bool))
    return model


def test_self_contained_imports():
    """模型仅导入标准库与torch，训练文件不导入任何旧训练或模型。"""

    for name in ("models/sensor_gat_cdan.py", "training/train_sensor_gat_cdan.py"):
        tree = ast.parse(Path(name).read_text(encoding="utf-8"))
        modules = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                modules.append(node.module or "")
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
        assert not any(module.startswith("training") for module in modules)
        if name.startswith("models"):
            assert all(module.split(".")[0] in {"__future__", "contextlib", "math", "torch"} for module in modules)
        else:
            assert all(not module.startswith("models.") or module == "models.sensor_gat_cdan" for module in modules)


@pytest.mark.parametrize("sensors,classes", [(16, 6), (8, 4)])
def test_shapes_heads_attention_and_strict_reload(sensors, classes):
    """两套输入和网络头尺寸固定，邻接图及预测可以严格恢复。"""

    model = _model(sensors, classes).eval()
    x = torch.randn(4, sensors, 8)
    logits, features = model(x, return_features=True)
    assert logits.shape == (4, classes) and features.shape == (4, 128)
    assert [layer.out_features for layer in model.class_classifier if isinstance(layer, nn.Linear)] == [64, classes]
    assert [layer.num_features for layer in model.class_classifier if isinstance(layer, nn.BatchNorm1d)] == [64]
    assert [layer.out_features for layer in model.domain_classifier if isinstance(layer, nn.Linear)] == [128, 64, 32, 2]
    assert [layer.num_features for layer in model.domain_classifier if isinstance(layer, nn.BatchNorm1d)] == [128, 64]
    assert model.conditional_representation(features, logits).shape == (4, 128 * classes)
    for attention in model.extract_attention_weights(x):
        assert attention.shape == (4, 2, sensors, sensors)
        assert torch.isfinite(attention).all()
        assert (attention[..., ~model.adjacency] == 0).all()
        assert torch.allclose(attention.sum(dim=-1), torch.ones(4, 2, sensors))
    restored = build_model("sensor_gat_cdan", classes, 0.0, num_sensors=sensors).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    assert torch.equal(restored.adjacency, model.adjacency)
    assert torch.equal(restored(x), logits)
    assert all(not isinstance(layer, nn.BatchNorm1d) for block in model.graph_blocks for layer in block.modules())


def test_graph_correlation_neighbors_and_degenerate_cases():
    """核对逐特征绝对相关、同分节点顺序、无向自环和零方差。"""

    base = torch.arange(12, dtype=torch.float64)[:, None].repeat(1, 8)
    x = torch.stack([base, -base, base, torch.ones_like(base)], dim=1)
    similarity, adjacency = build_source_graph(x, 1)
    assert torch.allclose(similarity[:3, :3], torch.ones(3, 3))
    assert torch.equal(similarity[3], torch.zeros(4))
    expected = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 1]], dtype=torch.bool)
    assert torch.equal(adjacency, expected)
    assert torch.equal(adjacency, build_source_graph(x, 1)[1])
    _, empty = build_source_graph(torch.zeros(3, 8, 8))
    assert torch.equal(empty, torch.eye(8, dtype=torch.bool))
    with pytest.raises(ValueError):
        build_source_graph(x, 0)
    with pytest.raises(ValueError):
        build_source_graph(x * float("nan"))
    with pytest.raises(RuntimeError, match="尚未安装"):
        SensorGATCDAN()(torch.randn(2, 16, 8))
    with pytest.raises(ValueError):
        _model(8).set_graph(torch.zeros(8, 8, dtype=torch.bool))


def test_source_train_only_graph_and_scaler():
    """外部验证/目标样本变化不能改变源域拟合结果。"""

    x = np.random.default_rng(8).normal(size=(40, 8, 8)).astype(np.float32)
    train = np.arange(15)
    first, scaler = fit_source_scaler(x, train)
    expected = build_source_graph(torch.from_numpy(first[train]))
    x[15:] = x[15:] * 10000.0 + 9999.0
    second, other_scaler = fit_source_scaler(x, train)
    actual = build_source_graph(torch.from_numpy(second[train]))
    assert np.array_equal(scaler.mean_, other_scaler.mean_)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))
    # 与独立的numpy逐特征相关性实现对照，防止错误沿传感器/特征轴求相关。
    reference = np.mean([np.abs(np.corrcoef(first[train, :, feature], rowvar=False)) for feature in range(8)], axis=0)
    assert np.allclose(actual[0].numpy(), reference, atol=1e-6)


def test_bn_isolation_stopped_probabilities_and_grl():
    """域损失能更新图编码器，但不经概率更新分类器；BN只更新预期次数。"""

    model = _model(8, 3).train()
    expected = deepcopy(model)
    source, target = torch.randn(6, 8, 8), torch.randn(1, 8, 8) + 100.0
    expected(source)
    _, source_domain, target_domain = model.forward_domains(source, target)
    actual_bn, expected_bn = model.class_classifier[1], expected.class_classifier[1]
    assert torch.equal(actual_bn.running_mean, expected_bn.running_mean)
    assert torch.equal(actual_bn.running_var, expected_bn.running_var)
    assert actual_bn.training and actual_bn.num_batches_tracked.item() == 1
    assert all(layer.num_batches_tracked.item() == 1 for layer in model.domain_classifier if isinstance(layer, nn.BatchNorm1d))
    training.balanced_domain_cross_entropy(source_domain, target_domain).backward()
    assert all(parameter.grad is None for parameter in model.class_classifier.parameters())
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in model.node_encoder.parameters())
    features = torch.randn(2, 128, requires_grad=True)
    logits = torch.randn(2, 3, requires_grad=True)
    model.conditional_representation(features, logits).sum().backward()
    assert logits.grad is None and features.grad is not None
    value = torch.randn(3, requires_grad=True)
    reversed_value = GradientReversal(0.4)(value)
    assert torch.equal(reversed_value, value)
    reversed_value.sum().backward()
    assert torch.equal(value.grad, torch.full_like(value, -0.4))


def test_losses_warmup_and_actual_learning_rate():
    """两域损失平衡，纯热身不计算域损失，记录优化前的真实学习率。"""

    source, target = torch.randn(2, 2), torch.randn(7, 2)
    loss = training.balanced_domain_cross_entropy(source, target)
    expected = 0.5 * nn.functional.cross_entropy(source, torch.zeros(2, dtype=torch.long))
    expected += 0.5 * nn.functional.cross_entropy(target, torch.ones(7, dtype=torch.long))
    assert torch.allclose(loss, expected)
    assert "target_labels" not in inspect.signature(training.compute_sensor_gat_cdan_loss).parameters
    model = _model(8, 2)
    loader = DataLoader(TensorDataset(torch.randn(8, 8, 8), torch.tensor([0, 1] * 4)), batch_size=4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    first, step = training.train_one_epoch(model, loader, loader, optimizer, torch.device("cpu"), 0, 4, 2, 0.3, scheduler)
    assert first["adversarial_steps"] == 0 and first["domain_loss"] is None
    assert first["learning_rate"] == pytest.approx((0.01 + 0.005) / 2)
    assert first["loss"] == first["class_loss"]
    assert all(parameter.grad is None for parameter in model.domain_classifier.parameters())
    second, _ = training.train_one_epoch(model, loader, loader, optimizer, torch.device("cpu"), step, 4, 2, 0.3)
    assert second["adversarial_steps"] == 2 and second["effective_adversarial_strength"] > 0
    assert second["loss"] == pytest.approx(second["class_loss"] + second["weighted_domain"], abs=1e-6)


def test_warmup_checkpoint_selection(monkeypatch, tmp_path):
    """热身验证更高也不保存，第一轮对抗仍能保存独立检查点。"""

    x = np.random.default_rng(4).normal(size=(40, 8, 8)).astype(np.float32)
    data = PreparedData("synthetic", x, np.tile([0, 1], 20), np.repeat([1, 2], 20), np.arange(40).astype(str), ["A", "B"], {})
    checkpoint_dir, result_dir = tmp_path / "checkpoints", tmp_path / "results"

    def directories(*args):
        checkpoint_dir.mkdir()
        result_dir.mkdir()
        return checkpoint_dir, result_dir, "B1_to_B2"

    def epoch_stub(*args):
        row = {key: 0.5 for key in ("loss", "class_loss", "domain_loss", "weighted_domain", "domain_accuracy", "accuracy", "grl_coefficient", "effective_adversarial_strength", "learning_rate")}
        row["adversarial_steps"] = int(args[5] > 0)
        return row, args[5] + 1

    validations = iter([1.0, 0.5])
    monkeypatch.setattr(training, "load_prepared", lambda path: data)
    monkeypatch.setattr(training, "experiment_directories", directories)
    monkeypatch.setattr(training, "train_one_epoch", epoch_stub)
    monkeypatch.setattr(training, "validate_source", lambda *args: {"macro_f1": next(validations), "loss": 0.5, "accuracy": 0.5})
    monkeypatch.setenv("GRADUATION_SKIP_AUTO_FIGURES", "1")
    result = training.run_sensor_gat_cdan(dict(dataset="uci", source_domains=[1], target_domain=2, epochs=2, batch_size=8, patience=1, device="cpu"))
    assert result["best_epoch"] == 2
    saved = torch.load(checkpoint_dir / "best.pt", map_location="cpu")
    restored = build_model("sensor_gat_cdan", 2, 0.3, num_sensors=8)
    restored.load_state_dict(saved["model_state"], strict=True)


@pytest.mark.real_data
@pytest.mark.parametrize("dataset,protocol,sensors", [("uci", "uci_setting1", 16), ("twin", "twin_setting3", 8)])
def test_real_data_and_all_saved_tools(dataset, protocol, sensors, monkeypatch, tmp_path):
    """两套真实缓存一轮训练、严格加载、评估、导出和全部图表只写测试目录。"""

    if not CACHE_PATHS[dataset].exists():
        pytest.skip("缺少本地真实数据缓存")
    checkpoint_dir, result_dir = tmp_path / "checkpoints", tmp_path / "results"

    def directories(*args):
        checkpoint_dir.mkdir()
        result_dir.mkdir()
        return checkpoint_dir, result_dir, "B1_to_B2"

    monkeypatch.setattr(training, "experiment_directories", directories)
    from scripts import generate_figures as figures

    original_supplementary = figures.generate_supplementary_figures
    auto_calls = []

    def small_auto_figures(directory, **kwargs):
        """实际执行自动补图，只缩小评估性分层抽样量，不替换绘图逻辑。"""

        auto_calls.append(directory)
        kwargs.update(max_samples=36, device_name="cpu")
        return original_supplementary(directory, **kwargs)

    monkeypatch.setattr(figures, "generate_supplementary_figures", small_auto_figures)
    monkeypatch.delenv("GRADUATION_SKIP_AUTO_FIGURES", raising=False)
    config = load_config(f"configs/{protocol}.yaml")
    config.update(source_domains=[1], target_domain=2, epochs=1, device="cpu", patience=0)
    result = training.run_sensor_gat_cdan(config)
    assert auto_calls == [result_dir]
    assert result["best_epoch"] == 1
    saved_config, data, model, scaled, _ = load_saved_run(checkpoint_dir, "cpu")
    assert model.num_sensors == sensors and saved_config["graph_neighbors"] == 3
    saved = torch.load(checkpoint_dir / "best.pt", map_location="cpu")
    model.load_state_dict(saved["model_state"], strict=True)
    with np.load(result_dir / "split_indices.npz") as split:
        similarity, adjacency = build_source_graph(torch.from_numpy(scaled[split["source_train"]]), 3)
    assert torch.equal(model.adjacency.cpu(), adjacency)
    assert torch.equal(saved["graph_similarity"], similarity)
    for script, extra in (("evaluate", []), ("predict", ["--domains", "B2"]), ("export_features", ["--domains", "B1", "B2"])):
        entry = importlib.import_module(f"scripts.{script}")
        monkeypatch.setattr(sys, "argv", [script, "--checkpoint-dir", str(checkpoint_dir), "--device", "cpu", *extra])
        entry.main()
    assert load_json(result_dir / "reevaluation.json")["accuracy"] == pytest.approx(result["target_metrics"]["accuracy"])
    assert (result_dir / "predictions_export.csv").exists()
    with np.load(result_dir / "exported_features.npz") as exported:
        assert exported["features"].shape == (int(np.isin(data.domains, [1, 2]).sum()), 128)
    from scripts.generate_figures import generate_run_figures

    # 源域图从权重读取，删除可再生的中间图文件后仍能完整补图。
    (result_dir / "graph_structure.npz").unlink()
    generated = generate_run_figures(result_dir, max_samples=36, device_name="cpu")
    assert all(path.exists() for path in generated.values())
    for name in ("training_curve", "confusion_matrix", "confusion_matrix_normalized", "pca", "tsne", "conditional_domain_diagnostics", "sensor_graph", "graph_attention"):
        assert (result_dir / f"{name}.png").exists()
    assert not (result_dir / "se_channel_weights.png").exists()
    with np.load(result_dir / "graph_attention.npz") as visual:
        assert visual["attention"].shape == (2, 2, sensors, sensors)
        assert np.allclose(visual["attention"].sum(axis=-1), 1.0, atol=1e-6)
        assert (visual["attention"][..., ~adjacency.numpy()] == 0).all()
        assert visual["sample_counts"].sum() == 36
    # 在临时表验证新模型与旧模型互不覆盖，seed仍不属于唯一键。
    csv_path = tmp_path / "summary.csv"
    old = {**result, "model": "dann"}
    upsert_protocol_summary(config, old, csv_path)
    upsert_protocol_summary(config, result, csv_path)
    changed = {**config, "seed": 7}
    upsert_protocol_summary(changed, result, csv_path)
    table = pd.read_csv(csv_path)
    assert len(table) == 2
    assert table.loc[table.model == "dann", "seed"].item() == 42
    assert table.loc[table.model == "sensor_gat_cdan", "seed"].item() == 7


def test_training_cli_and_summary(monkeypatch):
    """独立命令行完整传递三个新参数，并更新现有汇总接口。"""

    observed = []
    monkeypatch.setattr(training, "run_sensor_gat_cdan", lambda config: observed.append(dict(config)) or {"model": "sensor_gat_cdan"})
    monkeypatch.setattr(training, "upsert_protocol_summary", lambda config, result: observed.append(result))
    monkeypatch.setattr(sys, "argv", ["train_sensor_gat_cdan", "--config", "configs/uci_setting1.yaml",
                                    "--source", "B1", "--target", "B2", "--graph-neighbors", "4",
                                    "--warmup-ratio", "0.2", "--domain-loss-weight", "0.4"])
    training.main()
    assert observed[0]["graph_neighbors"] == 4
    assert observed[0]["graph_warmup_ratio"] == 0.2
    assert observed[0]["graph_domain_loss_weight"] == 0.4
    assert observed[0]["source_domains"] == [1] and observed[0]["target_domain"] == 2
    assert observed[1]["model"] == "sensor_gat_cdan"
