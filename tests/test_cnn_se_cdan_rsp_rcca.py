"""自包含 CNN+SE+CDAN+RCCA+RSP 模型和训练流程测试。"""

from __future__ import annotations

import ast
from copy import deepcopy
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.cnn_se_cdan_rsp_rcca import (
    CNNSECDANRSPRCCA,
    GradientReversal,
    SELayer,
    grl_schedule,
)
from training import train_cnn_se_cdan_rsp_rcca as training_module
from training.train_cnn_se_cdan_rsp_rcca import (
    RCCARSPSettings,
    ReferenceStatistics,
    build_source_reference_statistics,
    compute_rcca_rsp_loss,
    compute_reliability,
    compute_rsp_loss,
    create_reference_model,
    initialize_reference_model,
)
from utils.common import PreparedData, build_model, load_json


@pytest.fixture(autouse=True)
def _single_thread():
    """小张量测试使用单线程，并在退出时恢复原设置。"""

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _imports(path: Path) -> set[str]:
    """静态提取文件中的导入模块名称。"""

    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def _statistics(feature_dim: int = 128) -> ReferenceStatistics:
    """构造两个有效类别和一个无效类别的单位原型。"""

    prototypes = torch.zeros(3, feature_dim)
    prototypes[0, 0] = 1.0
    prototypes[1, 1] = 1.0
    return ReferenceStatistics(
        prototypes=prototypes,
        radii=torch.tensor([0.2, 0.2, 1e-4]),
        active_classes=torch.tensor([True, True, False]),
    )


def test_source_files_do_not_import_old_models_or_training():
    """新模型不得复用旧模型，新训练不得调用旧训练入口。"""

    root = Path(__file__).resolve().parents[1]
    model_imports = _imports(root / "models" / "cnn_se_cdan_rsp_rcca.py")
    training_imports = _imports(root / "training" / "train_cnn_se_cdan_rsp_rcca.py")
    assert not any(name == "models" or name.startswith("models.") for name in model_imports)
    assert not any(name == "training" or name.startswith("training.") for name in training_imports)
    model_dependencies = {name for name in training_imports if name.startswith("models.")}
    assert model_dependencies == {"models.cnn_se_cdan_rsp_rcca"}


@pytest.mark.parametrize("sensor_count,class_count", [(16, 6), (8, 4)])
def test_output_and_condition_shapes(sensor_count, class_count):
    """两套数据都应输出128维特征、类别logit和两个域logit。"""

    model = CNNSECDANRSPRCCA(num_classes=class_count).eval()
    x = torch.randn(5, sensor_count, 8)
    with torch.no_grad():
        class_logits, domain_logits, features = model(x, return_features=True)
        normalized = model.normalize_features(features)
        probabilities = torch.softmax(class_logits, dim=1)
        global_features, local_features = model.domain_features(normalized, probabilities)
    assert class_logits.shape == (5, class_count)
    assert domain_logits.shape == (5, 2)
    assert features.shape == (5, 128)
    assert global_features.shape == (5, class_count * 128)
    assert local_features.shape == (5, class_count * 128)
    restored = build_model("cnn_se_cdan_rsp_rcca", class_count, 0.3)
    assert isinstance(restored, CNNSECDANRSPRCCA)


def test_se_weights_and_grl_gradient():
    """SE权重保持有效范围，GRL按指定系数反转梯度。"""

    layer = SELayer(32, reduction=8)
    weights = layer.channel_weights(torch.randn(4, 32, 8))
    assert weights.shape == (4, 32, 1)
    assert torch.all((weights >= 0.0) & (weights <= 1.0))
    x = torch.tensor([1.0, -1.0], requires_grad=True)
    GradientReversal(0.4)(x).sum().backward()
    assert torch.allclose(x.grad, torch.tensor([-0.4, -0.4]))
    assert grl_schedule(0.0) == pytest.approx(0.0)


def test_reliability_and_rsp_boundaries():
    """可靠性保持有界，RSP在容忍带内为零并处罚错误类别结构。"""

    settings = RCCARSPSettings(reliable_min_count=1, effective_count_scale=1.0)
    statistics = _statistics()
    probabilities = torch.tensor(
        [[0.98, 0.01, 0.01], [0.01, 0.98, 0.01], [0.01, 0.01, 0.98]]
    )
    reliability = compute_reliability(
        probabilities,
        probabilities,
        statistics.prototypes.clone(),
        statistics,
        settings,
    )
    assert torch.all((reliability["reliability"] >= 0.0) & (reliability["reliability"] <= 1.0))
    assert reliability["coverage"][2].item() == pytest.approx(0.0)

    structure = {
        "predicted_classes": torch.tensor([0, 1]),
        "structure_weights": torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        "coverage": torch.tensor([1.0, 1.0, 0.0]),
    }
    inside = statistics.prototypes[:2].clone().requires_grad_(True)
    inside_loss, _, _, _ = compute_rsp_loss(
        inside,
        torch.tensor([0, 1]),
        inside,
        structure,
        statistics,
        ramp=1.0,
        settings=settings,
    )
    outside = statistics.prototypes[[1, 0]].clone().requires_grad_(True)
    outside_loss, _, _, _ = compute_rsp_loss(
        outside,
        torch.tensor([0, 1]),
        outside,
        structure,
        statistics,
        ramp=1.0,
        settings=settings,
    )
    assert inside_loss.item() == pytest.approx(0.0)
    assert outside_loss.item() > 0.0


def test_loss_excludes_target_labels_and_preserves_source_bn():
    """完整损失不接收目标标签，目标前向也不能污染源域骨干统计。"""

    assert "target_labels" not in inspect.signature(compute_rcca_rsp_loss).parameters
    model = CNNSECDANRSPRCCA(num_classes=3, dropout=0.0).train()
    expected = deepcopy(model)
    reference = create_reference_model(model)
    initialize_reference_model(model, reference)
    source = torch.randn(6, 8, 8)
    labels = torch.tensor([0, 1, 2, 0, 1, 2])
    target = torch.randn(4, 8, 8) + 1000.0
    loader = DataLoader(TensorDataset(source, labels), batch_size=6)
    settings = RCCARSPSettings(reliable_min_count=1, effective_count_scale=1.0)
    statistics = build_source_reference_statistics(reference, loader, torch.device("cpu"), settings)
    with torch.no_grad():
        expected.extract_features(source)
    loss, _ = compute_rcca_rsp_loss(
        model,
        reference,
        source,
        labels,
        target,
        statistics,
        progress=0.5,
        settings=settings,
    )
    loss.backward()
    expected_modules = dict(expected.backbone.named_modules())
    for name, module in model.backbone.named_modules():
        if isinstance(module, nn.BatchNorm1d):
            assert torch.allclose(module.running_mean, expected_modules[name].running_mean)
            assert torch.allclose(module.running_var, expected_modules[name].running_var)
    assert torch.isfinite(loss)
    assert all(parameter.grad is None for parameter in reference.parameters())


def test_synthetic_training_saves_strict_checkpoint_and_requests_figures(monkeypatch, tmp_path):
    """一轮合成训练应保存可严格加载权重，并调用统一补图入口。"""

    rng = np.random.default_rng(42)
    source_y = np.tile(np.asarray([0, 1, 2]), 12)
    target_y = np.tile(np.asarray([0, 1, 2]), 6)
    data = PreparedData(
        name="uci",
        x=rng.normal(size=(54, 16, 8)).astype(np.float32),
        y=np.concatenate([source_y, target_y]),
        domains=np.asarray([1] * 36 + [2] * 18),
        sample_ids=np.asarray([f"sample_{index}" for index in range(54)]),
        label_names=["A", "B", "C"],
        metadata={},
    )
    checkpoint_dir = tmp_path / "checkpoints"
    result_dir = tmp_path / "results"

    def directories(*args):
        checkpoint_dir.mkdir()
        result_dir.mkdir()
        return checkpoint_dir, result_dir, "B1_to_B2"

    monkeypatch.setattr(training_module, "load_prepared", lambda path: data)
    monkeypatch.setattr(training_module, "experiment_directories", directories)
    for name in ("plot_history", "plot_confusion", "plot_rcca_rsp_diagnostics"):
        monkeypatch.setattr(training_module, name, lambda *args, **kwargs: None)
    figure_calls = []
    monkeypatch.setattr(
        "scripts.generate_figures.generate_run_figures",
        lambda result_path, **kwargs: figure_calls.append(Path(result_path)) or {},
    )
    monkeypatch.delenv("GRADUATION_SKIP_AUTO_FIGURES", raising=False)
    monkeypatch.delenv("GRADUATION_DEFER_FIGURES", raising=False)
    config = {
        "dataset": "uci",
        "source_domains": [1],
        "target_domain": 2,
        "protocol": "synthetic",
        "seed": 42,
        "device": "cpu",
        "batch_size": 6,
        "num_workers": 0,
        "epochs": 1,
        "loss_warmup_ratio": 0.0,
        "patience": 0,
        "val_size": 0.25,
        "dropout": 0.0,
        "se_reduction": 8,
    }
    result = training_module.run_cnn_se_cdan_rsp_rcca(config)
    assert result["best_epoch"] == 1
    checkpoint = torch.load(checkpoint_dir / "best.pt", map_location="cpu")
    restored = build_model("cnn_se_cdan_rsp_rcca", 3, 0.0)
    restored.load_state_dict(checkpoint["model_state"], strict=True)
    assert checkpoint["model_type"] == "cnn_se_cdan_rsp_rcca"
    assert load_json(result_dir / "metrics.json")["model"] == "cnn_se_cdan_rsp_rcca"
    assert figure_calls == [result_dir]
