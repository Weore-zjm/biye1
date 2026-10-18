"""轻量双编码器V2 CDAN+E+SAM模型与训练规则测试。"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.light_dual_encoder_cdan_e_sam import LightDualEncoderCDANESAM
from models.light_dual_encoder_v2_cdan_e_sam import (
    GradientReversal,
    LightDualEncoderV2CDANESAM,
    MultiScaleResidualBlock,
    SensorAttentionBlock,
)
import training.train_light_dual_encoder_v2_cdan_e_sam as training
from utils.common import build_model, load_saved_run


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_v2_files_keep_independent_import_boundaries():
    """模型不得导入旧模型，训练入口不得导入旧训练流程。"""

    model_tree = ast.parse(
        (PROJECT_ROOT / "models/light_dual_encoder_v2_cdan_e_sam.py").read_text(
            encoding="utf-8"
        )
    )
    training_tree = ast.parse(
        (
            PROJECT_ROOT
            / "training/train_light_dual_encoder_v2_cdan_e_sam.py"
        ).read_text(encoding="utf-8")
    )
    model_imports = [
        node.module
        for node in ast.walk(model_tree)
        if isinstance(node, ast.ImportFrom) and node.module
    ]
    training_imports = [
        node.module
        for node in ast.walk(training_tree)
        if isinstance(node, ast.ImportFrom) and node.module
    ]
    assert all(not module.startswith("models.") for module in model_imports)
    assert all(not module.startswith("training.") for module in training_imports)


@pytest.mark.parametrize("sensors,classes", [(16, 6), (8, 4)])
def test_v2_shapes_scale_alignment_and_loader(sensors, classes):
    """两套输入都应得到尺度对齐的两分支和128维融合表示。"""

    model = LightDualEncoderV2CDANESAM(
        num_sensors=sensors,
        num_classes=classes,
        dropout=0.0,
    ).eval()
    x = torch.randn(5, sensors, 8)
    cnn, attention, fused, gate = model.extract_branch_features(x)
    logits, features = model(x, return_features=True)
    outputs = model.forward_domains(x[:2], x[2:])
    assert cnn.shape == attention.shape == fused.shape == features.shape == (5, 128)
    assert gate.shape == (5, 128)
    assert logits.shape == (5, classes)
    assert outputs["source_domain_logits"].shape == (2, 2)
    assert outputs["target_domain_logits"].shape == (3, 2)
    assert torch.allclose(cnn.mean(dim=1), torch.zeros(5), atol=1e-5)
    assert torch.allclose(attention.mean(dim=1), torch.zeros(5), atol=1e-5)
    assert torch.all((gate >= 0.0) & (gate <= 1.0))
    rebuilt = build_model(
        "light_dual_encoder_v2_cdan_e_sam",
        classes,
        0.0,
        num_sensors=sensors,
    )
    rebuilt.load_state_dict(model.state_dict(), strict=True)


def test_v2_is_smaller_and_domain_head_is_compact():
    """V2保留双编码器，但使用更小的单条件域头。"""

    model = LightDualEncoderV2CDANESAM(num_sensors=16, num_classes=6)
    old_model = LightDualEncoderCDANESAM(num_sensors=16, num_classes=6)
    assert sum(isinstance(layer, SensorAttentionBlock) for layer in model.modules()) == 1
    assert sum(isinstance(layer, MultiScaleResidualBlock) for layer in model.modules()) == 2
    assert not any(layer.__class__.__name__ == "SELayer" for layer in model.modules())
    assert not hasattr(model, "global_domain_classifier")
    assert model.parameter_counts()["total"] < old_model.parameter_counts()["total"]
    linear_layers = [
        layer for layer in model.domain_classifier if isinstance(layer, nn.Linear)
    ]
    batch_norms = [
        layer for layer in model.domain_classifier if isinstance(layer, nn.BatchNorm1d)
    ]
    assert [layer.in_features for layer in linear_layers] == [768, 64, 32]
    assert [layer.out_features for layer in linear_layers] == [64, 32, 2]
    assert len(batch_norms) == 1


def test_source_class_weights_only_use_source_training_indices():
    """类别权重只依赖源域训练索引，并用指数控制平衡强度。"""

    labels = np.array([0, 0, 0, 0, 1, 1, 2, 9, 9])
    indices = np.arange(7)
    counts, weights = training.compute_source_class_weights(
        labels,
        indices,
        num_classes=3,
        balance_power=0.5,
    )
    expected = np.array([4.0, 2.0, 1.0]) ** -0.5
    expected /= expected.mean()
    assert counts.tolist() == [4, 2, 1]
    assert np.allclose(weights, expected)
    assert "target_labels" not in inspect.signature(training.train_one_epoch).parameters
    with pytest.raises(ValueError, match="缺少类别"):
        training.compute_source_class_weights(labels, np.arange(6), 3, 0.5)


def test_grl_probability_detach_and_sam_restore():
    """GRL应反向梯度，条件概率停止梯度，SAM能精确恢复参数。"""

    x = torch.tensor([1.0, -2.0], requires_grad=True)
    GradientReversal(0.4)(x).sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, -0.4))

    model = LightDualEncoderV2CDANESAM(num_sensors=8, num_classes=4, dropout=0.0)
    logits = torch.randn(2, 4, requires_grad=True)
    features = torch.randn(2, 128, requires_grad=True)
    model.conditional_features(features, logits).sum().backward()
    assert logits.grad is None
    assert features.grad is not None

    parameters = list(model.feature_parameters())
    before = [parameter.detach().clone() for parameter in parameters]
    for parameter in parameters:
        parameter.grad = torch.ones_like(parameter)
    sam = training.SAMClassificationPerturbation(parameters, rho=0.01)
    sam.perturb()
    norm = torch.stack([value.norm() for value in sam.perturbations.values()]).norm()
    assert norm.item() == pytest.approx(0.01, rel=1e-5)
    sam.restore()
    assert all(torch.allclose(left, right) for left, right in zip(before, parameters))


def test_v2_bn_is_updated_only_by_first_source_forward():
    """SAM第二次前向和域前向不得重复更新特征器及分类器BN。"""

    torch.manual_seed(9)
    model = LightDualEncoderV2CDANESAM(
        num_sensors=8,
        num_classes=4,
        dropout=0.0,
    ).train()
    expected = LightDualEncoderV2CDANESAM(
        num_sensors=8,
        num_classes=4,
        dropout=0.0,
    ).train()
    expected.load_state_dict(model.state_dict())
    x = torch.randn(4, 8, 8)
    y = torch.tensor([0, 1, 2, 3])
    source_loader = DataLoader(TensorDataset(x, y), batch_size=4)
    target_loader = DataLoader(
        TensorDataset(x, torch.zeros(4, dtype=torch.long)),
        batch_size=4,
    )
    with torch.no_grad():
        expected(x)
    feature_optimizer = torch.optim.SGD(model.feature_parameters(), lr=0.0)
    domain_optimizer = torch.optim.SGD(model.domain_classifier.parameters(), lr=0.0)
    sam = training.SAMClassificationPerturbation(model.feature_parameters(), rho=0.01)
    training.train_one_epoch(
        model,
        source_loader,
        target_loader,
        feature_optimizer,
        domain_optimizer,
        sam,
        torch.device("cpu"),
        global_step=0,
        total_steps=1,
        warmup_steps=0,
        domain_weight=0.1,
        class_weights=torch.ones(4),
    )
    actual_bn = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm1d)]
    expected_bn = [
        layer for layer in expected.modules() if isinstance(layer, nn.BatchNorm1d)
    ]
    for actual_layer, expected_layer in zip(actual_bn[:3], expected_bn[:3]):
        assert torch.allclose(actual_layer.running_mean, expected_layer.running_mean)
        assert torch.allclose(actual_layer.running_var, expected_layer.running_var)
        assert torch.equal(
            actual_layer.num_batches_tracked,
            expected_layer.num_batches_tracked,
        )


def test_v2_one_epoch_saves_and_strictly_loads(tmp_path, monkeypatch):
    """真实UCI短训练应保存平均权重，并能由统一工具严格加载。"""

    def directories(dataset, model_name, source_domains, target_domain):
        run_name = f"B{source_domains[0]}_to_B{target_domain}"
        checkpoint = tmp_path / "checkpoints" / dataset / model_name / run_name
        result = tmp_path / "results" / dataset / model_name / run_name
        checkpoint.mkdir(parents=True, exist_ok=True)
        result.mkdir(parents=True, exist_ok=True)
        return checkpoint, result, run_name

    monkeypatch.setattr(training, "experiment_directories", directories)
    monkeypatch.setattr(training, "plot_history", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        training,
        "plot_light_dual_diagnostics",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(training, "plot_confusion", lambda *args, **kwargs: None)
    config = {
        "dataset": "uci",
        "source_domains": [1],
        "target_domain": 2,
        "epochs": 1,
        "batch_size": 256,
        "seed": 42,
        "device": "cpu",
        "dropout": 0.0,
        "val_size": 0.2,
        "num_workers": 0,
        "momentum": 0.9,
        "weight_decay": 1e-4,
        "lr_decay_gamma": 10.0,
        "lr_decay_power": 0.75,
        "light_dual_v2_warmup_ratio": 0.2,
        "light_dual_v2_domain_loss_weight": 0.1,
        "light_dual_v2_sam_rho": 0.01,
        "light_dual_v2_sam_learning_rate": 0.003,
        "light_dual_v2_domain_learning_rate": 0.01,
        "light_dual_v2_average_ratio": 0.2,
        "light_dual_v2_class_balance_power": 0.5,
    }
    result = training.run_light_dual_encoder_v2_cdan_e_sam(config)
    checkpoint_dir = (
        tmp_path
        / "checkpoints/uci/light_dual_encoder_v2_cdan_e_sam/B1_to_B2"
    )
    checkpoint = torch.load(checkpoint_dir / "best.pt", map_location="cpu")
    assert result["model"] == "light_dual_encoder_v2_cdan_e_sam"
    assert checkpoint["averaging_snapshot_count"] == 1
    assert checkpoint["source_bn_recalibrated"] is True
    restored = LightDualEncoderV2CDANESAM(num_sensors=16, num_classes=6)
    restored.load_state_dict(checkpoint["model_state"], strict=True)
    loaded_config, _, loaded_model, _, loaded_device = load_saved_run(
        checkpoint_dir,
        "cpu",
    )
    assert loaded_config["model"] == "light_dual_encoder_v2_cdan_e_sam"
    assert isinstance(loaded_model, LightDualEncoderV2CDANESAM)
    assert loaded_device.type == "cpu"
