"""轻量双编码器CDAN+E+SAM模型与独立训练流程测试。"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.light_dual_encoder_cdan_e_sam import (
    GradientReversal,
    LightDualEncoderCDANESAM,
    MultiScaleResidualBlock,
    SensorAttentionBlock,
)
import training.train_light_dual_encoder_cdan_e_sam as training
from scripts.generate_figures import generate_run_figures
from utils.common import build_model, load_saved_run
from utils.visualization import plot_light_dual_diagnostics


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_new_files_keep_independent_import_boundaries():
    """模型不得导入旧模型，训练入口不得导入旧训练流程。"""

    model_tree = ast.parse(
        (PROJECT_ROOT / "models/light_dual_encoder_cdan_e_sam.py").read_text(
            encoding="utf-8"
        )
    )
    training_tree = ast.parse(
        (PROJECT_ROOT / "training/train_light_dual_encoder_cdan_e_sam.py").read_text(
            encoding="utf-8"
        )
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
def test_shapes_and_unified_loader(sensors, classes):
    """两套数据均输出128维融合特征、门控和双logit域结果。"""

    model = LightDualEncoderCDANESAM(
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
    assert model.conditional_features(fused, logits).shape == (5, 128 * classes)
    rebuilt = build_model(
        "light_dual_encoder_cdan_e_sam",
        classes,
        0.0,
        num_sensors=sensors,
    )
    rebuilt.load_state_dict(model.state_dict(), strict=True)


def test_structure_is_lighter_and_aligns_fused_features():
    """模型只保留一个注意力块、一个条件域头且参数量低于旧模型。"""

    model = LightDualEncoderCDANESAM(num_sensors=16, num_classes=6)
    assert sum(isinstance(layer, SensorAttentionBlock) for layer in model.modules()) == 1
    assert sum(isinstance(layer, MultiScaleResidualBlock) for layer in model.modules()) == 2
    assert not any(layer.__class__.__name__ == "SELayer" for layer in model.modules())
    assert not hasattr(model, "global_domain_classifier")
    assert model.parameter_counts()["total"] < 269_670
    linear_layers = [layer for layer in model.domain_classifier if isinstance(layer, nn.Linear)]
    assert [layer.in_features for layer in linear_layers] == [768, 128, 64, 32]
    assert [layer.out_features for layer in linear_layers] == [128, 64, 32, 2]


def test_sensor_identity_and_gate_are_effective():
    """身份嵌入参与计算，门控有界且模型不再具有传感器排列不变性。"""

    torch.manual_seed(4)
    model = LightDualEncoderCDANESAM(
        num_sensors=8,
        num_classes=4,
        dropout=0.0,
    ).eval()
    x = torch.randn(3, 8, 8)
    original = model.attention_encoder(x)
    permuted = model.attention_encoder(x[:, torch.arange(7, -1, -1)])
    gate = model.extract_branch_features(x)[3]
    assert not torch.allclose(original, permuted)
    assert torch.all((gate >= 0.0) & (gate <= 1.0))
    model.zero_grad(set_to_none=True)
    original.sum().backward()
    assert model.attention_encoder.sensor_identity.weight.grad is not None


def test_entropy_weights_and_probability_are_detached():
    """条件外积停止概率梯度，熵分支按GRL反向更新分类结果。"""

    model = LightDualEncoderCDANESAM(num_sensors=8, num_classes=4, dropout=0.0)
    logits = torch.tensor([[4.0, 0.0, 0.0, 0.0]], requires_grad=True)
    features = torch.randn(1, 128, requires_grad=True)
    probabilities = logits.softmax(dim=1).detach()
    expected = 1.0 + torch.exp(
        (probabilities * torch.log(probabilities.clamp_min(1e-5))).sum(dim=1)
    )
    weights = model.entropy_weights(logits)
    conditioned = model.conditional_features(features, logits)
    conditioned.sum().backward()
    assert torch.allclose(weights, expected)
    assert logits.grad is None
    assert features.grad is not None

    raw_logits = torch.tensor([[2.0, 0.5, -0.5, -1.0]], requires_grad=True)
    raw_probabilities = raw_logits.softmax(dim=1)
    raw_entropy = -(
        raw_probabilities * torch.log(raw_probabilities.clamp_min(1e-5))
    ).sum(dim=1)
    (1.0 + torch.exp(-raw_entropy)).sum().backward()
    raw_gradient = raw_logits.grad.detach().clone()

    reversed_logits = raw_logits.detach().clone().requires_grad_(True)
    model.set_grl_coefficient(0.4)
    model.entropy_weights(reversed_logits).sum().backward()
    assert torch.allclose(reversed_logits.grad, -0.4 * raw_gradient, atol=1e-6)


def test_gradient_reversal_and_sam_restore_exactly():
    """GRL反转梯度，SAM只扰动特征分类参数并能精确恢复。"""

    x = torch.tensor([1.0, -2.0], requires_grad=True)
    GradientReversal(0.4)(x).sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, -0.4))

    model = LightDualEncoderCDANESAM(num_sensors=8, num_classes=4, dropout=0.0)
    feature_parameters = list(model.feature_parameters())
    for parameter in feature_parameters:
        parameter.grad = torch.ones_like(parameter)
    domain_before = {
        name: value.detach().clone()
        for name, value in model.domain_classifier.named_parameters()
    }
    feature_before = [parameter.detach().clone() for parameter in feature_parameters]
    sam = training.SAMClassificationPerturbation(feature_parameters, rho=0.05)
    sam.perturb()
    perturbation_norm = torch.stack(
        [value.norm() for value in sam.perturbations.values()]
    ).norm()
    assert perturbation_norm.item() == pytest.approx(0.05, rel=1e-5)
    assert all(
        torch.equal(value, dict(model.domain_classifier.named_parameters())[name])
        for name, value in domain_before.items()
    )
    sam.restore()
    assert all(torch.allclose(before, after) for before, after in zip(feature_before, feature_parameters))


def test_entropy_domain_loss_is_balanced_and_has_no_target_labels():
    """域损失不受两域批量比例支配，训练接口不接收目标类别标签。"""

    source = torch.tensor([[3.0, 0.0]])
    target = torch.tensor([[0.0, 3.0], [0.0, 3.0], [0.0, 3.0]])
    loss = training.entropy_balanced_domain_cross_entropy(
        source,
        target,
        torch.ones(1),
        torch.ones(3),
    )
    expected = 0.5 * nn.functional.cross_entropy(source, torch.zeros(1, dtype=torch.long))
    expected += 0.5 * nn.functional.cross_entropy(target, torch.ones(3, dtype=torch.long))
    assert torch.allclose(loss, expected)
    assert "target_labels" not in inspect.signature(training.train_one_epoch).parameters
    assert "target_labels" not in inspect.signature(
        training.entropy_balanced_domain_cross_entropy
    ).parameters


def test_sam_second_forward_does_not_update_bn_running_state():
    """SAM和域前向不得让特征器、分类器BN状态重复更新。"""

    torch.manual_seed(9)
    model = LightDualEncoderCDANESAM(
        num_sensors=8, num_classes=4, dropout=0.0
    ).train()
    expected = LightDualEncoderCDANESAM(
        num_sensors=8, num_classes=4, dropout=0.0
    ).train()
    expected.load_state_dict(model.state_dict())
    x = torch.randn(4, 8, 8)
    y = torch.tensor([0, 1, 2, 3])
    loader = DataLoader(TensorDataset(x, y), batch_size=4)
    target_loader = DataLoader(TensorDataset(x, torch.zeros(4, dtype=torch.long)), batch_size=4)
    with torch.no_grad():
        expected(x)
    feature_optimizer = torch.optim.SGD(model.feature_parameters(), lr=0.0)
    domain_optimizer = torch.optim.SGD(model.domain_classifier.parameters(), lr=0.0)
    sam = training.SAMClassificationPerturbation(model.feature_parameters(), rho=0.05)
    training.train_one_epoch(
        model,
        loader,
        target_loader,
        feature_optimizer,
        domain_optimizer,
        sam,
        torch.device("cpu"),
        global_step=0,
        total_steps=1,
        warmup_steps=0,
        domain_weight=0.1,
        training_mode="cdan_e_sam",
    )
    for actual_layer, expected_layer in zip(
        [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm1d)][:3],
        [layer for layer in expected.modules() if isinstance(layer, nn.BatchNorm1d)][:3],
    ):
        assert torch.allclose(actual_layer.running_mean, expected_layer.running_mean)
        assert torch.allclose(actual_layer.running_var, expected_layer.running_var)
        assert torch.equal(
            actual_layer.num_batches_tracked,
            expected_layer.num_batches_tracked,
        )


def test_light_dual_diagnostic_plot(tmp_path):
    """专用诊断图应同时接受对抗阶段数值和热身空值。"""

    row = {
        "epoch": 1,
        "class_loss": 1.0,
        "domain_loss": None,
        "domain_accuracy": None,
        "source_entropy_weight": None,
        "target_entropy_weight": None,
        "source_gate_mean": None,
        "target_gate_mean": None,
        "grl_coefficient": 0.0,
        "effective_adversarial_strength": 0.0,
        "sam_gradient_norm": 2.0,
        "feature_learning_rate": 0.001,
        "domain_learning_rate": 0.01,
    }
    output = tmp_path / "diagnostics.png"
    plot_light_dual_diagnostics([row, {**row, "epoch": 2, "domain_loss": 0.7}], output)
    assert output.exists() and output.stat().st_size > 0


def test_one_epoch_uses_sam_warmup_and_uniform_average(tmp_path, monkeypatch):
    """隔离执行真实UCI短训练，验证保存、平均、严格加载与源域对照目录。"""

    def directories(dataset, model_name, source_domains, target_domain):
        run_name = f"B{source_domains[0]}_to_B{target_domain}"
        checkpoint = tmp_path / "checkpoints" / dataset / model_name / run_name
        result = tmp_path / "results" / dataset / model_name / run_name
        checkpoint.mkdir(parents=True, exist_ok=True)
        result.mkdir(parents=True, exist_ok=True)
        return checkpoint, result, run_name

    monkeypatch.setattr(training, "experiment_directories", directories)
    monkeypatch.setattr(training, "plot_history", lambda *args, **kwargs: None)
    monkeypatch.setattr(training, "plot_light_dual_diagnostics", lambda *args, **kwargs: None)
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
        "light_dual_warmup_ratio": 0.2,
        "light_dual_domain_loss_weight": 0.1,
        "light_dual_sam_rho": 0.05,
        "light_dual_sam_learning_rate": 0.001,
        "light_dual_domain_learning_rate": 0.01,
        "light_dual_average_ratio": 0.2,
    }
    result = training.run_light_dual_encoder_cdan_e_sam(config)
    checkpoint_dir = tmp_path / "checkpoints/uci/light_dual_encoder_cdan_e_sam/B1_to_B2"
    checkpoint = torch.load(checkpoint_dir / "best.pt", map_location="cpu")
    assert result["selection_method"] == "last_20_percent_uniform_weight_average"
    assert checkpoint["averaging_snapshot_count"] == 1
    assert checkpoint["source_bn_recalibrated"] is True
    restored = LightDualEncoderCDANESAM(num_sensors=16, num_classes=6)
    restored.load_state_dict(checkpoint["model_state"], strict=True)
    assert (checkpoint_dir / "last.pt").exists()
    loaded_config, _, loaded_model, _, loaded_device = load_saved_run(
        checkpoint_dir, "cpu"
    )
    assert loaded_config["model"] == "light_dual_encoder_cdan_e_sam"
    assert isinstance(loaded_model, LightDualEncoderCDANESAM)
    assert loaded_device.type == "cpu"
    generated = generate_run_figures(
        tmp_path / "results/uci/light_dual_encoder_cdan_e_sam/B1_to_B2",
        max_samples=60,
        device_name="cpu",
        include_tsne=True,
    )
    for key in (
        "training_curve",
        "confusion_matrix_normalized",
        "pca",
        "tsne",
        "cdan_e_sam_diagnostics",
    ):
        assert generated[key].exists()

    source_result = training.run_light_dual_encoder_ce_sam(config)
    assert source_result["model"] == "light_dual_encoder_ce_sam"
    assert (
        tmp_path
        / "checkpoints/uci/light_dual_encoder_ce_sam/B1_to_B2/best.pt"
    ).exists()
