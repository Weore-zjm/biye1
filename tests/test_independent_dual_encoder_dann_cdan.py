"""独立双编码器的架构、梯度路径、BN和训练控制回归测试。"""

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

from models.independent_dual_encoder_dann_cdan import (
    GradientReversal, IndependentDualEncoderDANNCDAN, MultiScaleResidualBlock,
    SELayer, grl_schedule, use_source_batch_norm,
)
import training.train_independent_dual_encoder_dann_cdan as training
from training.train_independent_dual_encoder_dann_cdan import (
    balanced_domain_cross_entropy, compute_independent_dual_encoder_loss, train_one_epoch,
)
from utils.common import PreparedData, build_model


@pytest.fixture(autouse=True)
def _single_thread():
    """小张量测试使用单线程并恢复原线程设置。"""

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_self_contained_imports():
    """模型只依赖标准库和PyTorch，训练不导入其他模型或训练入口。"""

    root = Path(__file__).resolve().parents[1]
    for filename, allowed_model in (
        ("models/independent_dual_encoder_dann_cdan.py", None),
        ("training/train_independent_dual_encoder_dann_cdan.py",
         "models.independent_dual_encoder_dann_cdan"),
    ):
        tree = ast.parse((root / filename).read_text(encoding="utf-8"))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
        assert not any(name.startswith("training") for name in imported)
        assert all(name == allowed_model for name in imported if name.startswith("models"))


@pytest.mark.parametrize("sensors,classes", [(16, 6), (8, 4)])
def test_independent_features_shapes_and_heads(sensors, classes):
    """两个编码器无参数共享，融合维度、SE位置及三个网络头满足方案。"""

    model = IndependentDualEncoderDANNCDAN(num_classes=classes, dropout=0.0).eval()
    cnn_ids = {id(parameter) for parameter in model.cnn_encoder.parameters()}
    attention_ids = {id(parameter) for parameter in model.attention_encoder.parameters()}
    assert cnn_ids.isdisjoint(attention_ids)
    assert sum(isinstance(layer, SELayer) for layer in model.cnn_encoder.modules()) == 2
    assert not any(isinstance(layer, SELayer) for layer in model.attention_encoder.modules())
    assert model.fusion[0].in_features == 256
    for head, dimensions, bn_count in (
        (model.class_classifier, [128, 64, classes], 1),
        (model.global_domain_classifier, [128, 64, 32, 2], 1),
        (model.conditional_domain_classifier, [128 * classes, 128, 64, 32, 2], 2),
    ):
        layers = [layer for layer in head if isinstance(layer, nn.Linear)]
        assert [layers[0].in_features] + [layer.out_features for layer in layers] == dimensions
        assert sum(isinstance(layer, nn.BatchNorm1d) for layer in head) == bn_count
    x = torch.randn(5, sensors, 8)
    with torch.no_grad():
        cnn, attention, fused = model.extract_branch_features(x)
        assert cnn.shape == attention.shape == fused.shape == (5, 128)
        assert model(x).shape == (5, classes)
        outputs = model.forward_domains(x, x[:2])
        assert [tuple(value.shape) for value in outputs] == [
            (5, classes), (5, 2), (2, 2), (5, 2), (2, 2),
        ]
        assert model.conditional_features(attention, outputs[0]).shape == (5, 128 * classes)
    counts = model.parameter_counts()
    assert counts["total"] > counts["cnn_encoder"] + counts["attention_encoder"] > 0


def test_multiscale_residual_block_exact_forward_and_se():
    """验证多尺度核、融合通道、SE加权和捷径实际参与输出。"""

    block = MultiScaleResidualBlock(8, 16, 32).eval()
    assert [layer.kernel_size for layer in block.branches] == [(1,), (3,), (5,)]
    assert block.fusion.in_channels == 48 and block.fusion.out_channels == 32
    x = torch.randn(4, 8, 16, requires_grad=True)
    transformed = block.batch_norm(block.fusion(torch.cat([layer(x) for layer in block.branches], 1)))
    weights = block.se.channel_weights(transformed)
    assert weights.shape == (4, 32, 1)
    assert torch.all((weights >= 0.0) & (weights <= 1.0))
    assert block.se.excitation[0].out_features == 4
    expected = block.pool(block.activation(transformed * weights + block.shortcut(x)))
    result = block(x)
    assert torch.allclose(result, expected)
    assert result.shape == (4, 32, 8)
    result.square().mean().backward()
    assert block.shortcut.weight.grad.abs().sum() > 0
    assert block.se.excitation[0].weight.grad is not None
    assert x.grad.abs().sum() > 0


def test_bn_isolation_and_single_mixed_domain_update():
    """极端单目标样本不更新CNN或分类器BN，各域头只更新一次。"""

    model = IndependentDualEncoderDANNCDAN(num_classes=3, dropout=0.0).train()
    expected = deepcopy(model)
    source = torch.randn(6, 16, 8)
    target = torch.randn(1, 16, 8) + 1000.0
    with torch.no_grad():
        expected.class_classifier(expected.extract_features(source))
    model.forward_domains(source, target)
    for module_name in ("cnn_encoder", "class_classifier"):
        actual_layers = list(getattr(model, module_name).modules())
        expected_layers = list(getattr(expected, module_name).modules())
        for actual, wanted in zip(actual_layers, expected_layers):
            if isinstance(actual, nn.BatchNorm1d):
                assert actual.num_batches_tracked.item() == 1
                assert actual.training
                assert torch.equal(actual.running_mean, wanted.running_mean)
                assert torch.equal(actual.running_var, wanted.running_var)
    for head in (model.global_domain_classifier, model.conditional_domain_classifier):
        assert all(layer.num_batches_tracked.item() == 1
                   for layer in head if isinstance(layer, nn.BatchNorm1d))
    with pytest.raises(RuntimeError, match="测试异常"):
        with use_source_batch_norm(model.cnn_encoder):
            raise RuntimeError("测试异常")
    assert all(layer.training for layer in model.cnn_encoder.modules()
               if isinstance(layer, nn.BatchNorm1d))


def test_domain_gradient_routing_and_probability_detach():
    """全局域梯度只进入CNN，条件域梯度只进入注意力，均不进入分类器。"""

    for route in ("global", "conditional"):
        model = IndependentDualEncoderDANNCDAN(num_classes=3, dropout=0.0).train()
        model.set_grl_coefficient(0.7)
        outputs = model.forward_domains(torch.randn(5, 8, 8), torch.randn(3, 8, 8))
        loss = balanced_domain_cross_entropy(*(outputs[1:3] if route == "global" else outputs[3:5]))
        loss.backward()
        active = model.cnn_encoder if route == "global" else model.attention_encoder
        inactive = model.attention_encoder if route == "global" else model.cnn_encoder
        assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                   for parameter in active.parameters())
        assert all(parameter.grad is None for parameter in inactive.parameters())
        assert all(parameter.grad is None for parameter in model.class_classifier.parameters())
        assert all(parameter.grad is None for parameter in model.fusion.parameters())
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    result = GradientReversal(0.25)(x)
    assert torch.equal(result, x)
    result.sum().backward()
    assert torch.equal(x.grad, torch.full_like(x, -0.25))
    assert grl_schedule(0) == 0.0


def test_balanced_domain_loss_and_pure_ce_warmup():
    """两域批量不等也各占一半；热身不使用域项且接口没有目标气体标签。"""

    source = torch.randn(2, 2)
    target = torch.randn(7, 2)
    expected = 0.5 * nn.functional.cross_entropy(source, torch.zeros(2, dtype=torch.long))
    expected += 0.5 * nn.functional.cross_entropy(target, torch.ones(7, dtype=torch.long))
    assert torch.allclose(balanced_domain_cross_entropy(source, target), expected)
    assert "target_labels" not in inspect.signature(compute_independent_dual_encoder_loss).parameters
    logits = torch.randn(4, 3, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 0])
    total, ce, global_loss, conditional_loss = compute_independent_dual_encoder_loss(
        logits, labels, domain_enabled=False,
    )
    assert torch.equal(total, ce) and global_loss.item() == conditional_loss.item() == 0.0


def test_training_warmup_then_adaptation():
    """纯热身轮域头没有梯度，下一轮启用真实对抗并保留两域平衡统计。"""

    model = IndependentDualEncoderDANNCDAN(num_classes=2, dropout=0.0)
    loader = DataLoader(TensorDataset(torch.randn(8, 8, 8), torch.tensor([0, 1] * 4)), batch_size=4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    first, step = train_one_epoch(model, loader, loader, optimizer, torch.device("cpu"), 0, 4, 2, 0.1, 0.3)
    assert first["adversarial_steps"] == 0 and step == 2
    assert all(parameter.grad is None for parameter in model.global_domain_classifier.parameters())
    second, step = train_one_epoch(model, loader, loader, optimizer, torch.device("cpu"), step, 4, 2, 0.1, 0.3)
    assert second["adversarial_steps"] == 2 and step == 4
    assert second["conditional_effective_adversarial_strength"] > 0


def test_best_checkpoint_skips_warmup(monkeypatch, tmp_path):
    """源验证F1热身更高时仍不能保存热身检查点，早停也不能提前计数。"""

    labels = np.tile(np.arange(2), 20)
    data = PreparedData("synthetic", np.random.default_rng(42).normal(size=(40, 8, 8)).astype(np.float32),
                        labels, np.repeat([1, 2], 20), np.arange(40).astype(str), ["A", "B"], {})
    checkpoint_dir, result_dir = tmp_path / "checkpoints", tmp_path / "results"

    def directories(*args):
        checkpoint_dir.mkdir()
        result_dir.mkdir()
        return checkpoint_dir, result_dir, "B1_to_B2"

    def epoch_stub(*args):
        row = {key: 0.5 for key in (
            "loss", "class_loss", "global_domain_loss", "conditional_domain_loss",
            "weighted_global_domain", "weighted_conditional_domain", "accuracy",
            "global_domain_accuracy", "conditional_domain_accuracy", "grl_coefficient",
            "global_effective_adversarial_strength", "conditional_effective_adversarial_strength",
        )}
        row["adversarial_steps"] = int(args[5] > 0)
        return row, args[5] + 1

    validations = iter([1.0, 0.5])
    monkeypatch.setattr(training, "load_prepared", lambda path: data)
    monkeypatch.setattr(training, "experiment_directories", directories)
    monkeypatch.setattr(training, "train_one_epoch", epoch_stub)
    monkeypatch.setattr(training, "validate_source", lambda *args: {
        "macro_f1": next(validations), "loss": 0.5, "accuracy": 0.5,
    })
    monkeypatch.setenv("GRADUATION_SKIP_AUTO_FIGURES", "1")
    result = training.run_independent_dual_encoder_dann_cdan({
        "dataset": "uci", "source_domains": [1], "target_domain": 2, "epochs": 2,
        "batch_size": 8, "patience": 1, "device": "cpu", "dropout": 0.0,
    })
    assert result["best_epoch"] == 2
    checkpoint = torch.load(checkpoint_dir / "best.pt", map_location="cpu")
    restored = build_model(checkpoint["model_type"], 2, 0.0)
    restored.load_state_dict(checkpoint["model_state"], strict=True)
