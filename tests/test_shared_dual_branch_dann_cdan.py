"""独立共享双分支 DANN+CDAN 的结构、损失和训练回归测试。"""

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

from models.shared_dual_branch_dann_cdan import (
    GradientReversal,
    SELayer,
    SensorAttentionBlock,
    SharedDualBranchDANNCDAN,
    grl_schedule,
)
import training.train_shared_dual_branch_dann_cdan as training_module
from training.train_shared_dual_branch_dann_cdan import (
    balanced_domain_cross_entropy,
    compute_shared_dual_branch_loss,
    train_one_epoch,
)
from utils.common import PreparedData, build_model, load_json


def _imported_modules(path: Path) -> set[str]:
    """读取源码导入列表，用于检查独立实现边界。"""

    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
        elif isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
    return modules


def test_model_and_training_do_not_reuse_old_implementations():
    """模型不得导入旧模型，训练入口不得导入旧训练脚本。"""

    root = Path(__file__).resolve().parents[1]
    model_imports = _imported_modules(root / "models" / "shared_dual_branch_dann_cdan.py")
    training_imports = _imported_modules(
        root / "training" / "train_shared_dual_branch_dann_cdan.py"
    )
    assert not any(module.startswith("models.") for module in model_imports)
    assert not any(module.startswith("training.") for module in training_imports)
    assert {
        module for module in training_imports if module.startswith("models.")
    } == {"models.shared_dual_branch_dann_cdan"}


@pytest.mark.parametrize("sensor_count,class_count", [(16, 6), (8, 4)])
def test_branch_class_domain_and_condition_shapes(sensor_count, class_count):
    """两套数据的共享 token、双分支、分类和两种域输出形状应正确。"""

    model = SharedDualBranchDANNCDAN(num_classes=class_count, dropout=0.0).eval()
    source = torch.randn(5, sensor_count, 8)
    target = torch.randn(3, sensor_count, 8)
    with torch.no_grad():
        shared, response, relationship, fused = model.extract_branch_features(source)
        class_logits, features = model(source, return_features=True)
        conditioned = model.conditional_features(relationship, class_logits)
        domain_outputs = model.forward_domains(source, target)

    assert shared.shape == (5, sensor_count, 64)
    assert response.shape == relationship.shape == (5, 64)
    assert fused.shape == features.shape == (5, 128)
    assert class_logits.shape == (5, class_count)
    assert conditioned.shape == (5, 64 * class_count)
    assert [value.shape for value in domain_outputs] == [
        (5, class_count),
        (5, 2),
        (3, 2),
        (5, 2),
        (3, 2),
    ]


def test_attention_structure_and_sensor_mask_are_effective():
    """注意力块参数固定，掩码传感器不得影响双分支特征。"""

    model = SharedDualBranchDANNCDAN(num_classes=3, dropout=0.0).eval()
    assert len(model.relationship_blocks) == 2
    for block in model.relationship_blocks:
        assert isinstance(block, SensorAttentionBlock)
        assert block.self_attention.num_heads == 2
        linear_layers = [
            module for module in block.feed_forward if isinstance(module, nn.Linear)
        ]
        assert [(layer.in_features, layer.out_features) for layer in linear_layers] == [
            (64, 128),
            (128, 64),
        ]

    x = torch.randn(2, 8, 8)
    mask = torch.tensor(
        [[True, True, True, False, False, False, False, False]] * 2
    )
    changed = x.clone()
    changed[:, 3:] = 100000.0
    with torch.no_grad():
        original_features = model.extract_features(x, mask)
        changed_features = model.extract_features(changed, mask)
    assert torch.allclose(original_features, changed_features, atol=1e-6)
    with pytest.raises(ValueError, match="至少需要一个有效传感器"):
        model.extract_features(x, torch.zeros(2, 8, dtype=torch.bool))


def test_conditional_probability_stops_gradient_and_grl_reverses_gradient():
    """条件概率停止梯度，GRL 只在反向传播时改变方向和尺度。"""

    model = SharedDualBranchDANNCDAN(num_classes=3)
    relationship = torch.randn(4, 64, requires_grad=True)
    class_logits = torch.randn(4, 3, requires_grad=True)
    model.conditional_features(relationship, class_logits).sum().backward()
    assert relationship.grad is not None and relationship.grad.abs().sum() > 0
    assert class_logits.grad is None

    x = torch.tensor([1.0, -2.0], requires_grad=True)
    output = GradientReversal(0.25)(x)
    assert torch.equal(output, x)
    output.sum().backward()
    assert torch.allclose(x.grad, torch.tensor([-0.25, -0.25]))
    assert grl_schedule(0.0) == pytest.approx(0.0)
    assert grl_schedule(1.0) == pytest.approx(0.999909, rel=1e-5)


def test_head_batch_norm_layout_and_target_classifier_statistics():
    """全局域头一层BN、条件域头两层BN，目标分类不更新统计。"""

    model = SharedDualBranchDANNCDAN(num_classes=3, dropout=0.0).train()
    assert sum(isinstance(module, nn.BatchNorm1d)
               for module in model.global_domain_classifier) == 1
    assert isinstance(model.global_domain_classifier[1], nn.BatchNorm1d)
    assert [module.num_features for module in model.conditional_domain_classifier
            if isinstance(module, nn.BatchNorm1d)] == [128, 64]

    expected = deepcopy(model)
    source = torch.randn(6, 16, 8)
    target = torch.randn(1, 16, 8) + 10000.0
    with torch.no_grad():
        expected.class_classifier(expected.extract_features(source))
    model.forward_domains(source, target)
    actual_bn = model.class_classifier[1]
    expected_bn = expected.class_classifier[1]
    assert actual_bn.num_batches_tracked.item() == 1
    assert torch.equal(actual_bn.running_mean, expected_bn.running_mean)
    assert torch.equal(actual_bn.running_var, expected_bn.running_var)
    for module in model.conditional_domain_classifier:
        if isinstance(module, nn.BatchNorm1d):
            assert module.num_batches_tracked.item() == 1
    assert model.global_domain_classifier[1].num_batches_tracked.item() == 1


def test_shared_se_weights_mask_and_gradients():
    """共享SE按有效传感器汇聚，权重有界且输入和参数保留梯度。"""

    layer = SELayer(64, reduction=8)
    x = torch.randn(3, 8, 64, requires_grad=True)
    mask = torch.tensor([[True, True, True, False, False, False, False, False]] * 3)
    weights = layer.channel_weights(x, mask)
    expected = layer.excitation(x[:, :3].mean(dim=1)).unsqueeze(-1)
    assert weights.shape == (3, 64, 1)
    assert torch.allclose(weights, expected)
    assert torch.all((weights >= 0.0) & (weights <= 1.0))
    output = layer(x, mask)
    assert output.shape == x.shape
    assert torch.equal(output[:, 3:], torch.zeros_like(output[:, 3:]))
    output.square().mean().backward()
    assert x.grad[:, :3].abs().sum() > 0
    assert x.grad[:, 3:].abs().sum() == 0
    assert all(parameter.grad is not None for parameter in layer.parameters())
    assert sum(parameter.grad.abs().sum() for parameter in layer.parameters()) > 0
    assert layer.excitation[0].out_features == 8
    with pytest.raises(ValueError, match="有效传感器"):
        layer(x, torch.zeros(3, 8, dtype=torch.bool))


def test_masked_shared_se_weights_are_collected_correctly():
    """公共绘图提取器必须使用SE实际收到的传感器掩码。"""

    from scripts.generate_figures import collect_se_channel_weights

    inner = SharedDualBranchDANNCDAN(num_classes=2, dropout=0.0).eval()
    x = torch.randn(4, 8, 8)
    x[:, 3:] = 1000.0
    mask = torch.tensor([[True, True, True, False, False, False, False, False]] * 4)

    class MaskedModel(nn.Module):
        """通过包装器把固定掩码传给真实模型，仍使用公共收集接口。"""

        def __init__(self):
            super().__init__()
            self.model = inner

        def forward(self, values):
            return self.model(values, sensor_mask=mask)

    loader = DataLoader(TensorDataset(x, torch.zeros(4, dtype=torch.long)), batch_size=4)
    collected = collect_se_channel_weights(MaskedModel(), loader, torch.device("cpu"))
    with torch.no_grad():
        expected = inner.shared_se.channel_weights(inner.sensor_encoder(x), mask)
    assert list(collected) == ["SELayer 1"]
    assert collected["SELayer 1"].shape == (4, 64)
    assert np.allclose(collected["SELayer 1"], expected.squeeze(-1).numpy())


def test_domain_loss_is_balanced_between_unequal_domains():
    """不同批量大小下仍应先按域求均值，再让两域各占一半。"""

    source_logits = torch.tensor([[3.0, -1.0]], requires_grad=True)
    target_logits = torch.tensor(
        [[1.0, 0.0], [-1.0, 2.0], [0.5, 0.25]],
        requires_grad=True,
    )
    expected = 0.5 * nn.functional.cross_entropy(
        source_logits,
        torch.zeros(1, dtype=torch.long),
    ) + 0.5 * nn.functional.cross_entropy(
        target_logits,
        torch.ones(3, dtype=torch.long),
    )
    actual = balanced_domain_cross_entropy(source_logits, target_logits)
    assert torch.allclose(actual, expected)


def test_loss_interface_has_no_target_class_labels_and_warmup_is_pure_ce():
    """损失接口不能接收目标类别标签，关闭域项时总损失等于源域 CE。"""

    parameter_names = set(inspect.signature(compute_shared_dual_branch_loss).parameters)
    assert "target_labels" not in parameter_names
    logits = torch.tensor([[2.0, -1.0], [-0.5, 1.5]], requires_grad=True)
    labels = torch.tensor([0, 1])
    total, class_loss, global_loss, conditional_loss = compute_shared_dual_branch_loss(
        logits,
        labels,
        domain_enabled=False,
    )
    assert torch.equal(total, class_loss)
    assert global_loss.item() == 0.0
    assert conditional_loss.item() == 0.0


def test_one_epoch_crosses_warmup_and_records_effective_strength():
    """跨越热身边界后必须真正执行域对齐并记录正的实际对抗强度。"""

    model = SharedDualBranchDANNCDAN(num_classes=2, dropout=0.0)
    source_loader = DataLoader(
        TensorDataset(torch.randn(8, 8, 8), torch.tensor([0, 1] * 4)),
        batch_size=4,
    )
    target_loader = DataLoader(
        TensorDataset(torch.randn(8, 8, 8), torch.zeros(8, dtype=torch.long)),
        batch_size=4,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    stats, final_step = train_one_epoch(
        model,
        source_loader,
        target_loader,
        optimizer,
        torch.device("cpu"),
        global_step=0,
        total_steps=2,
        warmup_steps=1,
        global_domain_weight=0.1,
        conditional_domain_weight=0.3,
    )
    assert final_step == 2
    assert stats["adversarial_steps"] == 1
    assert stats["global_domain_loss"] is not None
    assert stats["conditional_domain_loss"] is not None
    assert stats["global_effective_adversarial_strength"] > 0.0
    assert stats["conditional_effective_adversarial_strength"] > 0.0


def test_synthetic_training_saves_and_strictly_reloads(monkeypatch, tmp_path):
    """合成数据一轮训练应保存检查点、结果和双域诊断图并可严格加载。"""

    rng = np.random.default_rng(42)
    samples_per_domain = 24
    x = rng.normal(size=(samples_per_domain * 2, 8, 8)).astype(np.float32)
    y = np.tile(np.arange(4, dtype=np.int64), samples_per_domain // 4 * 2)
    domains = np.repeat([1, 2], samples_per_domain).astype(np.int64)
    data = PreparedData(
        name="synthetic",
        x=x,
        y=y,
        domains=domains,
        sample_ids=np.asarray([f"sample_{index}" for index in range(len(x))]),
        label_names=["A", "B", "C", "D"],
        metadata={},
    )
    checkpoint_dir = tmp_path / "checkpoints"
    result_dir = tmp_path / "results"

    def directories(*args):
        checkpoint_dir.mkdir(exist_ok=True)
        result_dir.mkdir(exist_ok=True)
        return checkpoint_dir, result_dir, "B1_to_B2"

    monkeypatch.setattr(training_module, "load_prepared", lambda path: data)
    monkeypatch.setattr(training_module, "experiment_directories", directories)
    monkeypatch.setenv("GRADUATION_SKIP_AUTO_FIGURES", "1")
    result = training_module.run_shared_dual_branch_dann_cdan(
        {
            "dataset": "uci",
            "protocol": "synthetic",
            "source_domains": [1],
            "target_domain": 2,
            "seed": 42,
            "val_size": 0.25,
            "batch_size": 8,
            "epochs": 1,
            "learning_rate": 0.01,
            "momentum": 0.9,
            "weight_decay": 0.0,
            "dropout": 0.0,
            "se_reduction": 4,
            "num_workers": 0,
            "patience": 0,
            "device": "cpu",
            "dual_branch_global_domain_weight": 0.1,
            "dual_branch_conditional_domain_weight": 0.3,
            "dual_branch_warmup_ratio": 0.2,
        }
    )
    assert result["model"] == "shared_dual_branch_dann_cdan"
    assert result["best_epoch"] == 1
    assert (checkpoint_dir / "best.pt").exists()
    assert (result_dir / "dual_domain_diagnostics.png").stat().st_size > 0
    history = load_json(result_dir / "history.json")
    assert history[0]["adversarial_steps"] > 0

    checkpoint = torch.load(checkpoint_dir / "best.pt", map_location="cpu")
    assert checkpoint["warmup_steps"] == 1
    restored = build_model(
        checkpoint["model_type"],
        num_classes=checkpoint["num_classes"],
        dropout=0.0,
        se_reduction=4,
    )
    restored.load_state_dict(checkpoint["model_state"], strict=True)
    with torch.no_grad():
        logits, features = restored.eval()(torch.randn(3, 8, 8), return_features=True)
    assert logits.shape == (3, 4)
    assert features.shape == (3, 128)
