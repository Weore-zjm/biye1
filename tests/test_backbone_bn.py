"""对抗骨干源域 BN 统计和目标梯度的回归测试。"""

from copy import deepcopy

import pytest
import torch
from torch import nn

from models.cnn import use_source_batch_norm
from models.cnn_cdan import CNNCDAN
from models.cnn_dann import CNNDANN
from models.cnn_se_dann import CNNSEDANN
from models.cnn_se_dann_loss import CNNSEDANNLoss
from training.train_cnn_se_dann_loss import (
    SchemeASettings,
    build_source_reference_statistics,
    compute_scheme_a_loss,
    create_reference_model,
)
from torch.utils.data import DataLoader, TensorDataset


@pytest.fixture(autouse=True)
def _single_thread():
    """减少小张量测试开销，并恢复原来的线程设置。"""

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous_threads)


def _assert_backbone_statistics(model, expected):
    """每层运行统计必须等于一次纯源域前向的结果。"""

    actual_modules = dict(model.backbone.named_modules())
    for name, module in expected.backbone.named_modules():
        if isinstance(module, nn.BatchNorm1d):
            actual = actual_modules[name]
            assert actual.num_batches_tracked.item() == 1
            assert torch.allclose(actual.running_mean, module.running_mean)
            assert torch.allclose(actual.running_var, module.running_var)


@pytest.mark.parametrize("model_class", [CNNDANN, CNNCDAN, CNNSEDANN])
@pytest.mark.parametrize("sensor_count", [8, 16])
def test_target_cannot_change_source_bn_statistics(model_class, sensor_count):
    """极端目标值不得改变源域统计，目标路径仍可反传梯度。"""

    torch.manual_seed(42)
    model = model_class(num_classes=3, dropout=0.0).train()
    expected = deepcopy(model)
    source = torch.randn(5, sensor_count, 8, requires_grad=True)
    target = (torch.randn(3, sensor_count, 8) + 15000.0).requires_grad_(True)
    with torch.no_grad():
        expected_features = expected.extract_features(source)
        expected_logits = expected.class_classifier(expected_features)
    model.set_grl_coefficient(0.4)
    source_class, source_domain, target_domain = model.forward_domains(source, target)
    _assert_backbone_statistics(model, expected)
    assert torch.allclose(source_class, expected_logits, atol=1e-6)
    assert source_class.shape == (5, 3)
    assert source_domain.shape == (5, 1)
    assert target_domain.shape == (3, 1)
    assert model.domain_classifier[1].num_batches_tracked.item() == 1
    labels = torch.tensor([0, 1, 2, 0, 1])
    domain_logits = torch.cat([source_domain, target_domain]).flatten()
    domain_labels = torch.tensor([0.0] * 5 + [1.0] * 3)
    loss = nn.functional.cross_entropy(source_class, labels)
    loss = loss + nn.functional.binary_cross_entropy_with_logits(domain_logits, domain_labels)
    loss.backward()
    assert torch.isfinite(loss)
    assert source.grad is not None and torch.isfinite(source.grad).all()
    assert target.grad is not None and torch.isfinite(target.grad).all()
    assert source.grad.abs().sum() > 0
    assert target.grad.abs().sum() > 0


@pytest.mark.parametrize("sensor_count", [8, 16])
def test_scheme_a_uses_source_bn_and_reference_stays_frozen(sensor_count):
    """方案A学生只更新源域统计，EMA 保持评估模式且不更新统计或梯度。"""

    torch.manual_seed(42)
    model = CNNSEDANNLoss(num_classes=3, dropout=0.0).train()
    expected = deepcopy(model)
    reference = create_reference_model(model)
    source = torch.randn(6, sensor_count, 8, requires_grad=True)
    target = (torch.randn(3, sensor_count, 8) + 10.0).requires_grad_(True)
    labels = torch.tensor([0, 1, 2, 0, 1, 2])
    settings = SchemeASettings()
    loader = DataLoader(TensorDataset(source.detach(), labels), batch_size=6)
    statistics = build_source_reference_statistics(reference, loader, torch.device("cpu"), settings)
    reference_before = {name: value.clone() for name, value in reference.state_dict().items()}
    with torch.no_grad():
        expected.extract_features(source)
    model.set_grl_coefficient(0.4)
    loss, values = compute_scheme_a_loss(
        model, reference, source, labels, target, statistics, progress=0.5, settings=settings
    )
    _assert_backbone_statistics(model, expected)
    assert model.domain_classifier[1].num_batches_tracked.item() == 1
    assert values["source_logits"].shape == (6, 3)
    loss.backward()
    assert torch.isfinite(loss)
    assert source.grad is not None and torch.isfinite(source.grad).all()
    assert target.grad is not None and torch.isfinite(target.grad).all()
    assert target.grad.abs().sum() > 0
    assert reference.training is False
    assert all(parameter.grad is None for parameter in reference.parameters())
    assert all(torch.equal(value, reference.state_dict()[name])
               for name, value in reference_before.items())


def test_source_bn_context_restores_modes_after_exception():
    """目标前向发生异常时也恢复 BN 模式，不改变 Dropout 模式。"""

    model = CNNDANN().train()
    model.backbone.features[1].eval()
    states = {name: module.training for name, module in model.backbone.named_modules()}
    with pytest.raises(RuntimeError, match="测试异常"):
        with use_source_batch_norm(model.backbone):
            assert all(not module.training for module in model.backbone.modules()
                       if isinstance(module, nn.BatchNorm1d))
            assert model.backbone.projection[3].training is True
            raise RuntimeError("测试异常")
    assert states == {name: module.training for name, module in model.backbone.named_modules()}
