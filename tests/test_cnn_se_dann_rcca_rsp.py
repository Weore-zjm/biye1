"""RCCA+RSP 候选损失的 EMA、可靠性、RCCA/RSP 边界和标签隔离测试。"""

import inspect

import pytest
import torch

from models.cnn_se_dann_rcca_rsp import CNNSEDANNRCCARSP
from training.train_cnn_se_dann_rcca_rsp import (
    ReferenceStatistics,
    RCCARSPSettings,
    compute_reliability,
    compute_rsp_loss,
    compute_rcca_rsp_loss,
    create_reference_model,
    initialize_reference_model,
    sync_batch_norm_buffers,
    update_ema_reference,
)


def _statistics() -> ReferenceStatistics:
    """构造两个有效类别和一个无效类别的单位原型。"""

    prototypes = torch.zeros(3, 128)
    prototypes[0, 0] = 1.0
    prototypes[1, 1] = 1.0
    return ReferenceStatistics(
        prototypes=prototypes,
        radii=torch.tensor([0.2, 0.2, 1e-4]),
        active_classes=torch.tensor([True, True, False]),
    )


def test_reference_model_ema_and_batch_norm_sync():
    """EMA 只更新参考参数，BN运行统计按显式同步复制。"""

    student = CNNSEDANNRCCARSP(num_classes=3)
    reference = create_reference_model(student)
    initialize_reference_model(student, reference)
    assert all(not parameter.requires_grad for parameter in reference.parameters())

    with torch.no_grad():
        first_student = next(student.parameters())
        first_reference = next(reference.parameters())
        old_reference = first_reference.clone()
        first_student.add_(1.0)
        update_ema_reference(student, reference, decay=0.5)
    assert torch.allclose(first_reference, old_reference + 0.5)

    student_bn = student.backbone.features[1]
    reference_bn = reference.backbone.features[1]
    with torch.no_grad():
        student_bn.running_mean.fill_(2.0)
        student_bn.running_var.fill_(3.0)
    sync_batch_norm_buffers(student, reference)
    assert torch.equal(reference_bn.running_mean, student_bn.running_mean)
    assert torch.equal(reference_bn.running_var, student_bn.running_var)


def test_reliability_and_drift_boost_are_bounded():
    """可靠性保持在0到1，非单调偏移增强保持在1到1加κ。"""

    settings = RCCARSPSettings()
    statistics = _statistics()
    probabilities = torch.tensor(
        [[0.98, 0.01, 0.01], [0.01, 0.98, 0.01], [0.01, 0.01, 0.98]]
    )
    reference_features = statistics.prototypes.clone()
    result = compute_reliability(
        probabilities,
        probabilities,
        reference_features,
        statistics,
        settings,
    )
    assert torch.all((result["reliability"] >= 0.0) & (result["reliability"] <= 1.0))
    assert torch.all(result["drift_boost"] >= 1.0)
    assert torch.all(result["drift_boost"] <= 1.0 + settings.drift_boost_kappa)
    assert result["reliability"][2].item() == pytest.approx(0.0)
    assert result["coverage"][2].item() == pytest.approx(0.0)


def test_rsp_is_zero_inside_radius_and_positive_outside():
    """容忍带内不处罚，越界或接近异类时产生正损失。"""

    settings = RCCARSPSettings(reliable_min_count=1, effective_count_scale=1.0)
    statistics = _statistics()
    reliability = {
        "predicted_classes": torch.tensor([0, 1]),
        "structure_weights": torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        "coverage": torch.tensor([1.0, 1.0, 0.0]),
    }
    inside_features = statistics.prototypes[:2].clone().requires_grad_(True)
    zero_loss, _, _, _ = compute_rsp_loss(
        inside_features,
        torch.tensor([0, 1]),
        inside_features,
        reliability,
        statistics,
        ramp=1.0,
        settings=settings,
    )
    assert zero_loss.item() == pytest.approx(0.0)

    outside_features = statistics.prototypes[[1, 0]].clone().requires_grad_(True)
    positive_loss, _, _, _ = compute_rsp_loss(
        outside_features,
        torch.tensor([0, 1]),
        outside_features,
        reliability,
        statistics,
        ramp=1.0,
        settings=settings,
    )
    assert positive_loss.item() > 0.0


def test_rcca_rsp_loss_interface_excludes_target_labels():
    """RCCA+RSP 候选损失训练损失接口不得接收目标域真实气体标签。"""

    parameters = inspect.signature(compute_rcca_rsp_loss).parameters
    assert "target_labels" not in parameters


def test_rcca_rsp_settings_reject_invalid_reliability_weights():
    """可配置权重和阈值不得接受会破坏数值边界的取值。"""

    with pytest.raises(ValueError, match="不能为负数"):
        RCCARSPSettings.from_config({"drift_boost_kappa": -0.1})
    with pytest.raises(ValueError, match="reliability_minimum"):
        RCCARSPSettings.from_config({"reliability_minimum": 1.1})


def test_rcca_rsp_loss_is_finite_and_domain_path_skips_class_head():
    """完整损失应可反传，且RCCA/RSP不得额外更新气体分类头。"""

    torch.manual_seed(7)
    model = CNNSEDANNRCCARSP(num_classes=3)
    reference = create_reference_model(model)
    initialize_reference_model(model, reference)
    settings = RCCARSPSettings(reliable_min_count=1, effective_count_scale=1.0)
    statistics = _statistics()
    source_x = torch.randn(6, 8, 8)
    target_x = torch.randn(6, 8, 8)
    source_labels = torch.tensor([0, 1, 2, 0, 1, 2])

    total_loss, values = compute_rcca_rsp_loss(
        model,
        reference,
        source_x,
        source_labels,
        target_x,
        statistics,
        progress=0.5,
        settings=settings,
    )
    class_parameters = tuple(model.class_classifier.parameters())
    total_gradients = torch.autograd.grad(
        total_loss,
        class_parameters,
        retain_graph=True,
    )
    class_gradients = torch.autograd.grad(values["class_loss"], class_parameters)

    assert torch.isfinite(total_loss)
    assert all(torch.allclose(total, classification) for total, classification in zip(
        total_gradients,
        class_gradients,
    ))
