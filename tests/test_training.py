"""训练损失接口和配置解析测试。"""

import inspect


import torch

from training.train_cdan import compute_cdan_loss
from training.train_cnn_se_dann import compute_cnn_se_dann_objective
from training.train_dann import compute_dann_loss
from utils.common import learning_rate_factor, parse_domain


def test_dann_loss_does_not_accept_target_class_labels():
    """DANN 损失接口不得接收目标域气体类别标签。"""

    parameters = inspect.signature(compute_dann_loss).parameters
    assert "target_labels" not in parameters

    source_logits = torch.randn(4, 3, requires_grad=True)
    source_labels = torch.tensor([0, 1, 2, 0])
    source_domain = torch.randn(4, 2, requires_grad=True)
    target_domain = torch.randn(5, 2, requires_grad=True)
    total, class_loss, domain_loss = compute_dann_loss(
        source_logits,
        source_labels,
        source_domain,
        target_domain,
    )
    assert torch.allclose(total, class_loss + domain_loss)
    total.backward()
    assert source_logits.grad is not None
    assert target_domain.grad is not None


def test_cdan_loss_does_not_accept_target_class_labels():
    """CDAN 损失接口不得接收目标域气体类别标签。"""

    parameters = inspect.signature(compute_cdan_loss).parameters
    assert "target_labels" not in parameters

    source_logits = torch.randn(4, 3, requires_grad=True)
    source_labels = torch.tensor([0, 1, 2, 0])
    source_domain = torch.randn(4, 2, requires_grad=True)
    target_domain = torch.randn(5, 2, requires_grad=True)
    total, class_loss, domain_loss = compute_cdan_loss(
        source_logits,
        source_labels,
        source_domain,
        target_domain,
    )
    assert torch.allclose(total, class_loss + domain_loss)
    total.backward()
    assert source_logits.grad is not None
    assert target_domain.grad is not None


def test_cnn_se_dann_objective_does_not_accept_target_class_labels():
    """独立 SE-DANN 损失接口不得接收目标域气体类别标签。"""

    parameters = inspect.signature(compute_cnn_se_dann_objective).parameters
    assert "target_labels" not in parameters

    source_logits = torch.randn(4, 3, requires_grad=True)
    source_labels = torch.tensor([0, 1, 2, 0])
    source_domain = torch.randn(4, 2, requires_grad=True)
    target_domain = torch.randn(5, 2, requires_grad=True)
    total, class_loss, domain_loss = compute_cnn_se_dann_objective(
        source_logits,
        source_labels,
        source_domain,
        target_domain,
    )
    assert torch.allclose(total, class_loss + domain_loss)
    total.backward()
    assert source_logits.grad is not None
    assert target_domain.grad is not None


def test_domain_argument_accepts_b_prefix():
    """命令行应同时接受 B1 和 1 两种写法。"""

    assert parse_domain("B1") == 1
    assert parse_domain("b2") == 2
    assert parse_domain("3") == 3


def test_learning_rate_decays_with_training_progress():
    """学习率倍率应从1开始，并随训练进度持续下降。"""

    start = learning_rate_factor(0.0)
    middle = learning_rate_factor(0.5)
    end = learning_rate_factor(1.0)
    assert start == 1.0
    assert start > middle > end > 0.0
