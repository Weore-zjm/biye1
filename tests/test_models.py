"""CNN、DANN 和梯度反转层测试。"""

import pytest
import torch

from models.cnn import CNN1D
from models.cnn_cdan import CNNCDAN
from models.cnn_dann import CNNDANN, GradientReversal, grl_schedule


def test_cnn_supports_uci_and_twin_inputs():
    """相同 CNN 应同时支持16传感器和8传感器输入。"""

    model = CNN1D(num_classes=6).eval()
    with torch.no_grad():
        assert model(torch.randn(4, 16, 8)).shape == (4, 6)
        assert model(torch.randn(4, 8, 8)).shape == (4, 6)


def test_dann_output_shapes():
    """DANN 应输出分类结果、域结果和64维特征。"""

    model = CNNDANN(num_classes=4).eval()
    with torch.no_grad():
        class_logits, domain_logits, features = model(
            torch.randn(5, 8, 8),
            return_features=True,
        )
    assert class_logits.shape == (5, 4)
    assert domain_logits.shape == (5, 1)
    assert features.shape == (5, 64)


def test_cdan_output_and_condition_shapes():
    """CDAN 应使用类别概率和64维特征构造条件域判别输入。"""

    model = CNNCDAN(num_classes=4).eval()
    with torch.no_grad():
        class_logits, domain_logits, features = model(
            torch.randn(5, 8, 8),
            return_features=True,
        )
        conditioned = model.conditional_features(features, class_logits)
    assert class_logits.shape == (5, 4)
    assert domain_logits.shape == (5, 1)
    assert features.shape == (5, 64)
    assert conditioned.shape == (5, 4 * 64)


def test_cdan_condition_stops_class_probability_gradient():
    """基础 CDAN 的域损失不应通过类别概率反传到分类头。"""

    model = CNNCDAN(num_classes=3)
    features = torch.randn(2, 64, requires_grad=True)
    class_logits = torch.randn(2, 3, requires_grad=True)
    model.conditional_features(features, class_logits).sum().backward()
    assert features.grad is not None
    assert class_logits.grad is None


def test_grl_forward_and_backward():
    """GRL 前向保持不变，反向梯度乘以负系数。"""

    x = torch.tensor([1.0, -2.0], requires_grad=True)
    output = GradientReversal(0.25)(x)
    assert torch.equal(output, x)
    output.sum().backward()
    assert torch.allclose(x.grad, torch.tensor([-0.25, -0.25]))
    assert grl_schedule(0.0) == pytest.approx(0.0)
    assert grl_schedule(1.0) == pytest.approx(0.999909, rel=1e-5)
