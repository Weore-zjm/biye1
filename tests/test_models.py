"""CNN、DANN 和梯度反转层测试。"""

import pytest
import torch

from models.cnn import CNN1D
from models.cnn_cdan import CNNCDAN
from models.cnn_dann import CNNDANN, GradientReversal, grl_schedule
from models.cnn_se import CNNSE, SELayer
from models.cnn_se_dann import CNNSEDANN
from models.cnn_se_dann_rcca_rsp import CNNSEDANNRCCARSP
from utils.common import build_model


def test_cnn_supports_uci_and_twin_inputs():
    """相同 CNN 应同时支持16传感器和8传感器输入。"""

    model = CNN1D(num_classes=6).eval()
    with torch.no_grad():
        assert model(torch.randn(4, 16, 8)).shape == (4, 6)
        assert model(torch.randn(4, 8, 8)).shape == (4, 6)


def test_dann_output_shapes():
    """DANN 应输出分类结果、两类域结果和128维特征。"""

    model = CNNDANN(num_classes=4).eval()
    with torch.no_grad():
        class_logits, domain_logits, features = model(
            torch.randn(5, 8, 8),
            return_features=True,
        )
    assert class_logits.shape == (5, 4)
    assert domain_logits.shape == (5, 2)
    assert features.shape == (5, 128)


def test_cdan_output_and_condition_shapes():
    """CDAN 应使用类别概率和128维特征构造条件域判别输入。"""

    model = CNNCDAN(num_classes=4).eval()
    with torch.no_grad():
        class_logits, domain_logits, features = model(
            torch.randn(5, 8, 8),
            return_features=True,
        )
        conditioned = model.conditional_features(features, class_logits)
    assert class_logits.shape == (5, 4)
    assert domain_logits.shape == (5, 2)
    assert features.shape == (5, 128)
    assert conditioned.shape == (5, 4 * 128)


def test_cdan_condition_stops_class_probability_gradient():
    """基础 CDAN 的域损失不应通过类别概率反传到分类头。"""

    model = CNNCDAN(num_classes=3)
    features = torch.randn(2, 128, requires_grad=True)
    class_logits = torch.randn(2, 3, requires_grad=True)
    model.conditional_features(features, class_logits).sum().backward()
    assert features.grad is not None
    assert class_logits.grad is None


@pytest.mark.parametrize("channels", [32, 64, 128])
def test_se_layer_shape_weights_and_reduction(channels):
    """SELayer 应保持形状、输出0到1的权重，并使用缩减率8。"""

    layer = SELayer(channels, reduction=8).eval()
    x = torch.randn(4, channels, 8)
    with torch.no_grad():
        weights = layer.channel_weights(x)
        output = layer(x)
    assert output.shape == x.shape
    assert weights.shape == (4, channels, 1)
    assert torch.all((weights >= 0.0) & (weights <= 1.0))
    assert layer.excitation[0].out_features == channels // 8


def test_cnn_se_supports_uci_and_twin_inputs():
    """CNN+SELayer 应同时支持 UCI 和 Twin 输入。"""

    model = CNNSE(num_classes=6, se_reduction=8).eval()
    with torch.no_grad():
        assert model(torch.randn(4, 16, 8)).shape == (4, 6)
        assert model(torch.randn(4, 8, 8)).shape == (4, 6)


def test_cnn_se_dann_output_shapes():
    """CNN+SELayer+DANN 应输出分类、域判别结果和128维特征。"""

    model = CNNSEDANN(num_classes=4, se_reduction=8).eval()
    with torch.no_grad():
        class_logits, domain_logits, features = model(
            torch.randn(5, 8, 8),
            return_features=True,
        )
    assert class_logits.shape == (5, 4)
    assert domain_logits.shape == (5, 2)
    assert features.shape == (5, 128)


@pytest.mark.parametrize(
    "model_type",
    ["cnn_se", "cnn_se_dann", "cnn_se_dann_rcca_rsp"],
)
def test_build_model_supports_se_variants(model_type):
    """统一加载入口应能够重建全部 SE 模型。"""

    model = build_model(model_type, num_classes=4, dropout=0.3, se_reduction=8)
    assert model.backbone.se_reduction == 8


@pytest.mark.parametrize("sensor_count,class_count", [(16, 6), (8, 4)])
def test_cnn_se_dann_rcca_rsp_output_and_condition_shapes(sensor_count, class_count):
    """RCCA+RSP 候选损失模型应兼容两套数据，并构造128乘类别数的域表示。"""

    model = CNNSEDANNRCCARSP(num_classes=class_count, se_reduction=8).eval()
    x = torch.randn(5, sensor_count, 8)
    with torch.no_grad():
        class_logits, domain_logits, features = model(x, return_features=True)
        normalized = model.normalize_features(features)
        probabilities = torch.softmax(class_logits, dim=1)
        global_features, local_features = model.domain_features(normalized, probabilities)
    assert class_logits.shape == (5, class_count)
    assert domain_logits.shape == (5, 2)
    assert features.shape == (5, 128)
    assert global_features.shape == (5, 128 * class_count)
    assert local_features.shape == (5, 128 * class_count)


def test_rcca_rsp_domain_probabilities_stop_gradient():
    """RCCA 域表示不得通过参考类别概率更新分类分支。"""

    model = CNNSEDANNRCCARSP(num_classes=3)
    features = torch.randn(4, 128, requires_grad=True)
    probability_logits = torch.randn(4, 3, requires_grad=True)
    probabilities = torch.softmax(probability_logits, dim=1)
    _, local_features = model.domain_features(features, probabilities)
    local_features.sum().backward()
    assert features.grad is not None
    assert probability_logits.grad is None


def test_grl_forward_and_backward():
    """GRL 前向保持不变，反向梯度乘以负系数。"""

    x = torch.tensor([1.0, -2.0], requires_grad=True)
    output = GradientReversal(0.25)(x)
    assert torch.equal(output, x)
    output.sum().backward()
    assert torch.allclose(x.grad, torch.tensor([-0.25, -0.25]))
    assert grl_schedule(0.0) == pytest.approx(0.0)
    assert grl_schedule(1.0) == pytest.approx(0.999909, rel=1e-5)
