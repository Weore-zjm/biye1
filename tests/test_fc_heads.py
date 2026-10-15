"""统一 FC 结构、源域分类 BN 及新权重工具链回归测试。"""

from copy import deepcopy
import importlib
import sys

import numpy as np
import pytest
import torch
from torch import nn

from models.cnn import use_source_batch_norm
from models.cnn_cdan import CNNCDAN
from models.cnn_se_dann_rcca_rsp import CNNSEDANNRCCARSP
from training.train_cnn_se_dann_rcca_rsp import (
    RCCARSPSettings,
    build_source_reference_statistics,
    compute_rcca_rsp_loss,
    create_reference_model,
    sync_batch_norm_buffers,
)
from torch.utils.data import DataLoader, TensorDataset
from utils.common import CACHE_PATHS, build_model, load_config, load_json, load_saved_run


TRAINING_ENTRIES = [
    ("cnn", "training.train_cnn", "run_cnn"),
    ("dann", "training.train_dann", "run_dann"),
    ("cdan", "training.train_cdan", "run_cdan"),
    ("cnn_se", "training.train_cnn_se", "run_cnn_se"),
    ("cnn_se_dann", "training.train_cnn_se_dann", "run_cnn_se_dann"),
    ("cnn_se_dann_rcca_rsp", "training.train_cnn_se_dann_rcca_rsp", "run_cnn_se_dann_rcca_rsp"),
    (
        "cnn_se_cdan_rsp_rcca",
        "training.train_cnn_se_cdan_rsp_rcca",
        "run_cnn_se_cdan_rsp_rcca",
    ),
    (
        "shared_dual_branch_dann_cdan",
        "training.train_shared_dual_branch_dann_cdan",
        "run_shared_dual_branch_dann_cdan",
    ),
    (
        "independent_dual_encoder_dann_cdan",
        "training.train_independent_dual_encoder_dann_cdan",
        "run_independent_dual_encoder_dann_cdan",
    ),
]


@pytest.fixture(autouse=True)
def _single_thread():
    """小张量使用单线程，退出时恢复原设置。"""

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("model_name", [entry[0] for entry in TRAINING_ENTRIES])
@pytest.mark.parametrize("sensors,classes", [(16, 6), (8, 4)])
def test_fc_head_structure_and_single_sample_evaluation(model_name, sensors, classes):
    """九个模型使用统一分类层次，评估单样本与整批得到相同分类结果。"""

    model = build_model(model_name, num_classes=classes, dropout=0.3).eval()
    head = model.classifier if hasattr(model, "classifier") else model.class_classifier
    assert [type(module) for module in head] == [
        nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Dropout, nn.Linear,
    ]
    assert [(module.in_features, module.out_features) for module in head
            if isinstance(module, nn.Linear)] == [(128, 64), (64, classes)]
    if hasattr(model, "domain_classifier"):
        domain_head = model.domain_classifier
        if model_name in {"cdan", "cnn_se_dann_rcca_rsp", "cnn_se_cdan_rsp_rcca"}:
            assert [type(module) for module in domain_head] == [
                nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Dropout,
                nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Dropout,
                nn.Linear, nn.ReLU, nn.Dropout, nn.Linear,
            ]
            assert domain_head[0].in_features == classes * 128
            assert [module.out_features for module in domain_head
                    if isinstance(module, nn.Linear)] == [128, 64, 32, 2]
            assert [module.num_features for module in domain_head
                    if isinstance(module, nn.BatchNorm1d)] == [128, 64]
        else:
            assert [type(module) for module in domain_head] == [
                nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Dropout,
                nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Dropout, nn.Linear,
            ]
            assert [(module.in_features, module.out_features) for module in domain_head
                    if isinstance(module, nn.Linear)] == [(128, 64), (64, 32), (32, 2)]
            assert [module.num_features for module in domain_head
                    if isinstance(module, nn.BatchNorm1d)] == [64, 32]
        assert domain_head[-1].out_features == 2
    x = torch.randn(4, sensors, 8)
    with torch.no_grad():
        full = model(x, return_features=True)
        single = model(x[:1], return_features=True)
    assert full[0].shape == (4, classes)
    assert full[-1].shape == (4, 128)
    assert torch.allclose(full[0][:1], single[0], atol=1e-6)
    assert torch.allclose(full[-1][:1], single[-1], atol=1e-6)


def _assert_source_classifier_statistics(model, expected):
    """分类头统计只能来自一次源域前向，两层域头 BN 也只更新一次。"""

    actual_bn = model.class_classifier[1]
    expected_bn = expected.class_classifier[1]
    assert actual_bn.training is True
    assert actual_bn.num_batches_tracked.item() == 1
    assert torch.equal(actual_bn.running_mean, expected_bn.running_mean)
    assert torch.equal(actual_bn.running_var, expected_bn.running_var)
    for module in model.domain_classifier:
        if isinstance(module, nn.BatchNorm1d):
            assert module.num_batches_tracked.item() == 1


def test_cdan_target_classifier_cannot_update_bn():
    """真实 CDAN 双域接口不让极端目标样本更新分类头，且支持单目标样本。"""

    model = CNNCDAN(num_classes=3, dropout=0.0).train()
    expected = deepcopy(model)
    source = torch.randn(6, 16, 8)
    target = torch.randn(1, 16, 8) + 15000.0
    with torch.no_grad():
        expected.class_classifier(expected.extract_features(source))
    model.forward_domains(source, target)
    _assert_source_classifier_statistics(model, expected)


def test_rcca_rsp_classifier_bn_and_ema_sync():
    """RCCA+RSP 候选损失目标分类不更新 BN，EMA 同步包含新增分类头和第二层域头 BN。"""

    model = CNNSEDANNRCCARSP(num_classes=3, dropout=0.0).train()
    expected = deepcopy(model)
    reference = create_reference_model(model)
    source = torch.randn(6, 8, 8)
    labels = torch.tensor([0, 1, 2, 0, 1, 2])
    target = torch.randn(1, 8, 8) + 10.0
    loader = DataLoader(TensorDataset(source, labels), batch_size=6)
    settings = RCCARSPSettings()
    statistics = build_source_reference_statistics(reference, loader, torch.device("cpu"), settings)
    with torch.no_grad():
        expected.class_classifier(expected.extract_features(source))
    model.set_grl_coefficient(0.4)
    loss, _ = compute_rcca_rsp_loss(
        model, reference, source, labels, target, statistics, 0.5, settings,
    )
    loss.backward()
    assert torch.isfinite(loss)
    _assert_source_classifier_statistics(model, expected)
    sync_batch_norm_buffers(model, reference)
    for index in (1,):
        assert torch.equal(model.class_classifier[index].running_mean,
                           reference.class_classifier[index].running_mean)
    for index in (1, 5):
        assert torch.equal(model.domain_classifier[index].running_var,
                           reference.domain_classifier[index].running_var)
    assert all(parameter.grad is None for parameter in reference.parameters())
    assert not reference.training


def test_target_classifier_preserves_gradient_and_restores_bn_mode():
    """复用源域分类统计不冻结参数或输入梯度，异常后恢复模式和 Dropout。"""

    model = CNNCDAN(num_classes=3, dropout=0.0).train()
    model.class_classifier(torch.randn(6, 128))
    head = model.class_classifier
    before = {name: value.clone() for name, value in head.named_buffers()}
    target = torch.randn(2, 128, requires_grad=True)
    with use_source_batch_norm(head):
        assert not head[1].training
        assert head[3].training
        head(target).square().sum().backward()
    assert target.grad is not None and target.grad.abs().sum() > 0
    assert head[0].weight.grad is not None and head[0].weight.grad.abs().sum() > 0
    assert all(torch.equal(value, dict(head.named_buffers())[name])
               for name, value in before.items())
    with pytest.raises(RuntimeError, match="分类头测试异常"):
        with use_source_batch_norm(head):
            raise RuntimeError("分类头测试异常")
    assert head[1].training and head[3].training


@pytest.mark.real_data
@pytest.mark.parametrize("model_name,module_name,runner", TRAINING_ENTRIES)
def test_real_uci_training_and_saved_tools(model_name, module_name, runner, monkeypatch, tmp_path):
    """真实 UCI 一轮训练及评估、预测、特征导出全部写入测试目录，不更新正式汇总。"""

    # 仓库不一定附带本地数据，新克隆项目缺缓存时跳过真实数据集成测试。
    if not CACHE_PATHS["uci"].exists():
        pytest.skip("请先运行 datasets/prepare_data.py --dataset uci 生成缓存")

    module = importlib.import_module(module_name)
    checkpoint_dir = tmp_path / "checkpoints"
    result_dir = tmp_path / "results"

    def directories(*args):
        """仅创建本测试拥有的输出目录。"""

        checkpoint_dir.mkdir()
        result_dir.mkdir()
        return checkpoint_dir, result_dir, "B1_to_B2"

    monkeypatch.setattr(module, "experiment_directories", directories)
    monkeypatch.setenv("GRADUATION_SKIP_AUTO_FIGURES", "1")
    config = load_config("configs/uci_setting1.yaml")
    config.update(source_domains=[1], target_domain=2, epochs=1, device="cpu", patience=0)
    if model_name in {"shared_dual_branch_dann_cdan", "independent_dual_encoder_dann_cdan"}:
        # 使用非默认缩减率，确认训练配置能由公共加载器完整重建。
        config["se_reduction"] = 4
    result = getattr(module, runner)(config)
    assert result["best_epoch"] == 1
    history = load_json(result_dir / "history.json")
    assert len(history) == 1 and np.isfinite(history[0]["train_loss"])
    _, _, restored, _, _ = load_saved_run(checkpoint_dir, "cpu")
    assert not restored.training
    if model_name == "shared_dual_branch_dann_cdan":
        assert restored.shared_se.excitation[0].out_features == 16
    if model_name == "independent_dual_encoder_dann_cdan":
        assert restored.cnn_encoder.blocks[0].se.excitation[0].out_features == 8
    checkpoint = torch.load(checkpoint_dir / "best.pt", map_location="cpu")
    assert set(restored.state_dict()) == set(checkpoint["model_state"])

    for script_name, arguments in [
        ("evaluate", []),
        ("predict", ["--domains", "B2"]),
        ("export_features", ["--domains", "B1", "B2"]),
    ]:
        entry = importlib.import_module(f"scripts.{script_name}")
        monkeypatch.setattr(sys, "argv", [
            script_name, "--checkpoint-dir", str(checkpoint_dir), "--device", "cpu", *arguments,
        ])
        entry.main()
    assert load_json(result_dir / "reevaluation.json")["accuracy"] == pytest.approx(
        result["target_metrics"]["accuracy"]
    )
    assert (result_dir / "predictions_export.csv").exists()
    with np.load(result_dir / "exported_features.npz") as exported:
        assert exported["features"].shape == (1689, 128)

    # 缩小绘图样本量验证自动补图的模型接口，仍同时生成 PCA 和 t-SNE。
    from scripts.generate_figures import generate_run_figures

    generated = generate_run_figures(result_dir, max_samples=36, device_name="cpu")
    assert all(path.exists() for path in generated.values())
    assert (result_dir / "pca.png").exists() and (result_dir / "tsne.png").exists()
    assert (result_dir / "confusion_matrix_normalized.png").exists()
    if model_name.startswith("cnn_se") or model_name in {
        "shared_dual_branch_dann_cdan", "independent_dual_encoder_dann_cdan",
    }:
        assert (result_dir / "se_channel_weights.png").exists()
    if model_name == "shared_dual_branch_dann_cdan":
        assert (result_dir / "dual_domain_diagnostics.png").exists()
        with np.load(result_dir / "se_channel_weights.npz") as se_data:
            assert se_data["selayer_1"].shape[1] == 64
    if model_name == "independent_dual_encoder_dann_cdan":
        assert (result_dir / "dual_domain_diagnostics.png").exists()
        with np.load(result_dir / "se_channel_weights.npz") as se_data:
            assert [se_data[f"selayer_{index}"].shape[1] for index in (1, 2)] == [32, 64]
