"""七项训练修复的集成与边界回归测试。"""

from copy import deepcopy
import importlib
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.cnn_cdan import CNNCDAN
from models.cnn_dann import CNNDANN
from models.cnn_se_dann import CNNSEDANN
from models.cnn_se_dann_rcca_rsp import CNNSEDANNRCCARSP
from training.train_cnn_se_dann_rcca_rsp import (
    RCCARSPSettings,
    RCCARSPTrainingState,
    _checkpoint_reference_payload,
    build_source_reference_statistics,
    create_reference_model,
)
from utils.common import PreparedData, build_model, load_json, upsert_protocol_summary


TRAINING_ENTRIES = [
    ("training.train_cnn", "run_cnn", "cnn"),
    ("training.train_dann", "run_dann", "dann"),
    ("training.train_cdan", "run_cdan", "cdan"),
    ("training.train_cnn_se", "run_cnn_se", "cnn_se"),
    ("training.train_cnn_se_dann", "run_cnn_se_dann", "cnn_se_dann"),
    ("training.train_cnn_se_dann_rcca_rsp", "run_cnn_se_dann_rcca_rsp", "cnn_se_dann_rcca_rsp"),
    (
        "training.train_cnn_se_cdan_rsp_rcca",
        "run_cnn_se_cdan_rsp_rcca",
        "cnn_se_cdan_rsp_rcca",
    ),
]


@pytest.fixture(autouse=True)
def _small_cpu_workload():
    """小张量测试使用单线程，结束后恢复进程原来的线程设置。"""

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous_threads)


@pytest.mark.parametrize("model_class", [CNNDANN, CNNCDAN, CNNSEDANN])
@pytest.mark.parametrize("sensor_count", [8, 16])
def test_domain_forward_uses_one_mixed_head(model_class, sensor_count):
    """不等量两域只更新一次域头 BN，且保持模型权重键名不变。"""

    model = model_class(num_classes=3, dropout=0.0).train()
    original_keys = set(model.state_dict())
    seen_batches = []
    handle = model.domain_classifier.register_forward_pre_hook(
        lambda module, inputs: seen_batches.append(len(inputs[0]))
    )
    try:
        source_class, source_domain, target_domain = model.forward_domains(
            torch.randn(5, sensor_count, 8), torch.randn(3, sensor_count, 8)
        )
    finally:
        handle.remove()
    assert seen_batches == [8]
    assert model.domain_classifier[1].num_batches_tracked.item() == 1
    assert source_class.shape == (5, 3)
    assert source_domain.shape == (5, 2)
    assert target_domain.shape == (3, 2)
    assert set(model.state_dict()) == original_keys
    restored = model_class(num_classes=3, dropout=0.0)
    restored.load_state_dict(model.state_dict(), strict=True)


@pytest.mark.parametrize("model_class", [CNNDANN, CNNCDAN, CNNSEDANN])
def test_mixed_domain_gradient_direction_and_class_head_isolation(model_class, monkeypatch):
    """混合域头保留 GRL 反号和缩放，不经条件概率更新分类头。"""

    torch.manual_seed(7)
    reversed_model = model_class(num_classes=3, dropout=0.0).train()
    reversed_model.set_grl_coefficient(0.4)
    ordinary_model = deepcopy(reversed_model)
    ordinary_model.grl = nn.Identity()
    # 直接提供深度特征，以隔离域头梯度，不混入骨干 BN 的影响。
    monkeypatch.setattr(reversed_model, "extract_features", lambda x: x)
    monkeypatch.setattr(ordinary_model, "extract_features", lambda x: x)
    source = torch.randn(5, 128, requires_grad=True)
    target = torch.randn(3, 128, requires_grad=True)
    ordinary_source = source.detach().clone().requires_grad_(True)
    ordinary_target = target.detach().clone().requires_grad_(True)

    def domain_loss(model, source_features, target_features):
        """只构造域损失，源域分类结果不加入此次求导。"""

        _, source_logits, target_logits = model.forward_domains(source_features, target_features)
        logits = torch.cat([source_logits, target_logits], dim=0)
        labels = torch.tensor([0] * 5 + [1] * 3)
        return nn.functional.cross_entropy(logits, labels)

    domain_loss(reversed_model, source, target).backward()
    domain_loss(ordinary_model, ordinary_source, ordinary_target).backward()
    assert source.grad.abs().sum() > 0
    assert target.grad.abs().sum() > 0
    assert torch.allclose(source.grad, -0.4 * ordinary_source.grad, atol=1e-6)
    assert torch.allclose(target.grad, -0.4 * ordinary_target.grad, atol=1e-6)
    assert all(parameter.grad is None for parameter in reversed_model.class_classifier.parameters())
    assert torch.allclose(
        reversed_model.domain_classifier[0].weight.grad,
        ordinary_model.domain_classifier[0].weight.grad,
        atol=1e-6,
    )


@pytest.mark.parametrize("model_class", [CNNDANN, CNNSEDANN])
def test_mixed_head_preserves_mean_shift(model_class, monkeypatch):
    """纯均值偏移不会被两套独立的域头批统计完全抵消。"""

    torch.manual_seed(42)
    model = model_class(num_classes=3, dropout=0.0).train()
    monkeypatch.setattr(model, "extract_features", lambda x: x)
    source = torch.randn(32, 128)
    _, source_logits, target_logits = model.forward_domains(source, source + 10.0)
    assert (source_logits - target_logits).abs().max().item() > 1e-3


@pytest.mark.parametrize(
    "module_name,model_class",
    [
        ("training.train_dann", CNNDANN),
        ("training.train_cdan", CNNCDAN),
        ("training.train_cnn_se_dann", CNNSEDANN),
    ],
)
def test_training_loop_uses_mixed_domain_forward(module_name, model_class):
    """实际训练循环每步只调用一次域头，而不是只测试新增接口。"""

    module = importlib.import_module(module_name)
    model = model_class(num_classes=3, dropout=0.0)
    source_loader = DataLoader(
        TensorDataset(torch.randn(6, 8, 8), torch.tensor([0, 1, 2, 0, 1, 2])), batch_size=4
    )
    target_loader = DataLoader(
        TensorDataset(torch.randn(7, 8, 8), torch.full((7,), -999)), batch_size=4
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    stats = module.train_one_epoch(
        model, source_loader, target_loader, optimizer, torch.device("cpu"), 0, 2, 0.3
    )
    assert model.domain_classifier[1].num_batches_tracked.item() == 2
    assert np.isfinite(stats["loss"])


@pytest.mark.parametrize("module_name,runner_name,model_name", TRAINING_ENTRIES)
def test_overlap_is_rejected_before_loading_or_creating_outputs(
    module_name, runner_name, model_name, monkeypatch
):
    """七个入口均在读数据和写目录之前拒绝重叠域。"""

    module = importlib.import_module(module_name)

    def forbidden(*args, **kwargs):
        """重叠输入不得触及数据或实验输出。"""

        pytest.fail("重叠域检查发生得太晚")

    monkeypatch.setattr(module, "load_prepared", forbidden)
    monkeypatch.setattr(module, "experiment_directories", forbidden)
    with pytest.raises(ValueError, match="源域与目标域不能重叠"):
        getattr(module, runner_name)(
            {"dataset": "uci", "source_domains": [1, 2], "target_domain": 2}
        )


def _minimal_result(model_name, accuracy):
    """构造入口级 CSV 更新测试所需的最小结果。"""

    return {
        "dataset": "uci", "model": model_name, "source_domains": [1], "target_domain": 2,
        "target_metrics": {
            "accuracy": accuracy, "macro_precision": accuracy,
            "macro_recall": accuracy, "macro_f1": accuracy,
        },
    }


@pytest.mark.parametrize("module_name,runner_name,model_name", TRAINING_ENTRIES)
def test_single_entry_updates_only_its_csv_row(
    module_name, runner_name, model_name, monkeypatch, tmp_path
):
    """七个单次命令使用覆盖后的 seed 更新一行，保留其他模型行。"""

    module = importlib.import_module(module_name)
    summary = tmp_path / "summary.csv"
    base_config = {"protocol": "uci_setting1", "seed": 42}
    other_model = "dann" if model_name == "cnn" else "cnn"
    upsert_protocol_summary(base_config, _minimal_result(model_name, 0.6), summary)
    upsert_protocol_summary(base_config, _minimal_result(other_model, 0.7), summary)
    before = pd.read_csv(summary).loc[lambda frame: frame.model == other_model].iloc[0]
    calls = []

    def fake_run(config):
        """跳过真实训练，只核对单次命令的参数和写入行为。"""

        assert config["seed"] == 99
        return _minimal_result(model_name, 0.8)

    def write_summary(config, result):
        """将入口写入重定向到临时表，不触及正式结果。"""

        calls.append(result["model"])
        return upsert_protocol_summary(config, result, summary)

    monkeypatch.setattr(module, "load_config", lambda path: dict(base_config))
    monkeypatch.setattr(module, runner_name, fake_run)
    monkeypatch.setattr(module, "upsert_protocol_summary", write_summary)
    monkeypatch.setattr(sys, "argv", ["train", "--config", "unused", "--source", "B1",
                                       "--target", "B2", "--seed", "99"])
    module.main()
    after = pd.read_csv(summary)
    assert calls == [model_name]
    assert len(after) == 2
    updated = after.loc[after.model == model_name].iloc[0]
    assert updated.seed == 99
    assert updated.accuracy == pytest.approx(0.8)
    pd.testing.assert_series_equal(
        before, after.loc[after.model == other_model].iloc[0], check_names=False
    )


def test_reference_snapshot_matches_saved_ema_and_preserves_online_state():
    """快照几何统计来自保存的 EMA，且不改在线参数、参照和随机状态。"""

    torch.manual_seed(11)
    reference = create_reference_model(CNNSEDANNRCCARSP(num_classes=2, dropout=0.0))
    loader = DataLoader(
        TensorDataset(torch.randn(12, 8, 8), torch.tensor([0, 1] * 6)), batch_size=4
    )
    settings = RCCARSPSettings()
    device = torch.device("cpu")
    old_statistics = build_source_reference_statistics(reference, loader, device, settings)
    state = RCCARSPTrainingState(reference, True, old_statistics, global_step=23)
    with torch.no_grad():
        reference.backbone.projection[1].weight.add_(0.1)
    before = {name: value.clone() for name, value in reference.state_dict().items()}
    rng_before = torch.random.get_rng_state().clone()
    payload = _checkpoint_reference_payload(state, loader, device, settings)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert state.statistics is old_statistics
    assert reference.training is False
    assert all(torch.equal(value, reference.state_dict()[name]) for name, value in before.items())
    restored = CNNSEDANNRCCARSP(num_classes=2, dropout=0.0)
    restored.load_state_dict(payload["reference_model_state"])
    rebuilt = build_source_reference_statistics(restored, loader, device, settings)
    assert torch.allclose(rebuilt.prototypes, payload["source_prototypes"])
    assert torch.allclose(rebuilt.radii, payload["source_radii"])
    assert torch.equal(rebuilt.active_classes, payload["active_source_classes"])
    assert payload["reference_statistics_global_step"] == 23
    assert not torch.allclose(old_statistics.prototypes, payload["source_prototypes"])


def _isolated_scheme_run(monkeypatch, tmp_path):
    """使用小型合成数据和临时输出验证RCCA+RSP 候选损失完整的选择流程。"""

    module = importlib.import_module("training.train_cnn_se_dann_rcca_rsp")
    rng = np.random.default_rng(42)
    data = PreparedData(
        "uci", rng.normal(size=(36, 16, 8)).astype(np.float32),
        np.tile([0, 1], 18), np.asarray([1] * 24 + [2] * 12),
        np.asarray([f"sample_{index}" for index in range(36)]), ["A", "B"], {},
    )
    checkpoint_dir = tmp_path / "checkpoints"
    result_dir = tmp_path / "results"

    def directories(*args):
        """只创建该测试拥有的目录。"""

        checkpoint_dir.mkdir()
        result_dir.mkdir()
        return checkpoint_dir, result_dir, "B1_to_B2"

    monkeypatch.setattr(module, "load_prepared", lambda path: data)
    monkeypatch.setattr(module, "experiment_directories", directories)
    for name in ("plot_history", "plot_confusion", "plot_rcca_rsp_diagnostics"):
        monkeypatch.setattr(module, name, lambda *args, **kwargs: None)
    config = {
        "dataset": "uci", "source_domains": [1], "target_domain": 2,
        "seed": 42, "device": "cpu", "batch_size": 6, "num_workers": 0,
        "epochs": 10, "loss_warmup_ratio": 0.6, "patience": 2,
        "val_size": 0.25, "dropout": 0.0, "se_reduction": 6,
    }
    return module, config, checkpoint_dir, result_dir


@pytest.mark.parametrize("patience,expected_epochs", [(2, 9), (0, 10)])
def test_warmup_excluded_from_best_selection_and_early_stop(
    monkeypatch, tmp_path, patience, expected_epochs
):
    """更高的热身 F1 不能成为 best，早停也必须等到RCCA+RSP 候选损失启用。"""

    module, config, checkpoint_dir, result_dir = _isolated_scheme_run(monkeypatch, tmp_path)
    config["patience"] = patience
    validations = []

    def validate(model, loader, device):
        """前六轮热身性能更高，后续适应性能持平以触发早停。"""

        validations.append(len(validations) + 1)
        return {"loss": 0.5, "accuracy": 0.5,
                "macro_f1": 0.99 if len(validations) <= 6 else 0.5}

    monkeypatch.setattr(module, "validate_source", validate)
    result = module.run_cnn_se_dann_rcca_rsp(config)
    history = load_json(result_dir / "history.json")
    checkpoint = torch.load(checkpoint_dir / "best.pt", map_location="cpu")
    assert len(history) == expected_epochs
    assert all(not row["warmup_complete"] for row in history[:6])
    assert history[6]["warmup_complete"] is True
    assert result["best_epoch"] == 7
    assert result["best_source_val_macro_f1"] == pytest.approx(0.5)
    assert checkpoint["selection_phase"] == "rcca_rsp"
    assert checkpoint["reference_initialized"] is True
    assert checkpoint["reference_snapshot_from_best_student"] is False
    assert checkpoint["reference_statistics_global_step"] == checkpoint["global_step"]
    rebuilt_model = build_model("cnn_se_dann_rcca_rsp", 2, 0.0, se_reduction=6)
    rebuilt_model.load_state_dict(checkpoint["model_state"])


def test_mixed_warmup_epoch_is_eligible(monkeypatch, tmp_path):
    """一轮内跨越热身边界，只要执行了RCCA+RSP 候选损失更新就能够保存 best。"""

    module, config, checkpoint_dir, result_dir = _isolated_scheme_run(monkeypatch, tmp_path)
    config.update(epochs=1, loss_warmup_ratio=0.5, patience=1)
    result = module.run_cnn_se_dann_rcca_rsp(config)
    assert result["best_epoch"] == 1
    assert load_json(result_dir / "history.json")[0]["warmup_complete"] is True
    assert torch.load(checkpoint_dir / "best.pt", map_location="cpu")["reference_initialized"]
