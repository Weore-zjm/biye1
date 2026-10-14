"""协议汇总 CSV 定点更新测试。"""

import pandas as pd

from utils.common import upsert_protocol_summary


def _result(model: str, accuracy: float) -> dict:
    """构造一条最小训练结果，避免启动真实训练。"""

    return {
        "dataset": "uci",
        "model": model,
        "source_domains": [1],
        "target_domain": 2,
        "target_metrics": {
            "accuracy": accuracy,
            "macro_precision": accuracy - 0.01,
            "macro_recall": accuracy - 0.02,
            "macro_f1": accuracy - 0.03,
        },
    }


def test_summary_updates_only_matching_model_row(tmp_path):
    """改 seed 重跑 CNN 时只更新 CNN 行，DANN 行保持不变。"""

    summary_path = tmp_path / "uci_setting1.csv"
    base_config = {"protocol": "uci_setting1", "seed": 42}
    upsert_protocol_summary(base_config, _result("cnn", 0.60), summary_path)
    upsert_protocol_summary(base_config, _result("dann", 0.70), summary_path)
    before = pd.read_csv(summary_path, encoding="utf-8-sig")
    dann_before = before.loc[before["model"] == "dann"].iloc[0].copy()

    upsert_protocol_summary(
        {"protocol": "uci_setting1", "seed": 99},
        _result("cnn", 0.80),
        summary_path,
    )
    after = pd.read_csv(summary_path, encoding="utf-8-sig")

    assert len(after) == 2
    cnn_after = after.loc[after["model"] == "cnn"].iloc[0]
    dann_after = after.loc[after["model"] == "dann"].iloc[0]
    assert cnn_after["seed"] == 99
    assert cnn_after["accuracy"] == 0.80
    pd.testing.assert_series_equal(dann_before, dann_after, check_names=False)

    upsert_protocol_summary(
        {"protocol": "uci_setting1", "seed": 42},
        _result("cnn_se_dann_rcca_rsp", 0.75),
        summary_path,
    )
    with_rcca_rsp = pd.read_csv(summary_path, encoding="utf-8-sig")
    assert len(with_rcca_rsp) == 3
    assert set(with_rcca_rsp["model"]) == {"cnn", "dann", "cnn_se_dann_rcca_rsp"}
