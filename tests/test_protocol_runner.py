"""一键协议入口的编排和绘图容错测试。"""

from __future__ import annotations

import sys

import pytest

import scripts.run_protocol as protocol_runner


ALL_MODELS = [
    "cnn",
    "dann",
    "cdan",
    "cnn_se",
    "cnn_se_dann",
    "cnn_se_dann_rcca_rsp",
    "cnn_se_cdan_rsp_rcca",
    "shared_dual_branch_dann_cdan",
    "independent_dual_encoder_dann_cdan",
    "sensor_gat_cdan",
    "light_dual_encoder_cdan_e_sam",
    "light_dual_encoder_ce_sam",
    "light_dual_encoder_v2_cdan_e_sam",
]


def _result(model_name: str, source_domains: list[int], target_domain: int) -> dict:
    """构造协议编排所需的最小训练结果。"""

    return {
        "dataset": "uci",
        "model": model_name,
        "source_domains": source_domains,
        "target_domain": target_domain,
        "target_metrics": {
            "accuracy": 0.5,
            "macro_precision": 0.5,
            "macro_recall": 0.5,
            "macro_f1": 0.5,
        },
    }


def test_all_thirteen_models_continue_when_one_plot_temporarily_fails(monkeypatch, tmp_path):
    """单组补图首次失败时，十三个实验标识必须继续并在结尾重试。"""

    calls = []
    for model_name in ALL_MODELS:
        def fake_runner(config, current_model=model_name):
            calls.append((current_model, list(config["source_domains"]), config["target_domain"]))
            return _result(current_model, config["source_domains"], config["target_domain"])

        monkeypatch.setattr(protocol_runner, {
            "cnn": "run_cnn",
            "dann": "run_dann",
            "cdan": "run_cdan",
            "cnn_se": "run_cnn_se",
            "cnn_se_dann": "run_cnn_se_dann",
            "cnn_se_dann_rcca_rsp": "run_cnn_se_dann_rcca_rsp",
            "cnn_se_cdan_rsp_rcca": "run_cnn_se_cdan_rsp_rcca",
            "shared_dual_branch_dann_cdan": "run_shared_dual_branch_dann_cdan",
            "independent_dual_encoder_dann_cdan": "run_independent_dual_encoder_dann_cdan",
            "sensor_gat_cdan": "run_sensor_gat_cdan",
            "light_dual_encoder_cdan_e_sam": "run_light_dual_encoder_cdan_e_sam",
            "light_dual_encoder_ce_sam": "run_light_dual_encoder_ce_sam",
            "light_dual_encoder_v2_cdan_e_sam": (
                "run_light_dual_encoder_v2_cdan_e_sam"
            ),
        }[model_name], fake_runner)

    monkeypatch.setattr(
        protocol_runner,
        "load_config",
        lambda path: {"dataset": "uci", "source_domains": [1], "target_domains": [2, 3]},
    )
    monkeypatch.setattr(protocol_runner, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(protocol_runner, "upsert_protocol_summary", lambda *args: None)
    monkeypatch.setattr(protocol_runner, "generate_protocol_figures", lambda *args, **kwargs: None)

    def directories(dataset, model_name, source_domains, target_domain):
        result_dir = tmp_path / "results" / dataset / model_name / f"B1_to_B{target_domain}"
        result_dir.mkdir(parents=True, exist_ok=True)
        return tmp_path / "checkpoints", result_dir, result_dir.name

    monkeypatch.setattr(protocol_runner, "experiment_directories", directories)
    figure_calls = {}

    def generate(result_dir, **kwargs):
        figure_calls[result_dir] = figure_calls.get(result_dir, 0) + 1
        if len(figure_calls) == 1 and figure_calls[result_dir] == 1:
            raise RuntimeError("模拟临时绘图故障")
        return {"pca": result_dir / "pca.png"}

    monkeypatch.setattr(protocol_runner, "generate_run_figures", generate)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_protocol", "--protocol", "uci_setting1", "--models", *ALL_MODELS],
    )
    protocol_runner.main()

    assert len(calls) == len(ALL_MODELS) * 2
    assert set(model for model, _, _ in calls) == set(ALL_MODELS)
    assert max(figure_calls.values()) == 2


@pytest.mark.parametrize("model_name", ["cnn", "sensor_gat_cdan"])
@pytest.mark.parametrize(
    "protocol,config,expected_sources",
    [
        ("uci_setting1", {"dataset": "uci", "source_domains": [1], "target_domains": [4]}, [1]),
        ("uci_setting2", {"dataset": "uci", "source_domains": [1], "target_domains": [4]}, [1, 2, 3]),
        ("twin_setting3", {"dataset": "twin", "source_domains": [1], "target_domains": [4]}, [1]),
    ],
)
def test_three_protocols_construct_expected_sources(
    monkeypatch, tmp_path, protocol, config, expected_sources, model_name
):
    """三套协议应通过同一入口构造正确的源域组合。"""

    observed = []

    def fake_runner(run_config):
        observed.append(list(run_config["source_domains"]))
        return _result(model_name, run_config["source_domains"], run_config["target_domain"])

    monkeypatch.setattr(protocol_runner, f"run_{model_name}", fake_runner)
    monkeypatch.setattr(protocol_runner, "load_config", lambda path: dict(config))
    monkeypatch.setattr(protocol_runner, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(protocol_runner, "upsert_protocol_summary", lambda *args: None)
    monkeypatch.setattr(protocol_runner, "generate_protocol_figures", lambda *args, **kwargs: None)
    monkeypatch.setattr(protocol_runner, "generate_run_figures", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        protocol_runner,
        "experiment_directories",
        lambda *args: (tmp_path / "checkpoints", tmp_path / "results", "run"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_protocol", "--protocol", protocol, "--models", model_name],
    )
    protocol_runner.main()
    assert observed == [expected_sources]
