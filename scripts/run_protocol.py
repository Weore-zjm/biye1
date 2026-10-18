"""一键运行一套完整实验协议。"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.train_cnn import run_cnn
from training.train_cdan import run_cdan
from training.train_dann import run_dann
from training.train_cnn_se import run_cnn_se
from training.train_cnn_se_dann import run_cnn_se_dann
from training.train_cnn_se_dann_rcca_rsp import run_cnn_se_dann_rcca_rsp
from training.train_cnn_se_cdan_rsp_rcca import run_cnn_se_cdan_rsp_rcca
from training.train_shared_dual_branch_dann_cdan import run_shared_dual_branch_dann_cdan
from training.train_independent_dual_encoder_dann_cdan import run_independent_dual_encoder_dann_cdan
from training.train_sensor_gat_cdan import run_sensor_gat_cdan
from training.train_light_dual_encoder_cdan_e_sam import (
    run_light_dual_encoder_cdan_e_sam,
    run_light_dual_encoder_ce_sam,
)
from training.train_light_dual_encoder_v2_cdan_e_sam import (
    run_light_dual_encoder_v2_cdan_e_sam,
)
from scripts.generate_figures import generate_protocol_figures, generate_run_figures
from utils.common import experiment_directories, load_config, upsert_protocol_summary


PROTOCOL_FILES = {
    "uci_setting1": PROJECT_ROOT / "configs" / "uci_setting1.yaml",
    "uci_setting2": PROJECT_ROOT / "configs" / "uci_setting2.yaml",
    "twin_setting3": PROJECT_ROOT / "configs" / "twin_setting3.yaml",
}


def main() -> None:
    """依次运行协议中的全部源域—目标域组合并生成汇总表。"""

    parser = argparse.ArgumentParser(description="一键运行完整电子鼻漂移实验协议。")
    parser.add_argument("--protocol", choices=sorted(PROTOCOL_FILES), required=True)
    parser.add_argument(
        "--models",
        choices=[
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
        ],
        nargs="+",
        default=["cnn", "dann"],
        help="默认运行 CNN 和 DANN；也可指定 CDAN、SE 模型或 RCCA+RSP 候选损失模型",
    )
    parser.add_argument("--epochs", type=int, help="临时覆盖配置中的训练轮数")
    parser.add_argument("--seed", type=int, help="临时覆盖随机种子")
    parser.add_argument("--device", help="auto、cpu 或 cuda")
    parser.add_argument(
        "--figure-max-samples",
        type=int,
        default=3000,
        help="PCA、t-SNE 和 SE 热力图最多使用的分层抽样样本数",
    )
    parser.add_argument(
        "--skip-tsne",
        action="store_true",
        help="调试时临时跳过耗时较长的 t-SNE；正式实验默认不跳过",
    )
    args = parser.parse_args()

    protocol_config = load_config(PROTOCOL_FILES[args.protocol])
    target_domains = [int(value) for value in protocol_config["target_domains"]]
    summary_dir = PROJECT_ROOT / "results" / "protocol_summaries"
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_path = summary_dir / f"{args.protocol}.csv"
    figure_failures: dict[Path, str] = {}
    protocol_figure_error = ""
    runners = {
        "cnn": run_cnn,
        "dann": run_dann,
        "cdan": run_cdan,
        "cnn_se": run_cnn_se,
        "cnn_se_dann": run_cnn_se_dann,
        "cnn_se_dann_rcca_rsp": run_cnn_se_dann_rcca_rsp,
        "cnn_se_cdan_rsp_rcca": run_cnn_se_cdan_rsp_rcca,
        "shared_dual_branch_dann_cdan": run_shared_dual_branch_dann_cdan,
        "independent_dual_encoder_dann_cdan": run_independent_dual_encoder_dann_cdan,
        "sensor_gat_cdan": run_sensor_gat_cdan,
        "light_dual_encoder_cdan_e_sam": run_light_dual_encoder_cdan_e_sam,
        "light_dual_encoder_ce_sam": run_light_dual_encoder_ce_sam,
        "light_dual_encoder_v2_cdan_e_sam": run_light_dual_encoder_v2_cdan_e_sam,
    }

    for model_name in args.models:
        for target_domain in target_domains:
            # 设置2采用前面所有批次作为源域，其余设置使用配置中的固定源域。
            if args.protocol == "uci_setting2":
                source_domains = list(range(1, target_domain))
            else:
                source_domains = [int(value) for value in protocol_config["source_domains"]]

            config = {
                **protocol_config,
                "source_domains": source_domains,
                "target_domain": target_domain,
            }
            if args.epochs is not None:
                config["epochs"] = args.epochs
            if args.seed is not None:
                config["seed"] = args.seed
            if args.device is not None:
                config["device"] = args.device

            print("=" * 70)
            print(
                f"协议 {args.protocol}：模型={model_name}，"
                f"源域={source_domains}，目标域=B{target_domain}"
            )
            # 批量协议由本脚本统一控制绘图参数，先关闭训练结束时的默认自动补图。
            previous_auto_setting = os.environ.get("GRADUATION_SKIP_AUTO_FIGURES")
            previous_defer_setting = os.environ.get("GRADUATION_DEFER_FIGURES")
            os.environ["GRADUATION_SKIP_AUTO_FIGURES"] = "1"
            os.environ["GRADUATION_DEFER_FIGURES"] = "1"
            try:
                result = runners[model_name](config)
            finally:
                if previous_auto_setting is None:
                    os.environ.pop("GRADUATION_SKIP_AUTO_FIGURES", None)
                else:
                    os.environ["GRADUATION_SKIP_AUTO_FIGURES"] = previous_auto_setting
                if previous_defer_setting is None:
                    os.environ.pop("GRADUATION_DEFER_FIGURES", None)
                else:
                    os.environ["GRADUATION_DEFER_FIGURES"] = previous_defer_setting
            # 每完成一组就定点更新，保留其他模型和其他目标域的已有结果。
            upsert_protocol_summary(config, result, summary_path)

            # 不修改任何训练入口；协议脚本在训练结束后统一补齐本次实验的论文图。
            _, result_dir, _ = experiment_directories(
                result["dataset"],
                model_name,
                source_domains,
                target_domain,
            )
            try:
                generated = generate_run_figures(
                    result_dir,
                    max_samples=args.figure_max_samples,
                    device_name=args.device or "auto",
                    include_tsne=not args.skip_tsne,
                )
                figure_failures.pop(result_dir, None)
                print(f"本组已生成 {len(generated)} 个图表或坐标文件：{result_dir}")
            except Exception as error:
                figure_failures[result_dir] = f"{type(error).__name__}: {error}"
                print(f"警告：本组补图失败，完整协议将继续训练并在结束时重试：{error}")

            # 每完成一个目标批次都重新绘制；缺失模型或批次保留为空，不进行插值。
            try:
                generate_protocol_figures(summary_path, protocol=args.protocol)
                protocol_figure_error = ""
            except Exception as error:
                protocol_figure_error = f"{type(error).__name__}: {error}"
                print(f"警告：协议对比图生成失败，将在全部训练结束后重试：{error}")

    # 单组补图异常不应浪费已经排队的训练；全部训练完成后统一重试一次。
    for result_dir in list(figure_failures):
        try:
            generate_run_figures(
                result_dir,
                max_samples=args.figure_max_samples,
                device_name=args.device or "auto",
                include_tsne=not args.skip_tsne,
            )
            figure_failures.pop(result_dir, None)
        except Exception as error:
            figure_failures[result_dir] = f"{type(error).__name__}: {error}"
    if protocol_figure_error:
        try:
            generate_protocol_figures(summary_path, protocol=args.protocol)
            protocol_figure_error = ""
        except Exception as error:
            protocol_figure_error = f"{type(error).__name__}: {error}"

    if figure_failures or protocol_figure_error:
        details = [f"{path}: {error}" for path, error in figure_failures.items()]
        if protocol_figure_error:
            details.append(f"协议对比图: {protocol_figure_error}")
        raise RuntimeError("训练已完成，但以下图表重试后仍失败：\n" + "\n".join(details))

    print(f"完整协议运行结束，汇总文件：{summary_path}")


if __name__ == "__main__":
    main()
