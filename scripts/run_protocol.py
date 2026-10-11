"""一键运行一套完整实验协议。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.train_cnn import run_cnn
from training.train_cdan import run_cdan
from training.train_dann import run_dann
from utils.common import load_config


PROTOCOL_FILES = {
    "uci_setting1": PROJECT_ROOT / "configs" / "uci_setting1.yaml",
    "uci_setting2": PROJECT_ROOT / "configs" / "uci_setting2.yaml",
    "twin_setting3": PROJECT_ROOT / "configs" / "twin_setting3.yaml",
}


def main() -> None:
    """依次运行协议中的全部源域—目标域组合并生成汇总表。"""

    parser = argparse.ArgumentParser(description="一键运行完整 CNN/DANN/CDAN 漂移实验协议。")
    parser.add_argument("--protocol", choices=sorted(PROTOCOL_FILES), required=True)
    parser.add_argument(
        "--models",
        choices=["cnn", "dann", "cdan"],
        nargs="+",
        default=["cnn", "dann"],
        help="默认运行 CNN 和 DANN；可指定 cdan",
    )
    parser.add_argument("--epochs", type=int, help="临时覆盖配置中的训练轮数")
    parser.add_argument("--seed", type=int, help="临时覆盖随机种子")
    parser.add_argument("--device", help="auto、cpu 或 cuda")
    args = parser.parse_args()

    protocol_config = load_config(PROTOCOL_FILES[args.protocol])
    target_domains = [int(value) for value in protocol_config["target_domains"]]
    rows: list[dict] = []
    summary_dir = PROJECT_ROOT / "results" / "protocol_summaries"
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_path = summary_dir / f"{args.protocol}.csv"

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
            runners = {
                "cnn": run_cnn,
                "dann": run_dann,
                "cdan": run_cdan,
            }
            result = runners[model_name](config)
            metrics = result["target_metrics"]
            rows.append(
                {
                    "protocol": args.protocol,
                    "model": model_name,
                    "source_domains": json.dumps(source_domains),
                    "target_domain": target_domain,
                    "accuracy": metrics["accuracy"],
                    "macro_precision": metrics["macro_precision"],
                    "macro_recall": metrics["macro_recall"],
                    "macro_f1": metrics["macro_f1"],
                }
            )
            # 每完成一组就更新汇总，长时间批量实验中断时也能保留已完成结果。
            pd.DataFrame(rows).to_csv(summary_path, index=False, encoding="utf-8-sig")

    print(f"完整协议运行结束，汇总文件：{summary_path}")


if __name__ == "__main__":
    main()
