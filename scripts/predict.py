"""使用已经训练的模型导出逐样本预测结果。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.common import load_saved_run, make_loader, parse_domain, select_domains
from utils.metrics import predict_loader


def main() -> None:
    """对一个或多个域执行分类并导出 CSV。"""

    parser = argparse.ArgumentParser(description="导出已训练模型的逐样本预测结果。")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--domains", nargs="+", help="例如 B1 B2；默认使用训练时的目标域")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    config, data, model, x_scaled, device = load_saved_run(args.checkpoint_dir, args.device)
    domains = (
        [parse_domain(value) for value in args.domains]
        if args.domains
        else [int(config["target_domain"])]
    )
    indices = select_domains(data, domains)
    loader = make_loader(
        x_scaled,
        data.y,
        indices,
        int(config.get("batch_size", 128)),
        False,
        int(config.get("num_workers", 0)),
        int(config.get("seed", 42)),
    )
    y_true, y_pred, _ = predict_loader(model, loader, device)
    frame = pd.DataFrame(
        {
            "sample_id": data.sample_ids[indices],
            "domain": data.domains[indices],
            "true_index": y_true,
            "true_label": [data.label_names[index] for index in y_true],
            "predicted_index": y_pred,
            "predicted_label": [data.label_names[index] for index in y_pred],
        }
    )
    default_output = Path(config["result_dir"]) / "predictions_export.csv"
    output = args.output or default_output
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"预测结果：{output}")


if __name__ == "__main__":
    main()
