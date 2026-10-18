"""使用已经训练的模型导出128维共享深度特征。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.common import load_saved_run, make_loader, parse_domain, select_domains
from utils.metrics import predict_loader


def main() -> None:
    """导出指定域的特征、标签、预测结果和样本编号。"""

    parser = argparse.ArgumentParser(description="导出统一加载器支持模型的128维共享特征。")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--domains", nargs="+", required=True, help="例如 B1 B2")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    config, data, model, x_scaled, device = load_saved_run(args.checkpoint_dir, args.device)
    domains = [parse_domain(value) for value in args.domains]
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
    y_true, y_pred, features = predict_loader(model, loader, device)
    default_output = Path(config["result_dir"]) / "exported_features.npz"
    output = args.output or default_output
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        features=features.astype(np.float32),
        labels=y_true,
        predictions=y_pred,
        domains=data.domains[indices],
        sample_ids=data.sample_ids[indices],
    )
    print(f"特征文件：{output}")


if __name__ == "__main__":
    main()
