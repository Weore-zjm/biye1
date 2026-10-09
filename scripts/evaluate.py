"""加载已经训练的权重并重新评估目标域。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.common import load_saved_run, make_loader, save_json, select_domains
from utils.metrics import classification_metrics, predict_loader


def main() -> None:
    """重新计算训练配置中目标域的分类指标。"""

    parser = argparse.ArgumentParser(description="重新评估已保存的 CNN 或 DANN 模型。")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    config, data, model, x_scaled, device = load_saved_run(args.checkpoint_dir, args.device)
    target_indices = select_domains(data, [int(config["target_domain"])])
    loader = make_loader(
        x_scaled,
        data.y,
        target_indices,
        int(config.get("batch_size", 128)),
        False,
        int(config.get("num_workers", 0)),
        int(config.get("seed", 42)),
    )
    y_true, y_pred, _ = predict_loader(model, loader, device)
    metrics = classification_metrics(y_true, y_pred, data.label_names)
    default_output = Path(config["result_dir"]) / "reevaluation.json"
    save_json(metrics, args.output or default_output)
    print(f"准确率={metrics['accuracy']:.4f}，宏平均F1={metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
