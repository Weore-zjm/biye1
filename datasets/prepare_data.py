"""两套电子鼻数据的统一预处理入口。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# 支持直接运行 `python datasets/prepare_data.py`。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.twin_dataset import prepare_twin
from datasets.uci_dataset import prepare_uci
from utils.common import load_prepared


def _print_summary(path: Path) -> None:
    """打印缓存形状、域分布和类别分布。"""

    data = load_prepared(path)
    domain_counts = {
        int(domain): int((data.domains == domain).sum())
        for domain in sorted(set(data.domains.tolist()))
    }
    class_counts = {
        data.label_names[index]: int((data.y == index).sum())
        for index in range(data.num_classes)
    }
    print(f"已生成 {data.name}：形状={data.x.shape}，域分布={domain_counts}")
    print(f"类别分布：{class_counts}")


def main() -> None:
    """根据命令行参数处理 UCI、Twin 或全部数据。"""

    parser = argparse.ArgumentParser(description="处理已经解压的电子鼻原始数据。")
    parser.add_argument("--dataset", choices=["uci", "twin", "all"], default="all")
    parser.add_argument("--force", action="store_true", help="强制重建已有缓存")
    args = parser.parse_args()

    raw_dir = PROJECT_ROOT / "data" / "raw"
    processed_dir = PROJECT_ROOT / "data" / "processed"
    if args.dataset in ("uci", "all"):
        output = prepare_uci(
            raw_dir / "uci",
            processed_dir / "uci_drift.npz",
            force=args.force,
        )
        _print_summary(output)
    if args.dataset in ("twin", "all"):
        output = prepare_twin(
            raw_dir / "twin",
            processed_dir / "twin_arrays.npz",
            force=args.force,
        )
        _print_summary(output)


if __name__ == "__main__":
    main()
