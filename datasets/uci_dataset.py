"""UCI 气体传感器阵列长期漂移数据的读取和整理。"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np

from utils.common import save_prepared


UCI_LABELS = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]
EXPECTED_BATCH_COUNTS = {
    1: 445,
    2: 1244,
    3: 1586,
    4: 161,
    5: 197,
    6: 2300,
    7: 3613,
    8: 294,
    9: 470,
    10: 3600,
}


def _batch_number(filename: str) -> int:
    """从 batch1.dat 这类名称中提取批次编号。"""

    match = re.search(r"batch(\d+)\.dat$", filename, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"无法从文件名读取批次编号：{filename}")
    return int(match.group(1))


def _parse_line(raw_line: bytes, filename: str, line_number: int) -> tuple[int, np.ndarray]:
    """解析一行 LibSVM 数据，返回从0开始的标签和128维特征。"""

    parts = raw_line.decode("ascii").strip().split()
    if len(parts) != 129:
        raise ValueError(f"{filename}:{line_number} 应为1个标签和128个特征，实际为{len(parts)}列")

    label = int(parts[0]) - 1
    values = np.zeros(128, dtype=np.float32)
    seen = np.zeros(128, dtype=bool)
    for token in parts[1:]:
        index_text, value_text = token.split(":", maxsplit=1)
        index = int(index_text) - 1
        if not 0 <= index < 128:
            raise ValueError(f"{filename}:{line_number} 特征编号{index + 1}超出范围")
        values[index] = float(value_text)
        seen[index] = True

    if not seen.all():
        raise ValueError(f"{filename}:{line_number} 缺少部分特征")
    if not 0 <= label < len(UCI_LABELS):
        raise ValueError(f"{filename}:{line_number} 包含未知气体标签{label + 1}")
    return label, values


def prepare_uci(raw_dir: str | Path, output_path: str | Path, force: bool = False) -> Path:
    """读取已经解压的10个批次文件并生成 `[N,16,8]` 缓存。"""

    raw_dir = Path(raw_dir)
    output_path = Path(output_path)
    if output_path.exists() and not force:
        return output_path
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"找不到 UCI 解压目录：{raw_dir}")

    batch_files = sorted(raw_dir.glob("batch*.dat"), key=lambda path: _batch_number(path.name))
    if len(batch_files) != 10:
        raise ValueError(f"UCI 解压目录应包含10个 batch*.dat，实际找到{len(batch_files)}个")

    all_x: list[np.ndarray] = []
    all_y: list[int] = []
    all_domains: list[int] = []
    all_ids: list[str] = []
    counts: Counter[int] = Counter()

    for file_path in batch_files:
        batch = _batch_number(file_path.name)
        with file_path.open("rb") as stream:
            for line_number, raw_line in enumerate(stream, start=1):
                if not raw_line.strip():
                    continue
                label, features = _parse_line(raw_line, file_path.name, line_number)
                # 128维特征按照16个传感器、每个传感器8项特征重新排列。
                all_x.append(features.reshape(16, 8))
                all_y.append(label)
                all_domains.append(batch)
                all_ids.append(f"uci_B{batch}_{line_number:05d}")
                counts[batch] += 1

    if dict(counts) != EXPECTED_BATCH_COUNTS:
        raise ValueError(f"UCI 各批次样本数不正确：{dict(counts)}")
    if len(all_x) != 13910:
        raise ValueError(f"UCI 应有13910个样本，实际为{len(all_x)}个")

    return save_prepared(
        output_path,
        name="uci_drift",
        x=np.stack(all_x),
        y=np.asarray(all_y),
        domains=np.asarray(all_domains),
        sample_ids=np.asarray(all_ids),
        label_names=UCI_LABELS,
        metadata={
            "source": str(raw_dir),
            "shape": [len(all_x), 16, 8],
            "batch_counts": {str(key): counts[key] for key in sorted(counts)},
            "feature_layout": "16 sensors x 8 features",
        },
    )
