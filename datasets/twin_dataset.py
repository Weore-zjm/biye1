"""Twin 电子鼻板间漂移曲线的读取和特征提取。"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm

from utils.common import save_prepared


TWIN_GAS_CODES = {
    "GCO": "Carbon monoxide",
    "GEa": "Ethanol",
    "GEy": "Ethylene",
    "GMe": "Methane",
}
TWIN_GAS_TO_INDEX = {code: index for index, code in enumerate(TWIN_GAS_CODES)}
TWIN_PATTERN = re.compile(r"^(B\d+)_(GCO|GEa|GEy|GMe)_(F\d+)_(R\d+)\.txt$")
EXPECTED_BOARD_COUNTS = {1: 160, 2: 160, 3: 160, 4: 80, 5: 80}
FEATURE_NAMES = [
    "exposure_max",
    "exposure_min",
    "exposure_mean",
    "exposure_std",
    "exposure_auc",
    "exposure_slope",
    "normalized_peak_time",
    "recovery_residual",
]


def _metadata_from_name(filename: str) -> tuple[int, str, int, int]:
    """从文件名中解析板号、气体、流量和重复编号。"""

    match = TWIN_PATTERN.match(Path(filename).name)
    if not match:
        raise ValueError(f"无法识别 Twin 文件名：{filename}")
    return int(match.group(1)[1:]), match.group(2), int(match.group(3)[1:]), int(match.group(4)[1:])


def extract_twin_features(array: np.ndarray, filename: str = "sample") -> np.ndarray:
    """把一条时间曲线转换为8个传感器各8项特征。"""

    if array.ndim != 2 or array.shape[1] != 9:
        raise ValueError(f"{filename} 应为1列时间和8列传感器响应，实际形状为{array.shape}")

    time = array[:, 0].astype(np.float64)
    signals = array[:, 1:].astype(np.float64)
    finite = np.isfinite(time) & np.isfinite(signals).all(axis=1)
    time, signals = time[finite], signals[finite]
    if len(time) < 100:
        raise ValueError(f"{filename} 的有效采样点过少：{len(time)}")

    # 按照真实时间戳选取窗口，因此缺少少量采样点时仍然能够处理。
    baseline_mask = (time >= 0.0) & (time < 50.0)
    exposure_mask = (time >= 50.0) & (time < 150.0)
    if baseline_mask.sum() < 10 or exposure_mask.sum() < 10:
        raise ValueError(f"{filename} 缺少基线段或气体暴露段")

    baseline = signals[baseline_mask].mean(axis=0)
    denominator = np.maximum(np.abs(baseline), 1e-6)
    response = (signals - baseline) / denominator
    exposure_time = time[exposure_mask]
    exposure = response[exposure_mask]

    centered_time = exposure_time - exposure_time.mean()
    centered_response = exposure - exposure.mean(axis=0, keepdims=True)
    slope_denominator = max(np.square(centered_time).sum(), 1e-12)
    slope = (centered_time[:, None] * centered_response).sum(axis=0) / slope_denominator
    duration = max(float(exposure_time[-1] - exposure_time[0]), 1e-6)
    area = np.trapz(exposure, exposure_time, axis=0) / duration
    peak_indices = np.abs(exposure).argmax(axis=0)
    peak_time = np.clip((exposure_time[peak_indices] - 50.0) / 100.0, 0.0, 1.0)

    # 用记录末尾10秒的平均相对响应表示恢复残差。
    recovery_start = max(150.0, float(time.max()) - 10.0)
    recovery = response[time >= recovery_start].mean(axis=0)

    features = np.stack(
        [
            exposure.max(axis=0),
            exposure.min(axis=0),
            exposure.mean(axis=0),
            exposure.std(axis=0),
            area,
            slope,
            peak_time,
            recovery,
        ],
        axis=1,
    )
    if not np.isfinite(features).all():
        raise ValueError(f"{filename} 的提取结果包含无效数值")
    return features.astype(np.float32)


def prepare_twin(raw_dir: str | Path, output_path: str | Path, force: bool = False) -> Path:
    """读取640条已解压曲线并生成 `[N,8,8]` 特征缓存。"""

    raw_dir = Path(raw_dir)
    output_path = Path(output_path)
    if output_path.exists() and not force:
        return output_path
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"找不到 Twin 解压目录：{raw_dir}")

    files = sorted(path for path in raw_dir.glob("*.txt") if TWIN_PATTERN.match(path.name))
    if len(files) != 640:
        raise ValueError(f"Twin 解压目录应包含640条曲线，实际找到{len(files)}条")

    all_x: list[np.ndarray] = []
    all_y: list[int] = []
    all_domains: list[int] = []
    all_ids: list[str] = []
    flows: list[int] = []
    repetitions: list[int] = []
    counts: Counter[int] = Counter()

    for file_path in tqdm(files, desc="Twin特征提取", unit="文件"):
        board, gas_code, flow, repetition = _metadata_from_name(file_path.name)
        curve = np.loadtxt(file_path, dtype=np.float32, ndmin=2)
        all_x.append(extract_twin_features(curve, file_path.name))
        all_y.append(TWIN_GAS_TO_INDEX[gas_code])
        all_domains.append(board)
        all_ids.append(file_path.stem)
        flows.append(flow)
        repetitions.append(repetition)
        counts[board] += 1

    if dict(counts) != EXPECTED_BOARD_COUNTS:
        raise ValueError(f"Twin 各板样本数不正确：{dict(counts)}")

    return save_prepared(
        output_path,
        name="twin_arrays",
        x=np.stack(all_x),
        y=np.asarray(all_y),
        domains=np.asarray(all_domains),
        sample_ids=np.asarray(all_ids),
        label_names=list(TWIN_GAS_CODES.values()),
        metadata={
            "source": str(raw_dir),
            "shape": [len(all_x), 8, 8],
            "board_counts": {str(key): counts[key] for key in sorted(counts)},
            "feature_names": FEATURE_NAMES,
            "flow_values": sorted(set(flows)),
            "repetition_values": sorted(set(repetitions)),
            "baseline_window_seconds": [0, 50],
            "exposure_window_seconds": [50, 150],
        },
    )
