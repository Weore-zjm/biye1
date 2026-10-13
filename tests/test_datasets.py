"""数据处理和标准化测试。"""

from pathlib import Path

import numpy as np
import pytest

from datasets.twin_dataset import extract_twin_features
from utils.common import load_prepared
from utils.scaler import fit_source_scaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_scaler_only_fits_source_training_data():
    """目标域的极端数值不能影响标准化器的拟合结果。"""

    x = np.zeros((6, 2, 2), dtype=np.float32)
    x[:3] = np.arange(12, dtype=np.float32).reshape(3, 2, 2)
    x[3:] = 1000.0
    scaled, scaler = fit_source_scaler(x, np.array([0, 1, 2]))
    assert np.allclose(scaled[:3].reshape(3, -1).mean(axis=0), 0.0, atol=1e-6)
    assert np.all(scaler.mean_ < 100.0)
    assert scaled[3:].mean() > 100.0


def test_twin_feature_shape_on_synthetic_curve():
    """合成曲线应得到8个传感器乘8项特征。"""

    time = np.arange(0.0, 600.0, 0.1, dtype=np.float32)
    signals = np.stack([20.0 + index + 0.01 * time for index in range(8)], axis=1)
    features = extract_twin_features(np.column_stack([time, signals]))
    assert features.shape == (8, 8)
    assert np.isfinite(features).all()


@pytest.mark.real_data
@pytest.mark.parametrize(
    ("filename", "sample_shape", "sample_count", "domain_count", "class_count"),
    [
        ("uci_drift.npz", (16, 8), 13910, 10, 6),
        ("twin_arrays.npz", (8, 8), 640, 5, 4),
    ],
)
def test_real_processed_dataset(
    filename,
    sample_shape,
    sample_count,
    domain_count,
    class_count,
):
    """检查两套真实缓存的数量和形状。"""

    path = PROJECT_ROOT / "data" / "processed" / filename
    if not path.exists():
        pytest.skip("请先运行 datasets/prepare_data.py 生成缓存")
    data = load_prepared(path)
    assert len(data.x) == sample_count
    assert data.x.shape[1:] == sample_shape
    assert len(np.unique(data.domains)) == domain_count
    assert data.num_classes == class_count
