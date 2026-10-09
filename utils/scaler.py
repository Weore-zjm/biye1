"""训练和推理共同使用的数据标准化工具。"""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler


def fit_source_scaler(
    x: np.ndarray,
    source_train_indices: np.ndarray,
) -> tuple[np.ndarray, StandardScaler]:
    """只在源域训练子集上拟合标准化器，再转换全部样本。"""

    original_shape = x.shape
    flat = np.asarray(x, dtype=np.float32).reshape(len(x), -1)
    scaler = StandardScaler()
    scaler.fit(flat[source_train_indices])
    scaled = scaler.transform(flat).astype(np.float32).reshape(original_shape)
    return scaled, scaler
