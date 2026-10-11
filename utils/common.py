"""项目中各模块都会用到的基础工具。"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import torch
import yaml
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_PATHS = {
    "uci": PROJECT_ROOT / "data" / "processed" / "uci_drift.npz",
    "twin": PROJECT_ROOT / "data" / "processed" / "twin_arrays.npz",
}


@dataclass(frozen=True)
class PreparedData:
    """预处理后数据在内存中的统一表示。"""

    name: str
    x: np.ndarray
    y: np.ndarray
    domains: np.ndarray
    sample_ids: np.ndarray
    label_names: list[str]
    metadata: dict

    @property
    def num_classes(self) -> int:
        """返回气体类别数量。"""

        return len(self.label_names)


class ArrayDataset(Dataset):
    """把 NumPy 数组包装成 PyTorch 数据集。"""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)
        self.y = torch.as_tensor(np.asarray(y), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        return self.x[index], self.y[index]


def set_seed(seed: int) -> None:
    """固定随机种子，方便重复实验。"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(requested: str = "auto") -> torch.device:
    """自动选择 CUDA；也允许在命令行中明确指定 CPU。"""

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前 PyTorch 环境无法使用 CUDA")
    return torch.device(requested)


def load_yaml(path: str | Path) -> dict:
    """读取 YAML 文件。"""

    with Path(path).open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def save_yaml(data: dict, path: str | Path) -> None:
    """以 UTF-8 编码保存 YAML 文件。"""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(data, stream, allow_unicode=True, sort_keys=False)


def save_json(data, path: str | Path) -> None:
    """以便于人工阅读的格式保存 JSON 文件。"""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_config(config_path: str | Path) -> dict:
    """先读取基础配置，再用指定实验配置覆盖相同字段。"""

    base = load_yaml(PROJECT_ROOT / "configs" / "base.yaml")
    selected = Path(config_path)
    if not selected.is_absolute():
        selected = PROJECT_ROOT / selected
    return {**base, **load_yaml(selected)}


def parse_domain(value: str | int) -> int:
    """把 B1、b1 或 1 都转换为整数域编号 1。"""

    text = str(value).strip()
    if text.lower().startswith("b"):
        text = text[1:]
    try:
        domain = int(text)
    except ValueError as error:
        raise ValueError(f"无法识别域编号：{value}，请使用 B1 或 1 这类格式") from error
    if domain < 1:
        raise ValueError("域编号必须从 1 开始")
    return domain


def learning_rate_factor(
    progress: float,
    gamma: float = 10.0,
    power: float = 0.75,
) -> float:
    """根据训练进度计算学习率衰减倍率。

    训练进度 ``progress`` 从0增加到1，倍率按照
    ``(1 + gamma * progress) ** (-power)`` 平滑下降。
    """

    progress = min(max(float(progress), 0.0), 1.0)
    return (1.0 + float(gamma) * progress) ** (-float(power))


def save_prepared(
    output_path: str | Path,
    *,
    name: str,
    x: np.ndarray,
    y: np.ndarray,
    domains: np.ndarray,
    sample_ids: np.ndarray,
    label_names: Sequence[str],
    metadata: dict,
) -> Path:
    """保存可以直接用于训练的 NPZ 数据和对应说明。"""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        x=np.asarray(x, dtype=np.float32),
        y=np.asarray(y, dtype=np.int64),
        domains=np.asarray(domains, dtype=np.int64),
        sample_ids=np.asarray(sample_ids, dtype=str),
        label_names=np.asarray(label_names, dtype=str),
    )
    save_json({"name": name, **metadata}, output_path.with_suffix(".json"))
    return output_path


def load_prepared(path: str | Path) -> PreparedData:
    """读取预处理后的 NPZ 数据。"""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"找不到预处理数据：{path}\n请先运行 python datasets/prepare_data.py --dataset all"
        )
    with np.load(path, allow_pickle=False) as data:
        x = data["x"].astype(np.float32, copy=False)
        y = data["y"].astype(np.int64, copy=False)
        domains = data["domains"].astype(np.int64, copy=False)
        sample_ids = data["sample_ids"].astype(str)
        label_names = data["label_names"].astype(str).tolist()
    metadata_path = path.with_suffix(".json")
    metadata = load_json(metadata_path) if metadata_path.exists() else {}
    return PreparedData(metadata.get("name", path.stem), x, y, domains, sample_ids, label_names, metadata)


def load_json(path: str | Path):
    """读取 UTF-8 JSON 文件。"""

    return json.loads(Path(path).read_text(encoding="utf-8"))


def select_domains(data: PreparedData, domains: Sequence[int]) -> np.ndarray:
    """返回指定域对应的样本下标。"""

    wanted = np.asarray([int(value) for value in domains], dtype=np.int64)
    indices = np.flatnonzero(np.isin(data.domains, wanted))
    if len(indices) == 0:
        raise ValueError(f"指定域没有样本：{wanted.tolist()}")
    return indices


def split_source_data(
    data: PreparedData,
    source_domains: Sequence[int],
    val_size: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """按照“域编号+气体类别”分层划分源域训练集和验证集。"""

    indices = select_domains(data, source_domains)
    strata = data.domains[indices] * data.num_classes + data.y[indices]
    try:
        train_indices, val_indices = train_test_split(
            indices,
            test_size=val_size,
            random_state=seed,
            stratify=strata,
        )
    except ValueError:
        # 极小分组无法按照域和类别同时分层时，只按照类别分层。
        train_indices, val_indices = train_test_split(
            indices,
            test_size=val_size,
            random_state=seed,
            stratify=data.y[indices],
        )
    return np.asarray(train_indices), np.asarray(val_indices)


def make_loader(
    x: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    """根据全局样本下标创建可复现的数据加载器。"""

    dataset = ArrayDataset(x[indices], y[indices])
    generator = torch.Generator().manual_seed(seed)
    # 避免 BatchNorm 在最后一个批次只收到一个样本。
    drop_last = shuffle and len(dataset) > batch_size and len(dataset) % batch_size == 1
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
        generator=generator if shuffle else None,
    )


def experiment_directories(
    dataset: str,
    model: str,
    source_domains: Sequence[int],
    target_domain: int,
) -> tuple[Path, Path, str]:
    """创建并返回一次实验的权重目录和结果目录。"""

    source_name = "-".join(f"B{value}" for value in source_domains)
    run_name = f"{source_name}_to_B{target_domain}"
    checkpoint_dir = PROJECT_ROOT / "checkpoints" / dataset / model / run_name
    result_dir = PROJECT_ROOT / "results" / dataset / model / run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    return checkpoint_dir, result_dir, run_name


def build_model(model_type: str, num_classes: int, dropout: float):
    """根据保存的模型类型创建 CNN、CNN-DANN 或 CNN-CDAN。"""

    if model_type == "cnn":
        from models.cnn import CNN1D

        return CNN1D(num_classes=num_classes, dropout=dropout)
    if model_type == "dann":
        from models.cnn_dann import CNNDANN

        return CNNDANN(num_classes=num_classes, dropout=dropout)
    if model_type == "cdan":
        from models.cnn_cdan import CNNCDAN

        return CNNCDAN(num_classes=num_classes, dropout=dropout)
    raise ValueError(f"未知模型类型：{model_type}")


def load_saved_run(checkpoint_dir: str | Path, requested_device: str = "auto"):
    """加载模型、标准化器和对应数据，供评估与预测脚本使用。"""

    checkpoint_dir = Path(checkpoint_dir)
    config = load_yaml(checkpoint_dir / "config.yaml")
    data = load_prepared(CACHE_PATHS[config["dataset"]])
    device = resolve_device(requested_device)
    checkpoint = torch.load(checkpoint_dir / "best.pt", map_location=device)
    model = build_model(
        checkpoint["model_type"],
        int(checkpoint["num_classes"]),
        float(config.get("dropout", 0.3)),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    scaler = joblib.load(checkpoint_dir / "scaler.joblib")
    flat = data.x.reshape(len(data.x), -1)
    x_scaled = scaler.transform(flat).astype(np.float32).reshape(data.x.shape)
    return config, data, model, x_scaled, device
