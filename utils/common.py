"""项目中各模块都会用到的基础工具。"""

from __future__ import annotations

import json
import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_PATHS = {
    "uci": PROJECT_ROOT / "data" / "processed" / "uci_drift.npz",
    "twin": PROJECT_ROOT / "data" / "processed" / "twin_arrays.npz",
}
SUMMARY_COLUMNS = [
    "protocol",
    "model",
    "source_domains",
    "target_domain",
    "seed",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
]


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


def portable_project_path(path: str | Path) -> str:
    """项目内路径保存为相对路径，项目外测试目录保留绝对路径。"""

    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def resolve_project_path(path: str | Path) -> Path:
    """把配置中的项目相对路径解析到当前项目根目录。"""

    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _normalize_source_domains(value) -> tuple[int, ...]:
    """把 CSV 中不同写法的源域统一为整数元组。"""

    if isinstance(value, (list, tuple, np.ndarray)):
        return tuple(int(item) for item in value)
    text = str(value).strip()
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        parsed = [part.strip() for part in text.strip("[]").split(",") if part.strip()]
    if not isinstance(parsed, list):
        parsed = [parsed]
    return tuple(int(item) for item in parsed)


def upsert_protocol_summary(
    config: dict,
    result: dict,
    summary_path: str | Path | None = None,
) -> Path:
    """按协议、模型、源域和目标域定点更新实验汇总 CSV。"""

    protocol = str(config.get("protocol") or f"{result['dataset']}_custom")
    source_domains = [int(value) for value in result["source_domains"]]
    target_domain = int(result["target_domain"])
    metrics = result["target_metrics"]
    row = {
        "protocol": protocol,
        "model": str(result["model"]),
        "source_domains": json.dumps(source_domains),
        "target_domain": target_domain,
        "seed": int(config.get("seed", 42)),
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
    }

    if summary_path is None:
        summary_path = PROJECT_ROOT / "results" / "protocol_summaries" / f"{protocol}.csv"
    summary_path = Path(summary_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    if summary_path.exists():
        try:
            table = pd.read_csv(summary_path, encoding="utf-8-sig")
        except pd.errors.EmptyDataError:
            table = pd.DataFrame(columns=SUMMARY_COLUMNS)
    else:
        table = pd.DataFrame(columns=SUMMARY_COLUMNS)

    for column in SUMMARY_COLUMNS:
        if column not in table.columns:
            table[column] = pd.NA

    matching_indices = []
    wanted_sources = tuple(source_domains)
    for index, existing in table.iterrows():
        try:
            is_match = (
                str(existing["protocol"]) == protocol
                and str(existing["model"]) == row["model"]
                and _normalize_source_domains(existing["source_domains"]) == wanted_sources
                and int(existing["target_domain"]) == target_domain
            )
        except (TypeError, ValueError):
            is_match = False
        if is_match:
            matching_indices.append(index)

    if matching_indices:
        first_index = matching_indices[0]
        for column, value in row.items():
            table.at[first_index, column] = value
        if len(matching_indices) > 1:
            table = table.drop(index=matching_indices[1:])
    elif table.empty:
        first_row = {column: pd.NA for column in table.columns}
        first_row.update(row)
        table = pd.DataFrame([first_row], columns=table.columns)
    else:
        table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)

    extra_columns = [column for column in table.columns if column not in SUMMARY_COLUMNS]
    table = table[SUMMARY_COLUMNS + extra_columns]

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{summary_path.stem}-",
        suffix=".tmp",
        dir=summary_path.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        table.to_csv(temporary_path, index=False, encoding="utf-8-sig")
        os.replace(temporary_path, summary_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return summary_path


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


def validate_domain_split(source_domains: Sequence[int], target_domain: int) -> None:
    """拒绝把目标域同时作为有标签源域，避免训练与评估泄漏。"""

    if int(target_domain) in {int(value) for value in source_domains}:
        raise ValueError(
            f"源域与目标域不能重叠：目标域 B{target_domain} 已包含在源域中，"
            "请修改 --source 或 --target"
        )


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

    requested = [int(value) for value in domains]
    if not requested:
        raise ValueError("至少需要指定一个域")
    if len(set(requested)) != len(requested):
        raise ValueError(f"指定域包含重复值：{requested}")
    available = set(np.unique(data.domains).astype(int).tolist())
    missing = sorted(set(requested).difference(available))
    if missing:
        raise ValueError(
            f"指定域不存在或没有样本：{missing}；可用域为 {sorted(available)}"
        )
    wanted = np.asarray(requested, dtype=np.int64)
    indices = np.flatnonzero(np.isin(data.domains, wanted))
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

    if batch_size < 1:
        raise ValueError("batch_size 必须大于等于1")
    if shuffle and batch_size < 2:
        raise ValueError("训练批次大小必须大于等于2，否则 BatchNorm 无法稳定训练")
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


def build_model(
    model_type: str,
    num_classes: int,
    dropout: float,
    se_reduction: int = 8,
    feature_norm_epsilon: float = 1e-8,
    num_sensors: int = 16,
):
    """根据保存的模型类型创建对应网络。"""

    if model_type == "cnn":
        from models.cnn import CNN1D

        return CNN1D(num_classes=num_classes, dropout=dropout)
    if model_type == "dann":
        from models.cnn_dann import CNNDANN

        return CNNDANN(num_classes=num_classes, dropout=dropout)
    if model_type == "cdan":
        from models.cnn_cdan import CNNCDAN

        return CNNCDAN(num_classes=num_classes, dropout=dropout)
    if model_type == "cnn_se":
        from models.cnn_se import CNNSE

        return CNNSE(
            num_classes=num_classes,
            dropout=dropout,
            se_reduction=se_reduction,
        )
    if model_type == "cnn_se_dann":
        from models.cnn_se_dann import CNNSEDANN

        return CNNSEDANN(
            num_classes=num_classes,
            dropout=dropout,
            se_reduction=se_reduction,
        )
    if model_type == "cnn_se_dann_rcca_rsp":
        from models.cnn_se_dann_rcca_rsp import CNNSEDANNRCCARSP

        return CNNSEDANNRCCARSP(
            num_classes=num_classes,
            dropout=dropout,
            se_reduction=se_reduction,
            feature_norm_epsilon=feature_norm_epsilon,
        )
    if model_type == "cnn_se_cdan_rsp_rcca":
        from models.cnn_se_cdan_rsp_rcca import CNNSECDANRSPRCCA

        return CNNSECDANRSPRCCA(
            num_classes=num_classes,
            dropout=dropout,
            se_reduction=se_reduction,
            feature_norm_epsilon=feature_norm_epsilon,
        )
    if model_type == "shared_dual_branch_dann_cdan":
        from models.shared_dual_branch_dann_cdan import SharedDualBranchDANNCDAN

        return SharedDualBranchDANNCDAN(
            num_classes=num_classes,
            dropout=dropout,
            se_reduction=se_reduction,
        )
    if model_type == "independent_dual_encoder_dann_cdan":
        from models.independent_dual_encoder_dann_cdan import IndependentDualEncoderDANNCDAN

        return IndependentDualEncoderDANNCDAN(
            num_classes=num_classes, dropout=dropout, se_reduction=se_reduction,
        )
    if model_type == "sensor_gat_cdan":
        from models.sensor_gat_cdan import SensorGATCDAN

        return SensorGATCDAN(num_classes=num_classes, dropout=dropout, num_sensors=num_sensors)
    if model_type == "light_dual_encoder_cdan_e_sam":
        from models.light_dual_encoder_cdan_e_sam import LightDualEncoderCDANESAM

        return LightDualEncoderCDANESAM(
            num_classes=num_classes,
            dropout=dropout,
            num_sensors=num_sensors,
        )
    if model_type == "light_dual_encoder_v2_cdan_e_sam":
        from models.light_dual_encoder_v2_cdan_e_sam import (
            LightDualEncoderV2CDANESAM,
        )

        return LightDualEncoderV2CDANESAM(
            num_classes=num_classes,
            dropout=dropout,
            num_sensors=num_sensors,
        )
    raise ValueError(f"未知模型类型：{model_type}")


def load_saved_run(checkpoint_dir: str | Path, requested_device: str = "auto"):
    """加载模型、标准化器和对应数据，供评估与预测脚本使用。"""

    checkpoint_dir = Path(checkpoint_dir)
    config = load_yaml(checkpoint_dir / "config.yaml")
    configured_result = resolve_project_path(config.get("result_dir", ""))
    if not config.get("result_dir") or not configured_result.exists():
        try:
            relative = checkpoint_dir.resolve().relative_to(
                (PROJECT_ROOT / "checkpoints").resolve()
            )
            configured_result = PROJECT_ROOT / "results" / relative
        except ValueError:
            configured_result = checkpoint_dir.parent / "results"
    config["checkpoint_dir"] = str(checkpoint_dir.resolve())
    config["result_dir"] = str(configured_result.resolve())
    data = load_prepared(CACHE_PATHS[config["dataset"]])
    device = resolve_device(requested_device)
    checkpoint = torch.load(checkpoint_dir / "best.pt", map_location=device)
    model = build_model(
        checkpoint["model_type"],
        int(checkpoint["num_classes"]),
        float(config.get("dropout", 0.3)),
        int(config.get("se_reduction", 8)),
        float(config.get("feature_norm_epsilon", 1e-8)),
        num_sensors=int(checkpoint.get("num_sensors", data.x.shape[1])),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    scaler = joblib.load(checkpoint_dir / "scaler.joblib")
    flat = data.x.reshape(len(data.x), -1)
    x_scaled = scaler.transform(flat).astype(np.float32).reshape(data.x.shape)
    return config, data, model, x_scaled, device
