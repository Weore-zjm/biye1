"""从已有实验结果生成论文所需的全部可视化图片。"""

from __future__ import annotations

import argparse
import inspect
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.common import (
    CACHE_PATHS,
    load_config,
    load_json,
    load_prepared,
    load_saved_run,
    load_yaml,
    make_loader,
    select_domains,
)
from utils.metrics import predict_loader
from utils.visualization import (
    plot_confusion,
    plot_dual_branch_diagnostics,
    plot_embedding,
    plot_history,
    plot_light_dual_diagnostics,
    plot_graph_domain_diagnostics,
    plot_sensor_graph,
    plot_protocol_comparisons,
    plot_rcca_rsp_diagnostics,
    plot_se_channel_weights,
)


def stratified_subsample_indices(
    labels: np.ndarray,
    domains: np.ndarray,
    max_samples: int,
    seed: int,
) -> np.ndarray:
    """按“批次×类别”分层抽样，并确保每个已有分组至少保留一个样本。"""

    labels = np.asarray(labels)
    domains = np.asarray(domains)
    if labels.ndim != 1 or domains.ndim != 1 or len(labels) != len(domains):
        raise ValueError("labels 和 domains 必须是一维且长度相同")
    if max_samples < 1:
        raise ValueError("max_samples 必须大于0")
    if len(labels) <= max_samples:
        return np.arange(len(labels), dtype=np.int64)

    groups: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
    for domain in sorted(np.unique(domains).astype(int).tolist()):
        for label in sorted(np.unique(labels[domains == domain]).astype(int).tolist()):
            group_indices = np.flatnonzero((domains == domain) & (labels == label))
            if len(group_indices):
                groups[(domain, label)] = group_indices

    if max_samples < len(groups):
        raise ValueError(
            f"max_samples={max_samples} 小于已有分层数 {len(groups)}，无法保证每层都有样本"
        )

    total = len(labels)
    allocations = {
        key: min(len(indices), max(1, int(np.floor(max_samples * len(indices) / total))))
        for key, indices in groups.items()
    }

    # 按剩余容量逐个补齐，直到精确达到抽样上限。
    while sum(allocations.values()) < max_samples:
        candidates = [
            key for key, indices in groups.items() if allocations[key] < len(indices)
        ]
        if not candidates:
            break
        candidates.sort(
            key=lambda key: (
                max_samples * len(groups[key]) / total - allocations[key],
                len(groups[key]) - allocations[key],
            ),
            reverse=True,
        )
        allocations[candidates[0]] += 1

    while sum(allocations.values()) > max_samples:
        candidates = [key for key in groups if allocations[key] > 1]
        if not candidates:
            break
        candidates.sort(
            key=lambda key: (
                allocations[key] - max_samples * len(groups[key]) / total,
                allocations[key],
            ),
            reverse=True,
        )
        allocations[candidates[0]] -= 1

    rng = np.random.default_rng(seed)
    selected = []
    for key, indices in groups.items():
        chosen = rng.choice(indices, size=allocations[key], replace=False)
        selected.extend(chosen.tolist())
    return np.asarray(sorted(selected), dtype=np.int64)


def compute_embeddings(
    features: np.ndarray,
    seed: int,
    include_tsne: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """在同一批特征上计算 PCA 和 t-SNE 二维坐标。"""

    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or len(features) < 3:
        raise ValueError("至少需要3个二维特征样本才能计算 PCA 和 t-SNE")

    pca_coordinates = PCA(n_components=2, svd_solver="full").fit_transform(features)
    if not include_tsne:
        return pca_coordinates, None

    # 先降到不超过50维再计算 t-SNE，降低耗时并去除数值噪声。
    pre_dimensions = min(50, features.shape[1], len(features) - 1)
    if pre_dimensions < features.shape[1]:
        tsne_input = PCA(n_components=pre_dimensions, svd_solver="full").fit_transform(features)
    else:
        tsne_input = features
    perplexity = min(30.0, max(2.0, (len(features) - 1) / 3.0))
    tsne_kwargs = {
        "n_components": 2,
        "perplexity": perplexity,
        "init": "pca",
        "learning_rate": "auto",
        "random_state": int(seed),
    }
    # scikit-learn 新版本把 n_iter 政名为 max_iter，这里同时兼容两种版本。
    if "max_iter" in inspect.signature(TSNE).parameters:
        tsne_kwargs["max_iter"] = 1000
    else:
        tsne_kwargs["n_iter"] = 1000
    tsne_coordinates = TSNE(**tsne_kwargs).fit_transform(tsne_input)
    return pca_coordinates, tsne_coordinates


def _resolve_checkpoint_dir(config: dict, result_dir: Path) -> Path:
    """解析权重目录，并在旧绝对路径失效时按结果目录回退。"""

    configured = None
    if "checkpoint_dir" in config:
        configured = Path(config["checkpoint_dir"])
        if not configured.is_absolute():
            configured = PROJECT_ROOT / configured
        if configured.exists():
            return configured

    try:
        relative = result_dir.resolve().relative_to((PROJECT_ROOT / "results").resolve())
        derived = PROJECT_ROOT / "checkpoints" / relative
        if derived.exists() or configured is None:
            return derived
    except ValueError:
        pass
    if configured is not None:
        return configured
    raise FileNotFoundError(f"无法根据结果目录定位权重：{result_dir}")


def _make_visualization_loader(
    x_scaled: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray,
    config: dict,
):
    """为特征和 SE 权重提取创建不打乱顺序的数据加载器。"""

    return make_loader(
        x_scaled,
        y,
        indices,
        int(config.get("batch_size", 128)),
        False,
        int(config.get("num_workers", 0)),
        int(config.get("seed", 42)),
    )


def collect_se_channel_weights(model, loader, device: torch.device) -> OrderedDict[str, np.ndarray]:
    """动态查找所有 SELayer，并按样本顺序收集每层通道权重。"""

    se_modules = [
        (name, module)
        for name, module in model.named_modules()
        if callable(getattr(module, "channel_weights", None))
    ]
    if not se_modules:
        return OrderedDict()

    collected: OrderedDict[str, list[np.ndarray]] = OrderedDict(
        (f"SELayer {index + 1}", []) for index in range(len(se_modules))
    )
    handles = []
    for index, (_, module) in enumerate(se_modules):
        layer_name = f"SELayer {index + 1}"

        def capture_weights(current_module, inputs, name=layer_name):
            # 共享SE还接收有效传感器掩码，提取时必须使用本次实际前向参数。
            weights = current_module.channel_weights(*inputs).squeeze(-1)
            collected[name].append(weights.detach().cpu().numpy())

        handles.append(module.register_forward_pre_hook(capture_weights))

    model.eval()
    try:
        with torch.no_grad():
            for x, _ in loader:
                model(x.to(device))
    finally:
        for handle in handles:
            handle.remove()

    return OrderedDict(
        (name, np.concatenate(batches, axis=0))
        for name, batches in collected.items()
    )


def aggregate_se_weights(
    sample_weights: OrderedDict[str, np.ndarray],
    labels: np.ndarray,
    domains: np.ndarray,
    label_names: Sequence[str],
    source_domains: Sequence[int],
    target_domain: int,
) -> tuple[OrderedDict[str, np.ndarray], list[str]]:
    """按“源/目标域×气体类别”计算每个卷积通道的平均 SE 权重。"""

    source_mask = np.isin(domains, np.asarray(source_domains, dtype=np.int64))
    target_mask = domains == int(target_domain)
    row_masks = []
    row_labels = []
    for group_name, group_mask in (("源域", source_mask), ("目标域", target_mask)):
        for class_index, class_name in enumerate(label_names):
            mask = group_mask & (labels == class_index)
            if np.any(mask):
                row_masks.append(mask)
                row_labels.append(f"{group_name}-{class_name}")

    aggregated: OrderedDict[str, np.ndarray] = OrderedDict()
    for layer_name, weights in sample_weights.items():
        if len(weights) != len(labels):
            raise ValueError(f"{layer_name} 权重数量与样本数量不一致")
        aggregated[layer_name] = np.stack(
            [weights[mask].mean(axis=0) for mask in row_masks],
            axis=0,
        )
    return aggregated, row_labels


def generate_supplementary_figures(
    result_dir: str | Path,
    *,
    max_samples: int = 3000,
    device_name: str = "auto",
    include_tsne: bool = True,
) -> dict[str, Path]:
    """为已完成实验生成 PCA、t-SNE 和适用的 SELayer 热力图。"""

    result_dir = Path(result_dir)
    config = load_yaml(result_dir / "config.yaml")
    checkpoint_dir = _resolve_checkpoint_dir(config, result_dir)
    config, data, model, x_scaled, device = load_saved_run(checkpoint_dir, device_name)
    source_domains = [int(value) for value in config["source_domains"]]
    target_domain = int(config["target_domain"])
    all_indices = select_domains(data, [*source_domains, target_domain])
    local_indices = stratified_subsample_indices(
        data.y[all_indices],
        data.domains[all_indices],
        int(max_samples),
        int(config.get("seed", 42)),
    )
    selected_indices = all_indices[local_indices]
    loader = _make_visualization_loader(x_scaled, data.y, selected_indices, config)
    labels, predictions, features = predict_loader(model, loader, device)
    domains = data.domains[selected_indices]
    sample_ids = data.sample_ids[selected_indices]

    pca_coordinates, tsne_coordinates = compute_embeddings(
        features,
        int(config.get("seed", 42)),
        include_tsne=include_tsne,
    )
    plot_embedding(
        pca_coordinates,
        labels,
        domains,
        data.label_names,
        source_domains,
        target_domain,
        "PCA",
        result_dir / "pca.png",
    )
    if tsne_coordinates is not None:
        plot_embedding(
            tsne_coordinates,
            labels,
            domains,
            data.label_names,
            source_domains,
            target_domain,
            "t-SNE",
            result_dir / "tsne.png",
        )
    else:
        # 跳过 t-SNE 时删除同一实验留下的旧图，避免误以为旧图属于本次结果。
        (result_dir / "tsne.png").unlink(missing_ok=True)

    coordinates = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "domain": domains,
            "domain_type": np.where(np.isin(domains, source_domains), "source", "target"),
            "true_index": labels,
            "true_label": [data.label_names[index] for index in labels],
            "predicted_index": predictions,
            "predicted_label": [data.label_names[index] for index in predictions],
            "pca_1": pca_coordinates[:, 0],
            "pca_2": pca_coordinates[:, 1],
        }
    )
    if tsne_coordinates is not None:
        coordinates["tsne_1"] = tsne_coordinates[:, 0]
        coordinates["tsne_2"] = tsne_coordinates[:, 1]
    coordinates.to_csv(result_dir / "embedding_coordinates.csv", index=False, encoding="utf-8-sig")

    outputs = {
        "pca": result_dir / "pca.png",
        "embedding_coordinates": result_dir / "embedding_coordinates.csv",
    }
    if tsne_coordinates is not None:
        outputs["tsne"] = result_dir / "tsne.png"

    # 动态检测 SELayer，因此以后新增的 SE 模型也能自动生成权重热力图。
    se_loader = _make_visualization_loader(x_scaled, data.y, selected_indices, config)
    sample_weights = collect_se_channel_weights(model, se_loader, device)
    if sample_weights:
        aggregated, row_labels = aggregate_se_weights(
            sample_weights,
            labels,
            domains,
            data.label_names,
            source_domains,
            target_domain,
        )
        plot_se_channel_weights(
            aggregated,
            row_labels,
            result_dir / "se_channel_weights.png",
        )
        np.savez_compressed(
            result_dir / "se_channel_weights.npz",
            row_labels=np.asarray(row_labels, dtype=str),
            **{name.replace(" ", "_").lower(): values for name, values in aggregated.items()},
        )
        outputs["se_channel_weights"] = result_dir / "se_channel_weights.png"
        outputs["se_channel_weights_data"] = result_dir / "se_channel_weights.npz"

    if config.get("model") == "sensor_gat_cdan":
        # 使用与PCA相同的分层抽样；真实标签只用于评估性抽样，不参与训练或构图。
        domain_attention = []
        counts = []
        model.eval()
        with torch.no_grad():
            for source_group in (True, False):
                selected = selected_indices[np.isin(domains, source_domains) == source_group]
                group_loader = _make_visualization_loader(x_scaled, data.y, selected, config)
                sums = np.zeros((2, model.num_sensors, model.num_sensors), dtype=np.float64)
                count = 0
                for batch_x, _ in group_loader:
                    weights = model.extract_attention_weights(batch_x.to(device))
                    sums += np.stack([value.mean(dim=1).sum(dim=0).cpu().numpy() for value in weights])
                    count += len(batch_x)
                if count == 0:
                    raise ValueError("图注意力可视化需要源域和目标域均有样本")
                domain_attention.append(sums / count)
                counts.append(count)
        # 相似度从最佳检查点读取，不依赖可删除的中间结果文件，也不重新拟合。
        checkpoint = torch.load(checkpoint_dir / "best.pt", map_location="cpu")
        similarity = checkpoint["graph_similarity"].cpu().numpy()
        adjacency = model.adjacency.cpu().numpy()
        attention = np.stack(domain_attention)
        plot_sensor_graph(similarity, adjacency, attention, result_dir)
        np.savez_compressed(result_dir / "graph_attention.npz", similarity=similarity, adjacency=adjacency,
                            attention=attention, domain_names=np.asarray(["source", "target"]),
                            sample_counts=np.asarray(counts), sample_ids=sample_ids,
                            source_train=checkpoint["source_train_indices"])
        outputs.update(sensor_graph=result_dir / "sensor_graph.png", graph_attention=result_dir / "graph_attention.png",
                       graph_attention_data=result_dir / "graph_attention.npz")
    return outputs


def generate_run_figures(
    result_dir: str | Path,
    *,
    max_samples: int = 3000,
    device_name: str = "auto",
    include_tsne: bool = True,
) -> dict[str, Path]:
    """从一个已完成实验目录重新生成所有适用的论文图。"""

    result_dir = Path(result_dir)
    config = load_yaml(result_dir / "config.yaml")
    history = load_json(result_dir / "history.json")
    metrics = load_json(result_dir / "metrics.json")
    data = load_prepared(CACHE_PATHS[config["dataset"]])

    plot_history(history, result_dir / "training_curve.png")
    plot_confusion(
        metrics["target_metrics"]["confusion_matrix"],
        data.label_names,
        result_dir / "confusion_matrix.png",
        auto_complete=False,
    )
    outputs = {
        "training_curve": result_dir / "training_curve.png",
        "confusion_matrix": result_dir / "confusion_matrix.png",
        "confusion_matrix_normalized": result_dir / "confusion_matrix_normalized.png",
    }
    if config.get("model") == "sensor_gat_cdan":
        diagnostic_path = result_dir / "conditional_domain_diagnostics.png"
        plot_graph_domain_diagnostics(history, diagnostic_path)
        outputs["conditional_domain_diagnostics"] = diagnostic_path
    if config.get("model") in {
        "cnn_se_dann_rcca_rsp",
        "cnn_se_cdan_rsp_rcca",
    }:
        diagnostic_path = result_dir / "loss_diagnostics.png"
        plot_rcca_rsp_diagnostics(history, diagnostic_path)
        outputs["loss_diagnostics"] = diagnostic_path
    if config.get("model") in {"shared_dual_branch_dann_cdan", "independent_dual_encoder_dann_cdan"}:
        diagnostic_path = result_dir / "dual_domain_diagnostics.png"
        plot_dual_branch_diagnostics(history, diagnostic_path)
        outputs["dual_domain_diagnostics"] = diagnostic_path
    if config.get("model") in {
        "light_dual_encoder_cdan_e_sam",
        "light_dual_encoder_ce_sam",
        "light_dual_encoder_v2_cdan_e_sam",
    }:
        diagnostic_path = result_dir / "cdan_e_sam_diagnostics.png"
        plot_light_dual_diagnostics(history, diagnostic_path)
        outputs["cdan_e_sam_diagnostics"] = diagnostic_path
    outputs.update(
        generate_supplementary_figures(
            result_dir,
            max_samples=max_samples,
            device_name=device_name,
            include_tsne=include_tsne,
        )
    )
    return outputs


def generate_protocol_figures(
    summary_path: str | Path,
    *,
    protocol: str | None = None,
) -> tuple[Path, Path]:
    """从协议汇总 CSV 生成 Accuracy 和 Macro-F1 对比图。"""

    summary_path = Path(summary_path)
    summary = pd.read_csv(summary_path, encoding="utf-8-sig")
    protocol_name = protocol or summary_path.stem
    output_dir = PROJECT_ROOT / "results" / "protocol_figures" / protocol_name
    target_domains = None
    if protocol_name in {"uci_setting1", "uci_setting2", "twin_setting3"}:
        # 从实际协议配置补齐批次，而不是根据已有 CSV 猜测完整实验范围。
        protocol_config = load_config(Path("configs") / f"{protocol_name}.yaml")
        target_domains = [int(value) for value in protocol_config["target_domains"]]
    return plot_protocol_comparisons(
        summary, output_dir, protocol_name, target_domains=target_domains
    )


def _find_existing_result_dirs() -> list[Path]:
    """寻找所有具有完整配置、历史和指标文件的现有实验目录。"""

    required = ("config.yaml", "history.json", "metrics.json")
    result_dirs = []
    for config_path in (PROJECT_ROOT / "results").glob("*/*/*/config.yaml"):
        directory = config_path.parent
        if all((directory / name).exists() for name in required):
            result_dirs.append(directory)
    return sorted(result_dirs)


def main() -> None:
    """解析命令行参数并补画单次实验、全部实验或协议汇总图。"""

    parser = argparse.ArgumentParser(description="从已有实验结果生成论文图")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--result-dir", type=Path, help="单次实验结果目录")
    target.add_argument("--protocol-csv", type=Path, help="协议汇总 CSV")
    target.add_argument("--all-existing", action="store_true", help="补画 results 下全部已有实验")
    parser.add_argument("--protocol", help="协议名；默认使用 CSV 文件名")
    parser.add_argument("--max-samples", type=int, default=3000, help="降维图最多使用的样本数")
    parser.add_argument("--device", default="auto", help="auto、cpu 或 cuda")
    parser.add_argument("--skip-tsne", action="store_true", help="临时跳过耗时较长的 t-SNE")
    args = parser.parse_args()

    if args.protocol_csv is not None:
        outputs = generate_protocol_figures(args.protocol_csv, protocol=args.protocol)
        print("协议对比图：")
        for output in outputs:
            print(output)
        return

    result_dirs = _find_existing_result_dirs() if args.all_existing else [args.result_dir]
    if not result_dirs:
        raise FileNotFoundError("没有找到可以补画的已有实验结果")
    for result_dir in result_dirs:
        print(f"正在生成：{result_dir}")
        outputs = generate_run_figures(
            result_dir,
            max_samples=args.max_samples,
            device_name=args.device,
            include_tsne=not args.skip_tsne,
        )
        for output in outputs.values():
            print(f"  {output}")

    if args.all_existing:
        summary_dir = PROJECT_ROOT / "results" / "protocol_summaries"
        for summary_path in sorted(summary_dir.glob("*.csv")):
            outputs = generate_protocol_figures(summary_path)
            print(f"协议 {summary_path.stem}：")
            for output in outputs:
                print(f"  {output}")


if __name__ == "__main__":
    main()
