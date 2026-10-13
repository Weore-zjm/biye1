# 实验结果目录

## 单组实验

路径：`<dataset>/<model>/<source>_to_<target>/`。

主要文件包括 `config.yaml`、`history.json`、`metrics.json`、`predictions.csv`、`split_indices.npz`、`target_features.npz`，以及训练曲线、两种混淆矩阵、PCA/t-SNE 和坐标 CSV。SE 模型另有通道权重热力图与 NPZ；方案A另有 `loss_diagnostics.png`。

`metrics.json` 中的 `target_metrics` 是目标域最终评价。训练曲线中的验证 F1 是源域模型选择指标，不能代替目标域效果。

## 协议汇总与对比图

- `protocol_summaries/<protocol>.csv`：每组实验完成后定点更新。
- `protocol_figures/<protocol>/`：Accuracy 和 Macro-F1 对比图。
- `_diagnostics/`：本地排障结果，不与正式实验混合比较。

CSV 唯一键为 `protocol + model + source_domains + target_domain`，不包含随机种子。改 seed 重跑会更新同模型同域组合，其他模型和目标域行不变。保留多种子结果需另行归档。

这里只存结果，不存模型权重。结果中可能保留旧结构实验：上传前检查配置和训练预算，不能将不同版本混合解释为同一对照实验。
