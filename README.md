# CNN、DANN、CDAN、SELayer 与方案A损失电子鼻漂移补偿项目

这是一个适合继续修改为毕业设计的基础项目。项目包含普通 CNN、基础 DANN、基础 CDAN、两个独立的 SELayer 消融基线，以及单独的方案A候选损失实验。方案A尚未经过完整实验验证，不能预先表述为有效改进。

## 1. 项目结构

```text
graduation/
├─ README.md
├─ environment.yml
├─ requirements.txt
├─ .gitignore
├─ configs/
├─ models/
├─ training/
├─ utils/
├─ datasets/
├─ scripts/
├─ tests/
├─ data/
├─ checkpoints/
└─ results/
```

所有 `__init__.py` 都是空文件，仅用于表示对应目录是 Python 包。

## 2. 每个文件的作用

### 根目录

| 文件 | 作用 |
|---|---|
| `README.md` | 说明项目结构、文件作用、运行命令和输出结果。 |
| `environment.yml` | 记录 `breath_ai` Conda 环境及 PyTorch 2.1 等依赖。 |
| `requirements.txt` | 使用 pip 检查或安装辅助依赖。 |
| `.gitignore` | 忽略缓存、训练权重和运行结果。 |

### `configs/`：实验配置

| 文件 | 作用 |
|---|---|
| `configs/base.yaml` | 学习率、epoch、batch size、随机种子、早停等公共参数。 |
| `configs/uci_setting1.yaml` | UCI 设置1：B1 分别迁移到 B2～B10。 |
| `configs/uci_setting2.yaml` | UCI 设置2：前面多个批次作为源域，下一个批次作为目标域。 |
| `configs/twin_setting3.yaml` | Twin 设置3：板 B1 分别迁移到板 B2～B5。 |

### `models/`：神经网络模型

| 文件 | 作用 |
|---|---|
| `models/__init__.py` | 空文件。 |
| `models/cnn.py` | 三层 `Conv1d + BN + ReLU + Pooling` 骨干和普通 CNN 分类模型。 |
| `models/cnn_dann.py` | CNN-DANN 模型，同时包含 GRL、系数调度和域判别器。 |
| `models/cnn_cdan.py` | 基础 CNN-CDAN，使用类别概率与64维特征的外积作为条件域判别输入。 |
| `models/cnn_se.py` | 一维 SELayer、带三层 SE 的 CNN 骨干和分类模型。 |
| `models/cnn_se_dann.py` | 使用 SE 骨干、GRL 和域判别器的 CNN+SELayer+DANN。 |
| `models/cnn_se_dann_loss.py` | 使用 SE 骨干、共享条件域头并为 RCCA/RSP 提供接口的方案A模型。 |

`models/cnn.py` 是以后修改主干网络时最主要的文件。模型输入统一为：

```text
[批次大小, 传感器数量, 每个传感器8项特征]
```

UCI 使用16个传感器，Twin 使用8个传感器，同一个 CNN 均可处理。

默认训练优化参数为：

```yaml
learning_rate: 0.01
momentum: 0.9
lr_decay_gamma: 10.0
lr_decay_power: 0.75
```

所有模型都使用 SGD 优化器。学习率在每个训练批次后根据整体训练进度 `p` 衰减：`lr = 0.01 / (1 + 10p)^0.75`，其中 `p` 从0逐渐增加到1。SELayer 默认使用 `se_reduction: 8`，所有 SE 层均位于 BatchNorm 后、ReLU 前，采用直接乘法加权。

本项目中的基础 CDAN 使用原论文的多线性条件方式：将 `softmax` 类别概率与深度特征做外积，再送入域判别器。类别概率在该条件映射处停止梯度。不使用熵条件，因此它是 CDAN 基线而不是 `CDAN+E`。

### `training/`：完整训练流程

| 文件 | 作用 |
|---|---|
| `training/__init__.py` | 空文件。 |
| `training/train_cnn.py` | 普通 CNN 的加载数据、训练、验证、早停、测试和保存流程。 |
| `training/train_dann.py` | DANN 的源域分类、域对抗训练、验证、测试和保存流程。 |
| `training/train_cdan.py` | CDAN 的源域分类、条件域对抗训练、验证、测试和保存流程。 |
| `training/train_cnn_se.py` | CNN+SELayer 独立完整训练流程，不导入或调用 `train_cnn.py`。 |
| `training/train_cnn_se_dann.py` | CNN+SELayer+DANN 独立完整训练流程，不导入或调用 `train_dann.py`。 |
| `training/train_cnn_se_dann_loss.py` | 方案A的独立训练流程，包含 CE 热身、EMA、RCCA、RSP、验证、保存和评估。 |

所有训练文件都可以直接运行。原有训练入口保持原来的实现；新增方案A使用独立文件，不调用或修改基础 SE-DANN 训练。DANN、CDAN、SE-DANN和方案A中目标域气体标签均不参加训练或模型选择。

方案A总目标为 `源域CE + 0.3×RCCA + 0.1×RSP`。前10%训练步骤只使用源域CE，之后使用EMA参考模型产生参考概率、源域类别原型和90%分位类内半径。RCCA表示可靠覆盖控制的条件域对齐，RSP表示半径容忍的类别结构保护；二者属于待实验检验的候选设计，不是已经验证的算法结论。

方案A主要配置如下，全部可以在 YAML 中修改：

| 配置 | 默认值 | 含义 |
|---|---:|---|
| `loss_warmup_ratio` | 0.1 | 只训练源域CE的步骤比例。 |
| `ema_decay` | 0.99 | EMA参考模型的参数衰减系数。 |
| `domain_loss_weight` | 0.3 | RCCA在总目标中的权重。 |
| `rsp_loss_weight` | 0.1 | RSP在总目标中的权重。 |
| `prototype_quantile` | 0.9 | 来源类内平方距离的半径分位数。 |
| `confidence_temperature` | 1.0 | 学生和EMA类别概率使用的共同温度。 |
| `reliability_js_temperature` | 0.1 | 学生与EMA预测稳定性温度。 |
| `reliability_radius_temperature` | 2.0 | 来源几何支持的衰减温度。 |
| `target_rsp_max_weight` | 0.25 | 目标RSP随进度爬坡后的最大内部权重。 |

### `utils/`：公共辅助工具

| 文件 | 作用 |
|---|---|
| `utils/__init__.py` | 空文件。 |
| `utils/common.py` | 配置读写、随机种子、设备、数据划分、模型加载和协议 CSV 定点更新。 |
| `utils/scaler.py` | 标准化工具，只在源域训练子集上拟合。 |
| `utils/metrics.py` | Accuracy、Precision、Recall、F1、混淆矩阵、验证和预测。 |
| `utils/visualization.py` | 绘制训练三联图、方案A诊断图、两种混淆矩阵、特征分布图、协议对比图和 SE 权重热力图。 |

### `datasets/`：数据处理

| 文件 | 作用 |
|---|---|
| `datasets/__init__.py` | 空文件。 |
| `datasets/prepare_data.py` | 统一预处理入口，可处理 UCI、Twin 或两者。 |
| `datasets/uci_dataset.py` | 读取已解压的 UCI LibSVM 数据并整理为 `[13910,16,8]`。 |
| `datasets/twin_dataset.py` | 读取640条 Twin 曲线，进行基线校正并提取 `[640,8,8]` 特征。 |

Twin 每个传感器提取8项特征：最大值、最小值、均值、标准差、归一化面积、线性斜率、归一化峰值时间和恢复残差。

### `scripts/`：批量实验和独立功能入口

| 文件 | 作用 |
|---|---|
| `scripts/__init__.py` | 空文件。 |
| `scripts/run_protocol.py` | 一键运行 CNN、DANN、CDAN、SE 或方案A模型的完整实验协议。 |
| `scripts/generate_figures.py` | 从已有实验权重和结果补画 PCA、t-SNE、归一化混淆矩阵、协议对比图及适用的 SE 热力图。 |
| `scripts/evaluate.py` | 重新加载已有模型并评估目标域。 |
| `scripts/predict.py` | 导出每个样本的真实类别和预测类别 CSV。 |
| `scripts/export_features.py` | 导出模型提取的64维特征，用于 PCA、t-SNE 或后续算法。 |

### `tests/`：自动检查

| 文件 | 作用 |
|---|---|
| `tests/__init__.py` | 空文件。 |
| `tests/test_models.py` | 检查 CNN/DANN/CDAN/SE 输出形状、SE 权重、CDAN 条件映射和 GRL。 |
| `tests/test_datasets.py` | 检查数据数量、输入形状、Twin 特征和标准化防泄漏。 |
| `tests/test_scheme_a_loss.py` | 检查 EMA、可靠权重、RSP 边界、梯度路径和目标标签隔离。 |
| `tests/test_training.py` | 检查 DANN/CDAN/SE-DANN 损失和目标标签隔离。 |
| `tests/test_summary.py` | 检查协议汇总只更新唯一键对应行，其他模型结果保持不变。 |
| `tests/test_visualization.py` | 检查归一化、分层抽样、PCA/t-SNE、协议缺失点和动态 SE 权重提取。 |

### 数据和输出目录

| 路径 | 作用 |
|---|---|
| `data/README.md` | 原始数据和缓存的单独说明。 |
| `data/raw/uci/` | 已解压的10个 UCI `batch*.dat` 文件。 |
| `data/raw/twin/` | 已解压的640条 Twin TXT 曲线。 |
| `data/processed/` | 预处理后可直接训练的 NPZ 缓存和 JSON 说明。 |
| `checkpoints/<数据集>/<模型>/<实验>/` | 最佳权重、标准化器和训练配置。 |
| `results/<数据集>/<模型>/<实验>/` | 指标、预测、特征、训练曲线、两种混淆矩阵、PCA、t-SNE 和适用的 SE 热力图。 |
| `results/protocol_figures/<协议>/` | 各目标批次 Accuracy 与 Macro-F1 模型对比图。 |

## 3. 环境检查

先进入项目目录：

```powershell
cd E:\Anaconda_test\graduation
```

下面命令中的 `conda run --no-capture-output -n breath_ai` 表示在 `breath_ai` 环境中运行，并把中文训练日志直接显示在当前终端；`--no-capture-output` 可避免 Windows 下 Conda 捕获中文输出时出现编码错误。

检查 `breath_ai` 中的 PyTorch：

```powershell
conda run --no-capture-output -n breath_ai python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

这条命令不会训练模型，只会显示 PyTorch 版本以及 CUDA 是否可用。项目要求 PyTorch 保持为 `2.1.x`。

如有缺少的辅助库，可执行：

```powershell
conda run --no-capture-output -n breath_ai python -m pip install -r requirements.txt
```

### 在 VS Code 中使用

1. 用 VS Code 打开 `E:\Anaconda_test\graduation` 文件夹。
2. 按 `Ctrl+Shift+P`，搜索并选择 `Python: Select Interpreter`。
3. 选择 `breath_ai`；如果列表中没有，就手动选择 `E:\Anaconda\envs\breath_ai\python.exe`。
4. 在 VS Code 菜单中选择“终端 → 新建终端”。
5. 如果终端开头已经显示 `(breath_ai)`，后续命令可以直接写成 `python ...`。

例如，在已经激活 `breath_ai` 的 VS Code 终端中，UCI B1→B2 的 DANN 命令可以简写为：

```powershell
python training/train_dann.py --config configs/uci_setting1.yaml --source B1 --target B2
```

一键运行完整 UCI Setting 1 可以简写为：

```powershell
python scripts/run_protocol.py --protocol uci_setting1
```

如果 VS Code 终端没有激活环境，则使用本文后面的完整 `conda run --no-capture-output -n breath_ai ...` 命令。

## 4. 数据预处理命令

只处理 UCI：

```powershell
conda run --no-capture-output -n breath_ai python datasets/prepare_data.py --dataset uci
```

这条命令读取 `data/raw/uci/`，生成 `data/processed/uci_drift.npz`。

只处理 Twin：

```powershell
conda run --no-capture-output -n breath_ai python datasets/prepare_data.py --dataset twin
```

同时处理两套数据：

```powershell
conda run --no-capture-output -n breath_ai python datasets/prepare_data.py --dataset all
```

修改数据处理代码后，如果要强制重建已有缓存，在最后增加 `--force`。

## 5. 单组实验：UCI 第1批次到第2批次

普通 CNN：

```powershell
conda run --no-capture-output -n breath_ai python training/train_cnn.py --config configs/uci_setting1.yaml --source B1 --target B2
```

基础 DANN：

```powershell
conda run --no-capture-output -n breath_ai python training/train_dann.py --config configs/uci_setting1.yaml --source B1 --target B2
```

基础 CDAN：

```powershell
conda run --no-capture-output -n breath_ai python training/train_cdan.py --config configs/uci_setting1.yaml --source B1 --target B2
```

CNN+SELayer：

```powershell
conda run --no-capture-output -n breath_ai python training/train_cnn_se.py --config configs/uci_setting1.yaml --source B1 --target B2
```

CNN+SELayer+DANN：

```powershell
conda run --no-capture-output -n breath_ai python training/train_cnn_se_dann.py --config configs/uci_setting1.yaml --source B1 --target B2
```

CNN+SELayer+DANN+方案A：

```powershell
conda run --no-capture-output -n breath_ai python training/train_cnn_se_dann_loss.py --config configs/uci_setting1.yaml --source B1 --target B2
```

参数含义：

| 参数 | 含义 |
|---|---|
| `--config configs/uci_setting1.yaml` | 使用 UCI 设置1的数据与训练配置。 |
| `--source B1` | 第1批次作为有标签源域。 |
| `--target B2` | 第2批次作为需要漂移补偿的目标域。 |
| `train_cnn.py` | 目标域数据不参加训练，只进行最终测试。 |
| `train_dann.py` | 目标域输入参加域对抗，但目标域气体标签不参加训练。 |
| `train_cdan.py` | 目标域输入参加条件域对抗，但目标域气体标签不参加训练。 |
| `train_cnn_se.py` | 独立的 SE-CNN 流程，只使用源域标签训练。 |
| `train_cnn_se_dann.py` | 独立的 SE-DANN 流程，目标域标签不参加训练。 |
| `train_cnn_se_dann_loss.py` | 独立的方案A流程；目标输入参加无监督适应，目标真实标签只用于最终评估。 |

运行结果分别保存在：

```text
checkpoints/uci/cnn/B1_to_B2/
results/uci/cnn/B1_to_B2/
checkpoints/uci/dann/B1_to_B2/
results/uci/dann/B1_to_B2/
checkpoints/uci/cdan/B1_to_B2/
results/uci/cdan/B1_to_B2/
checkpoints/uci/cnn_se/B1_to_B2/
results/uci/cnn_se/B1_to_B2/
checkpoints/uci/cnn_se_dann/B1_to_B2/
results/uci/cnn_se_dann/B1_to_B2/
checkpoints/uci/cnn_se_dann_loss/B1_to_B2/
results/uci/cnn_se_dann_loss/B1_to_B2/
```

快速检查完整流程时可在命令末尾增加 `--epochs 1`。

## 6. 一键运行完整协议

### 完整 UCI Setting 1

```powershell
conda run --no-capture-output -n breath_ai python scripts/run_protocol.py --protocol uci_setting1
```

这条命令会自动完成：

```text
B1 → B2
B1 → B3
B1 → B4
B1 → B5
B1 → B6
B1 → B7
B1 → B8
B1 → B9
B1 → B10
```

默认先后运行普通 CNN 和 DANN，共18组训练。只运行 DANN：

```powershell
conda run --no-capture-output -n breath_ai python scripts/run_protocol.py --protocol uci_setting1 --models dann
```

只运行普通 CNN：

```powershell
conda run --no-capture-output -n breath_ai python scripts/run_protocol.py --protocol uci_setting1 --models cnn
```

只运行基础 CDAN：

```powershell
conda run --no-capture-output -n breath_ai python scripts/run_protocol.py --protocol uci_setting1 --models cdan
```

运行两个 SE 模型：

```powershell
conda run --no-capture-output -n breath_ai python scripts/run_protocol.py --protocol uci_setting1 --models cnn_se cnn_se_dann
```

只运行完整方案A：

```powershell
conda run --no-capture-output -n breath_ai python scripts/run_protocol.py --protocol uci_setting1 --models cnn_se_dann_loss
```

先用每组1个 epoch 检查完整批量流程：

```powershell
conda run --no-capture-output -n breath_ai python scripts/run_protocol.py --protocol uci_setting1 --models dann --epochs 1
```

完整协议汇总保存在 `results/protocol_summaries/uci_setting1.csv`。批量协议和各单次训练命令会按 `protocol + model + source_domains + target_domain` 定点更新对应行；修改 seed 后只覆盖同一模型、同一域组合的行，其他模型结果不变。

每组训练完成后会自动生成适用的论文图。`cnn_se`、`cnn_se_dann` 和 `cnn_se_dann_loss` 除通用图外还会生成 SELayer 权重热力图；绘图代码通过模型中的 `channel_weights()` 接口动态发现 SE 层。方案A另外生成损失贡献与可靠覆盖诊断图。完整协议还会在每组结束后更新 Accuracy 和 Macro-F1 对比折线图。

其他协议：

```powershell
conda run --no-capture-output -n breath_ai python scripts/run_protocol.py --protocol uci_setting2
conda run --no-capture-output -n breath_ai python scripts/run_protocol.py --protocol twin_setting3
```

## 7. 评估、预测和特征导出

重新评估 UCI B1→B2 的 DANN：

```powershell
conda run --no-capture-output -n breath_ai python scripts/evaluate.py --checkpoint-dir checkpoints/uci/dann/B1_to_B2
```

导出目标域预测：

```powershell
conda run --no-capture-output -n breath_ai python scripts/predict.py --checkpoint-dir checkpoints/uci/dann/B1_to_B2 --domains B2
```

导出源域和目标域的64维特征：

```powershell
conda run --no-capture-output -n breath_ai python scripts/export_features.py --checkpoint-dir checkpoints/uci/dann/B1_to_B2 --domains B1 B2
```

## 8. 论文实验图

单次训练完成后，实验结果目录会自动包含：

```text
training_curve.png                 训练/验证损失、验证 Macro-F1、学习率
confusion_matrix.png               目标域计数型混淆矩阵
confusion_matrix_normalized.png    按真实类别逐行归一化的混淆矩阵
pca.png                            源域与目标域64维特征的 PCA 图
tsne.png                           与 PCA 使用相同样本的 t-SNE 图
embedding_coordinates.csv          两种降维坐标及对应样本、类别和批次
se_channel_weights.png             三层 SE 卷积通道权重，仅 SE 模型生成
se_channel_weights.npz             热力图对应的平均权重数值，仅 SE 模型生成
loss_diagnostics.png               CE/RCCA/RSP贡献及可靠覆盖诊断，仅方案A生成
```

SELayer 热力图中的32、64、128个通道是 CNN 学到的卷积特征通道，不是原始电子鼻传感器。目标域真实标签只用于训练结束后的最终评估和绘图，不参加训练、早停或最佳模型选择。

已经完成的单次实验不需要重新训练，可以补画全部图：

```powershell
conda run --no-capture-output -n breath_ai python scripts/generate_figures.py --result-dir results/uci/cnn_se/B1_to_B2
```

补画 `results/` 下全部已有实验：

```powershell
conda run --no-capture-output -n breath_ai python scripts/generate_figures.py --all-existing
```

根据已有协议汇总表单独生成 Accuracy 和 Macro-F1 对比图：

```powershell
conda run --no-capture-output -n breath_ai python scripts/generate_figures.py --protocol-csv results/protocol_summaries/uci_setting1.csv
```

PCA、t-SNE 和 SE 图默认最多使用3000个样本。超过上限时按照“批次×气体类别”分层抽样，固定使用实验 seed，并把实际样本与坐标写入 CSV。调试绘图流程时可以临时增加 `--skip-tsne`；正式实验默认生成 t-SNE。

协议对比折线图使用颜色、点形和线型共同区分模型。某模型缺少一个目标批次时，该位置保留为空，不会在缺失点两侧错误连线。

## 9. 自动测试

```powershell
conda run --no-capture-output -n breath_ai python -m pytest -q
```

自动测试不会运行完整训练，主要用于确认数据、模型形状、SELayer、GRL、独立损失接口、CSV 定点更新和绘图数据处理。

## 10. 可视化设计参考

可视化实现参考以下科学图表可复现性与避免误导原则：

Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065
