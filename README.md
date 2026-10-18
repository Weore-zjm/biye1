# 电子鼻数据漂移补偿项目

本项目使用 PyTorch 实现电子鼻气体分类与无监督域适应实验。当前支持 UCI 长期漂移数据和 Twin 板间漂移数据，模型从基础 CNN、DANN、CDAN 逐步扩展到 SE、双编码器、图注意力和候选 RCCA/RSP 损失。

项目的主要目标是比较不同漂移补偿方法在目标批次上的 Accuracy 和 Macro-F1。目标域真实气体标签不参与训练、早停、权重平均或超参数选择，只在训练完成后的最终评估中使用。

## 1. 环境与快速开始

推荐在 VS Code 中打开 `E:\Anaconda_test\graduation`，然后在集成终端执行命令。

```powershell
conda activate breath_ai
python --version
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

项目按 PyTorch 2.1.x 和 Python 3.10 维护。依赖记录在 `environment.yml` 和 `requirements.txt` 中。

第一次使用先准备缓存：

```powershell
python datasets/prepare_data.py --dataset all
```

运行 UCI 设置1的基础 CNN 和 DANN：

```powershell
python scripts/run_protocol.py --protocol uci_setting1 --models cnn dann
```

运行新的轻量双编码器 V2：

```powershell
python scripts/run_protocol.py --protocol uci_setting1 --models light_dual_encoder_v2_cdan_e_sam
```

如果没有先激活环境，可把命令改为：

```powershell
conda run --no-capture-output -n breath_ai python scripts/run_protocol.py --protocol uci_setting1 --models light_dual_encoder_v2_cdan_e_sam
```

## 2. 项目目录

```text
graduation/
├─ configs/       实验公共参数和三套协议
├─ data/          原始数据与预处理缓存
├─ datasets/      UCI、Twin解析和统一预处理入口
├─ models/        神经网络结构
├─ training/      各模型独立训练流程
├─ scripts/       一键协议、评估、预测、导出和补图
├─ utils/         数据加载、标准化、指标和绘图工具
├─ tests/         自动化回归测试
├─ checkpoints/   模型权重、标准化器和配置快照
└─ results/       指标、预测、特征和实验图
```

### 配置与数据文件

| 文件 | 作用 |
|---|---|
| `configs/base.yaml` | 随机种子、训练轮数、优化器及各模型专用参数 |
| `configs/uci_setting1.yaml` | UCI：B1 分别迁移到 B2～B10 |
| `configs/uci_setting2.yaml` | UCI：B1～Bk 迁移到 B(k+1) |
| `configs/twin_setting3.yaml` | Twin：B1 分别迁移到 B2～B5 |
| `datasets/prepare_data.py` | 统一生成 UCI/Twin 缓存 |
| `datasets/uci_dataset.py` | 解析 UCI LibSVM 数据并形成 `[N,16,8]` |
| `datasets/twin_dataset.py` | 从 Twin 曲线提取每传感器8项统计特征，形成 `[N,8,8]` |
| `data/README.md` | 原始数据应放置的位置及数据说明 |

标准化器只在源域训练子集上拟合，源域验证集和目标域不会参与均值、标准差的估计。

### 公共工具与脚本

| 文件 | 作用 |
|---|---|
| `utils/common.py` | 配置、随机种子、设备、数据加载、模型重建和协议CSV定点更新 |
| `utils/scaler.py` | 只用源域训练子集拟合标准化器 |
| `utils/metrics.py` | Accuracy、Precision、Recall、Macro-F1和预测 |
| `utils/visualization.py` | 训练曲线、混淆矩阵、协议对比图和模型诊断图 |
| `scripts/run_protocol.py` | 一键运行整套协议并逐组保存结果 |
| `scripts/evaluate.py` | 重新加载 `best.pt` 做评估 |
| `scripts/predict.py` | 导出逐样本预测 CSV |
| `scripts/export_features.py` | 导出128维共享特征 |
| `scripts/generate_figures.py` | 从已有权重和结果补画 PCA、t-SNE 等图 |

所有 `__init__.py` 均为空文件，只用于标记 Python 包。

## 3. 模型递进关系

项目包含12个模型结构文件，对外提供13个实验标识。`light_dual_encoder_ce_sam` 与 `light_dual_encoder_cdan_e_sam` 共用同一结构和训练文件，只是前者关闭域对抗，用作源域对照。

### 3.1 基础模型

| 实验标识 | 在前一个基础上增加什么 | 为什么这样做 |
|---|---|---|
| `cnn` | 三层 `Conv1d + BN + ReLU`，前两层池化，输出128维特征 | 建立不做漂移补偿的分类基线 |
| `dann` | 在 CNN 后增加 GRL 和全局域判别器 | 让共享特征难以区分源域与目标域 |
| `cdan` | 用“128维特征 × 类别概率”的条件表示替代全局域表示 | 在类别条件下对齐分布，减少不同类别被直接混合 |

公共分类器为 `128→64→类别数`，隐藏层后使用一层 BN。基础 DANN 域判别器为 `128→64→32→2`；条件域头的输入维度为 `128×类别数`。

### 3.2 SE 与 RCCA/RSP 消融模型

| 实验标识 | 在什么基础上增加什么 | 设计目的 |
|---|---|---|
| `cnn_se` | 在 CNN 三个卷积模块中加入 SELayer | 学习卷积特征通道的相对权重 |
| `cnn_se_dann` | `cnn_se` 加全局 DANN | 比较 SE 对基础域对抗的影响 |
| `cnn_se_dann_rcca_rsp` | `cnn_se_dann` 加 RCCA 与 RSP 候选损失 | 用可靠性、类别覆盖和类内半径约束条件对齐 |
| `cnn_se_cdan_rsp_rcca` | 自包含 CNN-SE，用条件外积实现 RCCA，并加入 RSP | 比较条件域表示与全局域表示下的候选损失 |

RCCA 是“可靠覆盖控制的条件域对齐”，RSP 是“半径容忍的类别结构保护”。它们属于实验性候选损失，不能仅依据设计推断一定提高目标域指标。

SE 热力图表示卷积特征通道权重，不等同于原始传感器重要性。

### 3.3 双分支、双编码器和图模型

| 实验标识 | 在什么基础上增加什么 | 设计目的 |
|---|---|---|
| `shared_dual_branch_dann_cdan` | 共享传感器 MLP 后分成均值汇聚和自注意力两支，并加入共享 SE | 同时提取总体响应与传感器关系，减少两套底层编码器的参数重复 |
| `independent_dual_encoder_dann_cdan` | 独立的多尺度 CNN-SE 编码器和传感器注意力编码器 | 让局部响应组合与全局传感器关系分别学习 |
| `sensor_gat_cdan` | 把传感器作为图节点，用源域训练子集相关性建立固定图，再做 GAT+CDAN | 显式研究稀疏传感器关系；图边只表示统计关联，不表示因果关系 |

`independent_dual_encoder_dann_cdan` 的分类特征由两支融合，但全局 DANN 和条件 CDAN 分别约束不同分支。因此它适合作为双编码器起点，不是最终的融合特征对齐方案。

### 3.4 轻量双编码器 CDAN+E+SAM

`models/light_dual_encoder_cdan_e_sam.py` 在独立双编码器基础上做了以下调整：

- 移除 SE，避免在小规模源域上继续增加通道门控容量。
- 注意力块由两层缩减为一层。
- 加入传感器编号嵌入，使注意力分支能够区分传感器位置。
- 用门控把 CNN 与注意力两路128维表示融合为最终128维特征。
- 只对最终融合特征使用一个 CDAN+E 条件域头。
- SAM只平滑源域分类风险，域判别器使用普通 SGD。
- 最后20%轮次做等权参数平均，不按“首次源域验证F1达到最高值”选权重。

该文件提供两个实验标识：

- `light_dual_encoder_ce_sam`：只使用源域 CE+SAM，是判断负迁移的结构匹配对照。
- `light_dual_encoder_cdan_e_sam`：在相同结构和训练预算上加入 CDAN+E。

### 3.5 轻量双编码器 V2 CDAN+E+SAM

`models/light_dual_encoder_v2_cdan_e_sam.py` 不是覆盖旧模型，而是在上述 CDAN+E+SAM 模型上新增的独立 V2。它只提供 `light_dual_encoder_v2_cdan_e_sam`，不再复制一个 V2 CE 对照。

V2 的新增修改和原因如下：

| 修改 | 具体实现 | 目的 |
|---|---|---|
| 分支尺度对齐 | CNN与注意力分支在门控前分别经过 `LayerNorm(128)` | 旧实验中两分支特征范数差异明显，防止门控主要受数值尺度支配 |
| 紧凑条件域头 | 从 `128K→128→64→32→2` 缩减为 `128K→64→32→2`，只保留一层BN | 降低域头容量，避免域判别器相对小数据集过强 |
| 温和类别平衡 | 源域训练 CE 使用 `count^-0.5` 权重，并归一化到均值1 | 缓解少数类别在源域和目标域持续不被识别的问题 |
| 更小SAM半径 | 默认 `rho` 从0.05降到0.01 | 减少小数据训练时过强参数扰动 |
| 调整特征学习率 | 默认从0.001调到0.003，域头仍为0.01 | 避免特征器更新远慢于域判别器 |

V2 仍保留多尺度残差 CNN、单层传感器身份注意力、门控融合、CDAN+E、20% CE 热身和最后20%权重平均。总参数量约16.8万，低于旧轻量模型约22.6万。

这些修改针对已观察到的训练现象，但目标域准确率是否提高必须通过固定协议和多随机种子实验验证。不得根据目标域标签为 B2～B10 分别挑选不同超参数。

## 4. 数据与实验协议

### UCI 长期漂移数据

- 13,910个样本，10个批次，6类气体。
- 原始128维特征重塑为 `[样本,16传感器,8特征]`。
- 设置1：`B1→B2`、`B1→B3`，直到 `B1→B10`。
- 设置2：`B1→B2`、`B1+B2→B3`，直到 `B1+…+B9→B10`。

### Twin 板间漂移数据

- 640条曲线，5块板，4类气体。
- 先用前50秒估计基线，再从每个传感器提取最大值、最小值、均值、标准差、归一化面积、斜率、归一化峰值时间和末段恢复残差。
- 输出形状为 `[样本,8传感器,8特征]`。
- 设置3：`B1→B2`、`B1→B3`、`B1→B4`、`B1→B5`。

UCI 某些目标批次缺少类别或类别严重不平衡。因此全局域对齐可能出现负迁移，必须同时观察逐类 Recall、Macro-F1 和匹配的源域对照，不能只看总体 Accuracy。

## 5. 运行实验

### 单组训练

基础模型 B1→B2：

```powershell
python training/train_cnn.py --config configs/uci_setting1.yaml --source B1 --target B2
python training/train_dann.py --config configs/uci_setting1.yaml --source B1 --target B2
python training/train_cdan.py --config configs/uci_setting1.yaml --source B1 --target B2
```

轻量双编码器 V2 B1→B2：

```powershell
python training/train_light_dual_encoder_v2_cdan_e_sam.py --config configs/uci_setting1.yaml --source B1 --target B2
```

临时覆盖训练轮数、随机种子或V2参数：

```powershell
python training/train_light_dual_encoder_v2_cdan_e_sam.py --config configs/uci_setting1.yaml --source B1 --target B2 --epochs 20 --seed 42 --domain-loss-weight 0.1 --class-balance-power 0.5
```

`--class-balance-power 0` 表示不平衡，`0.5` 是默认平方根逆频率，`1` 是完整逆频率。

### 一键运行完整协议

```powershell
python scripts/run_protocol.py --protocol uci_setting1 --models light_dual_encoder_v2_cdan_e_sam
python scripts/run_protocol.py --protocol uci_setting2 --models light_dual_encoder_v2_cdan_e_sam
python scripts/run_protocol.py --protocol twin_setting3 --models light_dual_encoder_v2_cdan_e_sam
```

一次运行多个模型：

```powershell
python scripts/run_protocol.py --protocol uci_setting1 --models cnn dann cdan cnn_se cnn_se_dann
```

当前可用实验标识：

```text
cnn
dann
cdan
cnn_se
cnn_se_dann
cnn_se_dann_rcca_rsp
cnn_se_cdan_rsp_rcca
shared_dual_branch_dann_cdan
independent_dual_encoder_dann_cdan
sensor_gat_cdan
light_dual_encoder_ce_sam
light_dual_encoder_cdan_e_sam
light_dual_encoder_v2_cdan_e_sam
```

不传 `--models` 时仍只运行 `cnn dann`，避免意外启动全部耗时实验。

## 6. 评估、预测、特征与补图

以下命令以 V2 的 UCI B1→B2 为例：

```powershell
python scripts/evaluate.py --checkpoint-dir checkpoints/uci/light_dual_encoder_v2_cdan_e_sam/B1_to_B2
python scripts/predict.py --checkpoint-dir checkpoints/uci/light_dual_encoder_v2_cdan_e_sam/B1_to_B2
python scripts/export_features.py --checkpoint-dir checkpoints/uci/light_dual_encoder_v2_cdan_e_sam/B1_to_B2 --domains B1 B2
python scripts/generate_figures.py --result-dir results/uci/light_dual_encoder_v2_cdan_e_sam/B1_to_B2
```

单组实验通常产生：

- `training_curve.png`：训练/验证损失、验证 Macro-F1、学习率。
- `confusion_matrix.png`：计数混淆矩阵。
- `confusion_matrix_normalized.png`：按真实类别归一化的混淆矩阵。
- `pca.png`、`tsne.png`：按气体类别和域着色的二维投影。
- `embedding_coordinates.csv`：PCA/t-SNE实际使用样本的坐标。
- 模型专用诊断图：域损失、域准确率、GRL强度、熵权重或门控均值。
- `se_channel_weights.png`：仅SE模型生成。
- 图邻接和注意力图：仅 `sensor_gat_cdan` 生成。

协议对比图保存在：

```text
results/protocol_figures/<协议名>/accuracy_comparison.png
results/protocol_figures/<协议名>/macro_f1_comparison.png
```

## 7. 权重、结果与CSV更新规则

单组实验使用独立目录：

```text
checkpoints/<数据集>/<模型>/<源域>_to_<目标域>/
results/<数据集>/<模型>/<源域>_to_<目标域>/
```

检查点目录保存 `best.pt`、`last.pt`（适用时）、`scaler.joblib` 和配置快照。结果目录保存指标JSON、训练历史、逐样本预测、特征和图片。

协议汇总文件位于：

```text
results/protocol_summaries/<协议名>.csv
```

唯一键为：

```text
protocol + model + source_domains + target_domain
```

同一模型、协议和迁移任务再次运行时，只更新对应行；修改随机种子后也会覆盖该行。其他模型和其他目标批次保持不变。若要正式汇总多个随机种子的 `mean±std`，需要另建逐 seed 明细表，不能使用当前定点更新表代替。

## 8. 训练规则与实验公平性

- 基础模型默认使用 SGD、动量0.9、初始学习率0.01和多项式衰减。
- `patience: 0` 表示完整训练，不提前停止。
- DANN/CDAN 的目标域标签以占位值进入数据加载器，真实类别不进入训练损失。
- 轻量双编码器使用独立的特征优化器和域头优化器，具体学习率以配置快照为准。
- 权重平均、BN重新估计和模型保存均只依赖源域训练数据。
- 同一比较中的训练轮数、数据划分、随机种子和域权重必须预先固定。
- 不能根据目标域最终指标逐批次挑选超参数，否则结果不再是严格的无监督域适应评估。

## 9. 测试

运行全部测试：

```powershell
python -m pytest -p no:cacheprovider -q
```

只测试V2和一键协议入口：

```powershell
python -m pytest tests/test_light_dual_encoder_v2_cdan_e_sam.py tests/test_protocol_runner.py -p no:cacheprovider -q
```

测试覆盖输入形状、GRL、条件概率停止梯度、BN统计隔离、源域类别权重、SAM参数恢复、严格权重加载、协议编排和CSV定点更新。测试通过只说明实现按约定运行，不代表模型在所有目标批次上一定优于基线。
