# CNN、DANN、CDAN、SELayer 与 RCCA/RSP 电子鼻漂移补偿项目

这是一个使用 PyTorch 2.1 的电子鼻无监督漂移补偿实验项目，运行环境为 `breath_ai`。本机工作目录为 `E:\Anaconda_test\graduation`；克隆到其他目录后，在自己的项目根目录执行命令即可。项目包含普通 CNN、基础 DANN、基础 CDAN、SELayer 消融模型、RCCA+RSP 候选损失实验，以及四个完全自包含的独立模型。

最终目标是提高漂移目标域的气体识别 Accuracy 和 Macro-F1；源域验证用于选择权重，不代替目标域效果。RCCA/RSP 及新增 FC/BN 网络头均需要公平对照验证，不能预先表述为有效改进。

当前共有十个模型文件，均输出128维分类特征，并使用“两层FC＋一层BN”分类头。前七个模型使用CNN/SE-CNN骨干；共享双分支使用MLP响应汇聚与注意力关系表示，独立双编码器使用多尺度残差CNN-SE和注意力分别编码再融合。新增传感器图模型采用固定源域统计图与两层GAT。所有域判别器输出源域/目标域两个logits；不同结构的权重须分别训练。

## 1. 项目结构

```text
graduation/
├─ README.md
├─ environment.yml
├─ requirements.txt
├─ .gitignore
├─ pytest.ini                   正式测试发现范围和真实数据标记
├─ configs/
├─ models/
├─ training/
├─ utils/
├─ datasets/
├─ scripts/
├─ tests/
└─ data/
   ├─ README.md
   └─ raw/
      ├─ uci/.gitkeep
      └─ twin/.gitkeep
```

所有 `__init__.py` 都是空文件，仅用于表示对应目录是 Python 包。
`checkpoints/`、`results/`、真实数据、论文、毕业报告、本地工作记录和临时目录可保留在本机，但不纳入 Git。

## 2. 每个文件的作用

### 根目录

| 文件 | 作用 |
|---|---|
| `README.md` | 说明项目结构、文件作用、运行命令和输出结果。 |
| `environment.yml` | 记录 `breath_ai` Conda 环境及 PyTorch 2.1 等依赖。 |
| `requirements.txt` | 使用 pip 检查或安装辅助依赖。 |
| `.gitignore` | 使用根目录白名单，只允许项目源码、配置、测试、环境说明和数据占位文件进入 Git。 |
| `pytest.ini` | 默认只发现 `tests/`，避免扫描临时目录；注册 `real_data` 标记。 |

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
| `models/.gitkeep` | 本地目录占位文件；当前 `models/` 已有源码，保留或删除均不影响模型运行。 |
| `models/__init__.py` | 空文件。 |
| `models/cnn.py` | 三层 `Conv1d + BN + ReLU + Pooling` 骨干和普通 CNN 分类模型。 |
| `models/cnn_dann.py` | CNN-DANN 模型，同时包含 GRL、系数调度和域判别器。 |
| `models/cnn_cdan.py` | 基础 CNN-CDAN，使用类别概率与128维特征的外积作为条件域判别输入。 |
| `models/cnn_se.py` | 一维 SELayer、带三层 SE 的 CNN 骨干和分类模型。 |
| `models/cnn_se_dann.py` | 使用 SE 骨干、GRL 和域判别器的 CNN+SELayer+DANN。 |
| `models/cnn_se_dann_rcca_rsp.py` | 使用 SE 骨干、共享条件域头并为 RCCA/RSP 提供接口的 RCCA+RSP 候选损失模型。 |
| `models/cnn_se_cdan_rsp_rcca.py` | 完全自包含的 CNN+SE+CDAN+RCCA+RSP；在本文件内独立实现 CNN、SE、GRL、调度和多线性映射。 |
| `models/shared_dual_branch_dann_cdan.py` | 完全自包含的共享逐传感器MLP、共享SE、响应/关系双分支、全局DANN和条件CDAN模型。 |
| `models/independent_dual_encoder_dann_cdan.py` | 完全自包含的多尺度残差CNN-SE与注意力独立编码器、融合分类、全局DANN及条件CDAN。 |
| `models/sensor_gat_cdan.py` | 自包含的源域统计构图、两层图注意力、128维投影、分类器和条件CDAN。 |

`models/cnn.py` 是修改普通 CNN 及复用该骨干模型时的主要文件；完全自包含的 `cnn_se_cdan_rsp_rcca.py` 拥有自己的骨干，修改它不会自动同步到其他模型。模型输入统一为：

```text
[批次大小, 传感器数量, 每个传感器8项特征]
```

UCI 使用16个传感器，Twin 使用8个传感器，同一个 CNN 均可处理。

### 当前模型结构

| 模型标识 | 模型类 / 文件 | 训练目标 |
|---|---|---|
| `cnn` | `CNN1D` / `models/cnn.py` | 源域分类 CE。 |
| `dann` | `CNNDANN` / `models/cnn_dann.py` | 源域 CE＋基础域对抗损失。 |
| `cdan` | `CNNCDAN` / `models/cnn_cdan.py` | 源域 CE＋多线性条件域对抗损失，不含熵条件。 |
| `cnn_se` | `CNNSE` / `models/cnn_se.py` | 带 SE 的源域分类 CE。 |
| `cnn_se_dann` | `CNNSEDANN` / `models/cnn_se_dann.py` | 带 SE 的源域 CE＋基础域对抗损失。 |
| `cnn_se_dann_rcca_rsp` | `CNNSEDANNRCCARSP` / `models/cnn_se_dann_rcca_rsp.py` | 带 SE 的源域 CE＋RCCA＋RSP（RCCA+RSP 候选损失）。 |
| `cnn_se_cdan_rsp_rcca` | `CNNSECDANRSPRCCA` / `models/cnn_se_cdan_rsp_rcca.py` | 自包含的带 SE 条件域对齐模型，训练目标同为源域 CE＋RCCA＋RSP。 |
| `shared_dual_branch_dann_cdan` | `SharedDualBranchDANNCDAN` / `models/shared_dual_branch_dann_cdan.py` | 自包含的双表示模型：源域 CE＋较弱全局 DANN＋关系分支条件 CDAN。 |
| `independent_dual_encoder_dann_cdan` | `IndependentDualEncoderDANNCDAN` / `models/independent_dual_encoder_dann_cdan.py` | CNN-SE和注意力各自独立编码，融合分类，CNN全局对抗及注意力条件对抗。 |
| `sensor_gat_cdan` | `SensorGATCDAN` / `models/sensor_gat_cdan.py` | 固定源域传感器图、两层GAT和源域CE＋条件域对抗；不含SE或全局域头。 |

两个RCCA/RSP模型使用相同的候选损失目标和主要训练规则；`cnn_se_cdan_rsp_rcca` 的新增价值是代码自包含和命名明确，不应把它与 `cnn_se_dann_rcca_rsp` 的结果差异直接解释为一种新的算法改进。

共享骨干的通道为 `8 → 32 → 64 → 128`。三层卷积均使用 BN 和 ReLU，前两层使用 MaxPool；全局平均池化后，经 `FC(128→128) → ReLU → Dropout` 得到统一的128维共享特征。以后替换骨干时，只要继续输出128维特征，分类器、域判别器和训练入口就不需要改变。SE 版本在每个卷积 BN 后、ReLU 前插入 SELayer，其他骨干层次不变。

十个模型的分类头统一为：

```text
128维共享特征 → FC(128→64) → BN(64) → ReLU → Dropout(0.3)
             → FC(64→类别数) → 类别 logits
```

普通 DANN 与 SE-DANN 的域判别头为：

```text
128维共享特征 → FC(128→64) → BN(64) → ReLU → Dropout(0.3)
              → FC(64→32) → BN(32) → ReLU → Dropout(0.3)
              → FC(32→2) → 源域/目标域 logits
```

CDAN 与两种 RCCA/RSP 模型必须保留条件表示，不能直接套用普通 DANN 的128维输入：

```text
UCI：条件表示(6×128=768) → FC(768→128) → BN(128) → ReLU → Dropout
                          → FC(128→64) → BN(64) → ReLU → Dropout
                          → FC(64→32) → ReLU → Dropout → FC(32→2)

Twin：条件表示(4×128=512) → FC(512→128) → 后续结构同上
```

分类输出层和域输出层都不加 BN、ReLU、Sigmoid 或 Softmax；分类与域损失均直接使用 logits 和 `CrossEntropyLoss`。域标签0表示源域、1表示目标域。Dropout 概率由配置控制。

共享双分支模型先用共享MLP `8→32→64` 变换每个传感器，再通过一层共享SE对64维学习特征通道加权。SE沿有效传感器求均值，使用 `64→8→64→Sigmoid` 生成通道权重并直接相乘，默认 `se_reduction: 8`。响应分支对加权token求均值得到 `zr[64]`，关系分支经过两个“2头注意力＋残差＋LayerNorm＋64→128→64前馈网络”后求均值得到 `za[64]`，两者拼接为128维分类特征。全局域头为 `64→64→32→2`，仅第一个64维FC后使用一层BN；条件域头输入 `outer(za, stopgrad(p))`，UCI/Twin维度分别为384/256，使用 `条件维度→128→64→32→2` 和两层BN。两个域头分别对拼接后的源/目标批次执行一次前向。该模型支持有效传感器掩码，不使用传感器身份编码。

本轮保留MLP是因为旧版B1→B6的源域训练准确率约99.95%、验证F1为1.0，已有足够的源域拟合能力；其目标准确率仅14.04%，不能据此认定MLP容量不足。旧版还把1943/2300个目标样本预测为氨气，最佳权重停在第21轮、GRL平均值约0.0295，说明跨域泛化和模型选择时机也需要后续对照。本轮同时加入共享SE与全局域头BN，保留原来的选权重规则；新成绩变化不能单独归因于SE，也不预先承诺改善。

独立双编码器的两路参数不共享，同一份源域或目标域样本均经过两路。CNN分支含两个多尺度残差块：并行1/3/5卷积各输出16、32通道，拼接后用1×1卷积融合为32、64通道，依次执行BN、SE、捷径相加、ReLU和MaxPool(2)。捷径为不含BN的1×1卷积；全局池化后投影64→128。卷积轴是传感器位置，不是时间，不预设相邻传感器有物理相关性。

注意力分支使用独立的共享逐传感器MLP `8→32→64`、两个2头自注意力块和 `64→128→64` 前馈层，均值池化后投影64→128；仅CNN分支加入SE。两路128维拼接成256维，再经 `Linear(256→128)→ReLU→Dropout` 融合。第一版处理完整固定阵列，不提供缺传感器掩码或身份编码。

独立模型分类头 `128→64→K` 含一层BN；CNN全局域头 `128→64→32→2` 含一层BN；注意力条件域头 `128K→128→64→32→2` 含两层BN，UCI/Twin条件输入为768/512维。分类器概率在外积处停止梯度。CNN骨干BN和分类BN仅源域更新；两个域头各对拼接双域表示前向一次。配置和指标JSON记录总参数量及两个编码器参数量，用于容量对照，不能把额外容量直接解释成机制收益。

前七个CNN系列模型导出的128维特征来自骨干投影；共享双分支来自 `zr` 与 `za` 的拼接；独立双编码器来自256→128融合瓶颈。这些都不是分类头的64维隐藏层。SELayer 内部的两层 FC 属于通道权重模块，不属于气体分类器。

默认训练优化参数为：

```yaml
learning_rate: 0.01
momentum: 0.9
lr_decay_gamma: 10.0
lr_decay_power: 0.75
```

所有模型都使用 SGD 优化器。学习率在每个训练批次后根据整体训练进度 `p` 衰减：`lr = 0.01 / (1 + 10p)^0.75`，其中 `p` 从0逐渐增加到1。SELayer 默认使用 `se_reduction: 8`，所有 SE 层均位于 BatchNorm 后、ReLU 前，采用直接乘法加权。

本项目中的基础 CDAN 使用原论文的多线性条件方式：将 `softmax` 类别概率与深度特征做外积，再送入域判别器。类别概率在该条件映射处停止梯度。不使用熵条件，因此它是 CDAN 基线而不是 `CDAN+E`。

模型文件并非全部互相独立。`cnn.py`、`cnn_se.py`、`cnn_se_cdan_rsp_rcca.py`、`shared_dual_branch_dann_cdan.py` 和 `independent_dual_encoder_dann_cdan.py` 不导入其他模型文件；其余模型会复用已有骨干、GRL、SE 或条件映射组件。这种复用不影响正常运行，但不满足“每个模型单文件完全自包含”的定义。

训练表中的“独立流程”只表示训练脚本不调用另一个训练脚本，不代表其对应模型文件一定自包含；模型代码的独立性以上一段为准。

### `training/`：完整训练流程

| 文件 | 作用 |
|---|---|
| `training/__init__.py` | 空文件。 |
| `training/train_cnn.py` | 普通 CNN 的加载数据、训练、验证、早停、测试和保存流程。 |
| `training/train_dann.py` | DANN 的源域分类、域对抗训练、验证、测试和保存流程。 |
| `training/train_cdan.py` | CDAN 的源域分类、条件域对抗训练、验证、测试和保存流程。 |
| `training/train_cnn_se.py` | CNN+SELayer 独立完整训练流程，不导入或调用 `train_cnn.py`。 |
| `training/train_cnn_se_dann.py` | CNN+SELayer+DANN 独立完整训练流程，不导入或调用 `train_dann.py`。 |
| `training/train_cnn_se_dann_rcca_rsp.py` | RCCA+RSP 候选损失的独立训练流程，包含 CE 热身、EMA、RCCA、RSP、验证、保存和评估。 |
| `training/train_cnn_se_cdan_rsp_rcca.py` | 自包含新模型的独立训练流程；不导入旧训练脚本，仅从对应新模型模块读取网络和 BN 状态工具。 |
| `training/train_shared_dual_branch_dann_cdan.py` | 双分支模型的独立训练流程；实现纯 CE 热身、全局/条件域对齐、验证、保存和评估。 |
| `training/train_independent_dual_encoder_dann_cdan.py` | 独立双编码器完整训练流程，不导入其他训练入口；目标训练加载器使用占位类别标签。 |
| `training/train_sensor_gat_cdan.py` | 独立完成源域划分、标准化、构图、GAT训练、验证、保存、最终评估和自动出图。 |

十个训练入口都提供命令行接口，两个RCCA/RSP训练文件及共享/独立双路训练文件均不调用其他训练入口。目标气体标签不参与无监督域适配训练或模型选择。所有训练入口检查源域与目标域不重叠。

DANN、CDAN、SE-DANN 和两种 RCCA/RSP 模型保留三层骨干 BN。每步先提取源域特征，由源域训练批次更新骨干运行统计；提取目标域特征时，临时让骨干 BN 使用源域运行统计，并在退出后恢复原模式。已有模型复用 `models/cnn.py` 中的工具；自包含新模型在自己的训练文件中独立实现同样的状态切换。这个操作保留目标域对抗梯度，不冻结骨干参数或改变 Dropout 模式。

新增分类头 BN 只由源域训练前向更新。CDAN 和两种 RCCA/RSP 实现需要计算目标类别概率，其目标分类前向也临时复用源域运行统计；参考 EMA 模型始终处于评估模式。DANN/SE-DANN 在双域训练接口中只计算源域分类结果。普通 CNN、CNN+SE 只用源域训练，最终评估时所有 BN 使用保存的运行统计。

两域特征（RCCA 为全局/条件域表示）合并后只执行一次域判别器前向，域头的两层 BN 使用混合批统计；不对源域和目标域分别执行域头 BN。`tests/test_backbone_bn.py`、`tests/test_fc_heads.py` 和新模型专项测试检查骨干及分类头的统计隔离、目标梯度、EMA 同步及异常后的模式恢复。

两种 RCCA/RSP 实现的当前总目标均为 `源域CE + 0.3×RCCA + 0.1×RSP`。前20%训练步骤只使用源域CE，之后使用EMA参考模型产生参考概率、源域类别原型和90%分位类内半径。RCCA表示可靠覆盖控制的条件域对齐，负责按可靠性和类别覆盖控制源/目标域对齐；RSP表示半径容忍的类别结构保护，允许合理类内变化并处罚越界或异类间隔违反。二者属于待实验检验的候选设计，不是已经验证的算法结论。

RCCA/RSP 的纯 CE 热身轮次只记录指标，不参与最终最佳权重选择，也不累计早停次数。第一轮实际完成完整损失优化后，以源域验证 Macro-F1 初始化最佳模型和早停监控；跨越热身边界的混合轮次也符合条件。之后连续 `patience` 轮没有严格提高才停止，`patience: 0` 表示跑满训练。目标域真实标签不参与这一过程。

保存 RCCA/RSP 最佳检查点时，会复制当前 EMA，在副本上仅用源域训练子集重新计算原型、半径和有效类别，保证这些参照量与保存的 EMA 参数及 BN 缓冲处于同一坐标状态。`reference_statistics_global_step` 记录快照步数；此操作不改变在线 EMA、训练参照或随机序列。EMA 参数更新及缓冲同步包含新增分类头和域头 BN。不提供断点续训功能。

当前统一网络头没有改变三层卷积结构、GRL、SGD、学习率调度或 RCCA/RSP 的热身及最佳权重选择规则。域判别使用双 logit 交叉熵，与当前两类域输出一致；正式对比应统一使用当前结构重新训练。

共享双分支和独立双编码器读取相同的 `dual_branch_*` 参数：当前前10%步骤仅优化源域CE，之后加入 `0.1×全局域损失＋0.3×条件域损失`，GRL在剩余步骤内渐增。两种域损失先分别对源/目标域求均值，再各占一半。纯热身轮次不参与最佳权重选择或早停；跨越边界且实际执行域对齐的轮次可参与。两个模型均按源域验证Macro-F1选择权重，不按目标成绩挑轮次。

公共配置读取顺序为：`configs/base.yaml` → 指定协议YAML → 命令行覆盖。当前公共默认值为 `seed: 42`、`epochs: 200`、`val_size: 0.2`、`batch_size: 128`、`dropout: 0.3`、`weight_decay: 0.0001`、`device: auto`、`patience: 30`；Twin协议覆盖为 `batch_size: 20`。

`patience: 0` 跑满指定轮数；例如改成 `patience: 20`，则源域验证 Macro-F1 连续20轮没有严格提高时提前停止。即使跑满，最终评估仍加载验证 F1 最佳权重，不是最后一轮。FC 后的 BN 在训练模式要求每批至少两个样本，正式实验保持 `batch_size ≥ 2`；默认数据加载器在必要时丢弃末尾的单样本训练批次，评估可使用单样本。

域对抗与 RCCA/RSP 相关主要配置如下。`domain_loss_weight` 是所有域对抗模型共享的全局配置：DANN、CDAN 和 SE-DANN 将其作为域分类损失权重，两种 RCCA/RSP 模型将其作为 RCCA 权重；修改该值会同时影响这些模型。其余表中参数仅由两个 RCCA/RSP 训练入口读取：

| 配置 | 默认值 | 含义 |
|---|---:|---|
| `loss_warmup_ratio` | 0.2 | 只训练源域CE的步骤比例。 |
| `ema_decay` | 0.99 | EMA参考模型的参数衰减系数。 |
| `domain_loss_weight` | 0.3 | 所有域对抗模型共享的域损失权重；在两个 RCCA/RSP 候选模型中对应 RCCA 权重。 |
| `rsp_loss_weight` | 0.1 | RSP在总目标中的权重。 |
| `prototype_quantile` | 0.9 | 来源类内平方距离的半径分位数。 |
| `confidence_temperature` | 1.0 | 学生和EMA类别概率使用的共同温度。 |
| `reliability_js_temperature` | 0.1 | 学生与EMA预测稳定性温度。 |
| `reliability_radius_temperature` | 2.0 | 来源几何支持的衰减温度。 |
| `target_rsp_max_weight` | 0.25 | 目标RSP随进度爬坡后的最大内部权重。 |

共享双分支与独立双编码器共同读取以下配置，不影响其余八个模型：

| 配置 | 默认值 | 含义 |
|---|---:|---|
| `dual_branch_global_domain_weight` | 0.1 | 响应分支全局域损失权重。 |
| `dual_branch_conditional_domain_weight` | 0.3 | 关系分支条件域损失权重。 |
| `dual_branch_warmup_ratio` | 0.1 | 共享双分支及独立双编码器仅优化源域CE的步骤比例。 |

共享双分支模型同样读取 `se_reduction`；该参数也影响其他SE模型。训练与统一加载使用相同的缩减率，SE仅在共享MLP后使用一次。

独立双编码器同样读取 `se_reduction`，仅在CNN分支的32、64通道残差块中使用两次SE，注意力分支不使用SE。

### `utils/`：公共辅助工具

| 文件 | 作用 |
|---|---|
| `utils/__init__.py` | 空文件。 |
| `utils/common.py` | 配置读写、随机种子、设备、数据划分、模型加载和协议 CSV 定点更新。 |
| `utils/scaler.py` | 标准化工具，只在源域训练子集上拟合。 |
| `utils/metrics.py` | Accuracy、Precision、Recall、F1、混淆矩阵、验证和预测。 |
| `utils/visualization.py` | 绘制训练三联图、RCCA/RSP诊断图、两种混淆矩阵、特征分布图、协议对比图和 SE 权重热力图。 |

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
| `scripts/run_protocol.py` | 一键运行十个模型的完整实验协议，并在单组绘图失败时继续训练后续任务。 |
| `scripts/generate_figures.py` | 从已有实验权重和结果补画 PCA、t-SNE、归一化混淆矩阵、协议对比图及适用的 SE 热力图。 |
| `scripts/evaluate.py` | 重新加载已有模型并评估目标域。 |
| `scripts/predict.py` | 导出每个样本的真实类别和预测类别 CSV。 |
| `scripts/export_features.py` | 导出模型提取的128维共享特征，用于 PCA、t-SNE 或后续算法。 |

### `tests/`：自动检查

| 文件 | 作用 |
|---|---|
| `tests/__init__.py` | 空文件。 |
| `tests/test_models.py` | 检查 CNN/DANN/CDAN/SE 输出形状、SE 权重、CDAN 条件映射和 GRL。 |
| `tests/test_datasets.py` | 检查数据数量、输入形状、Twin 特征和标准化防泄漏。 |
| `tests/test_cnn_se_dann_rcca_rsp.py` | 检查共享组件版 RCCA/RSP 的 EMA、可靠权重、RSP 边界、梯度路径和目标标签隔离。 |
| `tests/test_training.py` | 检查 DANN/CDAN/SE-DANN 损失和目标标签隔离。 |
| `tests/test_summary.py` | 检查协议汇总只更新唯一键对应行，其他模型结果保持不变。 |
| `tests/test_visualization.py` | 检查归一化、分层抽样、PCA/t-SNE、协议缺失点和动态 SE 权重提取。 |
| `tests/test_backbone_bn.py` | 检查源域骨干统计隔离、目标域梯度和 BN 模式恢复。 |
| `tests/test_training_regressions.py` | 检查混合域头、GRL 梯度、域重叠拒绝、CSV 更新和 RCCA+RSP 候选损失权重选择。 |
| `tests/test_fc_heads.py` | 检查统一 FC/BN 层次、分类头统计、EMA 同步及已有模型的真实 UCI 训练/加载/导出/绘图流程。 |
| `tests/test_protocol_runner.py` | 检查十模型一键编排、三套协议源域构造和绘图失败后的继续训练与重试。 |
| `tests/test_cnn_se_cdan_rsp_rcca.py` | 检查自包含模型的导入隔离、形状、SE/GRL/条件映射、RSP边界和端到端保存加载。 |
| `tests/test_shared_dual_branch_dann_cdan.py` | 检查双分支模型的独立性、掩码、注意力、GRL、BN、平衡域损失、热身和严格加载。 |
| `tests/test_independent_dual_encoder_dann_cdan.py` | 检查独立编码器、残差、SE、两路域梯度、BN、平衡域损失和热身检查点选择。 |
| `tests/test_sensor_gat_cdan.py` | 检查源域构图、GAT、邻接buffer、BN、梯度、CSV及真实UCI/Twin工具链。 |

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
| `results/protocol_summaries/<协议>.csv` | 按模型和源域→目标域定点更新的指标汇总。 |
| `tmp/` | 本地调试脚本和测试临时输出，不是正式权重或指标目录。 |
| `.local/work_logs/` | 已完成任务的本地记录归档，不参与训练、不提交。 |
| `论文/`、`毕业报告的其他事宜/` | 文献、损失研究、开题报告与分析材料，不被训练入口自动读取。 |
| `skill_inventory/` | 本地技能清单和整理记录，不是模型依赖。 |

除 `data/README.md` 和 `data/raw/uci/`、`data/raw/twin/` 中两个受版本控制的 `.gitkeep` 占位文件外，本节中的数据、输出及研究资料目录均为本地目录，不上传到 Gitee。`models/.gitkeep`、`data/processed/.gitkeep` 和 `checkpoints/.gitkeep` 是当前工作区中的本地占位文件，不影响运行，也不属于上述两个原始数据目录占位文件。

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

如果本机 Conda 启动器提示 `Access is denied`，但环境解释器本身可运行，可在 PowerShell 中直接指定同一环境：

```powershell
& "E:\Anaconda\envs\breath_ai\python.exe" training/train_dann.py --config configs/uci_setting1.yaml --source B1 --target B2
```

这不是换环境，而是直接运行 `breath_ai` 中的 Python；若你的 Conda 安装位置不同，请使用实际解释器路径。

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

UCI 原文件已经是每样本128个提取好的特征，预处理解析 LibSVM、将类别编号从1～6映射到0～5，按16个传感器、每个8项特征重塑，并保存批次和样本编号；不额外平滑、取对数或裁剪。

Twin 使用前50秒均值作为基线，计算相对响应，主要在50～150秒响应段提取最大值、最小值、均值、标准差、按时间积分的归一化面积、线性斜率、归一化峰值时间和末段恢复残差。积分和斜率使用实际时间戳。

训练时先按源域的“批次×类别”拆分训练/验证集，仅在源域训练子集拟合 `StandardScaler`，再用同一标准化器转换源域验证和目标域。标准化器保存在权重目录中，评估、预测与绘图继续复用。当前缓存为 UCI `[13910,16,8]`（10批、6类）和 Twin `[640,8,8]`（5板、4类）。修改网络头不需要重建缓存；额外稳健变换需另做对照，不能预设会提高目标域成绩。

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

CNN+SELayer+DANN+RCCA+RSP（候选损失）：

```powershell
conda run --no-capture-output -n breath_ai python training/train_cnn_se_dann_rcca_rsp.py --config configs/uci_setting1.yaml --source B1 --target B2
```

完全自包含的 CNN+SE+CDAN+RCCA+RSP：

```powershell
conda run --no-capture-output -n breath_ai python training/train_cnn_se_cdan_rsp_rcca.py --config configs/uci_setting1.yaml --source B1 --target B2
```

完全自包含的共享双分支 DANN+CDAN：

```powershell
conda run --no-capture-output -n breath_ai python training/train_shared_dual_branch_dann_cdan.py --config configs/uci_setting1.yaml --source B1 --target B2
```

独立双编码器CNN-SE＋注意力：

```powershell
conda run --no-capture-output -n breath_ai python training/train_independent_dual_encoder_dann_cdan.py --config configs/uci_setting1.yaml --source B1 --target B2
```

各训练入口会保存适用的训练曲线、混淆矩阵和模型专用诊断图，并通过统一补图工具生成 PCA、t-SNE 及适用的 SE 通道权重图。

参数含义：

| 参数 | 含义 |
|---|---|
| `--config configs/uci_setting1.yaml` | 使用 UCI 设置1的数据与训练配置。 |
| `--source B1` | 第1批次作为有标签源域。 |
| `--target B2` | 第2批次作为需要漂移补偿的目标域。 |
| `--epochs 100` | 临时覆盖训练轮数，不修改 YAML。 |
| `--batch-size 128` | 临时覆盖训练批次大小；含 BN 的训练不使用1。 |
| `--learning-rate 0.01` | 临时覆盖初始学习率。 |
| `--seed 99` | 临时覆盖随机种子；不会自动保留旧种子的输出。 |
| `--device cpu` / `--device cuda` | 指定运行设备，默认自动选择。 |
| `train_cnn.py` | 目标域数据不参加训练，只进行最终测试。 |
| `train_dann.py` | 目标域输入参加域对抗，但目标域气体标签不参加训练。 |
| `train_cdan.py` | 目标域输入参加条件域对抗，但目标域气体标签不参加训练。 |
| `train_cnn_se.py` | 独立的 SE-CNN 流程，只使用源域标签训练。 |
| `train_cnn_se_dann.py` | 独立的 SE-DANN 流程，目标域标签不参加训练。 |
| `train_cnn_se_dann_rcca_rsp.py` | 独立的 RCCA+RSP 候选损失流程；目标输入参加无监督适应，目标真实标签只用于最终评估。 |
| `train_cnn_se_cdan_rsp_rcca.py` | 自包含模型的独立流程；目标输入参加 RCCA/RSP 无监督适应，目标真实标签只用于最终评估。 |
| `train_shared_dual_branch_dann_cdan.py` | 自包含双分支流程；目标输入参加全局与条件域对抗，目标真实标签只用于最终评估。 |
| `train_independent_dual_encoder_dann_cdan.py` | 自包含双编码器完整流程，独立输出目录，目标真实标签仅用于最终评估。 |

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
checkpoints/uci/cnn_se_dann_rcca_rsp/B1_to_B2/
results/uci/cnn_se_dann_rcca_rsp/B1_to_B2/
checkpoints/uci/cnn_se_cdan_rsp_rcca/B1_to_B2/
results/uci/cnn_se_cdan_rsp_rcca/B1_to_B2/
checkpoints/uci/shared_dual_branch_dann_cdan/B1_to_B2/
results/uci/shared_dual_branch_dann_cdan/B1_to_B2/
checkpoints/uci/independent_dual_encoder_dann_cdan/B1_to_B2/
results/uci/independent_dual_encoder_dann_cdan/B1_to_B2/
```

快速检查完整流程时可在命令末尾增加 `--epochs 1`。

注意：正常命令的一轮检查也会写入相同实验目录和协议 CSV，不要用它覆盖已经完成的正式训练。如需保留多次结果，运行前先复制对应权重、结果目录和汇总表；本项目目前不是多版本实验数据库。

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

只运行完整的 RCCA+RSP 候选损失模型：

```powershell
conda run --no-capture-output -n breath_ai python scripts/run_protocol.py --protocol uci_setting1 --models cnn_se_dann_rcca_rsp
```

只运行完全自包含的 RCCA/RSP 模型：

```powershell
conda run --no-capture-output -n breath_ai python scripts/run_protocol.py --protocol uci_setting1 --models cnn_se_cdan_rsp_rcca
```

只运行共享双分支 DANN+CDAN：

```powershell
conda run --no-capture-output -n breath_ai python scripts/run_protocol.py --protocol uci_setting1 --models shared_dual_branch_dann_cdan
```

只运行独立双编码器：

```powershell
python scripts/run_protocol.py --protocol uci_setting1 --models independent_dual_encoder_dann_cdan
```

该命令适用于已激活 `breath_ai` 的VS Code终端；也可添加上文的Conda命令前缀。设置2、Twin设置3仅需替换协议名。

先用每组1个 epoch 检查完整批量流程：

```powershell
conda run --no-capture-output -n breath_ai python scripts/run_protocol.py --protocol uci_setting1 --models dann --epochs 1
```

完整协议汇总保存在 `results/protocol_summaries/uci_setting1.csv`。批量协议和各单次训练命令会按 `protocol + model + source_domains + target_domain` 定点更新对应行；修改 seed 后只覆盖同一模型、同一域组合的行，其他模型结果不变。

每组训练完成后会自动生成适用的论文图。四个原CNN系列SE模型、共享双分支和独立双编码器均生成SELayer热力图；公共工具动态发现SE层。原CNN系列显示三层卷积通道，共享双分支显示一层64维MLP通道，独立双编码器显示两层32/64维CNN通道。两个RCCA/RSP模型另有专用诊断图；共享双分支和独立双编码器生成双域损失、平衡域准确率和对抗强度诊断图。协议每完成一组更新Accuracy和Macro-F1对比图。

如果某一组的 PCA、t-SNE、SE 图或协议对比图临时生成失败，一键入口会记录错误并继续后续训练，在全部训练结束后统一重试一次；重试仍失败时命令返回错误并列出对应实验目录，不会把“训练完成”误报成“所有图均完成”。

其他协议：

```powershell
conda run --no-capture-output -n breath_ai python scripts/run_protocol.py --protocol uci_setting2
conda run --no-capture-output -n breath_ai python scripts/run_protocol.py --protocol twin_setting3
```

当前 YAML 和协议代码实际运行范围为：

| 协议 | 源域→目标域 | 每个模型的实验数 |
|---|---|---:|
| `uci_setting1` | B1→B2、B3……B10 | 9 |
| `uci_setting2` | B1+B2→B3；B1+B2+B3→B4；……；B1……B9→B10 | 8 |
| `twin_setting3` | B1→B2、B3、B4、B5 | 4 |

`uci_setting2.yaml` 当前从目标 B3 开始，不包含 B1→B2；上表按实际配置说明，不自动增加实验。全部协议每个模型共21组。`--models` 可填写多个标识，例如运行全部十个模型：

```powershell
conda run --no-capture-output -n breath_ai python scripts/run_protocol.py --protocol uci_setting1 --models cnn dann cdan cnn_se cnn_se_dann cnn_se_dann_rcca_rsp cnn_se_cdan_rsp_rcca shared_dual_branch_dann_cdan independent_dual_encoder_dann_cdan sensor_gat_cdan
```

### 协议 CSV 定点更新规则

唯一键是 `protocol + model + source_domains + target_domain`，`seed` 不属于唯一键。CSV 字段为：

```text
protocol, model, source_domains, target_domain, seed,
accuracy, macro_precision, macro_recall, macro_f1
```

例如第一次运行 CNN 和 DANN 的 B1→B2 后，再以 `--seed 99` 运行 CNN：只更新 CNN 的 B1→B2 行，DANN 行不动；CNN 的其他目标批次也不动。新模型/域组合追加行，当前键的旧重复行合并为更新后的一行。每组完成后通过临时文件原子替换 CSV，已完成的批量结果在后续训练中断时保留。

单次训练的 `main()` 与一键协议都会写汇总；评估、预测、特征导出和独立补图不更新汇总指标。汇总更新与权重目录都不是多种子归档，保留多随机种子结果需要自行复制归档。原子替换不等于并发写入锁，请不要同时运行多个进程更新同一协议 CSV。

## 7. 评估、预测和特征导出

本节三个脚本通过 `utils/common.py` 中的 `build_model()` 重建模型，支持当前全部十个模型，包括 `shared_dual_branch_dann_cdan`。

重新评估 UCI B1→B2 的 DANN：

```powershell
conda run --no-capture-output -n breath_ai python scripts/evaluate.py --checkpoint-dir checkpoints/uci/dann/B1_to_B2
```

导出目标域预测：

```powershell
conda run --no-capture-output -n breath_ai python scripts/predict.py --checkpoint-dir checkpoints/uci/dann/B1_to_B2 --domains B2
```

导出源域和目标域的128维共享特征：

```powershell
conda run --no-capture-output -n breath_ai python scripts/export_features.py --checkpoint-dir checkpoints/uci/dann/B1_to_B2 --domains B1 B2
```

## 8. 论文实验图

已接入统一加载器的十个模型，在单次训练或完整协议结束后会自动补齐：

```text
training_curve.png                 训练/验证损失、验证 Macro-F1、学习率
confusion_matrix.png               目标域计数型混淆矩阵
confusion_matrix_normalized.png    按真实类别逐行归一化的混淆矩阵
pca.png                            源域与目标域128维特征的 PCA 图
tsne.png                           与 PCA 使用相同样本的 t-SNE 图
embedding_coordinates.csv          两种降维坐标及对应样本、类别和批次
se_channel_weights.png             SE学习特征通道：原CNN三层，共享一路，独立CNN两层
se_channel_weights.npz             热力图对应的平均权重数值，仅 SE 模型生成
loss_diagnostics.png               CE/RCCA/RSP贡献及可靠覆盖诊断，RCCA/RSP模型生成
dual_domain_diagnostics.png        全局/条件域损失、域准确率和对抗强度，共享双分支/独立双编码器生成
```

SELayer热力图中的通道是学习特征：原CNN系列为三层32/64/128维卷积通道，共享双分支为一层64维MLP通道，独立双编码器为两层32/64维CNN通道。它们都不是原始传感器权重。目标真实标签只用于最终评估和绘图。

已经完成的兼容实验不需要重新训练，可以补画全部图：

前提是权重与当前模型结构兼容，且配置、标准化器、历史和指标文件完整。旧版单层分类头权重不能通过当前代码补画特征图，应使用对应旧代码或重新训练。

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

PCA、t-SNE 和 SE 图默认最多使用3000个样本。超过上限时按照“批次×气体类别”分层抽样，固定使用实验 seed，并把实际样本与坐标写入 CSV。PCA/t-SNE 双面板使用相同坐标范围和等比例坐标轴，避免横纵轴拉伸造成视觉误判；坐标不会为了好看而裁剪。调试绘图流程时可以临时增加 `--skip-tsne`；正式实验默认生成 t-SNE。

协议对比折线图使用颜色、点形和线型共同区分模型。官方协议按照 YAML 中的完整目标批次补齐横轴，已有的额外批次也保留。缺失指标使用 `NaN` 留空，即使所有模型都没有 B3、只有 B2 和 B4，也不会跨过 B3 连线。自定义协议不提供完整目标列表时，仍按已有批次绘制。

## 9. 自动测试

```powershell
conda run --no-capture-output -n breath_ai python -m pytest tests -q
```

自动测试不运行完整200轮协议，主要确认数据、模型形状、SELayer、注意力、GRL、损失隔离、CSV 定点更新和绘图。部分集成测试执行少量训练；`test_fc_heads.py` 验证已注册模型的真实 UCI 流程，三个自包含模型各有独立专项测试，检查组件隔离、训练、保存、严格加载和工具接入。测试输出位于 pytest 临时目录，不修改正式协议汇总；2026-10-15加入独立双编码器后，在 `breath_ai` 中最终完整运行结果为152项通过。正式缩减率默认8，隔离加载测试临时使用4以验证参数可配置，不修改正式配置。

`pytest.ini` 将默认发现范围限定为 `tests/`，因此在根目录直接运行 `python -m pytest` 也不会扫描 `tmp/` 或毕业材料。真实数据测试使用 `real_data` 标记，缺少相应 NPZ 时会显示跳过；只运行不依赖真实数据的测试：

```powershell
conda run --no-capture-output -n breath_ai python -m pytest -m "not real_data"
```

跳过不等于完成真实数据验证。完整验收前仍需准备数据并运行全部测试。

## 10. 权重兼容与实验边界

2026-10-15共享双分支模型增加共享SE及全局域头BN。此前该模型的权重与当前结构不兼容，评估或补图会因严格加载缺失参数而失败，需用旧代码读取或重新训练。本次不迁移或删除历史实验；以后使用相同命令重跑时，原规则会覆盖该模型对应权重、结果和CSV行。

128维共享特征、双 logit 域输出以及 CDAN 条件域头改变了 `state_dict` 的参数尺寸及层次。当前 `load_saved_run()` 严格加载十个已注册模型的当前结构，不自动转换旧权重。不要使用 `strict=False` 随意忽略缺失参数后当成已训练模型。

2026-10-13 已按用户要求停止跟踪 `checkpoints/`、`results/` 及其他非源码资料；这些文件仍可保留在本地，但不会出现在当前 Gitee 版本中。Git 历史中的旧实验产物仍可通过历史提交恢复，但不应再与当前结构结果混用。以后以相同模型/域组合运行会在本地生成或覆盖 `best.pt`、配置、标准化器、指标、预测和图，并定点更新本地 CSV 行。

新实验配置把项目内的 `checkpoint_dir` 与 `result_dir` 保存为相对路径，移动项目后仍能评估、预测和补图；加载旧配置时，如果旧绝对路径已经失效，会根据当前权重或结果目录回退定位。

目标真实标签只用于最终指标与结束后的可视化，不用于训练损失、逐轮最佳权重选择、早停或阈值调节。源域验证 F1 提高、域判别器准确率提高或降维图看起来混合，都不能单独证明漂移补偿有效。论文结论应以统一预处理、训练预算与模型选择规则下的目标域 Accuracy、Macro-F1、多批次及多种子结果为依据。

原始输入特征的极端值并不一定是解析错误；当前数据处理不提供完整异常值质量审计或自动稳健变换。项目也没有 GUI、自动断点续训或多进程汇总锁。图表使用固定种子和分层抽样，协议缺失点不插值；这些是展示与复现措施，不是训练技巧。

## 11. 提交到 Gitee

按当前交付要求，Gitee 只保留 `models/`、`scripts/`、`configs/`、`utils/`、`datasets/`、`tests/`、`training/`、根目录说明与环境文件，以及 `data/README.md` 和两个原始数据目录占位文件。数据集、模型权重、标准化器、实验结果、论文、毕业材料、本地缓存、调试目录、工作记录和密钥均不上传。另一台电脑可按 [data/README.md](data/README.md) 获取两套官方数据并重新预处理。

`.gitignore` 采用严格白名单，新增根目录或资料目录默认不会进入 Git。公开数据或代码前仍需检查传播权限、隐私和许可证要求。

## 传感器图注意力＋CDAN：第十个独立模型

### 结构与固定构图

每个样本独立表示为传感器图：UCI为16节点、Twin为8节点，每节点8项现有统计特征，不需要原始时间曲线。先划分源域训练/验证集，标准化器仅拟合源域训练数据，再只用该训练切片构图：对每项特征沿样本维计算传感器间Pearson相关，取绝对值后对8项特征平均。每节点选择相似度大于0的前3个其他节点，随后无向化并加入自环；最终邻居数可能大于3。零方差相关按0处理，并列时按节点编号排序，无有效邻居只保留自环。

同次实验所有源/目标样本共享固定图，不按样本或训练轮次重建。设置2按每组源域训练子集分别拟合。图边仅是源域统计关联，不代表物理连线、因果关系或跨漂移稳定性；不使用验证集、目标输入或目标标签拟合图。

结构为共享节点MLP `8→32→64`、两层2头加性GAT（每头32维，拼接64维，残差＋LayerNorm＋ELU）、节点均值池化及 `64→128` 投影。分类器为 `128→64→K`，64维后一个BN。条件域表示为 `outer(z, stopgrad(softmax(logits)))`，UCI768维、Twin512维；域头为 `128K→128→64→32→2`，128和64维后各一个BN。图编码部分无BN；不加入SE、RCCA/RSP、额外全局域头或身份编码。

总损失为 `CE＋graph_domain_loss_weight×条件域交叉熵`，源/目标域各占一半。前10%步骤仅CE，之后GRL在剩余步骤渐增；纯热身轮次不参与最佳权重选择和早停。目标类别仅在最终评估使用，目标训练加载器使用占位标签。分类器BN只由源域更新，条件域头对拼接双域一次前向。SGD、动量、学习率及衰减沿用公共配置；历史学习率记录为每轮优化器实际使用值的均值。

新增配置仅由本模型读取，旧配置项保持原值：

| 配置 | 默认 | 含义 |
|---|---:|---|
| `graph_neighbors` | 3 | 无向化之前每节点最多选择的其他近邻数，节点不足时自动截断。 |
| `graph_warmup_ratio` | 0.1 | 纯CE热身占总训练步骤比例。 |
| `graph_domain_loss_weight` | 0.3 | 条件域对抗损失权重。 |

### VS Code命令

以下命令在已激活 `breath_ai` 的项目根目录终端执行，或添加 `conda run --no-capture-output -n breath_ai` 前缀。

单组UCI B1→B2：

```powershell
python training/train_sensor_gat_cdan.py --config configs/uci_setting1.yaml --source B1 --target B2
```

临时修改图近邻数、热身比例和域权重，不修改YAML：

```powershell
python training/train_sensor_gat_cdan.py --config configs/uci_setting1.yaml --source B1 --target B2 --graph-neighbors 4 --warmup-ratio 0.1 --domain-loss-weight 0.3
```

一键运行三套协议；同一协议也可通过 `--models cnn dann sensor_gat_cdan` 同时选择其他模型，默认仍为CNN和DANN：

```powershell
python scripts/run_protocol.py --protocol uci_setting1 --models sensor_gat_cdan
python scripts/run_protocol.py --protocol uci_setting2 --models sensor_gat_cdan
python scripts/run_protocol.py --protocol twin_setting3 --models sensor_gat_cdan
```

独立评估、预测、导出和补图：

```powershell
python scripts/evaluate.py --checkpoint-dir checkpoints/uci/sensor_gat_cdan/B1_to_B2
python scripts/predict.py --checkpoint-dir checkpoints/uci/sensor_gat_cdan/B1_to_B2 --domains B2
python scripts/export_features.py --checkpoint-dir checkpoints/uci/sensor_gat_cdan/B1_to_B2 --domains B1 B2
python scripts/generate_figures.py --result-dir results/uci/sensor_gat_cdan/B1_to_B2
```

### 保存、图表与实验边界

权重进入 `checkpoints/<dataset>/sensor_gat_cdan/<source>_to_<target>/`，结果进入对应 `results/`。邻接矩阵作为模型buffer严格保存与加载；检查点还保存相似度、源域训练索引及有效配置。加载时明确恢复传感器数量，不重新构图。正常保存其他模型的目录和结果不变。

除通用训练曲线、两种混淆矩阵、PCA/t-SNE及坐标CSV外，自动生成：

| 文件 | 作用 |
|---|---|
| `graph_structure.npz` | 源域相似度、固定邻接矩阵、源域训练样本索引。 |
| `sensor_graph.png` | 绝对相关均值与包含自环的固定邻接矩阵，均为0～1色标。 |
| `graph_attention.png` | 两层GAT各自的源/目标平均邻居权重，灰色明确表示无连接，统一0～1色标。 |
| `graph_attention.npz` | 图表数值、样本数、抽样样本标识和构图训练索引；注意力对抽样样本及两个头求均值。 |
| `conditional_domain_diagnostics.png` | 条件域损失、域平衡准确率及实际对抗强度，热身缺失域观测保留为空缺。 |

本模型没有SE，不生成SE热力图。注意力权重代表学习的邻居聚合系数，不代表传感器重要性或因果贡献。图注意力与PCA使用相同的域×类别分层抽样，固定seed；目标标签只用于训练结束后的评估性绘图。

CSV唯一键仍为协议＋模型＋源域＋目标域。修改seed、近邻数或其他超参数后重跑同一组合，会覆盖该模型对应行及输出目录；不会保留超参数版本，也不会覆盖其他模型行。需要多种子或消融归档时请事先复制相应产物。

实现正确和一轮冒烟通过不等于目标域效果提升。源域关联可能随漂移失效，应使用匹配容量/训练规则的消融、多随机种子及独立评估检验；不能仅凭与既有不同架构的分数差异归因于图结构。

2026-10-15加入图模型后的完整测试为166项通过，最终专项复验18项通过，均在`breath_ai`的PyTorch 2.1.0中执行。验证包含真实UCI和Twin各一轮隔离训练、自动绘图、评估、预测、特征导出、三协议编排及CSV定点更新；另检查两种节点数的CUDA前向和反向。测试临时产物已清理，不保留测试权重到正式实验目录；尚未运行图模型完整200轮协议。
