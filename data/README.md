# 数据目录说明

## 官方来源与数据准备

本项目使用两套不同的 UCI 数据，不能把带浓度标签的扩展数据直接替换到当前解析器中：

| 本地目录 | 官方数据集 | DOI |
|---|---|---|
| `raw/uci/` | [Gas Sensor Array Drift Dataset（ID 224）](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset) | `10.24432/C5RP6W` |
| `raw/twin/` | [Twin gas sensor arrays（ID 361）](https://archive.ics.uci.edu/dataset/361/twin+gas+sensor+arrays) | `10.24432/C5MW3K` |

下载后解压到对应目录，再运行预处理入口。两个解析器都会递归寻找对应文件，可保留压缩包中的中间目录。不要把 ZIP 本身当成训练输入。

UCI ID 270 是“带浓度信息的扩展集”，当前长期漂移解析器要求每行一个类别标签和128个 LibSVM 特征；请使用上表的 ID 224。Twin 官方说明中的 `F010～F100` 表示气体条件/浓度档位编码，不要直接当作所有气体相同单位的浓度值；当前模型只使用四类气体标签，文件解析保留该编码。

数据来源与许可应以官方页面为准。本项目的软件说明不代表有权重新授权数据或论文全文。

## `raw/uci/`

存放已经解压的 UCI 长期漂移数据，必须包含：

```text
batch1.dat
batch2.dat
...
batch10.dat
```

运行 `python datasets/prepare_data.py --dataset uci` 后，会在 `processed/` 生成：

- `uci_drift.npz`：13,910个样本，形状为 `[13910,16,8]`。
- `uci_drift.json`：批次数量和数据形状说明。

## `raw/twin/`

存放已经解压的640条 Twin 曲线，文件名类似：

```text
B1_GCO_F010_R1.txt
```

运行 `python datasets/prepare_data.py --dataset twin` 后，会在 `processed/` 生成：

- `twin_arrays.npz`：640个样本，形状为 `[640,8,8]`。
- `twin_arrays.json`：板号数量、特征名称和时间窗口说明。

## `processed/`

该目录中的缓存可以删除后重新生成。训练代码只读取这里的 NPZ，不会在训练时重复解析原始文件。
