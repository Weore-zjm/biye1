# 数据目录说明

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
