# MOS气体传感器迁移学习数据

- 官方名称：Transfer Learning Dataset for Metal Oxide Semiconductor Gas Sensors
- DOI：10.5281/zenodo.6821340
- 配套论文：10.3390/atmos13101614
- 官方页面：https://zenodo.org/records/6821340
- 官方文件：`fullData.mat`，106.3 MB
- 官方MD5：`6ce3fefe1852219e1a66b3fcc24db045`
- 下载状态：未下载；本机当前无法解析`zenodo.org`

数据包含3个SGP40，其中A和B同批，C来自不同生产批次；每个设备有4个气敏像素。共有约900种由多种VOC、CO、氢气和湿度组成的混合气，适合研究跨设备和跨生产批次的校准迁移。

## 对项目的用途

域可定义为设备A、B、C。它是连续浓度预测任务，不是单一气体闭集分类；建议用于DANN回归扩展或多任务域适应，不直接混入当前六分类结果表。

许可字段在当前Zenodo页面抓取结果中没有显示具体值，正式再分发前需复核。

