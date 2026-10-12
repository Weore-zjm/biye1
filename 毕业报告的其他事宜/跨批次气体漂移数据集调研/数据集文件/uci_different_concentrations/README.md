# UCI 气体漂移数据集（带浓度）

- 官方名称：Gas Sensor Array Drift at Different Concentrations
- UCI编号：270
- DOI：10.24432/C5MK6M
- 许可：CC BY 4.0
- 官方页面：https://archive.ics.uci.edu/dataset/270/gas%2Bsensor%2Barray%2Bdrift%2Bdataset%2Bat%2Bdifferent%2Bconcentrations
- 下载状态：已下载并校验

压缩包包含10个`batch*.dat`，共13910条记录、16个传感器、每传感器8项特征、6种气体。它与项目现有UCI数据同源，区别是每行开头由`类别`扩展为`类别;浓度`。

## 对项目的用途

1. 原有气体分类和DANN协议可以保持不变，浓度作为额外元数据保存。
2. 可按浓度段分析DANN在低浓度和高浓度下的稳定性。
3. 可研究“气体类别分类＋浓度回归”的多任务模型，但这属于后续扩展，不应直接混入当前基线。

## 校验

- 文件：`gas_sensor_array_drift_different_concentrations.zip`
- 大小：10,118,308字节
- SHA-256：`98FE3A30981A222DD4518FBCC3DDDD45D5C0CE9B03EF6DC6FE5CF7A04CFBFF5E`

