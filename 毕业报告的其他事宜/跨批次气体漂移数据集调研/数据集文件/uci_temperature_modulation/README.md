# UCI 温度调制气体传感器阵列数据

- 官方名称：Gas sensor array temperature modulation
- UCI编号：487
- DOI：10.24432/C5S302
- 许可：CC BY 4.0
- 官方页面：https://archive.ics.uci.edu/dataset/487/gas%2Bsensor%2Barray%2Btemperature%2Bmodulation
- 下载状态：已下载并校验

数据由14个温度调制MOX传感器采集，包含CO浓度、湿度、温度、流量、加热电压和传感器阻值。实验在13个工作日完成，覆盖17个自然日；每个日文件可定义为一个域。

## 对项目的用途

- 推荐定位：跨日环境/工况域适应，不等同于36个月的传感器老化。
- 推荐任务：CO浓度回归，域标签为测量日。
- 若必须使用分类头，应预先、统一地定义CO浓度区间，并报告分箱依据；不能在看完目标域结果后再调分箱。
- 可按15分钟暴露片段切样本，再对每个传感器提取最大值、最小值、均值、标准差、面积、斜率、峰值时间和恢复残差，形成`[样本,14,8]`。

## 校验

- 文件：`gas_sensor_array_temperature_modulation.zip`
- 大小：183,298,753字节
- SHA-256：`CB5CE4A6AF1A51B933D1979952D7845F0E9BAAC54E15A81A1E3599E8B85905D4`
- 外层ZIP包含官方`README.txt`和174.8 MB的内层ZIP；为节省空间未完整解压。

