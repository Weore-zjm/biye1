# 气体跨批次漂移数据集调研记录

## 来源记录

本文件记录检索式、论文、数据仓库、许可、下载状态和不适用原因。最终结论见《气体跨批次漂移补偿数据集清单与项目适配建议.md》。

## 检索边界

- 研究对象：电子鼻、MOS气体传感器阵列、跨时间/批次/设备/环境域适应。
- 现有数据：UCI长期漂移与Twin板间漂移，只核验不重复下载。
- 排除：没有气体类别标签、无法区分域、仅有论文图表、来源不明或许可不明的数据。

## 已核验候选

1. UCI 224：Gas Sensor Array Drift Dataset。13910条、16传感器、6类、10批、36个月；本项目已经存在，不重复下载。
2. UCI 270：Gas Sensor Array Drift at Different Concentrations。与UCI 224同源，但每行额外给出浓度；已从官方仓库下载并校验。
3. UCI 487：Gas sensor array temperature modulation。14传感器、13个工作日、17天、CO/湿度连续标签；已从官方仓库下载并校验。它是跨日环境/工况域，不应写成长期老化数据。
4. Zenodo 15681119：Long-Term Drift Behavior of Electronic Nose。62个气敏传感器、700条记录、40个测量日、12个月、3种分析物；真实长期漂移，优先级最高。
5. Zenodo 15423482：Lab Calibrations of MOS Gas Sensors。7个SGP40、两个生产批次、两次相隔一年实验室标定；同时包含跨批次和跨时间域，但主要目标为浓度回归。
6. Zenodo 6821340：Transfer Learning Dataset for MOS Gas Sensors。3个SGP40，其中两个同批、一个异批；900种混合气，适合跨设备/批次回归迁移。
7. Zenodo 13854443：E-nose drift analysis dataset。仓库说明含板间漂移与时间漂移，体积小；需下载后与现有Twin数据查重，不能仅凭描述认定相同或不同。
8. Mendeley s7c74xw673：Electronic noses synthetic database。10套人工数据、漂移和噪声强度可控，适合压力测试，不替代真实数据验证。
9. UCI 251：开放采样风洞数据，10种气体、6个空间位置、16个月，但总下载量7.8 GB；更适合跨位置/开放环境鲁棒性，不作为首批下载对象。

## 排除或降级候选

- UCI动态混合气、湍流混合气、低浓度、流量调制数据：可用于混合气、重复性或工况研究，但没有可靠的跨时间/跨批次域定义，不应包装成漂移补偿基准。
- 仅在论文中出现但未提供公开仓库链接的数据：只做文献线索，不列为可复现实验数据集。

## 下载与校验记录

- `uci_different_concentrations/gas_sensor_array_drift_different_concentrations.zip`
  - 10,118,308字节；10个`batch*.dat`；SHA-256：`98FE3A30981A222DD4518FBCC3DDDD45D5C0CE9B03EF6DC6FE5CF7A04CFBFF5E`。
  - 首行格式为`类别;浓度 特征号:特征值 ...`，确认比现有UCI文件多浓度字段。
- `uci_temperature_modulation/gas_sensor_array_temperature_modulation.zip`
  - 183,298,753字节；外层ZIP可正常读取；SHA-256：`CB5CE4A6AF1A51B933D1979952D7845F0E9BAAC54E15A81A1E3599E8B85905D4`。
  - 外层包含官方README和一个174.8 MB内层ZIP，未完整解压。

## 错误与访问限制

- 2026-10-11：终端访问`zenodo.org`多次出现`Could not resolve host: zenodo.org`；即使使用已授权的外部网络执行仍失败。因此没有把0字节或不完整文件留在目录中，只保存官方链接、文件名、大小和MD5，并提供后续重试脚本。
- 2026-10-11：终端无法连接`api.data.mendeley.com`和`data.mendeley.com`；网页检索可以核验元数据与CC BY 4.0许可，但无法获得公开文件列表和下载地址。
- 2026-10-11：应用内浏览器访问Mendeley/Zenodo时多次超时，不能作为成功下载证据。
