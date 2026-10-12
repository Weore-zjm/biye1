# 一年前后实验室标定与跨批次数据

- 官方名称：Lab Calibrations of MOS Gas Sensors: Dataset to Investigate Drift Compensation
- DOI：10.5281/zenodo.15423482
- 官方页面：https://zenodo.org/records/15423482
- 官方文件：`Zenodo_First_Calibration.mat`（226.1 MB）和`Zenodo_Second_Calibration.mat`（193.0 MB）
- 官方MD5：第一份`0205135ec71cf52c9b33fe1215d61cd5`；第二份`e0b15cfb6d3fffdefd3ac76ebdec379a`
- 下载状态：未下载；本机当前无法解析`zenodo.org`

数据包含7个SGP40，每个设备有4个气敏像素；设备来自两个生产批次。两次实验室标定相隔约一年，中间进行了办公室现场运行，因此可以构造跨设备批次和跨时间漂移两类域。每次标定包含200种随机混合气，原始温度循环为144秒、10 Hz，即每像素每周期1440点。

## 对项目的用途

这是第四章研究“类别/条件信息与加权对齐”之外，验证真实跨设备与长期漂移泛化的高价值数据。其标签是多种气体浓度，最自然的任务是多输出回归；建议为现有DANN增加回归头，并用RMSE、MAE和R²评价。若毕业论文只保留分类问题，则先不纳入主实验，不建议随意把连续浓度分箱后宣称为气体识别。

许可字段在当前Zenodo页面抓取结果中没有显示具体值，正式再分发前需复核。

