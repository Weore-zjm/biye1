---
title: "An Adversarial Network Used for Drift Correction in Electronic Nose"
authors: "Jiang, Q.; Zhang, Y.; Zhang, Y.; et al."
year: 2024
journal: "Sensors and Actuators A: Physical"
doi: "10.1016/j.sna.2024.115720"
classification: "A_核心主线"
tags: [电子鼻, 漂移补偿, 域对抗, 条件熵, 特征范数]
date_read: 2026-10-11
source_level: "全文"
---

## 核心主张

EMAD通过对抗训练缩小漂移前后数据差异，并以条件熵和特征范数约束缓解类别重叠。对本课题而言，它说明“域混淆”之外还需要保护类别判别结构。

## 方法

模型复用分类器参与隐式对抗，组合分类损失、对抗项、目标条件熵和特征范数约束。

## 关键发现

- 条件熵推动目标预测更确定。
- 特征范数项用于约束特征表示并保留有效信息。
- 多损失联合训练必须通过消融确认每一项贡献。

## 批判

熵最小化会在早期错误预测上产生确认偏差；特征范数的方向、目标值和权重需要结合公式与代码复核，不能只根据摘要复现。

## Connection to Research

可作为“DANN + 类别结构正则”的电子鼻直接对照方法。中心损失、MCC或原型约束应与其目的区分。

## 下一步

逐式核对论文第3节损失定义，并记录各项权重、训练顺序和目标标签使用边界。
