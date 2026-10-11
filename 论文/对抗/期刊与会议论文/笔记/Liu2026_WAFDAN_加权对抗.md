---
title: "Gas Open-Set Recognition and Drift Compensation via Weighted Adversarial Fusion-Domain Adaptation Network"
authors: "Liu, H.; Yao, Y.; Liu, C.; et al."
year: 2026
journal: "Knowledge-Based Systems"
doi: "10.1016/j.knosys.2025.114767"
classification: "A_核心主线"
tags: [电子鼻, 加权域对抗, 开放集, 漂移程度]
date_read: 2026-10-11
source_level: "全文"
---

## 核心主张

不同漂移程度和未知类别不应被等权处理。WAFDAN通过加权对抗学习与融合域训练同时处理漂移补偿和开放集识别。

## 方法

组合未知类对抗项、源/目标域判别项、样本权重和熵正则，并用新的训练策略兼顾历史域与当前域。

## 关键发现

- 样本权重是处理负迁移的重要入口。
- 开放集风险边界与闭集UCI分类是不同实验问题。
- 熵正则有助于提高预测确定性，但同样可能放大伪标签错误。

## 批判

该模型针对未知气体设计，不能把未知类损失直接搬到闭集任务。应提取“漂移感知权重”的一般思想，而不是完整复制其开放集目标。

## Connection to Research

为自定义DCAL中的漂移权重提供直接领域依据，但新的权重定义必须与WAFDAN逐项比较，避免重复创新。

## 下一步

整理其权重计算所用信息、是否依赖目标标签、权重是否停止梯度，以及不同漂移程度实验的消融结果。
