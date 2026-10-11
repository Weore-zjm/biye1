---
title: "Domain-Adversarial Training of Neural Networks"
authors: "Ganin, Y.; Ustinova, E.; Ajakan, H.; et al."
year: 2016
journal: "Journal of Machine Learning Research"
doi: ""
classification: "A_核心主线"
tags: [域对抗, DANN, GRL, 无监督域适应]
date_read: 2026-10-11
source_level: "全文"
---

## 核心主张

通过让特征同时具备源域类别判别性和域不可区分性，可以利用有标签源域与无标签目标域完成无监督域适应。该结论是域对抗方法的成熟基础。

## 方法

网络由特征提取器、标签分类器和域分类器组成。GRL前向保持恒等，反向将域损失梯度乘以负系数，从而用一次反向传播实现极小极大训练。

## 关键发现

- 基本目标为源域标签损失与源/目标域二元域损失。
- 域判别器希望正确识别域；特征提取器希望使其失败。
- 目标域类别标签不是训练所需输入。

## 批判

域边缘分布接近并不保证类别条件分布正确对齐。域准确率接近50%只能作为域混淆诊断量，不能替代目标任务评价。

## Connection to Research

作为当前电子鼻项目的统一基线。后续所有新损失都应在同一CNN骨干上与该两项损失比较。

## 下一步

检查当前实现的GRL符号、调度和域损失记录；保留纯DANN结果用于第四章消融。
