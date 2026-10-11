---
title: "Electronic Nose Drift Suppression Based on Smooth Conditional Domain Adversarial Networks"
authors: "Zhu, H.; Wu, Y.; Yang, G.; et al."
year: 2024
journal: "Sensors"
doi: "10.3390/s24041319"
classification: "A_核心主线"
tags: [电子鼻, CDAN, SAM, 条件域对齐]
date_read: 2026-10-11
source_level: "全文"
---

## 核心主张

将类别预测与特征共同输入域判别器，并使用SAM改善优化平滑性，可以比普通DANN更好地处理电子鼻漂移。

## 方法

采用CDAN的多线性条件映射完成类别条件域对齐；SAM通过寻找邻域内较差参数点再更新模型，属于优化策略而不是独立损失创新。

## 关键发现

- CDAN显式利用了类别预测信息。
- SAM改善训练与泛化，但会增加一次近似扰动更新。
- 论文在长期漂移与板间差异场景进行验证。

## 批判

条件信息来自模型预测，训练初期可能不可靠。需要区分CDAN带来的提升和SAM带来的提升，并检查是否使用了目标域真标签调参。

## Connection to Research

这是第四章从DANN转向类别条件对抗的最直接电子鼻参考，也是自定义置信加权项的出发点。

## 下一步

优先复现CDAN而暂不加入SAM；CDAN稳定后再把SAM作为训练策略做独立消融。
