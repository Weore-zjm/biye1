---
title: "Diffusion-Enhanced Semi-Supervised Adversarial Domain Adaptation for E-Nose Sensor Drift Compensation"
authors: "Li, Z.; Jiao, M.; Heng, Y.; et al."
year: 2026
journal: "Sensors and Actuators B: Chemical"
doi: "10.1016/j.snb.2026.139995"
classification: "A_核心主线"
tags: [电子鼻, 半监督域适应, MMD, 方差约束, 伪标签]
date_read: 2026-10-11
source_level: "全文"
---

## 核心主张

扩散特征、置信伪标签和多约束域适应联合使用，可以增强复杂漂移条件下的鲁棒性。

## 方法

论文采用分阶段训练，总损失由任务损失、域对抗损失、MMD分布对齐损失和方差最小化损失组成：$L=L_{task}+\lambda_aL_{adv}+\lambda_mL_{MMD}+\lambda_vL_{var}$。

## 关键发现

- 显式MMD和隐式域对抗可同时使用。
- 方差项用于增强类内稳定性。
- 温度缩放和不确定性约束用于筛选目标伪标签。

## 批判

特征提取器、伪标签流程和损失函数同时变化，直接与基础DANN比较时难以归因；模型复杂度也高于当前毕业设计第一阶段需要。

## Connection to Research

适合作为多损失上限参考，不适合作为第一版复现目标。其MMD与方差项可被拆开，作为后续独立消融。

## 下一步

记录论文各阶段是否冻结网络、各损失权重和伪标签阈值，不在基础DANN阶段引入扩散模型。
