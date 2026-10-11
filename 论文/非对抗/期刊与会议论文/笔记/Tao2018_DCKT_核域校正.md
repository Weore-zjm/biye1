---
title: "Domain Correction Based on Kernel Transformation for Drift Compensation in the E-Nose System"
authors: "Tao, Y.; Xu, J.; Liang, Z.; et al."
year: 2018
journal: "Sensors"
doi: "10.3390/s18103209"
classification: "B_章节支撑"
tags: [电子鼻, 非对抗补偿, 核方法, 域距离]
date_read: 2026-10-11
source_level: "全文"
---

## 核心主张

把源域和目标域映射到核空间，并直接减小域距离，可以在没有域判别器的情况下补偿电子鼻漂移。

## 方法

DCKT学习核变换，使两域分布更一致，同时保留数据本身的结构信息，最终在变换空间训练分类器。

## 关键发现

- 属于显式分布校正，不存在域判别器极小极大训练。
- 适合作为基础DANN之外的稳定非对抗基线。
- 使用公开长期漂移数据验证。

## 批判

核选择和正则参数影响明显；传统矩阵方法与深度网络的训练预算、参数量并不完全可比。

## Connection to Research

可用于第二章非对抗域适应介绍，也可启发在深度模型中加入MMD或核距离辅助项。

## 下一步

复核其域距离与结构保持项，并在论文中与DANN的“隐式对齐”形成对照。
