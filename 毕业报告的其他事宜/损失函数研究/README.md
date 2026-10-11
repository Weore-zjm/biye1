# 损失函数研究资料

先阅读《电子鼻漂移补偿_论文损失分析与定制方案.docx》，公式为可编辑Word公式；同名Markdown便于VS Code检索和修改。

研究范围固定为UCI长期漂移与Twin板间漂移；主方案为源域CE、可靠覆盖控制的条件对齐RCCA、半径容忍的结构保护RSP。浅层RCM和Wasserstein型RCW作为备选。方案尚未进行真实数据训练，不能据此声称已经优于DANN/CDAN。

| 文件/目录 | 作用 |
|---|---|
| 电子鼻漂移补偿_论文损失分析与定制方案.docx | 中文分析与定制公式报告，可在Word中编辑 |
| 电子鼻漂移补偿_论文损失分析与定制方案.md | 报告Markdown来源，含参考文献和公式 |
| 电子鼻漂移补偿_论文损失分析与定制方案.pdf | Word固定版式预览，方便直接阅读；编辑请使用docx |
| 原文损失对应表.csv | 各论文原目标、作用位置、核验页码和本次借鉴点 |
| 公式数值核验.json | 人工合成数据下的数学性质与梯度方向检查结果 |
| Word结构验收.json | 原生公式、文档结构与版式检查记录 |
| 原文核验/ | 从23篇本地PDF提取的带页码文本、索引和关键公式页渲染；不替代全文阅读 |
| notes.md | 原文疑点、检索边界、推理和核验记录 |
| task_plan.md | 工作进度记录 |
| extract_evidence.py | 读取本地PDF生成核验材料，保留原始PDF |
| audit_formulas.py | 核验权重边界、容忍带、熵符号、域平衡和梯度方向 |
| build_loss_report_docx.py | 从Markdown导出原生公式Word，设置中文样式 |
| render_word.ps1 | 可选本地PDF导出脚本，默认WPS，也支持Word；本次用WPS导出 |
| check_word_preview.py | 渲染导出PDF的每页与缩略图，检查纸张越界 |
| PDF版式验收.json、版式核验/ | 导出分页结构检查与目视核验图片 |

## 可复现命令

在项目根目录E:\Anaconda_test\graduation执行：

```powershell
conda run -n breath_ai python "毕业报告的其他事宜/损失函数研究/audit_formulas.py"
conda run -n breath_ai python "毕业报告的其他事宜/损失函数研究/build_loss_report_docx.py"
```

第一条只核验合成例子，不训练模型；第二条重建报告Word，需要本机Pandoc和python-docx。代码均为文档辅助脚本，与models/、training/中的工程实现分开存放。

最终报告24页，已检查分页和关键公式。参考文献保留原始方法来源；新公式是待验证候选设计，不构成已证明的原创性或性能结论。
