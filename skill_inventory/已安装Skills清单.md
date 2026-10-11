# 已安装 Codex Skills 完整清单

> 盘点日期：2026-10-10  
> 全局技能目录：`C:\Users\21236\.codex\skills`  
> 插件缓存目录：`C:\Users\21236\.codex\plugins\cache`

## 一、数量与状态

| 类型 | 数量 | 说明 |
|---|---:|---|
| 当前会话明确公开、可按名称触发 | 254 | 出现在当前 Codex 的 Available skills 列表中 |
| 磁盘上存在的 `SKILL.md` | 278 | 包括内部依赖、审查代理、模板缓存和嵌套示例 |
| 未在当前会话公开 | 24 | 不应默认当作可直接调用技能 |

注意：安装 Skill 只会加入工作说明和辅助资源，不等于自动安装其依赖的软件、Python 包、API Key 或外部账号。

## 二、Codex 系统技能（内置目录）

来源：Codex 系统目录 `.system`。前 4 个当前公开，`review-agent` 为内部用途。

| Skill | 用来做什么 / 有什么用 |
|---|---|
| `imagegen` | 生成或编辑位图、插画、照片、贴图和透明背景图片；适合直接制作视觉素材。 |
| `openai-docs` | 查询 OpenAI/Codex 官方文档、设置、模型与产品用法；适合解决 Codex 自身使用问题。 |
| `skill-creator` | 创建或更新符合 Codex 规范的 Skill；适合把重复工作沉淀成可复用能力。 |
| `skill-installer` | 从官方列表或 GitHub 仓库安装 Skill；适合全局扩展 Codex 能力。 |
| `review-agent`（内部） | 只读审查代码改动并报告可操作缺陷；主要供代理协作时做独立代码复核。 |

## 三、早期独立安装技能（来源仓库信息不完整）

这两个目录早于本次 GitHub 仓库安装批次。`playwright` 的 NOTICE 标明其内容派生自 `microsoft/playwright-cli`。

| Skill | 用来做什么 / 有什么用 |
|---|---|
| `pdf` | 读取、生成和审阅 PDF，并通过页面渲染检查版式；适合论文、报告和表格类 PDF。 |
| `playwright` | 从终端驱动真实浏览器，完成导航、表单、截图、抓取和 UI 流程调试。 |

## 四、Yuan1z0825/nature-skills（20 个目录）

仓库：[Yuan1z0825/nature-skills](https://github.com/Yuan1z0825/nature-skills)

| Skill | 用来做什么 / 有什么用 |
|---|---|
| `nature-academic-search` | 多来源文献检索、引文核对和检索式设计；用于建立可追溯的学术证据集。 |
| `nature-citation` | 为 Nature/CNS 风格论述查找并核验支持文献；用于把具体论点映射到可靠引用。 |
| `nature-data` | 撰写或审查数据/代码可用性声明、仓库方案和 FAIR 元数据。 |
| `nature-downloader` | 合法获取开放论文、补充材料或通过机构访问下载全文。 |
| `nature-experiment-log` | 将图片、语音和文字整理成带 YAML 的标准实验日志，并可连接 Obsidian/飞书。 |
| `nature-figure` | 创建、修改、审查和导出论文级科研图；适合多面板图和投稿制图。 |
| `nature-image2ppt` | 把截图、扫描 PDF 或图片式幻灯片重建为对象可编辑的 PPT。 |
| `nature-literature-pipeline` | 自动完成检索、评分、精读、交付和归档的文献流水线。 |
| `nature-paper-card` | 为单篇论文制作结构化精读卡，拆解方法、证据、局限和研究启发。 |
| `nature-paper-to-patent` | 将论文或发明材料整理成中文技术交底书和发明专利草案。 |
| `nature-paper2ppt` | 根据论文制作或改进中文学术汇报、组会或答辩 PPT。 |
| `nature-polishing` | 在不改变事实和证据边界的前提下润色、翻译或压缩学术文本。 |
| `researchwrite`（目录 `nature-proposal-writer`） | 撰写和审查研究计划、开题报告、项目申请书；名称为兼容别名。 |
| `nature-reader` | 生成带原文、图表、公式对齐的中英双语论文阅读材料。 |
| `nature-ref-verifier` | 逐条交叉核验参考文献作者、题名、年份、卷期、页码和 DOI。 |
| `nature-response` | 撰写和审查审稿意见回复、返修信及修改稿说明。 |
| `nature-reviewer` | 从审稿人视角对论文做基于证据的模拟同行评审。 |
| `nature-statistics` | 审查实验单位、重复、误差、不确定性、统计检验和图注报告。 |
| `nature-writing` | 根据作者提供的证据起草或重构论文正文与首次投稿材料。 |
| `nature-shared`（内部依赖） | 为多个 Nature Skill 提供共享格式和规则，不能作为独立用户工作流调用。 |

## 五、leo-lilinxiao/codex-autoresearch（1 个）

仓库：[leo-lilinxiao/codex-autoresearch](https://github.com/leo-lilinxiao/codex-autoresearch)

| Skill | 用来做什么 / 有什么用 |
|---|---|
| `codex-autoresearch` | 围绕数值目标反复进行“提出假设→改代码→测量→保留或回滚”的 Git 实验；适合自动优化模型或程序。当前磁盘已安装，但未出现在本会话公开技能列表中。 |

## 六、Galaxy-Dawn/claude-scholar（41 个）

仓库：[Galaxy-Dawn/claude-scholar](https://github.com/Galaxy-Dawn/claude-scholar)

| Skill | 用来做什么 / 有什么用 |
|---|---|
| `agent-identifier` | 创建或配置 Claude Code Agent 及其 frontmatter。 |
| `architecture-design` | 为需要 Factory/Registry 的新机器学习组件设计可注册架构。 |
| `bug-detective` | 系统诊断报错、失败和异常行为，定位根因并提出修复。 |
| `citation-verification` | 指导学术引用核验，减少假文献、错 DOI 和错误元数据。 |
| `code-review-excellence` | 审阅 Diff/PR、输出代码审查意见并建立团队审查规范。 |
| `codex-hook-emulation` | 在 Codex 中模拟 Claude Code hooks，加入启动检查、危险操作防护和编辑后验证。 |
| `daily-coding` | 处理日常代码编写和修改任务，强调小步实现与验证。 |
| `daily-paper-generator` | 从 arXiv/bioRxiv 按主题生成每日论文摘要或双语简报。 |
| `defuddle` | 从网页提取干净 Markdown，去掉导航和广告，便于低噪声阅读分析。 |
| `doc-coauthoring` | 协作撰写技术文档、方案、RFC 和决策文档，并进行读者验证。 |
| `expression-skill` | 用结论先行、证据明确的方式组织报告、沟通、计划和总结。 |
| `frontend-design` | 设计并实现有辨识度、可用于生产的网页和前端组件。 |
| `git-commit` | 按 Conventional Commits 暂存并创建本地 Git 提交，不推送。 |
| `git-push` | 按规范提交并推送到 GitHub 远端。 |
| `git-workflow` | 处理分支、提交、合并冲突和常规 Git 工作流。 |
| `kaggle-learner` | 学习 Kaggle 竞赛方案、代码与特征工程，提取可复用方法。 |
| `latex-conference-template-organizer` | 清理会议 LaTeX 压缩包并整理成可直接上传 Overleaf 的结构。 |
| `ml-paper-writing` | 撰写和完善 NeurIPS、ICML、ICLR、ACL、AAAI 等 ML/AI 论文。 |
| `obsidian-kb-artifacts` | 生成 Obsidian 原生 Markdown、双链、注册表、Canvas 和 Bases 等知识库产物。 |
| `obsidian-literature-workflow` | 在项目知识库中完成文献收集、精读、综合和写作交接。 |
| `obsidian-project-kb-core` | 建立并维护项目级 Obsidian 研究知识库的目录、索引、日志和路由。 |
| `obsidian-source-ingestion` | 把论文、网页、文档、数据和访谈等外部资料摄取为 Obsidian 来源笔记。 |
| `paper-self-review` | 投稿前自查论文结构、证据链、完整性和是否过度宣称。 |
| `planning-with-files` | 用任务计划、研究笔记和最终交付文件管理复杂多步骤工作。 |
| `post-acceptance` | 论文接收后制作演示、海报和科研宣传内容。 |
| `publication-chart-skill` | 选择并制作论文级图表及配套表格，强调可解释和可投稿。 |
| `research-ideation` | 用 5W1H、研究空白等方法生成和筛选研究问题。 |
| `results-analysis` | 严谨分析实验结果、模型对比、显著性和消融实验并生成科学图。 |
| `results-report` | 将已完成实验整理成结果报告、实验总结和复盘。 |
| `review-response` | 系统分析审稿意见并撰写专业逐点回复或 rebuttal。 |
| `session-wrap-up` | 生成会话工作日志、检查 AGENTS.md 更新并清理临时文件。 |
| `skill-development` | 创建、修复和重构 Skill，使触发描述和资源组织更可靠。 |
| `skill-improver` | 根据改进计划更新 Skill 并修复已发现的问题。 |
| `skill-quality-reviewer` | 评估 Skill 的触发说明、结构、完整性和可维护性。 |
| `ui-ux-pro-max` | 设计或审查 UI、配色、字体、无障碍和设计系统。 |
| `uv-package-manager` | 使用 uv 管理 Python 包、虚拟环境和现代 Python 项目依赖。 |
| `verification-loop` | 在提交或交付前执行构建、类型检查、测试、安全和质量验证。 |
| `web-design-reviewer` | 视觉检查本地或线上网站，发现并修复布局与设计问题。 |
| `webapp-testing` | 使用 Playwright 测试本地 Web 应用、截图并检查浏览器日志。 |
| `writing-anti-ai` | 去除机械化和模板化的 AI 写作痕迹，使文本更自然。 |
| `zotero-obsidian-bridge` | 将 Zotero 文献及全文信息同步为 Obsidian 项目来源笔记和写作知识。 |

## 七、K-Dense-AI/scientific-agent-skills（177 个）

仓库：[K-Dense-AI/scientific-agent-skills](https://github.com/K-Dense-AI/scientific-agent-skills)

| Skill | 用来做什么 / 有什么用 |
|---|---|
| `13c-metabolic-flux` | 根据稳定态碳-13 示踪数据估计细胞内代谢通量，并检查通量是否被数据约束。 |
| `adaptyv` | 通过 Adaptyv Bio Foundry API 设计蛋白实验、估价、提交序列、跟踪进度并取回结果。 |
| `aeon` | 用 Aeon 完成时间序列分类、回归、聚类、预测、异常检测和相似性搜索。 |
| `alphagenome` | 查询或运行 AlphaGenome，预测非编码变异对表达、剪接和调控轨迹的影响。 |
| `analytical-method-validation` | 规划、执行并记录分析方法验证，检查准确度、精密度、线性和稳健性。 |
| `anndata` | 读写和管理单细胞分析中的 AnnData、H5AD、Zarr 注释矩阵。 |
| `arbor` | 用假设树管理多轮研究实验，记录候选假设、评估结果和证据传播。 |
| `arboreto` | 使用 GRNBoost2/GENIE3 从表达矩阵推断转录因子—靶基因网络。 |
| `astropy` | 处理天文单位、坐标、FITS、时间、WCS、表格和宇宙学计算。 |
| `autoskill` | 分析用户授权的 Screenpipe 历史，发现重复工作并提出新 Skill 草案。 |
| `benchling-integration` | 使用 Benchling SDK/API 自动管理注册实体、库存、ELN、工作流和数据仓库。 |
| `bgpt-paper-search` | 按主题或 DOI 搜索论文，并提取全文实验、统计、局限和可追溯证据。 |
| `bids` | 按 BIDS 标准组织、查询和验证神经影像或生理数据集。 |
| `biopython` | 用 Biopython 处理序列、FASTA/GenBank/PDB、BLAST、系统发育和 NCBI 数据。 |
| `bioservices` | 统一访问 UniProt、KEGG、ChEMBL、Reactome、QuickGO 等生物数据库。 |
| `bulk-rnaseq` | 从 FASTQ、Salmon、STAR 或 featureCounts 准备批量 RNA-seq 差异分析输入。 |
| `cantera` | 用 Cantera 模拟化学反应器、燃烧动力学和点火延迟，并做数值核验。 |
| `cellprofiler` | 构建和运行显微图像分割、细胞计数与荧光测量流水线。 |
| `cellxgene-census` | 查询 CELLxGENE Census 的公开单细胞/空间转录组数据和元数据。 |
| `cirq` | 面向 Google Quantum AI 设计量子电路、噪声模型和硬件实验。 |
| `citation-management` | 搜索、核验和管理文献元数据，生成准确 BibTeX 并减少引用错误。 |
| `clinical-decision-support` | 编写研究用途的临床决策支持评估、队列和治理材料，不用于真实诊疗决策。 |
| `clinical-reports` | 基于去标识或聚合数据生成临床、试验或安全报告草稿并做结构检查。 |
| `cobrapy` | 用 COBRApy 做 FBA、pFBA、FVA、敲除、通量采样和代谢工程分析。 |
| `consciousness-council` | 组织多视角意识研究评议，比较不同理论、假设和证据边界。 |
| `dask` | 将 pandas、NumPy 和自定义任务扩展到大于内存或分布式计算。 |
| `database-lookup` | 通过公共数据库 API 做可复现查询，明确端点、过滤、分页和来源。 |
| `datalad` | 用 DataLad/git-annex 获取、版本化、发布科研数据并记录计算来源。 |
| `datamol` | 用简洁的 RDKit 封装完成 SMILES 标准化、描述符、指纹、聚类和构象生成。 |
| `deepchem` | 构建分子性质预测、MoleculeNet、图模型和预训练迁移学习流程。 |
| `deepspot-m` | 根据 H&E 病理图像生成虚拟空间转录组表达预测。 |
| `deeptools` | 完成 BAM 转 bigWig、组学 QC、PCA、热图和信号曲线。 |
| `depmap` | 查询和分析 DepMap 的 CRISPR 依赖、细胞系、组学和 PRISM 药敏数据。 |
| `dhdna-profiler` | 用 DHDNA 框架分析文本推理与写作模式，不将结果当作心理诊断。 |
| `diffdock` | 用 DiffDock 预测蛋白—小分子结合姿势并做批量对接和置信度筛选。 |
| `dnanexus-integration` | 用 DNAnexus CLI、SDK、Applet、Workflow 或 Nextflow 运行基因组流程。 |
| `esm` | 使用 ESM3/ESMC/ESMFold2 做蛋白生成、嵌入和结构预测。 |
| `etetoolkit` | 用 ETE 读取、编辑、比较、注释和可视化系统发育树及层级树。 |
| `exa-search` | 使用 Exa 搜索科学与技术网页，适合发现相关资料和原始来源。 |
| `experimental-design` | 设计实验方案，明确假设、变量、对照、样本量、随机化和风险。 |
| `exploratory-data-analysis` | 对本地数据做探索性分析、质量检查和初步可视化。 |
| `fictiv` | 操作 Fictiv 制造平台的报价、设计文件和生产流程。 |
| `flowio` | 读取、检查和写入流式细胞术 FCS 文件及通道、事件和元数据。 |
| `flowkit` | 对流式细胞术数据做补偿、变换、门控、批量分析和可视化。 |
| `fluidsim` | 规划、运行和检查 Fluidsim 流体模拟，管理数值配置与结果。 |
| `folklore-variant-evidence` | 检索 ClinGen 等来源的基因—疾病和变异证据，形成证据摘要。 |
| `generate-image` | 通过图像模型生成或编辑科研配图草案和一般视觉素材。 |
| `geniml` | 使用 Geniml 处理基因组区间、区域嵌入和基因组机器学习。 |
| `genomic-coordinates` | 在基因组版本和坐标格式间转换区间，并检查染色体命名与边界。 |
| `genomic-intelligence` | 预测和解释基因组调控特征、变异效应与序列功能。 |
| `geomaster` | 规划和执行地理空间研究流程，处理坐标、栅格、矢量和空间分析。 |
| `geopandas` | 使用 GeoPandas 读取、转换、连接、分析和绘制矢量地理数据。 |
| `get-available-resources` | 检测本机 CPU、GPU、内存和软件资源，帮助选择执行方案。 |
| `gget` | 通过统一接口查询 Ensembl、UniProt、PDB、BLAST 等生物信息资源。 |
| `ginkgo-cloud-lab` | 选择和准备 Ginkgo 云实验室协议、输入数据及实验请求。 |
| `glycoengineering` | 分析和设计蛋白糖基化位点、糖型与糖工程策略。 |
| `gtars` | 使用 Gtars 高性能处理基因组区间、tokenization 和区域集合。 |
| `histolab` | 从全切片病理图像中提取组织区域和图块，供计算病理模型使用。 |
| `hugging-science` | 发现、评估和使用 Hugging Face 上的科研模型、数据集与演示。 |
| `hypogenic` | 用 Hypogenic 类研究框架生成、筛选和审计候选科学假设。 |
| `hypothesis-generation` | 基于证据提出可检验、边界明确的科学假设和验证路径。 |
| `imaging-data-commons` | 查询和下载 NCI Imaging Data Commons 的公开癌症影像及元数据。 |
| `infographics` | 设计或审查信息图，将复杂研究信息转为清晰的视觉叙事。 |
| `iso-standards-readiness` | 准备并结构化审查 ISO 标准符合性、证据和差距材料。 |
| `labarchive-integration` | 使用 LabArchives 接口管理电子实验记录、附件和自动化流程。 |
| `lab-hardware-cad` | 设计实验室定制硬件、夹具、容器和 CAD 制造方案。 |
| `lamindb` | 用 LaminDB 管理生物数据集、元数据、版本、追踪和可复现分析。 |
| `latchbio-integration` | 在 LatchBio 上构建、注册、调试和运行生物信息工作流。 |
| `latex-posters` | 使用 LaTeX 制作科研海报并检查版式、字号和打印尺寸。 |
| `liteparse` | 在本地解析文档和 PDF，为检索、抽取和分析生成结构化文本。 |
| `literature-review` | 执行系统综述、范围综述或一般文献综述，管理检索、筛选和综合。 |
| `mageck` | 分析 pooled CRISPR 筛选数据，识别富集或耗竭的基因和通路。 |
| `marine-carbonate-chemistry` | 计算海水碳酸盐体系、pH、碱度、DIC 和不确定性。 |
| `markdown-mermaid-writing` | 编写包含 Mermaid 流程图、架构图和科研结构图的 Markdown 文档。 |
| `market-research-reports` | 制作证据可追溯的市场研究报告、竞争分析和趋势判断。 |
| `markitdown` | 将 PDF、Office、HTML 等多种文档转换为便于分析的 Markdown。 |
| `matchms` | 清洗、标准化、比较质谱谱图并计算谱图相似度。 |
| `matlab` | 编写、审查、迁移和调试 MATLAB 科研与工程代码。 |
| `matplotlib` | 使用 Matplotlib 构建和定制静态科研图、布局、标注和导出。 |
| `medchem` | 应用药物化学过滤、结构警示、理化性质和候选分子优先级规则。 |
| `modal` | 用 Modal 在云端运行无服务器 Python、GPU、批处理和模型服务。 |
| `molecular-dynamics` | 规划、运行和分析分子动力学模拟，包括体系准备、轨迹和质量控制。 |
| `molfeat` | 使用 MolFeat 将小分子转换为描述符、指纹、图和预训练表示。 |
| `ncats-arax` | 查询 NCATS Translator ARAX 知识图谱，探索药物、基因、疾病关系。 |
| `networkx` | 构建、分析和可视化复杂网络、图指标、路径、社群和连通性。 |
| `neurokit2` | 用 NeuroKit2 处理 ECG、EDA、EMG、呼吸等生理信号并提取指标。 |
| `neuropixels-analysis` | 分析 Neuropixels 电生理数据、spike sorting 输出、质量和神经活动。 |
| `nextflow` | 构建、运行和调试可复现、可移植的 Nextflow 生物信息流程。 |
| `nmrglue` | 读取、处理、校准和分析一维或多维 NMR 数据。 |
| `nwb-conversion` | 将神经科学采集数据转换为 NWB，并核对元数据与格式。 |
| `omero-integration` | 连接 OMERO 显微图像平台，查询、管理和自动处理图像与标注。 |
| `onekgpd` | 查询 1000 Genomes Project 的群体变异、等位基因频率和样本数据。 |
| `ontology-term-resolution` | 把自由文本术语映射到标准本体 ID，并记录候选和消歧依据。 |
| `open-notebook` | 使用 Open Notebook 组织资料、笔记、引用和研究项目。 |
| `openpiv` | 用 OpenPIV 从粒子图像计算速度场并评估 PIV 结果。 |
| `opentrons-integration` | 编写、迁移、模拟和审查 Opentrons 自动移液协议。 |
| `optimize-for-gpu` | 分析并加速 PyTorch/科学 Python 的 GPU 计算、显存和吞吐性能。 |
| `pacsomatic` | 准备和运行体细胞变异分析流程，特别是 nf-core/oncoanalyser 类工作流。 |
| `paperclip` | 搜索和阅读生物医学论文，提取实验与结论相关证据。 |
| `paper-lookup` | 跨多个学术 API 搜索论文、作者、DOI 和引用元数据。 |
| `paperzilla` | 在科研项目资料中搜索、读取和组织论文与相关文档。 |
| `parallel-web` | 使用 Parallel CLI 进行网页搜索、来源抽取和深度研究。 |
| `pathml` | 构建计算病理流程，处理全切片图像、切块、特征和模型。 |
| `pathogen-variant-surveillance` | 查询公共病原体变异监测数据，分析谱系、突变和时空趋势。 |
| `pathway-enrichment` | 对基因列表执行 GO、KEGG、Reactome 等通路和基因集富集分析。 |
| `peer-review` | 撰写基于证据、建设性的正式同行评审意见。 |
| `pennylane` | 构建可微量子电路、量子机器学习和混合量子—经典模型。 |
| `phylogenetics` | 从序列构建和分析系统发育树，处理比对、模型选择和树解释。 |
| `pi-agent` | 构建和操作 Pi Agent，包括工具调用、会话和代理工作流。 |
| `pkpd-modeling` | 建立药代/药效模型，估计参数并模拟剂量—浓度—效应关系。 |
| `polars` | 用 Polars 高性能处理 DataFrame、惰性查询和大规模表格数据。 |
| `polars-bio` | 使用 Polars 进行基因组区间重叠、连接和高性能生物表格分析。 |
| `pptx-posters` | 创建和审查对象可编辑的 PowerPoint 科研海报。 |
| `primekg` | 查询 Precision Medicine Knowledge Graph，探索疾病、基因、药物关联。 |
| `primer-design` | 设计并审查 PCR/RT-qPCR 引物、扩增子、特异性和实验约束。 |
| `protocolsio-integration` | 读取、校验和安全导出 protocols.io 实验协议。 |
| `pufferlib` | 使用 PufferLib 构建和优化高吞吐强化学习训练环境。 |
| `pybamm` | 用 PyBaMM 建模锂离子电池、电化学过程、退化和参数变化。 |
| `pycalphad` | 用 CALPHAD 计算相平衡、热力学性质和相图。 |
| `pydeseq2` | 用 PyDESeq2 对批量 RNA-seq 计数做差异表达分析。 |
| `pydicom` | 读取、检查、匿名化、转换和写入 DICOM 医学影像文件。 |
| `pyhealth` | 用 PyHealth 构建和验证医疗 AI 数据集、任务和模型流程。 |
| `pylabrobot` | 用 PyLabRobot 控制和模拟实验室机器人、液体处理器及耗材。 |
| `pymatgen` | 分析和转换晶体结构、材料组成、相图、能带与计算材料数据。 |
| `pymc` | 构建贝叶斯模型、MCMC 推断、后验检查和不确定性分析。 |
| `pymoo` | 求解单目标或多目标优化问题，处理约束、Pareto 前沿和算法比较。 |
| `pyopenms` | 用 PyOpenMS 处理 LC-MS/MS、色谱峰、肽段和蛋白质组数据。 |
| `pysam` | 使用 Python/HTSlib 读取和处理 SAM/BAM/CRAM、VCF/BCF 及基因组区间。 |
| `pytdc` | 使用 Therapeutics Data Commons 数据集、任务和基准进行药物 AI 研究。 |
| `pytorch-lightning` | 用 Lightning 组织 PyTorch 训练、日志、检查点、分布式训练和复现实验。 |
| `pyzotero` | 通过 Zotero API 查询、创建和管理文献条目、集合和附件。 |
| `qiime2-amplicon` | 处理 16S/扩增子测序数据，完成去噪、分类、系统发育和多样性分析。 |
| `qiskit` | 为 IBM 量子计算平台构建、模拟、转译和运行量子电路。 |
| `qutip` | 模拟封闭或开放量子系统、主方程、动力学和量子测量。 |
| `rdkit` | 用 RDKit 做化学信息学、分子表示、子结构、指纹、描述符和构象。 |
| `relion` | 配置、运行和检查 RELION 冷冻电镜单颗粒重构流程。 |
| `relsa-severity-assessment` | 进行多变量严重度评估、分层和透明的评分分析。 |
| `research-grants` | 准备科研基金申请、合规矩阵、预算叙事和提案审查。 |
| `research-lookup` | 为论文或研究简报检索当前文献并构建带来源的证据包。 |
| `rowan` | 通过 Rowan 云平台运行 pKa、构象、对接、共折叠、分子动力学等分子建模。 |
| `scanpy` | 用 Scanpy 完成单细胞 RNA-seq 质控、标准化、降维、聚类和标记基因探索。 |
| `scholar-evaluation` | 对学术成果做定性优先、证据可追溯的发展性评价，不用于对人的高风险排名。 |
| `scientific-brainstorming` | 以证据、假设、反方审查和决策记录组织科研创意讨论。 |
| `scientific-critical-thinking` | 评估科学论断、实验设计、偏倚、混杂、统计解释和证据质量。 |
| `scientific-schematics` | 生成并迭代科研示意图、网络结构图、系统图和生物通路图。 |
| `scientific-slides` | 制作科研报告、会议演讲、组会和答辩幻灯片，并检查结构和视觉效果。 |
| `scientific-visualization` | 创建和审查真实、可访问、可投稿的 Matplotlib/Seaborn/Plotly 科研图。 |
| `scientific-writing` | 起草、修订和审查科学论文或报告，强调证据来源、规范和一致性。 |
| `scikit-bio` | 用 scikit-bio 做生物序列、系统发育、多样性、PCoA 和 PERMANOVA。 |
| `scikit-learn` | 用 scikit-learn 完成分类、回归、聚类、降维、预处理、调参和 Pipeline。 |
| `scikit-survival` | 构建和评估删失数据与竞争风险的生存分析模型。 |
| `scvelo` | 根据 spliced/unspliced 单细胞计数分析 RNA velocity 和潜在时间。 |
| `scvi-tools` | 用 scVI、scANVI、totalVI、MultiVI 等概率模型整合和分析单细胞组学。 |
| `seaborn` | 用 Seaborn 绘制分布、关系、类别比较、回归、配对图和热图。 |
| `shap` | 使用 SHAP 解释机器学习预测，检查局部/全局特征贡献并绘图。 |
| `simpy` | 构建和分析离散事件模拟，包括资源队列、中断、监控和重复试验。 |
| `stable-baselines3` | 使用 PPO、SAC、DQN、TD3、A2C 等训练和评估单智能体强化学习。 |
| `statistical-analysis` | 指导统计检验选择、假设检查、效应量、功效和 APA 风格报告。 |
| `statistical-power` | 计算样本量、统计功效、最小可检测效应和敏感性分析。 |
| `statsmodels` | 用 Statsmodels 拟合 OLS、GLM、离散、混合和 ARIMA/SARIMAX 模型。 |
| `sympy` | 用 SymPy 做精确符号代数、微积分、方程、线性代数和代码生成。 |
| `tamarind` | 通过 Tamarind Bio 云端运行结构预测、蛋白设计、对接和分子动力学工具。 |
| `tellurium` | 用 Tellurium/libRoadRunner 模拟 SBML/Antimony 生化动力学并导出可复现实验。 |
| `tiledbvcf` | 用 TileDB-VCF 存储、增量导入和高效查询大规模 VCF/BCF 队列。 |
| `timesfm-forecasting` | 使用 TimesFM 做零样本时间序列预测和预测结果评估。 |
| `torchdrug` | 用 TorchDrug 构建分子图、性质预测、生成、逆合成和蛋白表示模型。 |
| `torch-geometric` | 用 PyTorch Geometric 构建 GCN、GAT、GraphSAGE、异构图和采样训练。 |
| `transformers` | 用 Hugging Face Transformers 加载、推理和微调 NLP、视觉、音频及多模态模型。 |
| `treatment-plans` | 对已由合格专业人员确定的治疗方案做格式化和结构校验，不负责临床决策。 |
| `umap-learn` | 使用 UMAP 做非线性降维、可视化、聚类预处理和监督/半监督嵌入。 |
| `uncertainty-and-units` | 在科学计算中跟踪物理单位、不确定度、传播规则和结果有效位数。 |
| `usfiscaldata` | 查询美国财政部 Fiscal Data API 的国债、收支、利率和拍卖数据。 |
| `vaex` | 用 Vaex 处理大于内存的表格数据、惰性表达式、流式统计和分箱可视化。 |
| `venue-templates` | 为期刊、会议、海报和基金选择并检查官方格式模板与投稿规则。 |
| `waypoint-bio` | 支持 Waypoint/Outpost Bio 相关实验平台、数据和生物研究工作流。 |
| `what-if-oracle` | 对科研计划做多情景推演，明确假设、风险、二阶影响和决策触发点。 |
| `zarr-python` | 用 Zarr v3 存储和查询分块 N 维数组，并连接 NumPy、Dask、Xarray 和云存储。 |

## 八、Codex 插件附带的当前可调用技能（11 个）

| 插件/仓库 | Skill | 用来做什么 / 有什么用 |
|---|---|---|
| OpenAI bundled `computer-use` | `computer-use:computer-use` | 控制 Windows 应用和浏览器界面，适合必须通过真实 UI 完成的操作。 |
| OpenAI bundled `visualize` | `visualize:visualize` | 在对话中创建交互式可视化、模拟、比较图和解释工具。 |
| OpenAI curated `plugin-creator` | `plugin-creator:create-plugin` | 创建本地或云端插件、MCP 工具、应用与可复用工作流。 |
| OpenAI curated `plugin-creator` | `plugin-creator:prepare-plugin-submission` | 准备插件公开提交所需的元数据、示例、演示和审核访问材料。 |
| OpenAI curated `plugin-creator` | `plugin-creator:update-plugin` | 检查并修改已有插件的技能、工具、UI、元数据和配置。 |
| OpenAI curated `plugin-management` | `plugin-management:plugin-management` | 发现插件、检查权限与依赖、管理连接或卸载插件。 |
| OpenAI curated `sites` | `sites:sites` | 创建、修改和发布网站、落地页、仪表板、门户或交互工具。 |
| OpenAI curated `work-pets` | `work-pets:create-pet` | 创建、校验、预览和启用 ChatGPT Work 动画宠物。 |
| OpenAI curated `work-pets` | `work-pets:pets` | 列出、查看、选择、下载或删除已有动画宠物。 |
| OpenAI curated `work-pets` | `work-pets:update-pet` | 更新或修复宠物名称、描述和精灵图。 |
| OpenAI curated `zotero` | `zotero:Zotero` | 连接 Zotero Desktop，检索文献、集合和全文，导出 BibTeX 并插入引用键。 |

## 九、插件缓存中存在但当前未公开的模板/示例（21 个）

这些文件位于插件缓存中，但不在本会话 Available skills 列表里，通常由其他插件内部调用或作为模板示例使用。

| 缓存包 | Skill | 用来做什么 / 有什么用 |
|---|---|---|
| `openai-templates` | `artifact-template-analytics-dashboard` | 分析仪表板的成品模板。 |
| `openai-templates` | `artifact-template-business-review` | 业务复盘文档模板。 |
| `openai-templates` | `artifact-template-design-report` | 设计评审或设计报告模板。 |
| `openai-templates` | `artifact-template-experiment-analysis` | 实验分析与结论汇报模板。 |
| `openai-templates` | `artifact-template-financial-budget` | 财务预算表与说明模板。 |
| `openai-templates` | `artifact-template-investment-committee-memo` | 投资委员会备忘录模板。 |
| `openai-templates` | `artifact-template-legal-memorandum` | 法律备忘录结构模板。 |
| `openai-templates` | `artifact-template-market-trends-report` | 市场趋势报告模板。 |
| `openai-templates` | `artifact-template-minimal-letterhead` | 简洁信头与正式函件模板。 |
| `openai-templates` | `artifact-template-operating-calendar` | 运营日历和节奏规划模板。 |
| `openai-templates` | `artifact-template-operating-review` | 运营评审模板。 |
| `openai-templates` | `artifact-template-project-kickoff` | 项目启动材料模板。 |
| `openai-templates` | `artifact-template-project-tracker` | 项目进度跟踪器模板。 |
| `openai-templates` | `artifact-template-sales-pipeline` | 销售漏斗与机会跟踪模板。 |
| `openai-templates` | `artifact-template-simple-dark-mode` | 简洁深色界面模板。 |
| `openai-templates` | `artifact-template-simple-light-mode` | 简洁浅色界面模板。 |
| `openai-templates` | `artifact-template-strategy-memorandum` | 战略备忘录模板。 |
| `openai-templates` | `artifact-template-system-design` | 系统设计文档模板。 |
| `openai-templates` | `artifact-template-team-alignment` | 团队目标和协作对齐模板。 |
| `openai-templates` | `artifact-template-three-statement-forecast` | 三大财务报表预测模板。 |
| `plugin-creator` 内嵌示例 | `starter-workflow` | 创建插件时使用的示例工作流骨架，不是独立安装的用户技能。 |

## 十、使用建议

1. 平时不需要手动指定 Skill。只要请求与描述匹配，Codex 会自动加载对应说明。
2. 需要强制使用时，可以直接说：`请使用 results-analysis 分析这些实验结果`。
3. Skill 不等于依赖环境。例如 `scanpy`、`rdkit`、`matlab`、`qiskit` 仍可能要求另装软件或配置账号/API。
4. 对当前电子鼻毕业设计，最有直接价值的一组是：`daily-coding`、`bug-detective`、`verification-loop`、`scikit-learn`、`pytorch-lightning`、`statistical-analysis`、`results-analysis`、`scientific-visualization`、`nature-writing` 和 `nature-figure`。
5. `codex-autoresearch` 已在磁盘上，但当前会话没有注册显示；如后续仍不出现，可单独检查其 frontmatter 或重新安装。
