# Gitee 项目提交说明

## 1. 本项目的提交范围

用户确认：除数据集外，项目其余交付内容保留，包含源码、配置、项目文档、模型权重、标准化器、实验结果、论文、毕业材料和技能记录。

| 内容 | 提交策略 |
|---|---|
| `models/`、`training/`、`utils/`、`datasets/`、`scripts/`、`tests/`、`configs/` | 提交源码与配置。 |
| `README.md`、`docs/`、`environment.yml`、`requirements.txt`、`pytest.ini`、`.gitignore` | 提交项目说明及开发配置。 |
| `checkpoints/` | 提交已有权重、标准化器、配置；没有重新训练或转换旧权重。 |
| `results/` | 提交已有指标、预测、图表和特征结果，包含既有排障目录；排障结果不当成正式对照。 |
| `论文/`、`毕业报告的其他事宜/`、`skill_inventory/` | 保留提交范围，但不包含调研数据集压缩包与系统缓存。 |
| `data/raw/`、`data/processed/` | 不提交数据内容，仅提交占位文件与数据说明。 |
| `毕业报告的其他事宜/跨批次气体漂移数据集调研/数据集文件/**/*.zip` | 不提交下载的数据集压缩包。 |
| `.local/`、`tmp/`、Python/pytest缓存、编辑器临时文件、密钥和 `.env` | 不提交。 |

模型源码 `models/*.py` 和权重 `checkpoints/**/best.pt` 都在提交范围内。排除的是数据集，不是模型。

## 2. 提交前核对

在项目根目录的 VS Code 终端执行：

```powershell
git status --short
git status --short --untracked-files=all
git diff --check
git ls-files -ci --exclude-standard
```

最后一条检查“已经被 Git 跟踪，但现在匹配忽略规则”的文件。`.gitignore` 不会自动取消已有跟踪；本次整理不修改 Git 索引或历史。[Git 官方说明](https://git-scm.com/docs/gitignore)

本次检查前仓库位于 `main`，已经存在 `origin`；不要重复初始化或直接覆盖原远程地址。示例命令不等于本次已执行提交或上传。

## 3. 后续提交与推送

确认所有待提交文件均符合范围后，再执行以下步骤；这里仅提供操作说明，不替用户执行：

```powershell
git add .
git diff --cached --stat
git diff --cached --name-only
git diff --cached --check
```

检查清单不能出现 `data/raw/` 或 `data/processed/` 的实际数据文件；只有 `.gitkeep` 占位允许提交。核对后提交，例如：

```powershell
git commit -m "chore: organize drift compensation project"
```

在 Gitee 建立目标仓库并确认其地址后，使用独立远程名保留已有 `origin`：

```powershell
# 下列地址必须替换为自己的真实 Gitee 仓库地址，不能直接照抄占位地址。
git remote add gitee https://gitee.com/YOUR_ACCOUNT/YOUR_REPOSITORY.git
git push -u gitee main
```

若 `gitee` 远程已存在，先运行 `git remote -v` 检查，不要重复添加。若目标仓库已有独立提交，先检查双方历史并选择正常合并方式；不要直接强制推送。本次不改写历史、不执行 force push，也不创建或修改任何远程资源。

## 4. 容量、材料与隐私

本地原始数据约2668 MiB、缓存约6.56 MiB，这两部分排除后仍有权重、结果、论文和毕业材料。目录文件总大小不是实际 Git 仓库大小；Git 历史中的二进制旧版本仍可能占空间。Gitee 会检查大文件和仓库容量，应以自己的仓库/账号当前配额为准，不保证一次推送一定成功。[Gitee 官方容量说明](https://help.gitee.com/questions/仓库体积过大，如何减小)

本次没有擅自加入 Git LFS、迁移旧二进制、压缩论文或删改历史；如遇容量限制，应先确认限制和文件清单，再决定使用 LFS、附件存储或重新规划交付范围。

2026-10-13 的本地检查：按当前 Git 跟踪文件和未忽略文件统计，待提交内容约296 MiB，最大单文件约10.62 MiB。这只是工作区文件体积，不包含完整 Git 历史，也不是远程配额验证。

论文原文、个人毕业材料可能涉及版权及隐私，公开仓库前请确认传播权限并检查个人信息。源码的授权范围与数据/论文的授权不是一回事，本次不擅自添加开源 LICENSE。已有配置与结果也可能记录旧工作目录绝对路径；不要批量替换而破坏结果与权重的关联。

## 5. 在另一台电脑复现

1. 获取项目并准备 `breath_ai` 环境，保持 PyTorch 2.1.x。
2. 按 [数据说明](../data/README.md) 从官方来源获取并解压数据。
3. 在项目根目录执行预处理，生成本地缓存。
4. 按 README 运行训练或加载兼容当前结构的权重。

```powershell
conda run --no-capture-output -n breath_ai python datasets/prepare_data.py --dataset all
conda run --no-capture-output -n breath_ai python -m pytest
```

只检查不依赖真实数据的测试：

```powershell
conda run --no-capture-output -n breath_ai python -m pytest -m "not real_data"
```

缺少真实缓存时，相应数据测试和真实训练集成测试跳过，不代表真实数据流程已经通过。两层 FC 分类头版本与旧单层分类头权重不兼容；仓库中历史权重需使用对应代码版本，或者重新训练后生成新版权重。

本次逐个检查 `checkpoints/` 下的114个 `best.pt`，均含旧单层分类头参数，不能直接使用当前代码严格加载。本次保留其原始文件，未伪造转换或重训；测试通过的是测试目录里新训练的新结构权重，不是这些历史权重。

跨机器移动还需核对保存配置中的 `checkpoint_dir` 与 `result_dir`：补图优先读取保存的 `checkpoint_dir`；评估、预测和特征导出默认写入保存的 `result_dir`。因此复制后路径不会自动迁移。对兼容权重，三个独立导出脚本可用 `--output` 指定新输出位置；补图前先归档原配置，再核对并调整结果配置中的权重路径。不要直接批量改写历史实验配置。
