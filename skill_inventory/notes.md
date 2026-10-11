# Notes: 已安装 Codex Skills 清单

## 数据来源

- 全局技能目录：`C:\Users\21236\.codex\skills`
- Codex 内置系统技能目录：`C:\Users\21236\.codex\skills\.system`
- 插件缓存目录：`C:\Users\21236\.codex\plugins\cache`

## 待核对内容

- 技能目录名与 `SKILL.md` 的 `name`、`description`
- 用户安装的 GitHub 仓库归属
- 插件附带技能的插件包归属

## 盘点结果

- 全局目录中带 `SKILL.md` 的目录：241 个。
- 分批来源：早期独立技能 2 个、nature-skills 20 个、codex-autoresearch 1 个、claude-scholar 41 个、scientific-agent-skills 177 个。
- `.system` 中有 5 个 `SKILL.md`，当前会话公开 4 个，`review-agent` 为内部审查代理说明。
- 插件缓存中有 32 个 `SKILL.md`：当前会话公开 11 个；其余为 20 个模板技能和 1 个嵌套示例技能。
- 当前会话公开的可调用技能总数：254 个。
- 磁盘上的 `SKILL.md` 总数：278 个；其中 24 个未在当前会话技能列表中公开。

## 最终验证

- K-Dense 预期 177，文档实际 177，缺失 0，重复 0。
- 其余章节：系统 5、独立 2、Nature 20、Autoresearch 1、Claude Scholar 41、活动插件 11、缓存模板/示例 21。
- 文档占位符剩余 0；总计 344 行。
