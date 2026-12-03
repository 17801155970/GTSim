# GTSim 仓内 skills

用户指定来源：`https://github.com/17801155970/GTSim`，提交
`e6a53c68e4355699142ff54a9f8f242a942fef71`（短版本 `e6a53c6`）。

- [gtsim-tile-audit](gtsim-tile-audit/SKILL.md)：入口、分块、拓扑、工作量、地址、依赖及时间的逐层核验。
- [gtsim-ppu15-tune](gtsim-ppu15-tune/SKILL.md)：固定 PPU 1.5 硬件参数，比较合法的 tile 调度候选。

两个 `SKILL.md` 保持上游原文，下载后已逐字节核对 Git blob 哈希。
这是仓库内的 skill 副本，不是用户全局 skills 目录的安装。

当前主线 `09f8d37` 不含这两个 skill 引用的 tile 引擎及寻优脚本。
首次执行使用指定提交的隔离快照，位于
`tuning/ppu15-skill-run-20261203/upstream/`。
skill 中相对于仓库根目录的命令，需要在该快照根目录执行，或在已包含匹配 tile 引擎的开发分支执行。
不要把仅安装 skill 文档误认为主线已经合入 tile 引擎。

首次寻优的脚本、回执、审计及复现方法位于
[tuning/ppu15-skill-run-20261203](../tuning/ppu15-skill-run-20261203/REPORT.md)。
