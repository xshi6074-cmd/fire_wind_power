# 风电预测协作仓库

主要创新围绕单场：**输入 → 物理风速基线 → 风速残差修正 → 功率映射**。源场迁移独立维护，比较源场预训练与目标场适配的贡献。

## 开始工作

先读 [候选共识](Protocol/consensus.md)、[贡献与消融](Protocol/contribution.md)，再读负责模块的 README 和 handoff。现有代码、结果保留各自协议；目录迁移不代表旧结果已满足新门槛。

| 模块 | 轮子与工作入口 | 当前交接 |
| --- | --- | --- |
| 输入与预处理 | [inputs](inputs/README.md) | [handoff](inputs/handoff.md) |
| 物理风速基线 | [physics](physics/README.md) | [handoff](physics/handoff.md) |
| 单场风速模型 | [wind](wind/README.md) | [handoff](wind/handoff.md) |
| 功率映射与直接功率 | [power](power/README.md) | [handoff](power/handoff.md) |
| 源场迁移 | [transfer](transfer/README.md) | [handoff](transfer/handoff.md) |

共同网格：**D＝7／14／30／90 天；未来 1h／4h／24h＝6／24／144 点，10 分钟分辨率。** D 是目标场可学习标签的总预算，包含训练和选轮。其余通用参数以候选共识的状态为准，未决项不得自行补成全队默认值。

方法可自带脚本、环境和运行方式。新增方法要指定本模块已有基线，固定共同条件完成消融；有效贡献经审查才进入 main 的正式方法与推荐清单。协议变更先汇报、请求审计。

## 跑实验和交付

改输入、物理风速或模型时，必交风速／整场功率两套D折线图，每个预测时长分别出图。[这里有空表生成、字段说明和新方法出图命令](reporting/README.md)，不用修改硬编码模型名单。旧评测复现入口单列保留。

1. 用 [实验卡](Protocol/templates/experiment.json) 记录改什么、对照、固定条件、网格、预算、判据及产物。
2. 用 [流水线入口](pipeline/README.md) 找到真实实现；批量前检查全网格依赖，并走实际设备的代表性首件。
3. 用 [评测入口](evaluation/README.md) 选择与该实验协议一致的评分器；用 [结果服务](reporting/README.md) 统一交付图表、记录和交接。
4. [结果总索引](results/README.md) 保留各协议主图与旧结论；核查后再进入同一比较。

[完整候选协议](Protocol/README.md) · [架构图](docs/plan-map.md) · [接口](docs/interfaces.md) · [迁移与验证](docs/reorganization.md) · [贡献来源](docs/contributions.md)

数据、样本级预测、权重、全量日志留仓库外。硬件、并网、决策保留在 [applications](applications/README.md)。
