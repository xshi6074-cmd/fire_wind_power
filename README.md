# fire_wind_power

目前主要做的是提供人与agent相对友好的协作空间、防止仓库会慢慢变成垃圾堆、提供几种可能的入口，给agent们写了基本通用的执行、汇报、代码管理约束。至于合作如何...暂时没有考虑
[一些思路，请随时补充](https://app.notion.com/p/406aaacddef181dd8953e0a8b27b0593)

## 开始使用

先读本页及 [Protocol 入口](Protocol/README.md)，再读所涉及方向的 handoff.md。handoff 以外的细节按当前任务读取。

| 方向 | 工作目录 | 当前交接 |
| --- | --- | --- |
| 风速预测 | [parts/wind_prediction/](parts/wind_prediction/) | [handoff.md](parts/wind_prediction/handoff.md) |
| 冷启动（30 天目标场） | [parts/cold_start/](parts/cold_start/) | [handoff.md](parts/cold_start/handoff.md) |
| 尾流 | [parts/wake/](parts/wake/) | [handoff.md](parts/wake/handoff.md) |
| 硬件配件问题 | [parts/hardware/](parts/hardware/) | [handoff.md](parts/hardware/handoff.md) |
| 并网 | [parts/grid/](parts/grid/) | [handoff.md](parts/grid/handoff.md) |
| 数据问题 | [parts/data_quality/](parts/data_quality/) | [handoff.md](parts/data_quality/handoff.md) |
| 综合决策 | [parts/decision/](parts/decision/) | [handoff.md](parts/decision/handoff.md) |

## 每个方向的文件

| 位置 | 用途 |
| --- | --- |
| code/ | 当前维护源码、配置、执行与绘图入口；依赖随实际代码建立 |
| results/ | 主图、主要汇总结果及其复现记录 |
| docs/ | 当前设计、依据、流程图、阶段报告及有必要保留的历史结论 |
| ideas/ | 尚未验证的想法；写明问题和依据，开始实施后链接到正式设计 |
| handoff.md | 面向未参与者的摘要，以及当前状态、关键入口、阻塞与下一步 |

数据、模型权重、全量预测、日志和全量图片放在仓库外。仓库保留必要的数据说明、外部位置、关键图表和复现入口，见 [数据与结果](Protocol/data-and-results.md)。

跨方向接口见 [接口约定](docs/interfaces.md)。共享实现从真实复用中提取，出现需要时再建立 shared/。

已有调研入口：[风机冷启动：业务切口与研究入口](https://app.notion.com/p/406aaacddef181dd8953e0a8b27b0593)。该页提供阅读入口，尚未形成已验证的技术路线。本仓库中的代码、运行结果和当前交接以 Git 中的版本为准；外部笔记引用其位置，避免两边维护同一份“当前结论”。

## 当前状态
风速预测方向保留[CNC站研究](parts/wind_prediction/results/README.md)和[Kelmarsh／Penmanshiel U/M冻结评测](parts/wind_prediction/results/kp_frozen_baseline_20261125/README.md)，新增[物理参考功率的直接组与残差组](parts/wind_prediction/results/kp_physics_20261126/README.md)。新入口包含三组定义、两份结果表和覆盖六模型／两场的主图；均未微调，尚非全年验证或完整M＋S。冷启动方向已完成 Block 1 数据/物理/特征链路、去泄漏 P_phy 与 W0–W3 多种子实验，主结果见[冷启动 results](parts/cold_start/results/README.md)；其余方向以对应 handoff.md 为准。
