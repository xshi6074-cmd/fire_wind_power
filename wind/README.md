# 单场风速模型

负责：直接风速、NWP残差、底座适配位置及损失。本模块基线：**原始 NWP；每个学习方法另指定自身冻结/原结构基线**。

## 已有轮子

| 内容 | 权威实现/入口 |
| --- | --- |
| CNC 模型、loss 和契约检查 | [code/wind_forecast/](code/wind_forecast/) |
| TimesFM/Chronos LoRA | [../pipeline/single_farm/code/fm_finetune/](../pipeline/single_farm/code/fm_finetune/) |
| D/H 冷启动模型与可微功率路线 | [../pipeline/single_farm/code/coldstart/](../pipeline/single_farm/code/coldstart/) |
| 十月结构单点适配 | [../pipeline/single_farm/code/october_supplement/](../pipeline/single_farm/code/october_supplement/) |

方法可保留自己的脚本和环境。跨模块耦合包集中在 pipeline，避免把历史方法拆坏；表中链接是当前维护位置，不另复制实现。使用 [pipeline/run.py](../pipeline/run.py) 可从仓库根目录启动已有模块/脚本，或按方法 README 在指定工作目录运行。

## 接口与消融

残差目标是观测风速减基准，恢复时加回同目标时刻同机组基准。声明冻结/训练参数、归一化、截断及上下文。

冻结→QKVO；需要时输出头对照；换loss、输入、底座分别立项，不能混归因。

实验按 [候选共识](../Protocol/consensus.md) 和 [贡献要求](../Protocol/contribution.md) 登记；本模块 [handoff](handoff.md) 说明当前状态。结果从 [总索引](../results/README.md) 按协议进入。

## 参考图

结构、底座适配或loss改动必须同时交风速／整场功率D折线图，每个H单独出图，按 [新方法操作指南](../reporting/README.md) 接自己的方法。下文参考图按两个目标分别维护；只画风速涨点不算完整交付。

默认一张 D×预测时长的配对主图，必要时补一张本模块诊断图。当前图表入口见 [绘图服务](../reporting/README.md)，新方法以新增系列加入兼容协议的参考图。旧协议单独保留，不混排。新五模块参考图尚未全部建立，禁止用空白/样例冒充结果。

本地新增实验：[9×9网格/成员信息、长时递归、尖峰旁路](../pipeline/single_farm/code/wind_extensions/README.md)。含完整单格入口和三条独立配置，尚无真实数据收益结论。
