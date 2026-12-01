# 功率映射与直接功率

负责：逐机曲线、可微功率头、整场直接/残差预测。本模块基线：**只用D内训练段拟合的逐机曲线；历史CatBoost按其原协议保留**。

## 已有轮子

| 内容 | 权威实现/入口 |
| --- | --- |
| CatBoost base、OOF、评分和契约 | [code/kp_basefit/](code/kp_basefit/) |
| 逐机曲线及功率路线 | [../pipeline/single_farm/code/coldstart/power_route.py](../pipeline/single_farm/code/coldstart/power_route.py) |
| 可微功率映射 | [../pipeline/single_farm/code/coldstart/power_diff.py](../pipeline/single_farm/code/coldstart/power_diff.py) |
| Block1 曲线物理链 | [../pipeline/source_transfer/code/src/block1/physical.py](../pipeline/source_transfer/code/src/block1/physical.py) |

方法可保留自己的脚本和环境。跨模块耦合包集中在 pipeline，避免把历史方法拆坏；表中链接是当前维护位置，不另复制实现。使用 [pipeline/run.py](../pipeline/run.py) 可从仓库根目录启动已有模块/脚本，或按方法 README 在指定工作目录运行。

## 接口与消融

功率主指标整场RMSE kW；逐机求和使用完整风场有效掩码。曲线训练数据、风域、额定值及后处理显式记录。

曲线单用→风速修正再映射；直接功率与残差；功率loss回传/不回传均保留风速loss。

实验按 [候选共识](../Protocol/consensus.md) 和 [贡献要求](../Protocol/contribution.md) 登记；本模块 [handoff](handoff.md) 说明当前状态。结果从 [总索引](../results/README.md) 按协议进入。

## 参考图

默认一张 D×预测时长的配对主图，必要时补一张本模块诊断图。当前图表入口见 [绘图服务](../reporting/README.md)，新方法以新增系列加入兼容协议的参考图。旧协议单独保留，不混排。新五模块参考图尚未全部建立，禁止用空白/样例冒充结果。
