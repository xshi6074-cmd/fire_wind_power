# 物理风速基线

负责：NWP 风速的尾流、地形及其他物理校正。本模块基线：**原始 NWP 不校正**。

当前补充：[D30／4h 参考风速修正交接](docs/site_calibration_20261203/README.md)。这是原局部实验的归档，未升级默认方法；参数包尚无共享下载地址。

## 已有轮子

| 内容 | 权威实现/入口 |
| --- | --- |
| 逐机 NOJ/Jensen 有效风速表 | [../pipeline/single_farm/code/scripts_24h/gen_wake_tables.py](../pipeline/single_farm/code/scripts_24h/gen_wake_tables.py) |
| Block1 尾流与功率物理链 | [../pipeline/source_transfer/code/src/block1/physical.py](../pipeline/source_transfer/code/src/block1/physical.py) |
| 冻结参考物理实现 | [../pipeline/single_farm/code/kp_frozen_baseline/src/physical_reference.py](../pipeline/single_farm/code/kp_frozen_baseline/src/physical_reference.py) |

方法可保留自己的脚本和环境。跨模块耦合包集中在 pipeline，避免把历史方法拆坏；表中链接是当前维护位置，不另复制实现。使用 [pipeline/run.py](../pipeline/run.py) 可从仓库根目录启动已有模块/脚本，或按方法 README 在指定工作目录运行。

## 接口与消融

输出逐机基准风速及其定义；不要把整场功率的立方根反推当逐机有效风速。地形校正尚未有登记实现。功率曲线归 power。

有/无校正；尾流×清洗四臂使用同一 report mask，下游按相同规则重训。

实验按 [候选共识](../Protocol/consensus.md) 和 [贡献要求](../Protocol/contribution.md) 登记；本模块 [handoff](handoff.md) 说明当前状态。结果从 [总索引](../results/README.md) 按协议进入。

## 参考图

物理风速校正必须同时画风速和整场功率D折线图，已有物理/NWP基线与新校正同图，每个H分别出图。可运行入口及字段见 [新方法操作指南](../reporting/README.md)。下文参考图按两个目标分别维护，尾流表诊断不能替代最终双目标对照。

默认一张 D×预测时长的配对主图，必要时补一张本模块诊断图。当前图表入口见 [绘图服务](../reporting/README.md)，新方法以新增系列加入兼容协议的参考图。旧协议单独保留，不混排。新五模块参考图尚未全部建立，禁止用空白/样例冒充结果。
