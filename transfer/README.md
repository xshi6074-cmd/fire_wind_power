# 源场迁移

负责：真实/合成源场、初始化、零样本及目标场适配。本模块基线：**目标场同D天从头训练**。

## 已有轮子

| 内容 | 权威实现/入口 |
| --- | --- |
| 真实源场冷启动实验 | [../pipeline/source_transfer/code/scripts/coldstart_gefs.py](../pipeline/source_transfer/code/scripts/coldstart_gefs.py) |
| 冷启动与源场方法包 | [../pipeline/source_transfer/code/](../pipeline/source_transfer/code/) |
| 合成源域生成 | [../pipeline/source_transfer/code/src/block1/synthetic.py](../pipeline/source_transfer/code/src/block1/synthetic.py) |
| 原实验结果 | [../pipeline/source_transfer/results/README.md](../pipeline/source_transfer/results/README.md) |

方法可保留自己的脚本和环境。跨模块耦合包集中在 pipeline，避免把历史方法拆坏；表中链接是当前维护位置，不另复制实现。使用 [pipeline/run.py](../pipeline/run.py) 可从仓库根目录启动已有模块/脚本，或按方法 README 在指定工作目录运行。

## 接口与消融

迁移是独立研究部分，作用于模型/功率训练。目标场D与源场数据量分开登记。合成源域生成不等于已验证合成迁移收益。

目标从头/源场零样本/仅目标适配/源场初始化后适配；必要时源数据、适配位置、源选择逐项消融。

实验按 [候选共识](../Protocol/consensus.md) 和 [贡献要求](../Protocol/contribution.md) 登记；本模块 [handoff](handoff.md) 说明当前状态。结果从 [总索引](../results/README.md) 按协议进入。

## 参考图

默认一张 D×预测时长的配对主图，必要时补一张本模块诊断图。当前图表入口见 [绘图服务](../reporting/README.md)，新方法以新增系列加入兼容协议的参考图。旧协议单独保留，不混排。新五模块参考图尚未全部建立，禁止用空白/样例冒充结果。
