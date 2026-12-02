# 输入与预处理

负责：单点/周边 NWP、历史 SCADA、因果清洗与特征。本模块基线：**单点预报＋原有基础有效性和 mask**。

## 已有轮子

| 内容 | 权威实现/入口 |
| --- | --- |
| SCADA/GEFS 下载及审计 | [code/kp_baseline/prepare_kp.py](code/kp_baseline/prepare_kp.py) |
| Block1 下载/清洗/特征 | [../pipeline/source_transfer/code/src/block1/](../pipeline/source_transfer/code/src/block1/) |
| 冻结基线准备输入 | [../pipeline/single_farm/code/kp_frozen_baseline/src/](../pipeline/single_farm/code/kp_frozen_baseline/src/) |
| FM 清洗对照 | [../pipeline/single_farm/code/coldstart/cleaning.py](../pipeline/single_farm/code/coldstart/cleaning.py) |

方法可保留自己的脚本和环境。跨模块耦合包集中在 pipeline，避免把历史方法拆坏；表中链接是当前维护位置，不另复制实现。使用 [pipeline/run.py](../pipeline/run.py) 可从仓库根目录启动已有模块/脚本，或按方法 README 在指定工作目录运行。

## 接口与消融

缺测、异常、停机、限电分别表示；NWP 保存 init/available/valid time。清洗仅按因果可用信息改变输入/训练样本，评分真值与人群独立固定。

原始单点→加入周边；基础清洗→因果清洗，先各自消融，再按假设组合。

实验按 [候选共识](../Protocol/consensus.md) 和 [贡献要求](../Protocol/contribution.md) 登记；本模块 [handoff](handoff.md) 说明当前状态。结果从 [总索引](../results/README.md) 按协议进入。

## 参考图

本模块新改进必交风速／整场功率两套D折线图，每个H单独出图；按 [新方法操作指南](../reporting/README.md) 创建评分空表、导入自己的评分结果、检查并生成。周边输入或清洗改动不能只交输入诊断图。下文“默认一张”按每个目标理解，双方评分契约必须一致。

默认一张 D×预测时长的配对主图，必要时补一张本模块诊断图。当前图表入口见 [绘图服务](../reporting/README.md)，新方法以新增系列加入兼容协议的参考图。旧协议单独保留，不混排。新五模块参考图尚未全部建立，禁止用空白/样例冒充结果。
