# 风电风速与功率实验：2026-12-05 运行快照

K→P 全部完成，P→K 尚在运行。Chronos-2 采用风速 NWP 误差、QKVO LoRA，1/4/24h 和 D7/14/30/90；D 包含训练及选轮。源场 S0 普通微调，S1 加照抄惩罚；A=S0→普通，B=S0→惩罚，C=S1→普通，D=S1→惩罚，T=目标场从原模型普通微调，Z0/Z1=源场零样本。J2 固定 A 骨干，输出三条五点曲线与概率，J0 为 A 的 P50。训练按 epoch 和 D 内早停，NWP 同一起报按 +7h 可用性。

![迁移和惩罚对照](chronos.png)

[汇总风速 RMSE 与照抄诊断](chronos_transfer.csv)；[五点事件指标](joint_events.csv)。事件阈值和报警阈值由选轮段决定，各组不同，比较时结合事件数、误报与基率。

## 已完成旧实验

![尾流与功率](power.png)

[旧风速及整场功率评分](old_scores.csv)：功率按逐机分箱中位数曲线和线性插值换算并求和，功率 loss 不回传。不同清洗组的评分有效点可能不同，不能直接把差异归因于清洗。无尾流版本一并展示。

[十月架构 GRU＋MLP 双向迁移评分](gru_transfer.csv)：与 Chronos-2 是不同结构。

![网格与旁路](grid_shape.png)

[网格和旁路评分](grid_shape_scores.csv)：网格/成员信息由新增旁路接入，不能将效果完全归因于单一输入。直接递归部分发散或手动停止，不作为有效收益。

数据、逐点预测和权重留在运行环境。详细配置见 [Chronos 迁移实验卡](../../code/chronos_transfer/experiment.json)，单场旁路见 [说明](../../../single_farm/code/wind_extensions/README.md)。
