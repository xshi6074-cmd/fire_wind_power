# 主结果总索引

**新增改进从 [双目标D折线图交付指南](../reporting/README.md) 开始。** 下表是旧评测索引；输入、物理、模型改动需要把本轮基线与变体的新评分接入风速／整场功率两套图，不能拿旧图代替。

目录重构不改变原实验结论或验证等级；以下按原协议保留，尚未统一审成一个排行榜。

权重复用：[62份 K&P LoRA 的清单、下载与加载说明](../pipeline/single_farm/results/kp_lora_adapters_20261201/README.md)。权重由仓库 Release 分发；原24h、冷启动和恢复基准分别登记，未完成实验未纳入。

功率基准：[CatBoost最终模型与3个OOF模型](../power/results/kp_catboost_base_20261202/README.md)，含原配置、特征顺序、哈希及CPU重放记录，供旧功率残差适配器配套使用。

| 结果组 | 主图/主表/解释入口 | 适用范围 |
| --- | --- | --- |
| CNC 风速研究 | [主结果](../pipeline/single_farm/results/README.md) | 原CNC数据/单位/选择协议 |
| K&P U/M 冻结模型 | [结果](../pipeline/single_farm/results/kp_frozen_baseline_20261125/README.md) | 四日起报等原协议 |
| D30／4h 场站校准（历史探索） | [公式与既有结果](../physics/results/site_calibration_D30_H4_20261201/README.md) | 同批冻结 Chronos-2／TimesFM 3.0；非全网格、待共同协议复核 |
| K&P 物理参考 | [结果](../pipeline/single_farm/results/kp_physics_20261126/README.md) | 直接与残差组；后处理差异见原记录 |
| K&P FM LoRA | [结果](../pipeline/single_farm/results/kp_fm_lora_20261127/README.md) | 原300步实验 |
| 十月结构单点适配 | [结果](../pipeline/single_farm/results/kp_october_point_gefs_20261128/README.md) | 修正版三seed；均值与集成分别记 |
| D/H 单场冷启动 | [结果](../pipeline/single_farm/results/kp_coldstart_grid_20261201/README.md) | 1h/4h与旧24h分开，物理/清洗未作完成发布 |
| Block1 与源场冷启动 | [结果](../pipeline/source_transfer/results/README.md) | W0–W3等，风域审计与替代关系见原记录 |

每个结果组保留自身图表和来源。新正式方法登记所属模块/基线/实验卡、协议版本、结果记录和图表入口；状态区分探索、有收益、负结果、待审计、被替代。方法被替代仍保留必要负结果和证据。
