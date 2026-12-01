# 已有贡献与规则依据

整理基准：`b6186999a1b6428f9b9b7b4f14845405e7b405b3`。以下按代码/结果及 Git 提交记录定位工作，不以提交数分配作者权重，也不把 AI、操作者、提交者自动等同于科研作者。团队三人的身份映射及最终署名由用户确认。

| 工作线 | 仓库证据 | 新结构入口 |
| --- | --- | --- |
| 冻结 FM、物理参考输入/残差、六模型结果 | 3044183877ug-debug：e4db46d、de1cd81，bce2511 修时间索引/隔离 | pipeline/single_farm/code/kp_frozen_baseline |
| CPU 功率 base、OOF 残差、独立评分 | zian：072eb7a、69178f7 | power/code/kp_basefit |
| 数据清洗、物理、GEFS 对齐、冷启动、真实/合成源域与迁移 | Jesse-dry：c14289f、7b5ef07、5027788、eb39457 | pipeline/source_transfer；五块 README 按阶段定位 |
| CNC、FM LoRA、十月结构、冷启动网格、运行门控与交接 | xinshi：502479e、867106d、154c218、3db0297、b618699 | wind/code/wind_forecast、pipeline/single_farm |

## 与用户合作记录中提炼的通用候选

已有工作要求单项消融、固定对照；区分 seed 平均和预测集成、诊断与训练、实现与收益。K&P 执行/验收实际暴露：只验一个 D/H 不足以放行全网格、masked NaN 仍可能污染、NaN 比较可假通过、默认上下文/后处理影响计算、临时 CUDA 探针也要守资源边界。

这些形成 consensus、code、data-and-results 的规则候选。没有把个人 session、机器卡号、桌面记录、凭据或当前未发布实验结果复制入团队仓库。仓库之外的后续运行不在本次核验范围内。

代码与权重的版本、来源和复现能力必须明确；贡献/署名不是按模型体积、代码行数或涨点单一指标排序。已有原始提交和历史 provenance 保留。
