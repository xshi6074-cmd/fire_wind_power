# 20261201_coldstart_multiseed 结果记录

- 问题／假设：去 P_phy 与加尾流的 1% 级差异是否只是种子噪声。
- 产生结果的代码提交：随本结果记录一同提交（`scripts/coldstart_gefs.py --seed/--no-phy/--wake`、`scripts/summarize_coldstart_grid.py`、`scripts/paired_multiseed.py`）。
- 入口、命令与配置：`python scripts/coldstart_gefs.py --seed 0..4 [--no-phy|--wake]`；GEFS 2023、W0–W3。
- 数据版本／指纹、预处理、筛选及划分：GEFS 2023（31 成员、init+7 h）；GEFS 风域曲线；尾流表用 GEFS u/v 方向。
- 依赖、设备、必要环境及随机种子：Python 3.12、LightGBM 4.7；种子 0/1/2/3/4（残差 0/1/2）。
- 指标定义、单位、样本范围与聚合：场站级 RMSE/MAE/Bias（kW）；seeds × windows 均值±std；配对差按同 window/seed。
- 直接对照与实际变化：C2 含 P_phy 3,392±413、去 P_phy 3,394±457、尾流 3,401±434；B 6,161 → 5,662（去 P_phy）→ 4,604（残差）；D 3,600 / 3,573 / 3,632。
- 主要结果：见 `summary_grid.csv`、`paired_multiseed.csv`、`metrics_seed*.csv`。
- 主图、汇总表与绘图入口：`figures/fig15_coldstart_wake.png`（variant 对比）；`code/scripts/summarize_coldstart_grid.py`。
- 外部详细产物位置与获取方式：GEFS 与 u/v 缓存在仓库外；冷曲线在 `data/physical_coldstart_gefs*`。
- 实际检查及其范围：5 seeds × 4 windows × 3 变体 + 3 seeds 残差；配对差统计。
- 状态（有效／待复核／被替代）、原因与去向：有效（多 seed 结论）。C 线失效、残差 C2/D 不稳；下一步按“无 P_phy”主线定稿。
