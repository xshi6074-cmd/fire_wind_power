# 20261201_coldstart_wake 结果记录

- 问题／假设：给冷启动 P_phy 补尾流表、并用真实 GEFS 风向替换 ERA5 代理后，物理基线与模型是否改善。
- 产生结果的代码提交：随本结果记录一同提交（`scripts/fetch_gefs_uv_batch.py`、`scripts/build_coldstart_gefs_wake.py`、`scripts/coldstart_gefs.py --wake`、`scripts/summarize_coldstart_grid.py`）。
- 入口、命令与配置：
  - `python scripts/fetch_gefs_uv_batch.py`（按月批量，全年约 2 分钟）
  - `python scripts/build_coldstart_gefs_wake.py`
  - `python scripts/coldstart_gefs.py --seed 0|1|2 --wake`
- 数据版本／指纹、预处理、筛选及划分：GEFS 2023 `v_eq` + 31 成员 u/v 集合均值方向；GEFS 风域曲线；W0–W3。
- 依赖、设备、必要环境及随机种子：Python 3.12、LightGBM 4.7、PyWake（Jensen NOJ k=0.075）；种子 0/1/2。
- 指标定义、单位、样本范围与聚合：场站级 RMSE/MAE/Bias（kW）；3 seeds × 4 windows 均值±std。
- 直接对照与实际变化：A 4,595→4,528；C2 3,407→3,393；D 3,618→3,638；B 6,176→5,677；残差 B 4,604。
- 主要结果：见 `summary_grid.csv`、`metrics_seed*_wake.csv`、`metrics_seed*_resid.csv`。
- 主图、汇总表与绘图入口：`figures/fig15_coldstart_wake.png`；`code/scripts/summarize_coldstart_grid.py`。
- 外部详细产物位置与获取方式：GEFS u/v 缓存在 `data/raw/gefs_2023_uv/`；尾流 P_phy 在 `data/physical_coldstart_gefs_wake/`（仓库外，可重建）。
- 实际检查及其范围：确认 u/v 缓存 397 个 init、按月批量读取；尾流表用 GEFS 风域曲线重建；3 seeds × 4 windows。
- 状态（有效／待复核／被替代）、原因与去向：有效（尾流增益很小）。C 线口径失败，未纳入结论；下一步更多种子/分层与“无 P_phy”主线。
