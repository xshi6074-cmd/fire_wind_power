# 20261201_coldstart_phy_audit 结果记录

- 问题／假设：去 P_phy 消融的“负贡献”是否来自 P_phy 构造/使用错误；残差版是否更稳。
- 产生结果的代码提交：随本结果记录一同提交（`scripts/build_coldstart_gefs_curve.py`、`scripts/coldstart_gefs.py`、`scripts/audit_coldstart_phy.py`、`scripts/audit_coldstart_bias.py`、`scripts/summarize_coldstart_grid.py`）。
- 入口、命令与配置：
  - `python scripts/build_coldstart_gefs_curve.py`
  - `python scripts/coldstart_gefs.py --seed 0|1|2 [--no-phy|--residual]`
  - `python scripts/summarize_coldstart_grid.py`
- 数据版本／指纹、预处理、筛选及划分：GEFS 2023（31 成员、init+7 h）；W0–W3；GEFS 风域曲线 `data/physical_coldstart_gefs/`。
- 依赖、设备、必要环境及随机种子：Python 3.12、LightGBM 4.7；种子 0/1/2。
- 指标定义、单位、样本范围与聚合：场站级 RMSE/MAE/Bias（kW）；先窗口后 3 seeds × 4 windows 均值±std。
- 直接对照与实际变化：A 4595±311；B 6162→5665（去 P_phy）→5004（残差）；C2 3428→3385→3451；D 3573→3568→3769。
- 主要结果：见 `summary_grid.csv`、`metrics_seed*.csv`。
- 主图、汇总表与绘图入口：`figures/fig14_coldstart_residual.png`；`code/scripts/summarize_coldstart_grid.py`。
- 外部详细产物位置与获取方式：GEFS 缓存、GEFS 风域曲线在仓库外；逐窗口指标已入库。
- 实际检查及其范围：审计了 P_phy 计算路径（无双重因子/泄漏）；对比 ERA5 与 GEFS 风域（corr 0.75–0.89，factor 0.80–0.91 → 0.97–1.00）；3 seeds × 3 变体 × 4 窗口。
- 状态（有效／待复核／被替代）、原因与去向：有效（修正版）。此前 `block1_coldstart_ablation.md` 的“−4.2%”结论被本轮修正；P_phy 仍无尾流、单模型。
