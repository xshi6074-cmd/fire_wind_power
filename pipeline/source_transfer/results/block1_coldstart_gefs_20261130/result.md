# 20261130_coldstart_gefs 结果记录

- 问题／假设：把冷启动的天气从 ERA5 换成 GEFS 后，各条线退化多少；C2 相对 D 的迁移优势是否还在。
- 产生结果的代码提交：随本结果记录一同提交（`scripts/coldstart_gefs.py`、`scripts/make_coldstart_gefs_figure.py`）。
- 入口、命令与配置：`python scripts/coldstart_gefs.py`；GEFS init+7 h 可用；W0–W3 窗口。
- 数据版本／指纹、预处理、筛选及划分：GEFS `noaa-gefs-forecast-35-day` 2023 全年 366 个 init；冷曲线 `data/physical_coldstart/<window>`；SCADA 同前。
- 依赖、设备、必要环境及随机种子：Python 3.12、LightGBM 4.7；随机种子 0。
- 指标定义、单位、样本范围与聚合：场站级 RMSE/MAE/Bias（kW），每窗口独立测试，W0–W3 均值±std。
- 直接对照与实际变化：A 4553±356；B 6134±1020；C 3820±488；C2 3496±563；D 3825±692。相对 ERA5 版 +12%~+21%。
- 主要结果：见 `metrics.csv`、`summary.csv`。
- 主图、汇总表与绘图入口：`figures/fig12_coldstart_gefs.png`；`code/scripts/make_coldstart_gefs_figure.py`。
- 外部详细产物位置与获取方式：GEFS 缓存在 `data/raw/gefs_2023/`（仓库外）；冷曲线在 `data/physical_coldstart/`（仓库外）。
- 实际检查及其范围：确认 GEFS 时刻按 init+7 h 选择；功率因子只用可见 30 天；W0–W3 全部运行。
- 状态（有效／待复核／被替代）、原因与去向：有效（第一版真实天气冷启动）。P_phy 未接尾流表、单种子；下一步补 u/v 与尾流、多种子。
