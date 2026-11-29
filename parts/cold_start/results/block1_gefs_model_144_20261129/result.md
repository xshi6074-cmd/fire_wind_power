# 20261129_gefs_model_144 结果记录

- 问题／假设：把 GEFS 模型升到队友原生 144×10 min 粒度后，是否仍能保持/超过其 CatBoost base；小时粒度下的优势是否只是聚合效应。
- 产生结果的代码提交：随本结果记录一同提交（`scripts/gefs_model_144.py`、`scripts/make_gefs_144_figure.py`）。
- 入口、命令与配置：`python scripts/gefs_model_144.py --period val`、`--period test`；早停切片 2023-08-15→09-01；评分 `kp_basefit/score.py`。
- 数据版本／指纹、预处理、筛选及划分：GEFS `noaa-gefs-forecast-35-day` v0.2.0，2023 全年 366 个 init；train 01-01→08-15、stop 08-15→09-01、report 09-01→11-01、test 11-01→12-31；SCADA 同前。
- 依赖、设备、必要环境及随机种子：Python 3.12、LightGBM 4.7、icechunk 2.4、zarr 3.4；随机种子 0。
- 指标定义、单位、样本范围与聚合：逐机 RMSE/MAE（kW），场内等权；144 个 10 min lead，lead 分段。
- 直接对照与实际变化：Sep–Oct 我们 389.0/487.6 vs 队友 base 346.5/426.9、最佳 FM 332.1/419.9；test 517.7/571.2；参考 24×1 h 为 290.7/415.7。
- 主要结果：见 `comparison.csv`、`metrics_farm_{val,test}.csv`、`metrics_turbine_{val,test}.csv`。
- 主图、汇总表与绘图入口：`figures/fig09_gefs_144.png`；`code/scripts/make_gefs_144_figure.py`。
- 外部详细产物位置与获取方式：GEFS 日缓存在 `data/raw/gefs_2023/`（仓库外）；逐点预测 `data/features/_gefs_model_144_{val,test}_predictions.parquet`（仓库外）。
- 实际检查及其范围：训练集 2.40M 行、stop 194.8k、report 692.7k；确认早停不再使用 Sep–Oct；预测 20 台 × 144 点。
- 状态（有效／待复核／被替代）、原因与去向：有效（负结果）。当前 LGBM 在 144 点上落后队友 base；改进方向见报告第 4–5 节。
