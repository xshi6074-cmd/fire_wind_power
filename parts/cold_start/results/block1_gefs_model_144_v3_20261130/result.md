# 20261130_gefs_model_144_v3 结果记录

- 问题／假设：v1 落后队友 base 的原因是否是“每 6 个 lead 取 1 个”导致中间 lead 外推；改为全 lead 训练能否追平。
- 产生结果的代码提交：随本结果记录一同提交（`scripts/gefs_model_144_v3.py`、`scripts/make_v3_results.py`）。
- 入口、命令与配置：`python scripts/gefs_model_144_v3.py --period val`、`--period test`；origin 每 6 h 取样；早停 2023-08-15→09-01。
- 数据版本／指纹、预处理、筛选及划分：GEFS 2023 全年 366 个 init（31 成员、7 h 可用）；train 01-01→08-15、stop 08-15→09-01、report 09-01→11-01、test 11-01→12-31。
- 依赖、设备、必要环境及随机种子：Python 3.12、LightGBM 4.7、icechunk 2.4、zarr 3.4；随机种子 0。
- 指标定义、单位、样本范围与聚合：逐机 RMSE/MAE（kW），场内等权；144 个 10 min lead。
- 直接对照与实际变化：v1 389.0/487.6 → v3 314.2/428.8（Sep–Oct）；队友 base 346.5/426.9、最佳 FM 332.1/419.9；v3 test 419.8/504.8。
- 主要结果：见 `comparison.csv`、`metrics_farm_test.csv`、`metrics_turbine_test.csv`。
- 主图、汇总表与绘图入口：`figures/fig10_gefs_144_v3.png`；`code/scripts/make_v3_results.py`。
- 外部详细产物位置与获取方式：GEFS 缓存在 `data/raw/gefs_2023/`（仓库外）；逐点预测 `data/features/_gefs_model_144_v3_{val,test}_predictions.parquet`（仓库外）。
- 实际检查及其范围：训练表约 4.2M 行；Sep–Oct 不参与早停；同窗口、同评分与队友基线对照。
- 状态（有效／待复核／被替代）、原因与去向：有效（首个在 144 点口径追平/超过 base 的版本）。单种子、单年，下一步加密 origin 与多种子。
