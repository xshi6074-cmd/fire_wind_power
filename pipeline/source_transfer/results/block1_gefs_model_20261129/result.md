# 20261129_gefs_model 结果记录

- 问题／假设：在全年 GEFS（31 成员、7 h 可用）驱动下，我们的 LGBM 能否达到/超过队友 CatBoost base 与最佳 FM 的水平；物理基线到模型的增量有多大。
- 产生结果的代码提交：随本结果记录一同提交（`scripts/gefs_model_compare.py`、`scripts/make_gefs_model_figure.py`）。
- 入口、命令与配置：`python scripts/fetch_gefs_2023.py`（366 天缓存）→ `python scripts/gefs_model_compare.py`；评分 `kp_basefit/score.py`（`config.json` 的 lead bins）。
- 数据版本／指纹、预处理、筛选及划分：GEFS `noaa-gefs-forecast-35-day` v0.2.0；2023 全年 366 个 init（00Z）；train 01-01→09-01、val 09-01→11-01、test 11-01→12-31；SCADA 同前。
- 依赖、设备、必要环境及随机种子：Python 3.12、LightGBM 4.7、icechunk 2.4、zarr 3.4；随机种子 0。
- 指标定义、单位、样本范围与聚合：逐机 RMSE/MAE（kW），场内等权；lead 分段；本次为 24 个逐时 lead。
- 直接对照与实际变化：Sep–Oct：我们 290.7/415.7 vs 队友 base 346.5/426.9、最佳 FM 332.1/419.9；独立 test 408.1/501.7；P_ref（GEFS）452.3/601.3。
- 主要结果：见 `comparison.csv`、`metrics_farm.csv`、`metrics_turbine.csv`。
- 主图、汇总表与绘图入口：`figures/fig08_gefs_model.png`；`code/scripts/make_gefs_model_figure.py`。
- 外部详细产物位置与获取方式：GEFS 日缓存 `data/raw/gefs_2023/*.npz`（仓库外，可由脚本重拉）；逐点预测 `data/features/_gefs_model_predictions.parquet`（仓库外）。
- 实际检查及其范围：修正了历史特征包含当前小时的泄漏（`shift(1)`）后重跑；确认 366 天无缺；分数与直接逐机计算一致。
- 状态（有效／待复核／被替代）、原因与去向：待复核。粒度（24×1 h vs 144×10 min）、早停用 val、单年单种子均使对比偏乐观；下一步 144×10 min + 独立早停。
