# 20261129_baseline_legal 结果记录

- 问题／假设：去掉目标时刻实测风、把 P_phy 参数冻结在训练期后，真实预报口径的基线有多难；滞后功率能恢复多少。
- 产生结果的代码提交：随本结果记录一同提交（`scripts/build_p_phy_frozen.py`、`src/block1/features.py`、`scripts/baseline_lgbm.py`）。
- 入口、命令与配置：
  - `python scripts/build_p_phy_frozen.py --site all --fit-through 2020`
  - `python -m src.block1.features --site all --years 2016-2024 --physical-root data/physical_frozen --out-root data/features_frozen`
  - `python scripts/baseline_lgbm.py --legal --features-root data/features_frozen`
  - 消融：`python scripts/baseline_lgbm.py --legal --no-lags --features-root data/features_frozen`
- 数据版本／指纹、预处理、筛选及划分：Kelmarsh v4 / Penmanshiel v3；train ≤2020、valid 2021、test ≥2022；只保留满编机组；P_phy 曲线/标定/功率因子仅用 2016–2020。
- 依赖、设备、必要环境及随机种子：Python 3.12、LightGBM 4.7；随机种子 0。
- 指标定义、单位、样本范围与聚合：场站级 RMSE/MAE/Bias（kW）、R²；测试 2022+。
- 直接对照与实际变化：nowcast 497.1/1,058.2 → 合法无滞后 1,413.7/3,952.9 → 合法含滞后 1,228.5/3,288.8（K/P，残差版）。
- 主要结果：见 `comparison.csv` 与 `metrics_legal*.csv`；P_phy 冻结版 1,527.4/4,908.6。
- 主图、汇总表与绘图入口：`figures/fig07_baseline_legal.png`；`code/scripts/make_legal_baseline_figure.py`。
- 外部详细产物位置与获取方式：冻结 P_phy 在 `data/physical_frozen/`（仓库外，可由脚本重建）；特征在 `data/features_frozen/`（仓库外）；逐点预测未入库。
- 实际检查及其范围：无滞后版与 08 文档的 1,409.7/3,945.2 对齐（差 <0.2%）；确认特征中不含 `ws_farm_ms`；滞后只向后取。
- 状态（有效／待复核／被替代）、原因与去向：有效（阶段一基线）。天气仍为 ERA5 代理；冷启动 30 天重标定与 GEFS 版待做。
