# Block 1 · Baseline：物理先验 vs LightGBM

> 脚本：[scripts/baseline_lgbm.py](../../code/scripts/baseline_lgbm.py)
> 结果：`data/features/_baseline_metrics.csv`
> 说明：这是**同场站时间外推**基线（warm start），不是冷启动；冷启动协议另做。
> ⚠️ 口径警告：特征含目标时刻实测机舱风（`ws_farm_ms`），因此这是 **nowcast 而非 forecast**；且为场站总功率口径。与队友数字不可直接比较，诊断见 [08 基线口径诊断](08_基线口径诊断.md)。

## 1. 设置

- 数据：`data/features/<site>/<site>_features_*.parquet`，只保留全场满编时段（Penmanshiel 2024 的 5 台机年份被剔除）。
- 划分：train ≤ 2020，valid 2021（早停），test ≥ 2022。
- 特征（12 个）：`p_phy_wake_kw, p_phy_nw_kw, ws_farm_ms, ws100_ms, wd_sin, wd_cos, temp_c, rho_kg_m3, alpha, hour, month, day_of_year`。
- 模型：
  1. `P_phy`：直接拿物理期望当预测；
  2. `LGBM_direct`：以 `p_obs_kw` 为目标；
  3. `P_phy + LGBM_residual`：以 `delta_kw = p_obs − p_phy` 为目标，再加回 P_phy。
- LightGBM：1200 棵、lr 0.05、63 叶、subsample/colsample 0.8、早停 80。

## 2. 结果（test ≥ 2022）

| 场站 | 模型 | RMSE (kW) | MAE (kW) | Bias (kW) | R² |
|---|---|---|---|---|---|
| Kelmarsh | P_phy | 1536.8 | 1062.5 | +142.9 | 0.80 |
| Kelmarsh | LGBM_direct | **491.7** | 301.3 | +48.7 | ~0.98 |
| Kelmarsh | P_phy+LGBM_residual | 497.1 | **291.8** | +43.5 | ~0.98 |
| Penmanshiel | P_phy | 4894.0 | 3283.3 | −209.9 | 0.70 |
| Penmanshiel | LGBM_direct | **1038.7** | 553.1 | +152.8 | ~0.99 |
| Penmanshiel | P_phy+LGBM_residual | 1058.2 | **547.8** | +149.4 | ~0.99 |

要点：

- 同场站有历史数据时，LightGBM 把 RMSE 从 1.5 MW 降到 0.49 MW（Kelmarsh，−68%）、从 4.9 MW 降到 1.04 MW（Penmanshiel，−79%）。
- 直接预测与“物理 + 残差”几乎打平（残差版 MAE 略好）；说明 P_phy 提供的信息大部分能被树模型自己学出来，但在小样本/冷启动下残差版更稳，后续以它为主。
- Penmanshiel 的 P_phy RMSE 明显大于 Kelmarsh（4.9 vs 1.5 MW），主要来自 14 台机的聚合误差与 ERA5 驱动偏差，不是尾流模型。

![Baseline metrics](../../results/block1_20261129/figures/fig01_baseline_metrics.png)

> 图 1：左/中为两场站三种模型的 RMSE、MAE；右为 Penmanshiel 2022-01-08 至 01-15 的测试周，黑线观测、灰虚线 P_phy、蓝线 P_phy+残差。图由 [make_baseline_figure.py](../../code/scripts/make_baseline_figure.py) 生成，索引见 [../../results/block1_20261129/figures/README.md](../../results/block1_20261129/figures/README.md)。

## 3. 这不是冷启动

现在训练集包含目标场 5 年数据。冷启动场景只有 30 天，且要从 Kelmarsh 迁移，难度完全不同；下一步：

1. 30 天微调协议（AdaBN / 分层解冻 / 残差校正）；
2. 源场预训练 + 目标场 30 天校准；
3. 与“P_phy + 30 天线性校准”这个物理基线对比，证明迁移学习的增量。
