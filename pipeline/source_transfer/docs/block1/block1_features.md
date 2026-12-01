# Block 1 · Phase 4：特征表（给 2/3/4/5 号）

> 代码：[src/block1/features.py](../../code/src/block1/features.py)
> 产物：`data/features/<site>/<site>_features_<year>.parquet`（18 个文件，共 104.6 MB）

## 1. 粒度与主键

**一场站一行一个 10-min 时间戳**（farm level），不是单机表。主键：`site + timestamp_utc`。

单机表仍在 `data/cleaned/<site>/<site>_10min_<year>.parquet`，需要单机建模时从那里取，再用 `timestamp_utc` 关联本表的物理量。

## 2. 列说明

| 列 | 单位 | 说明 |
|---|---|---|
| `site`, `year`, `timestamp_utc` | — | 主键 |
| `n_turbines` | 台 | 该时刻参与聚合的有效机组数（2023-01 只有 5，2024 全年 5） |
| `rated_kw` | kW | 单机额定（2050） |
| `p_obs_kw` | kW | 该时刻 `P_clean` 求和（仅有效机组） |
| `p_phy_nw_kw` | kW | 无尾流物理期望 |
| `p_phy_wake_kw` | kW | Jensen 含尾流物理期望（默认版本） |
| `delta_kw` | kW | `p_obs_kw − p_phy_wake_kw`，数据模型要学的残差 |
| `delta_nw_kw` | kW | 相对无尾流版本的残差 |
| `p_norm`, `p_phy_norm`, `delta_norm` | p.u. | 按 `n_turbines × rated` 归一 |
| `ws_farm_ms` | m/s | 全场机舱风中位数 |
| `wd_farm_deg` | ° | 全场风向圆周平均 |
| `temp_c` | °C | 机舱环境温度中位数 |
| `frac_l1_*`, `frac_l2_*`, `frac_l3_*` | 0–1 | 该时刻各掩码在机组间的占比 |
| `wake_loss` | 0–1 | 查表得到的尾流损失 |
| `v_hub_ms`, `v_eq_ms` | m/s | 轮毂自由流、密度修正后等效风速 |
| `rho_kg_m3`, `alpha` | kg/m³, — | 空气密度、切变指数 |
| `ws100_ms`, `wd100_deg` | m/s, ° | 标定后的 ERA5 100 m 风（驱动量） |
| `hour`, `month`, `day_of_year`, `wd_sin`, `wd_cos` | — | 日历与风向编码 |

## 3. 使用约定

```python
import pandas as pd
df = pd.read_parquet("data/features/kelmarsh/kelmarsh_features_2019.parquet")

# 只评估“全机可用”的时段（2023-01、2024 必须这样筛）
full = df[df["n_turbines"] == df.groupby("year")["n_turbines"].transform("max")]

# 残差建模
X = full[["p_phy_wake_kw", "ws_farm_ms", "wd_sin", "wd_cos", "hour", "month"]]
y = full["delta_kw"]
```

## 4. 冷启动标定的坑（重要）

P_phy 里的功率因子现在是用**整年观测**拟合的（Kelmarsh 1.137、Penmanshiel 1.048）。冷启动只有 30 天，必须用 30 天重拟合。做了敏感性测试：

| 场站 | 全年因子 | 前 30 天因子 | 用 30 天因子后各年偏差 |
|---|---|---|---|
| Kelmarsh | 1.137 | **0.888** | −17% ~ −27% |
| Penmanshiel | 1.048 | **1.116** | +3% ~ +11% |

原因：30 天窗口太短且季节偏。把 2017 年按月切窗口，因子波动：

- Kelmarsh：0.919 ~ 1.095（±10%）
- Penmanshiel：0.844 ~ 1.221（±20%）

**结论**：冷启动不能只用“30 天总量比”一个标量因子。建议：

1. 按风速分箱拟合标定（每箱一个比值，至少 5–6 个箱），比单标量稳；
2. 或用源场（Kelmarsh）的因子做先验，再用目标场 30 天做小幅度修正；
3. 评估时必须报告“30 天标定”和“全年标定”两套结果，不能只报后者。

## 5. 已知限制

- `p_phy_*` 是**场站级**，同一时刻所有机组共用；单机 P_phy 需要按机位逐台建表（下一步）。
- 2024 年 Penmanshiel 只有 5 台机，`n_turbines=5`；P_phy 用 5 台专用尾流表，可比，但不能和 14 台年份直接混在一起做统计。
- 2023-01 的 WT01–10 缺数，`n_turbines=5`；评估时要按第 3 节过滤。
- 特征表未做任何归一化/标准化，交给下游按训练集统计量处理（避免泄漏）。
