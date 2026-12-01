# Block 1 数据与物理交接说明

> 面向：`wind_prediction` / 冷启动方向的同学
> 版本：2026-11-30
> 位置：`pipeline/source_transfer/docs/block1/block1_data_handoff.md`
> 一句话：两场 9 年 SCADA 已清洗成逐机 `P_clean`，物理基线（曲线 + 尾流 + ERA5 标定）和 40 列场站特征表已全量产出；GEFS 2023 全年已缓存；冷启动 W0–W3 已能无泄漏运行。

---

## 1. 数据源总览

| 数据 | 来源 / 许可 | 覆盖 | 关键变量 | 用途 | 状态 |
|---|---|---|---|---|---|
| **Kelmarsh v4** | Zenodo（Cubico / Greenbyte 二级 SCADA），CC-BY-4.0 | 2016–2024，6 台 Senvion MM92 | 10 min 功率、机舱风、风向、温度、可用率、setpoint | 源域 / 主实验场 | 已下载、md5 校验、全量清洗 |
| **Penmanshiel v3** | Zenodo，CC-BY-4.0 | 2016–2024，14 台 MM82（无 T03） | 同上 | 目标域 / 主实验场 | 同上；2023-01 缺 WT01–10，2024 仅 5 台 |
| **ERA5（Open-Meteo 派生）** | Open-Meteo archive（ERA5/ERA5-Land），CC-BY | 2016–2024，逐时 | 10/100 m 风、2 m 温度、地面气压、湿度 | 物理基线驱动、气候背景 | 已下载，每场 78,912 行 |
| **GEFS** | NOAA GEFS 35-day archive（dynamical.org），公开 | 2023 全年，366 天 | 31 成员、80 m u/v/T/P，3 h 步长，0–72 h | 真实预报驱动 | 均值 + 集合 std 两套缓存 |
| **SDWPF** | 中国某风场公开数据 | 134 台、245 天、10 min | 功率、风速、桨距、坐标 | 多机/图模型预训练 | **仅入库，未处理** |
| **GEFCom2014-W** | 竞赛公开数据 | 10 个匿名风区、2012–2013、逐时 | 归一化功率 + 真 NWP（u/v） | NWP→功率预训练、概率基准 | **仅入库，未处理** |
| **合成源域 syn00–12** | 本项目 PyWake 生成 | 12 个虚拟场站、2 年逐时（21 万行） | 功率、风速、布局、机型 | 预训练/选源，**不用于评估** | 已生成，未接入训练 |

> 所有原始数据在仓库外 `data/raw/`（16.6 GB）；仓库只保留 manifest 与结果表。

---

## 2. 处理链

```
Zenodo 原始 (每台机一个 CSV)
  │  cleaning.py：Greenbyte 读取 + 三层掩码
  ▼
data/cleaned/<site>/<site>_10min_<year>.parquet      逐机 10 min
  │
  ├─ physical.py：曲线 → 尾流表 → ERA5 标定 → P_phy
  │        ▼
  │  data/physical/<site>/...                       全量标定（历史对照用）
  │  data/physical_frozen/...                        仅 2016–2020 拟合（合法预报）
  │  data/physical_coldstart/<window>/...            每窗口 30 天拟合（冷启动）
  │
  ├─ features.py：按 timestamp 聚合 + 关联 P_phy + 滞后
  │        ▼
  │  data/features/<site>/<site>_features_<year>.parquet      40 列
  │  data/features_frozen/<site>/...                           合法特征（带 lag）
  │
  └─ synthetic.py：PyWake 虚拟场站
           ▼
     data/synthetic/syn00..syn11.parquet
```

命令：

```bash
python -m src.block1.cleaning --site all --years 2016-2024
python -m src.block1.physical wake-table --site all
python -m src.block1.physical p-phy --site all --years 2016-2024
python -m src.block1.features --site all --years 2016-2024
python -m src.block1.synthetic --farms 12 --hours 17520 --seed 7

# 冻结版 / 冷启动版
python scripts/build_p_phy_frozen.py --site all --fit-through 2020
python scripts/build_coldstart_physical.py --window all
```

规模：清洗后 **18 个场站-年、约 860 万行、0.40 GB**；特征表 28 个 parquet（0.30 GB）；冻结特征 20 个（0.13 GB）。

---

## 3. 清洗：三层掩码

入口 `code/src/block1/cleaning.py`，规则 `code/configs/cleaning_rules.yaml`。

| 层 | 检查 | 典型阈值 |
|---|---|---|
| **L1 可用性** | 缺测、NaN、Data Availability < 1、连续缺口 | 缺口 > 30 min 记 `l1_gap`；短缺口 `l1_missing` |
| **L2 物理** | 负功率、超额定、风速越界、低风速有功率、偏航失配、功率卡死、结冰 | 功率 > 105% 额定；< −30 kW；ws ∉ [0,40]；ws < 1.5 且 P > 50 kW；偏航差 > 30°；连续 6 点功率不变且风速 std > 1；T < 0 且出力 < 10% 额定 |
| **L3 一致性** | 曲线离群、单机单日欠发、限电 | 稳健 z > 5；单日残差中位 < −150 kW；实际 < 期望×0.8 且 setpoint < 期望×0.9 |

- **硬掩码**（`p_clean_kw` 置 NaN）：`l1_missing/nan/unavailable`、`l2_negative/over_rated/ws_invalid/power_ws_mismatch/stuck`；
- 其余 flag 只标记、保留功率（限电、结冰、欠发），下游可自行取舍；
- 输出列：`timestamp_utc, turbine_id, p_clean_kw, valid, wind_speed_ms, wind_dir_deg, nacelle_deg, ambient_temp_c, ...` + 14 个 mask 列。

已处理的坑：

- Greenbyte CSV 前 9 行是元数据，列名带 `# `；
- 2023+ 导出每时间戳重复约 80 行，不能简单 `drop_duplicates`；用 `dropna(how='all')` + `groupby(timestamp).first()` 分块读；
- `setpoint_kw` 是“可用功率”语义，不是限值，限电规则已改成“实际和 setpoint 都低于期望”。

结果：`P_clean` 覆盖率 **84–99.8%**；Penmanshiel 2023-01 只有 WT11–15，2024 只有 5 台——用“满编机组”过滤后再评估。

---

## 4. 物理基线 P_phy

### 4.1 功率曲线

- 先由机舱风 + 0.5 m/s 分箱、**均值**（不是中位数；中位数会低估均值 8–10%）拟合；
- 再用尾流表把机舱风反解成自由流：`v_free = v_nac / (1 - L)^(1/3)`，二次拟合；
- 最小样本 100/箱；结果写入 `power_curve.parquet`。

### 4.2 尾流表

- 默认 **Jensen NOJ，k = 0.075**；网格 5° × 0.5 m/s，到 25 m/s；
- 另提供 **FLORIS 4.7 GCH** 版本对照（`wake_table_floris.parquet`）；
- 能量加权尾流损失：Jensen **10.3% / 10.9%**（K/P），FLORIS **11.6% / 12.6%**；换 FLORIS 对 P_phy RMSE 影响 +1.4% / −0.1%，说明在 ERA5 逐时精度下**尾流模型不是瓶颈**。

### 4.3 ERA5 → 轮毂标定

- 用去尾流的轮毂自由流与 ERA5 100 m 风做线性拟合（slope/intercept），把“平均切变”吸收进标定，**不再二次加切变**；
- 冷启动/冻结版只在对应可见期拟合，避免测试泄漏。

### 4.4 密度修正与 P_phy

```
v_eq = v_hub * (rho / 1.225)^(1/3)
P_phy = table(wd, min(v_eq, 25)) * bias_factor
```

- `rho` 由 ERA5 温度/气压算；
- `bias_factor` 是观测/物理均值比（探针年 2019），clamp [0.8, 1.3]；
- P_phy 年偏差：Kelmarsh **−6.9% ~ +6.0%**；Penmanshiel 2017–2023 **−3.2% ~ +0.8%**（2016 +4.0%，2024 +5.2% 且只有 5 台）。

### 4.5 三种标定口径（重要）

| 目录 | 拟合数据 | 用途 |
|---|---|---|
| `data/physical` | 2016–2024 全量 | **只作历史对照，不能用于预报评估**（含测试期） |
| `data/physical_frozen` | 2016–2020 | 合法预报基线（1,527 / 4,909 kW） |
| `data/physical_coldstart/<window>` | 每窗口 30 天可见期 | 冷启动（W0–W4），无测试泄漏 |

全量 vs 冻结的 P_phy RMSE：1,536.8 / 4,894.0 vs **1,527.4 / 4,908.6**——差别很小，说明之前的主要泄漏不是 P_phy。

---

## 5. 特征表

入口 `code/src/block1/features.py`，一行一个 10 min 时间戳。

| 组 | 列 | 说明 |
|---|---|---|
| 标识 | `site, year, timestamp_utc, n_turbines, rated_kw` | 场站/年份/机组数 |
| 目标 | `p_obs_kw, p_norm` | `p_norm = P_obs / (n × rated)` |
| 物理 | `p_phy_wake_kw, p_phy_nw_kw, p_phy_norm, delta_kw, delta_nw_kw, delta_norm` | δ = 观测 − 物理 |
| 物理诊断 | `wake_loss, v_hub_ms, v_eq_ms, rho_kg_m3, alpha` | 尾流损失、轮毂/等效风速、密度、切变 |
| 气象 | `ws_farm_ms, ws100_ms, ws_rho_norm, wd_farm_deg, wd_sin, wd_cos, temp_c` | 机舱风、ERA5 风、密度等效风、风向周期编码 |
| 滞后 | `p_lag_1h_norm, p_lag_24h_norm` | 起报前 1 h / 24 h 功率，`shift(6/144)`，只取过去 |
| 掩码占比 | `frac_l1_* … frac_l3_*`（12 列） | 每个 flag 在该时间戳的机组占比 |
| 日历 | `hour, month, day_of_year` |

### 泄漏边界（必须遵守）

| 列 | 能否用于预报 | 原因 |
|---|---|---|
| `ws_farm_ms` | ❌ | 目标时刻实测机舱风，等于偷看答案 |
| `p_obs_kw / p_norm` | ❌ 作为特征 | 目标 |
| `p_lag_1h_norm / p_lag_24h_norm` | ✅ | 起报前已知 |
| `p_phy_*` | ✅（冻结版） | 由 NWP/ERA5 驱动，不依赖实测；但必须用冻结/冷启动标定 |
| `ws100_ms, rho, alpha, temp_c` | ⚠️ | ERA5 是“完美气象代理”，不是真预报；用 GEFS 时换成 GEFS |
| 日历 | ✅ | — |

**实测对比**：含 `ws_farm_ms` 的 nowcast K 491.7 / P 1,038.7 kW；去掉后（合法、无滞后）1,413.7 / 3,952.9；加滞后 1,228.5 / 3,288.8。R² 从 0.98 降到 0.90。

---

## 6. 效果

### 6.1 物理基线质量

| 场站 | P_phy RMSE（全量/冻结） | 年偏差 |
|---|---|---|
| Kelmarsh | 1,536.8 / 1,527.4 kW | −6.9% ~ +6.0% |
| Penmanshiel | 4,894.0 / 4,908.6 kW | −3.2% ~ +0.8%（2017–2023） |

### 6.2 预报口径（GEFS 2023，144×10 min）

| 方法 | Kelmarsh | Penmanshiel |
|---|---|---|
| 我们 LGBM（全 lead） | **314.2** | **428.8** |
| 队友 CatBoost base | 346.5 | 426.9 |
| 队友最佳 FM | 332.1 | 419.9 |
| 我们 LGBM（Nov–Dec 独立） | 419.8 | 504.8 |

### 6.3 冷启动（W0–W3 均值±std，kW）

| 线 | ERA5 | GEFS |
|---|---|---|
| A 冷 P_phy | 4,062±122 | 4,553±356 |
| B 源场零样本 | 5,478±750 | 6,134±1,020 |
| C 线性校正 | 3,156±465 | 3,820±488 |
| **C2 30 天微调** | **3,131±318** | **3,496±563** |
| D 目标 30 天 | 3,286±340 | 3,825±692 |

结论：真实预报让冷启动退化 12–21%；C2 仍最好，相对 D 的优势从 4.7% 扩大到 8.6%——天气越难，源场先验越值钱。

### 6.4 与队友口径对齐

- 物理参考（厂家曲线 + GEFS）Kelmarsh 452.3 vs 队友 451.5（+0.2%），Penmanshiel 601.3 vs 591.2（+1.7%），在 2% 门槛内；
- 评分直接复用 `kp_basefit/score.py`（逐机 → 场内等权、lead 分段、common mask）。

---

## 7. 给队友的接口与复用建议

### 可复用

1. **`P_clean`**：逐机 10 min，带 14 个 mask，可直接替换/补充你们的 `clean_scada.py` 输出；
2. **特征表**：40 列场站级，含 δ、尾流损失、密度等效风、滞后功率；字段与 `kp_basefit` 的 farm-level 表可对齐；
3. **P_phy**：冻结/冷启动两套，作为残差目标或物理先验；
4. **GEFS 2023 缓存**：均值 + 集合 std，按 init+7 h 可用；
5. **评分**：`code/scripts` 里已有调用 `kp_basefit/score.py` 的完整例子。

### 不要直接用

- `data/physical` 的全量标定 P_phy（含测试期）；
- `ws_farm_ms` 作为预报特征；
- 旧冷启动 1,246 kW（`docs/block1/block1_coldstart.md`，已标“被替代”）。

### 结果格式

每个运行目录 `results/<run>/` 包含：

```
metrics_farm.csv / metrics_turbine.csv   # 汇总指标（不是逐点）
figures/*.png                            # 主图
result.md                                # 运行标识、代码提交、配置、数据版本、命令、口径
```

---

## 8. 已知问题与限制

1. **SDWPF / GEFCom 未转统一长表**，多源预训练未启动；
2. **合成源域未接入训练**，目前只生成；
3. **GEFS 缓存只有 u/v 合成后的速度**，没有风向，GEFS 冷启动的 P_phy 未接尾流表；
4. 冷启动只有单种子，W2（初夏）异常，30 天标定斜率 0.62–0.94 不稳；
5. ERA5 是再分析，作为“完美气象代理”必须标注；真实部署只能用 NWP/GEFS；
6. PVR、概率区间未实现。

---

## 9. 文件索引

| 内容 | 路径 |
|---|---|
| 代码入口 | [`code/README.md`](../../code/README.md) |
| 清洗/物理/特征 | [`code/src/block1/`](../../code/src/block1) |
| 配置 | [`code/configs/`](../../code/configs) |
| 报告 | [`docs/block1/`](.)：phase1/2/3、features、synthetic、baseline、coldstart、gefs… |
| 结果 | [`results/`](../../results)：每个运行一个目录 |
| 交接 | [`handoff.md`](../../handoff.md) |
