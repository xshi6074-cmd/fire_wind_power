# Block 1 · Phase 2：三层清洗掩码与 P_clean

> 代码：[src/block1/cleaning.py](../../code/src/block1/cleaning.py) · 规则：[configs/cleaning_rules.yaml](../../code/configs/cleaning_rules.yaml)
> 输入：`data/raw/<site>/*.zip`（Greenbyte 年度导出）
> 输出：`data/cleaned/<site>/<site>_10min_<year>.parquet` + `data/cleaned/_summary.csv`

---

## 1. 读取约定（踩过的坑）

- 每个 zip 内是 `Turbine_Data_<场站>_<编号>_<起止>_<id>.csv`，**前 9 行是 `#` 注释，第 10 行是表头且以 `# ` 开头**。
- 正确读法：`skiprows=9` 后把列名去掉前缀 `# `；直接 `comment='#'` 会连表头一起丢掉。
- 每台机 299–300 列，其中约 200 列是 Max/Min/StdDev 等派生列；清洗只按白名单取 12 列，避免整表读。
- 缺测在文件里表现为 **整行存在但值为 NaN**（`Data Availability=0`），不是时间戳缺失，所以 `l1_missing` 当前恒为 0；时间网格重采样仍保留，用于将来补文件缺口。
- **2023/2024 的导出结构变了**：每个时间戳重复约 80 行，每行只填一部分信号（同一时间戳的功率只有一个非空值）。直接 `drop_duplicates(keep='last')` 会拿到空行，导致覆盖率跌到 5%。正确做法是按时间戳做 `first()`（逐列取第一个非空值），代码里在 `read_zip` 分块读入时就地合并。

## 2. 掩码定义

| flag | 层 | 判定 | 是否置空 P_clean |
|---|---|---|---|
| `l1_missing` | L1 | 10-min 网格重采样后新增的行 | ✅ |
| `l1_nan` | L1 | 功率或风速为 NaN | ✅ |
| `l1_unavailable` | L1 | `Data Availability < 1` | ✅ |
| `l1_gap` | L1 | 连续缺行 > 30 min | ❌（仅标记） |
| `l2_negative` | L2 | 功率 < −30 kW | ✅ |
| `l2_over_rated` | L2 | 功率 > 额定 × 1.05 | ✅ |
| `l2_ws_invalid` | L2 | 风速 < 0 或 > 40 m/s | ✅ |
| `l2_power_ws_mismatch` | L2 | 风速 < 1.5 m/s 但功率 > 50 kW | ✅ |
| `l2_yaw_mismatch` | L2 | 风向−机舱夹角 > 30°，且功率 > 100 kW | ❌（偏航影响效率，但功率可用） |
| `l2_stuck` | L2 | 连续 6 个点（1 h）功率标准差 < 0.5 kW，同时风速标准差 > 1 m/s | ✅ |
| `l2_icing` | L2 | 环境温度 ≤ 0 °C、风速 ≥ 切入、功率 < 10% 额定 | ❌（结冰是真实工况） |
| `l3_curve_outlier` | L3 | 对稳健功率曲线的残差，按 1 m/s 风速段做稳健 z，\|z\| > 5 | ❌ |
| `l3_underperform_day` | L3 | 单机单日残差中位数 < −150 kW，且有效点 ≥ 72（12 h） | ❌ |
| `l3_curtailment` | L3 | 实际功率 < 期望曲线×0.8，且 setpoint < 期望曲线×0.9（期望 > 100 kW）；或 `Lost Production to Curtailment > 0` | ❌ |

**P_clean 定义**：`p_clean_kw = clip(power_kw, 0, rated)`，仅当命中 `hard_flags`（上表 ✅ 的 8 个）时置 NaN。软标记保留功率，下游可按任务筛。

## 3. 稳健功率曲线

1. 只用 L1/L2 干净、未限功率、风速在 [切入, 切出] 的点；
2. 按 0.5 m/s 分箱取中位数，样本 < 30 的箱丢弃；
3. 线性插值补空箱；
4. L3 残差 = 实际功率 − 曲线期望，再按 1 m/s 风段做 median/MAD 标准化。这样额定平台段不会被过度标记（初版用全局 MAD，平台段 64% 被标，已修正到 ~0.5%）。

## 4. 全量结果（2016–2024，脚本生成，明细见 `data/cleaned/_summary.csv`）

| 场站 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
|---|---|---|---|---|---|---|---|---|---|
| Kelmarsh P_clean 覆盖 | 90.4% | 98.7% | 96.3% | 99.8% | 99.0% | 98.5% | 99.3% | 98.9% | 99.2% |
| Penmanshiel P_clean 覆盖 | 83.9% | 99.5% | 99.3% | 99.0% | 94.1% | 99.4% | 98.5% | 98.6% | 98.7%* |

\* Penmanshiel 2024 只有 WT11–15 五台机（原始数据缺口）。

- 合计 **8.60 M 行**、408 MB parquet；主键 (`turbine_id`, `timestamp_utc`) 唯一。
- 掩码量级：`l1_nan` 0.1–15.1%（2016 年风向/温度段缺失）、`l2_stuck` 0.03–1.0%、`l2_yaw_mismatch` ≤0.6%、`l2_icing` ≤0.8%、`l3_curve_outlier` 0.25–1.4%、`l3_underperform_day` 0.1–4.4%、`l3_curtailment` 0–2.8%。
- 2016 年覆盖率低是两个场站并网/信号上线导致的整段缺失，不是随机丢点；2020 年 Penmanshiel 94.1% 主要是通信中断。
- 2022 年 Kelmarsh `l3_underperform_day` 3.3% 高于常年，且集中在 KWF4（9.3%）与 KWF2（4.4%）；同年这两台机的 `l3_curtailment` 也最高（7.8% / 2.9%），建议结合运行日志复核是长期降容还是限电。

## 5. 已知限制（留给下一阶段）

1. **未做密度/切变修正**：L3 用的还是机舱风速；等 `physical.py` 落地后应改用轮毂高度、密度归一化风速重拟合曲线。
2. **尾流未剔除**：下风向机组在特定扇区的功率天然偏低，`l3_underperform_day` 可能把持续尾流误判为欠发；后续用布局 + 风向做扇区掩码。
3. **限功率识别依赖 setpoint 语义**：原始 `Turbine Power setpoint` 看起来是“可用功率/控制器设定”，不是限电阈值（中位数约 1250 kW，且多数点远高于实际功率）；直接用它会误标 80%。现改为“实际功率与设定值同时显著低于期望曲线”的间接判据，2019 年 Kelmarsh 得到 0.28%，量级合理但仍需用场站限电记录校验。
4. **负功率**：−30 kW 以内视为自耗电，保留并 clip 到 0，不打 flag；若下游需要“停机”标签，可加 `p_clean==0 & ws>cut_in` 判据。

## 6. 数据契约（给 2/3/4/5 号）

文件：`data/cleaned/<site>/<site>_10min_<year>.parquet`，一年一场站一个文件；主键 = (`site` 由路径给出, `turbine_id`, `timestamp_utc`)。

| 列 | 类型 | 单位 | 说明 |
|---|---|---|---|
| `timestamp_utc` | datetime64[us] | UTC | 10 min 起点 |
| `turbine_id` | str | — | `KWF1`…`KWF6` / `T01`…`T15`（无 T03） |
| `power_kw` | float64 | kW | 原始有功功率 |
| `p_clean_kw` | float64 | kW | 清洗后功率，硬掩码置 NaN，已 clip 到 [0, 额定] |
| `wind_speed_ms` | float64 | m/s | 机舱风速 |
| `wind_dir_deg` | float64 | ° | 气象风向（0=北，顺时针） |
| `nacelle_deg` | float64 | ° | 机舱朝向 |
| `ws_dens_ms` | float64 | m/s | Greenbyte 密度修正风速（与风向同段可用） |
| `ambient_temp_c` | float64 | °C | 机舱环境温度 |
| `availability` | int64 | 0/1 | Data Availability |
| `setpoint_kw` | float64 | kW | 限功率设定值（Kelmarsh 多为空） |
| `curtail_loss_kwh` | float64 | kWh | 限电损失电量 |
| `l1_*` / `l2_*` / `l3_*` | int8 | 0/1 | 掩码，语义见第 2 节 |
| `valid` | bool | — | 未命中任何硬掩码 |

读取示例：

```python
import pandas as pd
df = pd.read_parquet("data/cleaned/kelmarsh/kelmarsh_10min_2020.parquet")
df = df[df["valid"]]
```

> 变更规则：列名/掩码语义一旦改动，文件名加 `_v2` 并在本文件记录；不要静默改列。

## 7. 运行

```bash
python -m src.block1.cleaning --site kelmarsh --years 2016
python -m src.block1.cleaning --site all --years 2016-2024
python -m src.block1.cleaning --site all --years 2016-2024 --overwrite
```
