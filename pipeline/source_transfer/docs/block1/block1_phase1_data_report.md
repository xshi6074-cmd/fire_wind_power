# Block 1 · Phase 0–1 数据与仿真环境交接说明

> 版本：2026-11-25 · 范围：只做 Phase 0（环境 + 配置）与 Phase 1（下载 + 字段检查）
> 状态：**SCADA 与环境已就绪；SDWPF / GEFCom2014 已手动补齐；ERA5 等待 CDS 许可接受**，见第 7 节。

---

## 1. 已完成

| 项 | 结果 |
|---|---|
| 目录结构 | `data/{raw,cleaned,physical,synthetic,features}`、`src/block1/`、`configs/` 已建好 |
| 机型配置 | [configs/turbine_params.yaml](../../code/configs/turbine_params.yaml)，含 6 + 14 台机位坐标（局部 ENU） |
| 下载脚本 | [src/block1/download.py](../../code/src/block1/download.py)：Zenodo 并行下载 + md5 校验 + 断点续传 + manifest；ERA5 走 cdsapi |
| Kelmarsh v4 | 9 个年度 SCADA zip，3.69 GB，2016–2024，6 台 Senvion MM92 |
| Penmanshiel v3 | 20 个 SCADA zip，7.36 GB，2016–2024，14 台 Senvion MM82（无 WT03） |
| 溯源 | `data/raw/_manifest.jsonl`（49 条，含 DOI/许可/md5/URL）、`data/raw/_inventory.csv` |
| 环境 | `.venv`（Python 3.12.10）：floris 4.7、py-wake 2.6.20、numpy 2.5.5、pandas 3.1.1、xarray 2026.9.0；两端最小算例均已跑通 |

校验：35 个数据文件全部通过 Zenodo md5；`data/raw/` 合计 **11.05 GB**。

---

## 2. 与你给的方案不一致、需要知道的 4 件事

1. **Zenodo 记录号已更新**。你给的 5841834 / 5946808 是旧版（只到 2021/2022）。本次用最新版：
   - Kelmarsh **v4**：`10.5281/zenodo.16807551`（2016–2024）
   - Penmanshiel **v3**：`10.5281/zenodo.16807304`（2016–2024）
2. **文件名不是 `kelmarsh_turbine_data_2016_T1.csv`**。真实结构是每年一个 zip，内含 `Turbine_Data_Kelmarsh_<n>_<起止日期>_<id>.csv` 与 `Status_*.csv`；CSV 前 9 行是 `#` 注释，**第 10 行才是表头且表头也以 `# ` 开头**，直接 `comment='#'` 会把表头吞掉。读取方式：`skiprows=9` 后再去掉列名前缀 `# `。
3. **Penmanshiel 不是 MM92**。静态表写的是 **Senvion MM82：转子 82 m、轮毂 59 m、2050 kW**，14 台（现场编号 01–15，无 03）。你 yaml 里的 93 m / 80 m 是 Kelmarsh 的值，已按静态表修正。
   Kelmarsh 也有两档轮毂：KWF3、KWF6 为 **68.5 m**，其余 4 台 **78.5 m**（yaml 的 `layout.z` 已逐台记录）。
4. **`pip install pywake` 会失败**，PyPI 包名是 **`py-wake`**；本机没有 conda，已改用 venv（见第 6 节）。

---

## 3. 数据覆盖

| 风场 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
|---|---|---|---|---|---|---|---|---|---|
| Kelmarsh（6 台） | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Penmanshiel WT01–10（9 台） | ✅（6 月起） | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ⚠️ 缺 1 月，2 月起 | ❌ 缺 |
| Penmanshiel WT11–15（5 台） | ✅（6–7 月起） | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

- 全部为 **10 min、UTC**、无重复时间戳；`Date and time` 为唯一时间列。
- 2023 年 WT01–10 被拆成 4 个文件（2 月、3 月、Q2、Q3Q4），拼接时注意去重/排序。
- Penmanshiel 2024 年只有 WT11–15；**WT01–10 在 2024 年整年缺失**（v3 记录本身没有该文件）。

---

## 4. 字段实况（2016 年抽样，单台机）

| 信号 | Kelmarsh | Penmanshiel |
|---|---|---|
| 行数 / 列数 | 52,416 / 299 | 29,987 / 300 |
| `Power (kW)` 缺失 | 7.5% | 3.5% |
| `Wind speed (m/s)` 缺失 | 7.5% | 3.5% |
| `Wind direction (°)` 缺失 | **34.5%** | 3.5% |
| `Density adjusted wind speed` 缺失 | **34.5%** | 3.5% |
| `Nacelle ambient temperature (°C)` 缺失 | 34.5% | 3.5% |
| `Blade angle (pitch position) A` 缺失 | 34.5%（且有 0–337° 回绕） | **100%** |
| `Data Availability`（0/1） | 0 缺失 | 0 缺失 |
| 负功率占比 | 5.9% | 18.2% |
| 有数据的列（>1% 非空） | 107 / 298 | 200 / 299 |

要点：
- Kelmarsh 2016 的**风向、密度修正风速、环境温度、桨距角是同一批信号，整段缺失**（34.5%）：2016-01-01 至 2016-05-03 无值，5 月 3 日之后连续可用。这是“信号段上线”而非随机缺测，清洗时按“信号段可用性”处理，不能简单插值。
- 负功率是停机/自耗电的正常尾巴，但 Penmanshiel 占比偏高，需在掩码里区分“停机”与“传感器故障”。
- `Power (kW)` 最大值约 2072 kW（额定 2050 的 1.01 倍），量纲确认无误；**不是 kWh**（信号映射表里写的 kWh 是错的）。
- Greenbyte 导出含大量空列/统计列（Max/Min/StdDev），实际可用约 100–200 列；清洗时只取白名单，别整表读。

---

## 5. 下游接口（建议，待你确认后固化）

```text
data/raw/<site>/*.zip                    # 原始，不改
data/cleaned/<site>/<site>_10min_<year>.parquet
    timestamp_utc, site, turbine_id,
    wind_speed_ms, wind_dir_deg, power_kw, ambient_temp_c,
    nacelle_dir_deg, data_availability,
    flag_*（三层掩码）, p_clean_kw
data/physical/<site>/<site>_p_phy_<model>.parquet   # P_phy: jensen / floris
data/features/<site>_features.parquet               # 给 2/3/4/5 号
```

约定：时间一律 UTC；功率 kW；风向气象 convention（0°=北，顺时针）；每行必须带 `site + turbine_id + timestamp_utc` 三元主键。

---

## 6. 环境说明（与方案不同）

- 机器上没有 conda（`conda` 不在 PATH），改用 **项目内 `.venv`（Python 3.12.10）**；依赖已装齐并跑通：
  - PyWake Jensen：Hornsrev1 80 台机 8 m/s 算例通过；
  - FLORIS 4.7：`default_inputs.yaml` 单机算例通过。
- `requirements.txt`（顶层约束）+ `requirements.lock.txt`（56 个包的精确版本）已放在项目根目录。
- 已知坑：本机沙箱下 `pip` 解包 wheel 的临时目录会被拒，本次是通过“预下载 wheel 解包 + 沙箱外安装”完成的；后续加包若报 `Permission denied ... Temp`，需用同样方式或临时放开沙箱。

---

## 7. 没做完 / 需要你拍板

| # | 事项 | 现状 | 需要你做什么 |
|---|---|---|---|
| 1 | **ERA5** | ✅ 许可已接受、key 可用；CDS 队列极慢（整年请求还触发 cost limit），已改为按季度拉取；同时已拉取 ERA5 派生的两场站逐时点序列（Open-Meteo，2016–2024，无缺测） | 确认是否继续等官方 CDS 网格文件，或先用点序列 |
| 2 | **SDWPF** | ✅ 已放入 `data/raw/sdwpf/`（6.5 GB，full + KDD Cup 两版），已登记 manifest | 确认时间戳时区 |
| 3 | **GEFCom2014 Track 4** | ✅ 已放入 `data/raw/gefcom2014/`（265 MB，15 个 task），已登记 manifest | 无 |
| 4 | **“NWP”口径** | ERA5 是再分析；GEFCom 提供真正的 NWP 预报（10 m/100 m u/v），可用于 NWP 预训练 | 确认主实验是否用 GEFCom 的 NWP 做预训练、ERA5 只做气象背景 |
| 5 | Penmanshiel 2024 WT01–10 缺失 | v3 记录就没有 | 接受缺口，或换用 v2/其他源补 |

另：`v_cut_in / v_rated / v_cut_out` 目前是机型先验占位值（3 / 12 / 25 m/s），等清洗阶段用 SCADA 分箱功率曲线拟合后再回填。

---

## 8. 下一步（等你确认后再动）

Phase 2 三层清洗掩码（对应交付物 `P_clean`、掩码标志位）：
1. **L1 可用性**：时间完整性、`Data Availability`、通信中断；
2. **L2 物理合理性**：功率–风速包络、负功率/超额定、风向与机舱偏差、桨距角回绕、结冰/停机；
3. **L3 一致性**：功率曲线分箱残差、密度/切变修正后的一致性、跨机同位对比。
产出 `flag_l1/flag_l2/flag_l3` 与 `P_clean`，写入 `data/cleaned/`，接口按第 5 节。

> 2026-11-26 更新：Phase 2 已实现并通过 2016 年验证，掩码定义、数据契约与逐年结果见 [block1_phase2_cleaning.md](block1_phase2_cleaning.md)。
