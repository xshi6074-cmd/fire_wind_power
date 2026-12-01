# 辅助数据源：SDWPF 与 GEFCom2014

> 2026-11-28 · 对应 Block 1 的"多源预训练域"
> 原始文件位置：`data/raw/sdwpf/`、`data/raw/gefcom2014/`；均已登记到 `data/raw/_manifest.jsonl`。

---

## 1. 体量

| 数据源 | 文件 | 大小 | 粒度 | 覆盖 |
|---|---|---|---|---|
| SDWPF full | `sdwpf_2001_2112_full.parquet`（+ 同名 csv） | 278 MB（csv 1.6 GB） | 10 min × 134 台 | 2020-01-01 – 2022-01-01 |
| SDWPF KDD Cup | `kddcup/sdwpf_245days_v1.csv` | 319 MB | 10 min × 134 台 | 245 天（2020） |
| GEFCom2014-W | `Task 1..15/*.zip` | 265 MB | 1 h × 10 个风场 | 2012-01 – 2013-12 |

SDWPF 另有 `sdwpf_turb_location_elevation.csv`（134 台机的局部 x/y 与海拔）和 KDD Cup 的 `final_phase_test.zip`。

---

## 2. SDWPF

**full 版字段（18 列）**

| 列 | 含义 | 单位/备注 |
|---|---|---|
| `TurbID` | 机号 1–134 | — |
| `Tmstamp` | 时间戳 | 10 min，本地时？需确认时区（数据说明未写明，按 UTC+8 处理前要核对） |
| `Wspd` / `Wdir` | 轮毂风速 / 风向 | m/s, ° |
| `Etmp` / `Itmp` | 环境温度 / 机舱温度 | °C |
| `Ndir` | 机舱朝向 | ° |
| `Pab1-3` | 三叶片桨距角 | ° |
| `Prtv` | 无功功率 | kvar |
| `Patv` | 有功功率 | kW，额定约 1500（p99.9 = 1526） |
| `T2m` / `Sp` / `RelH` | 2 m 温度 / 气压 / 相对湿度 | 天气列（疑似再分析/测风塔） |
| `Wspd_w` / `Wdir_w` | 气象风速 / 风向 | 与机舱风不同源 |
| `Tp` | 降水? | 待核对 |

**KDD Cup 版**只有前 13 列（无 T2m/Sp/RelH/Wspd_w/Wdir_w/Tp），245 天，官方训练/测试划分。

要点：
- 134 台机、两整年、10-min，是本项目**最大的单场站多机数据**，适合做空间/尾流相关的预训练。
- 有布局（x/y）但没有机型/轮毂高度/功率曲线；额定功率需按 1500 kW 占位，后续用 `Patv` 分位拟合。
- 天气列是否是**预报**未标注；如果是再分析，就不能当 NWP 用（和 ERA5 同问题）。
- 负功率（自耗电）与限电需要按 Kelmarsh/Penmanshiel 同样的三层掩码处理。

---

## 3. GEFCom2014 Track 4（Wind）

**目录结构**

```
gefcom2014/
├── Task 1..15/
│   ├── TaskN_W_Zone1_10.zip          # 目标功率（累计历史，逐任务加长）
│   ├── TaskExpVarsN_W_Zone1_10.zip   # 该任务评估月的 NWP 预报（U/V，10 m & 100 m）
│   └── benchmarkN_W.csv              # 官方基准的分位数预测（0.01–0.99）
├── Solution to Task 15/solution15_W.csv
└── Instructions.txt
```

**字段**

| 文件 | 列 |
|---|---|
| `TaskN_W_ZoneK.csv` | `ZONEID, TIMESTAMP, TARGETVAR, U10, V10, U100, V100` |
| `TaskExpVarsN_W_ZoneK.csv` | `ZONEID, TIMESTAMP, U10, V10, U100, V100` |
| `benchmarkN_W.csv` | `ZONEID, TIMESTAMP, 0.01 … 0.99` |

- `TARGETVAR` 是**按额定容量归一化**的功率（0–1），10 个风场匿名。
- 目标文件是累计的：Task1 覆盖 2012-01 至 2012-10，Task15 覆盖 2012-01 至 2013-12。
- `TaskExpVars` 只给**评估月**的 NWP：Task1 = 2012-10，Task15 = 2013-12，共 15 个月。
- 拼装方式：所有 `TaskN` 的目标按 (zone, timestamp) 去重取并集 → 2012-01–2013-12 的逐时功率；所有 `TaskExpVars` 去重取并集 → 2012-10–2013-12 的逐时 NWP；再按 (zone, timestamp) 左连接。

**价值**：这是本项目唯一**真正的 NWP 预报**（含 10 m/100 m 两个高度的 u/v，可直接转风速/风向与切变）。农场级、逐时、10 个场站，适合做"NWP → 功率"的预训练分支，也正好补上 ERA5 作为再分析而非预报的短板。

**限制**：无布局、无机型、无轮毂高度；只有 10 个匿名风场；NWP 只有 15 个月；功率是标幺值。

---

## 4. 在主实验中的位置

| 数据 | 角色 |
|---|---|
| Kelmarsh / Penmanshiel | 主实验（目标场 + 源场），10-min、有机型/布局、有 SCADA |
| GEFCom2014 | 预训练域：**NWP 预报 → 农场功率**（逐时、标幺） |
| SDWPF | 预训练域：**多机 SCADA → 单机/场站功率**（10-min、134 台、有布局） |
| ERA5 | 统一气象背景 / 再分析，用于密度、切变、缺测补全（不是预报） |

预训练时三套数据需要统一到同一"物理归一化空间"：功率标幺（按额定）、风速按轮毂高度与密度归一、风向统一气象 convention。GEFCom 无轮毂高度，只能用 100 m u/v 近似的轮毂风。

---

## 5. 接入计划（下一步）

1. **适配器**：`src/block1/sources.py`，把 SDWPF / GEFCom 转成统一长表
   `timestamp_utc, site, unit_id, power_norm, wind_speed_ms, wind_dir_deg, temp_c, nwp_u100, nwp_v100, nwp_u10, nwp_v10, source`
2. **掩码**：复用 `cleaning_rules.yaml` 的 L1/L2 规则；GEFCom 是标幺功率，阈值按额定比例换算。
3. **对齐**：GEFCom 的 NWP 是"预报"，SCADA 是"观测"，预训练样本要按 lead time 组织（NWP 时刻 → 目标时刻）。
4. **物理基准**：`physical.py` 先用 Jensen 对 Kelmarsh/Penmanshiel 生成 P_phy 查找表（wd × ws 网格），再逐时插值。

---

## 6. 已知待确认

1. SDWPF 时间戳时区（影响与 ERA5 对齐）。
2. SDWPF 天气列来源（再分析 or 测风塔），决定能否当 NWP 用。
3. GEFCom 10 个 zone 的额定容量（官方未给），标幺功率够预训练用，但换算成 MW 需要假设。
4. GEFCom 的 NWP 是"评估月"预报，lead time 覆盖 1–24 h 还是更长，需要看 TaskExpVars 的时间分辨率与发布时刻（目前看是逐时值，未给发布时刻）。
