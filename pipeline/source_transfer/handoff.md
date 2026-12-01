# 源场方法包交接

2026-12-01整理：已有Block1数据/清洗/物理、GEFS对齐、W0–W3迁移与目标场适配，以及后续多seed/尾流结果。按阶段从 [五模块入口](../../README.md) 查找；当前结果见 [results](results/README.md)。本轮只迁移结构，未重训或重新核验收益。

下文保留历次交接作为证据，其中早期尚未实现、无正式结果等描述只对应当时时点；不作为当前工作指令。

---

# 冷启动方向交接

更新时间：2026-11-28

摘要：目标场只有约 30 天历史时的功率预测，在 `wind_prediction` 里还没有任何实现（现有结果是 0 天冻结与 184 天微调两个端点）。本方向先把地基补齐：SCADA 三层清洗与掩码、场站物理基线（拟合功率曲线 + PyWake 尾流 + ERA5 驱动）、10 分钟场站特征表、12 个虚拟源域；再把冷启动切分做成可执行清单（5 个窗口、逐时起报、24 h×144 点），最后给出与 `wind_prediction` 对齐所需的 5 个接口。

**本分支不含正式结果。** 只有协议、切分脚本和一份口径诊断；文中所有数字来自 Block 1 的本地产物，未登记运行提交，仅用于说明"为什么两边的 RMSE 不能直接比"。

## 当前状态

| 项 | 状态 | 入口 |
|---|---|---|
| 数据与清洗（2016–2024，两场 20 台） | 已实现并全量运行 | [docs/00](docs/00_现状与对齐说明.md) §1 |
| 物理基线 P_phy（Jensen + FLORIS 对照） | 已实现并全量运行 | 同上 §1.3 |
| 场站特征表（10 min，含残差 δ） | 已实现并全量运行 | 同上 §1.4 |
| 虚拟源域（12 个场站） | 已实现 | 同上 §1.5 |
| 冷启动协议 v1 | 已生成清单，30 项校验通过 | [docs/01](docs/01_冷启动协议v1.md)、[code/splits.py](code/splits.py) |
| 基线口径诊断 | 已完成 | [docs/02](docs/02_基线口径诊断.md) |
| 冷启动模型（B0–B8） | **尚未开始** | [docs/01](docs/01_冷启动协议v1.md) §4 |

## 阻塞与需要确认

1. GEFS 的可用时延在新旧产物里是 6 h 与 7 h 两套，需要定一个。
2. SCADA 时间戳是"区间起点"这个假设，发布方语义还没核实。
3. 冻结/微调把 2023-11→12 留作测试；我们默认不读，需要确认这条边界。
4. 外部产物（GEFS、逐点预测）在 FlyGCL，没有共享地址；若要复用需给访问方式。

## 下一步

先做 B0/B1/B2 三个基线（持续、物理曲线、目标场 30 天从零），跑通后与 `wind_prediction` 做一次口径对齐实验：同一窗口同一 mask 下各算一遍厂商曲线物理基线，差值 <2% 才算打通。

---

## 2026-11-29 更新：Block 1 全链路落地

摘要：数据→清洗→物理基线→特征→合成源域已全部实现并全量运行；补跑同场站暖启动基线、30 天冷启动对照、以及与 `wind_prediction` 对齐的 forecast v0。**天气仍是 ERA5（非 GEFS），forecast v0 为 24×1 h，不是 144×10 min。**

### 新增入口

| 内容 | 入口 |
|---|---|
| 原始数据下载/登记 | `code/src/block1/download.py`（`zenodo`/`era5`/`openmeteo`/`ingest`） |
| 三层清洗与 P_clean | `code/src/block1/cleaning.py` + `code/configs/cleaning_rules.yaml` |
| 功率曲线/尾流表/P_phy | `code/src/block1/physical.py` + `code/configs/physical.yaml` |
| 场站特征表（40 列） | `code/src/block1/features.py` |
| 合成源域（12 场站） | `code/src/block1/synthetic.py` |
| 基线/冷启动/对齐实验 | `code/scripts/{baseline_lgbm,coldstart_experiment,aligned_forecast_baseline}.py` |

报告在 `docs/block1/`（9 篇），指标表与三张图在 `results/block1_20261129/`。

### 主要数字

| 实验 | Kelmarsh | Penmanshiel | 说明 |
|---|---|---|---|
| 暖启动 P_phy → LGBM | 1537 → 492 kW | 4894 → 1039 kW | 同场站时间外推，场站级 |
| 冷启动（30 天 + 源场微调） | — | 1247 kW | 目标场 2021-12 30 天，测试 2022–2023 |
| 对齐 forecast v0（逐机） | 曲线 318 / LGBM 337 kW | 曲线 419 / LGBM 381 kW | 24×1 h，ERA5 完美气象 |

### 未解决

1. P_phy 的标定/功率曲线用了全期数据，冷启动实验存在轻度泄漏；需只用 30 天重拟合后重跑。
2. forecast v0 是 24×1 h 且天气为 ERA5，不能与 GEFS 144×10 min 数字直接同表。
3. 功率曲线是 SCADA 拟合（强于队友的制造商曲线），对比时需注明。

### 2026-11-29 补充：路线 A（队友口径物理基线）

复用队友的 `manufacturer_curves.json` 与 `kp_basefit/score.py`，在 2023 年 4 个冻结日（02/05/08/11-08）上跑厂家曲线 + ERA5 物理参考。实现与队友 `physical_reference.reference_power` 数值完全一致（最大差 0.0 kW），口径已通。

| 场站 | 我们 P_ref（ERA5） | 队友 P_ref（GEFS） | 队友最佳模型 |
|---|---|---|---|
| Kelmarsh | 416.1 kW | 451.5 kW | 272.0 kW |
| Penmanshiel | 412.9 kW | 591.2 kW | 434.8 kW |

差异主要来自天气（ERA5 完美 vs GEFS 预报），Penmanshiel 沿海 GEFS 误差更大。下一步用 `acquire_gefs.py` 拉 4 日 GEFS 复现 451.5/591.2，再在同一天气下比模型。

### 2026-11-29 补充：GEFS 天气链对齐

用 dynamical.org 的 GEFS 冰chunk 归档（31 成员、80 m、3 h）重跑物理参考，起报可用性按冻结档 init+6 h（00–05Z 回退前一日 00Z）。

| 场站 | 我们 P_ref（GEFS） | 队友 P_ref（GEFS） | 差异 |
|---|---|---|---|
| Kelmarsh | 452.3 kW | 451.5 kW | +0.2% |
| Penmanshiel | 601.3 kW | 591.2 kW | +1.7% |

天气链与评分口径均已对齐（<2%）。同一物理链路下，GEFS 相对 ERA5 使 RMSE 升 8.7%（K）/45.6%（P），说明再分析当预报会明显高估物理基线。下一步扩到全年或 Sep–Oct，并在同一 GEFS 天气下训练/评测我们的模型。

---

## 2026-12-01 更新：P_phy 风域审计与冷启动多窗口结果

摘要：冷启动 W0–W3 已能无泄漏运行；审计发现 P_phy 曲线在 ERA5 风域拟合、却在 GEFS 风域求值，修到 GEFS 风域后“去 P_phy −4.2%”的旧结论不成立。当前最优 C2（30 天微调）约 3.39–3.43 MW，物理 A 线约 4.60 MW。

### 关键数字（GEFS 天气，W0–W3，3 seeds）

| 线 | RMSE 均值 |
|---|---|
| A 冷 P_phy（物理） | 4,595 kW |
| B 源场零样本 | 5,665（去 P_phy）/ 5,004（残差） |
| C2 30 天微调 | 3,385（去 P_phy）/ 3,428（含 P_phy）/ 3,451（残差） |
| D 目标 30 天 | 3,568–3,769 kW |

### 入口

- 冷启动实验：`code/scripts/coldstart_v2.py`（ERA5）、`code/scripts/coldstart_gefs.py --seed/--no-phy/--residual`
- GEFS 风域曲线：`code/scripts/build_coldstart_gefs_curve.py`
- 审计与汇总：`code/scripts/audit_coldstart_*.py`、`summarize_coldstart_grid.py`
- 报告：`docs/block1/block1_coldstart_v2.md`、`block1_coldstart_gefs.md`、`block1_coldstart_phy_audit.md`
- 结果：`results/block1_coldstart_*/`

### 未解决

1. GEFS 缓存无风向，P_phy 未接尾流表；
2. 残差版的 C 线口径不对（对 δ 做线性校正后叠回），需改成对最终功率校正；
3. 单模型、3 seeds，1–5% 差异仍可能落在噪声内；
4. SDWPF / GEFCom 未转统一长表，合成源域未接入训练。
