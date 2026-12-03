# WP1 + T1 原型：GEFS 误差统计与长序列合成（2026-12-04）

> 对应 `docs/12` 的 WP1（NWP 误差统计）与 WP2/T1 原型（长程再分析 + 物理链）。
> 本文件只记录原型与分布校验，**尚未做预训练增益实验**。

## 1. WP1：GEFS 对实测的风速误差（仅 2023-01–08 训练期）

- 数据：GEFS 00Z、3 小时 lead、集合平均 100 m 风速；实测为两场 SCADA 逐 10 分钟机组平均；
- 误差 = GEFS − 实测，按 lead 0–24 h 统计。

| 场站 | lead 0 RMSE | lead 12 RMSE | lead 24 RMSE | 平均偏差 |
|---|---|---|---|---|
| Kelmarsh | 1.58 | 1.83 | 1.96 | +1.2 ~ +1.5 |
| Penmanshiel | 2.35 | 1.82 | 2.59 | +0.1 ~ +1.2 |

- 误差随 lead 增长很弱（0–24 h 只增加约 0.3–0.4 m/s），**主导项是系统性正偏差**；
- AR(1)：Kelmarsh 0.20–0.38，Penmanshiel 0.05–0.22（短 lead 更高）；
- 偏差随风速增大：Kelmarsh 在 12–14 m/s 达 +3.0 m/s，说明高风速段 GEFS 明显高估。

产物：`nwp_error_by_lead.csv`、`nwp_error_by_ws.csv`、`nwp_error_by_month.csv`、
`nwp_error_by_dir.csv`、`nwp_error_ar1.csv`、`nwp_error_stats.json`、`nwp_error_summary.png`。

## 2. T1 原型：Kelmarsh 2016–2024，10 分钟

- 真值：ERA5 100 m 风速 → 按 2023 年重叠期线性校准到机舱高度（slope 0.713，intercept 0.654）
  → 10 分钟插值 + AR(1) 次小时纹理（σ=0.48 m/s，由 SCADA 10 分钟残差标定）；
- 预报：真值 + WP1 的 lead 偏差 + AR(1) 误差（φ、σ 按 lead 取训练期统计）；
- 输出：473,467 行 `(valid_time, lead_h, truth, forecast)`。

### 分布校验

| 指标 | 实测 | 合成 |
|---|---|---|
| 中位数 | 5.90 | 5.86 |
| q90 | 9.56 | 9.16 |
| q99 | 13.56 | 12.44 |
| 10-min 差分 std | 0.511 | 0.438 |
| 功率谱斜率 | −1.62 | −1.43 |
| 预报偏差 | — | +1.23 |
| 预报 RMSE | — | 1.95 |

结论：**一阶分布基本对齐，高频纹理偏强、极值偏低**；作为 T1 原型可用，
但正式预训练前需要（a）tail 校准、（b）多机型/布局、（c）尾流与限电状态。

## 3. 限制

- ERA5 只有 2016–2024（8 年），未达到文档 12 的 20–40 年；
- 只做了一个场站、一个等效机型，没有尾流/布局多样性；
- 误差模型用日 init 的 AR(1)，未建模天气过程持续性；
- 尚未接入 FM 预训练，未验证 H1/H2。

## 4. 复现

```bash
python scripts/nwp_error_stats.py
python scripts/build_t1_prototype.py
```
