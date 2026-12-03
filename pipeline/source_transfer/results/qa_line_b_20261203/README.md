# 线 B：30 天窗口的数据质量审计与加权（2026-12-03）

> 目标：按 `docs/10` 的线 B，用物理规则审计目标场 30 天窗口，降权疑似未标记限电/故障样本，
> 看能否改善严格 30 天冷启动；同时补 cross-site 的 target-only 基线。

## 1. 方法

- 工具：`src/block1/qa/tools.py`（flag 审计、跨机组偏差、窗口覆盖、R1 权重）+ `curtailment.py`
  （SCADA 功率曲线 → 期望功率，`deficit & (setpoint cap | plateau)` 判疑似未标记限电）；
- 权重：`l3_curtailment` 0.2、`l2_icing` 0.3、`l2_stuck`/`l1_gap` 0.5、`l3_curve_outlier` 0.3、
  跨机组持续偏离 0.5；最后再对疑似限电样本压到 0.2，下限 0.1；
- 接法：30 天 CatBoost 拟合时按样本权重（`build_cold_base.py --weights`），再跑 30 天 LoRA；
- 评测：Sep–Oct，Kelmarsh / Penmanshiel 分别报告。

## 2. 结果（kW）

| 设置 | Kelmarsh | Penmanshiel |
|---|---|---|
| 30 天 base，不加权 | 386.4 | 453.4 |
| **30 天 base，QA 加权** | **381.8（−1.2%）** | **463.1（+2.1%）** |
| 30 天 base + LoRA，不加权 | 377.8 | 429.1 |
| **30 天 base + LoRA，QA 加权** | **370.7（−1.9%）** | **435.5（+1.5%）** |

- 权重均值 0.970 / 0.961，低权样本 4.3% / 5.7%；
- 疑似限电候选率 2.7% / 3.7%；对 `l3_curtailment` 的召回 59.9% / 63.1%（2023 全年）；
- 候选里确实是 flag 的比例（precision 代理）：Kelmarsh 39.7%、Penmanshiel 11.9%。

**结论**：线 B 的 R1 加权是**场站相关**的——Kelmarsh 有改善，Penmanshiel 因误报多而变差；
幅度未达到 `docs/10` 的 ≥5% 门槛，暂不能声称有效。

## 3. 32 天窗口覆盖（30 天窗口）

| 场站 | 风速箱覆盖 | 最小箱样本 | 风向扇区 | 温度段 |
|---|---|---|---|---|
| Kelmarsh | 13 / 26 | 0 | 12 | 5 |
| Penmanshiel | 25 / 26 | 0 | 12 | 5 |

Kelmarsh 的 30 天只覆盖一半风速箱，说明“窗口够不够”比“单条数据干不干净”更有解释力。

## 4. Cross-site target-only（B0）

| 设置（Penmanshiel） | RMSE kW |
|---|---|
| 两场联合 30 天 base + LoRA | **429.1** |
| 仅目标场 30 天 base + LoRA | 442.7 |

联合训练比 target-only 好 3.2%，说明源场数据有可迁移信息，但幅度有限。



## 4b. Source-init 迁移（B1，风速）

| 设置（Penmanshiel，m/s） | RMSE |
|---|---|
| 仅目标场 30 天 LoRA，3000 步 | **2.690** |
| Kelmarsh 90 天预训练 → 目标场 30 天续训，3000 步 | **2.710** |

source-init 比 target-only 略差（+0.02 m/s），说明“源场初始化”不如“两场混采”；
与功率侧 429.1 vs 442.7 的结论一致。

## 5. 限制

- 疑似限电检测的 precision 代理只有 39.7% / 11.9%，Penmanshiel 误报明显；
- 30 天样本少，权重阈值只在可见期内确定，未做多窗口验证；
- LoRA 训练本身未加权（只有 base 加权）；
- target-only 只做了 LoRA，base 单独分数未评。

## 6. 复现

```bash
python scripts/qa_curtailment_probe.py        # 检测统计
python scripts/build_qa_weights.py            # R1 权重
python scripts/build_qa_weights_v2.py         # 限电加权
# 远端：build_cold_base.py --days 30 --weights ...；再 fm_finetune train/eval
```


## 7. 24h 扩展队列的 D 网格（风速，m/s）

| D | Chronos2 | TimesFM2.5 | TimesFM3 |
|---|---|---|---|
| 7 | 1.934 / 2.748 | 1.843 / 2.545 | 1.863 / 2.565 |
| 14 | 1.986 / 2.613 | 2.126 / 2.677 | 1.969 / 2.573 |
| 30 | 2.048 / 2.769 | 1.960 / 2.554 | 1.924 / 2.580 |
| 90 | 2.057 / 2.772 | —（训练损坏，跳过） | 1.909 / 2.642 |

D7 最好，D14–D90 没有稳定改善；该队列的 patience=1 + 30k 步 预算与早停不匹配，
不能用于 D-scaling 结论。TimesFM2.5 D90 因两个进程写同一 run 目录而作废。
