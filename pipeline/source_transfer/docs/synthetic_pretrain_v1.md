# 合成预训练用于风电冷启动：数据、模型、实验与结论（v1）

> 日期：2026-12-05 · 状态：阶段性汇总，最佳配置 **mix25**
> 关联：[12 合成预训练任务计划](12_合成预训练数据任务计划.md) · [10 数据质量智能体](10_数据质量智能体设计.md) · [11 FM 数据量网格](11_FM数据量网格与30天LoRA现状.md)

---

## 0. 一句话结论

> 用 **75% 平滑合成语料 + 25% 真实动态语料** 预训练 Chronos-2 LoRA，再在目标场 30 天真实数据上续训，
> Penmanshiel 冷启动风速 RMSE 从 **2.693 → 2.523 m/s（−6.3%）**，3 个 seed 全部优于基线；
> 全动态语料、多布局、目标混合都没有增益。

---

## 1. 任务与口径

- 任务：严格 30 天冷启动，目标场只可见 30 天 SCADA + NWP；
- 输入：`W_NWP_ERROR`（GEFS 预报历史），标签：实测风速 − 预报（残差），评测时再加回预报；
- 目标场：**Penmanshiel**，训练窗 2023-08-02 至 09-01；
- 评测：2023-09-01 至 10-31，26,167 个窗口；
- 指标：逐机 RMSE，先机组、后场站等权，风速 m/s。

---

## 2. WP1：GEFS 误差统计（只用训练期）

| 场站 | lead 0 RMSE | lead 12 RMSE | lead 24 RMSE | 平均偏差 |
|---|---|---|---|---|
| Kelmarsh | 1.58 | 1.83 | 1.96 | +1.2 ~ +1.5 |
| Penmanshiel | 2.35 | 1.82 | 2.59 | +0.1 ~ +1.2 |

- 误差随 lead 增长很弱，**主导项是系统性正偏差**；
- AR(1)：Kelmarsh 0.20–0.38，Penmanshiel 0.05–0.22；
- 偏差随风速增大，Kelmarsh 在 12–14 m/s 达 +3.0 m/s。

![GEFS error](figs/fig_gefs_error.png)

---

## 3. T1 合成语料

### 3.1 生成链

1. ERA5 100 m 风速（2016–2023-08-01）→ 按 2023 重叠期线性校准到机舱高度；
2. 10 分钟插值 + 次小时纹理：
   - **smooth**：AR(1)，φ=0.9，σ 按 ramp std 校准；
   - **dynamic**：真实 10 分钟增量 block bootstrap，再叠加到 ERA5 低频路径；
3. 分位数映射到真实 SCADA 分布（只用训练期）；
4. 预报 = 真值 + `bias(lead)` + AR(1) 误差（WP1 参数）；
5. 输出 `(valid_time, lead_h, truth, forecast)`，2 场站 × 3 seed × 2016–2023-08。

### 3.2 分布校验

| 指标 | 实测 | smooth | dynamic |
|---|---|---|---|
| q99 | 18.65 | 18.53 | 18.65 |
| ramp std | 0.580 | 0.566 | 0.572 |
| ramp q99 | 1.63 | 1.62 | 1.62 |
| lag1 | 0.978 | — | 0.978 |
| 谱斜率 | −1.87 | −1.77 | −1.95 |

![synthetic validation](figs/fig_synth_validation.png)

- 平滑语料分布接近，但高频/极值弱；
- 动态语料极值和 ramp 几乎完全对齐，但谱略陡。

---

## 4. 模型与训练

| 项 | 设置 |
|---|---|
| 底座 | `amazon/chronos-2`（冻结） |
| LoRA | r=8，alpha=16，dropout=0，q/k/v/o 共 96 模块 |
| 可训练参数 | 1.18M |
| 预训练窗口 | 上下文 432 点（3 天），预测 144 点（24h） |
| 预训练样本 | 12,000 个窗口，batch 8，AdamW lr 1e-4，3,000 步 |
| 微调 | 目标场 30 天，3,000 步，从预训练 adapter 初始化 |
| 评测 | Sep–Oct，restored 尺度，SCADA 绝对风速标签 |

---

## 5. 主结果

### 5.1 最佳配置：mix25

> 75% smooth + 25% dynamic，纯 residual 任务，3,000 步预训练。

| 初始化 | seed | RMSE (m/s) |
|---|---|---|
| target-only | 42 | 2.693 |
| mix25 | 909 | 2.553 |
| mix25 | **911** | **2.483** |
| mix25 | 912 | 2.531 |
| **mix25 均值** | — | **2.523（−6.3%）** |

![seed bars](figs/fig_final_seeds.png)

### 5.2 RMSE 随 lead

![RMSE by lead](figs/fig_final_lead.png)

- 0–1h 两者接近；
- **2h 之后 mix25 一致更低**，24h 时约 0.13 m/s 优势。

### 5.3 单次 24h 预报

![single origin](figs/fig_final_origin.png)

- mix25 在 9/11 的峰值上更贴近，9/10 的爬坡偏保守；
- 两者都比真值平滑，10 分钟脉动仍未学到。

---

## 6. 消融与负结果

| 实验 | 设置 | RMSE | 结论 |
|---|---|---|---|
| 纯 smooth | 3 seed 均值 | 2.605 | −3.3%，有增益但不稳 |
| 纯 dynamic | 707 / 808 | 2.700 / 2.666 | 无增益 |
| mix50（50% dynamic） | 910 | 2.678 | 动态比例过高，增益消失 |
| mix25 + 20% 多布局 | 1001 | 2.613 | 多布局无增益 |
| 目标混合 50% | 1101 | 2.600 | 无增益 |
| 目标混合 25% | 1102 | 2.766 | 更差 |

- 早期一版语料截止 2023-09-01（含 8 月冷启动窗），得到 2.457，**已判定泄漏作废**；
- 多布局在“整场平均风速”层面年均尾流损失仅 0.2%，多样性不足；
- 目标混合会稀释 residual 任务。

---

## 7. 限制

1. 只做 Penmanshiel 一个目标场，Kelmarsh 对称实验未做；
2. 只有两个场站、一个等效机型，没有真实尾流/限电/结冰；
3. 预测仍偏平滑，10 分钟脉动和高风速极值未解决；
4. 3 个 seed，均值 −6.3%，但 seed 方差仍有 0.036；
5. 预训练语料截止 2023-08-01，测试期完全未参与。

---

## 8. 复现

```bash
python scripts/nwp_error_stats.py        # WP1
python scripts/build_t1_smooth.py        # smooth 语料
python scripts/build_t1_corpus.py        # dynamic 语料
python scripts/build_t1_smooth.py        # 2 场站
python scripts/pretrain_synthetic_lora.py --dyn_frac 0.25 --steps 3000
# 远端：coldstart.train_lora + coldstart.eval_short
```

关键产物：

| 内容 | 位置 |
|---|---|
| WP1 统计 | `data/qa/nwp_error_*.csv` |
| 语料 | `data/synthetic_v2/t1_*_2016_2024.parquet` |
| 预训练 adapter | `/data/dj/wind-agent/runs/synth_pretrain_mix911/adapter` |
| 评测点 | `/data/dj/wind-agent/runs/cold24_p_mix_seed911/eval/...` |
| 汇总 | `results/synthetic_t1_20261204/synth_gain.csv` |

---

## 9. 下一步

1. Kelmarsh 作为目标场的对称实验；
2. 补到 5 个 seed，确认 −6.3% 的稳定性；
3. 逐机级多布局/真实多场站，而不是整场平均；
4. 高频动态与高风速极值的单独建模。
