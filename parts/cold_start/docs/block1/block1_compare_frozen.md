# Block 1 · 4 个冻结日的横向对比

> 窗口：队友冻结评测的 2023-02-08 / 05-08 / 08-08 / 11-08，每天 24 个逐时起报、24 h×144 点
> 评分：队友 `kp_basefit/score.py`，逐机 RMSE 后场内等权
> 数据：`results/block1/compare_frozen/comparison.csv`

## 1. 对比表

| 方法 | 天气 | Kelmarsh (kW) | Penmanshiel (kW) |
|---|---|---|---|
| persistence | — | 529.2 | 672.9 |
| P_ref（我们） | ERA5 完美 | 416.1 | 412.9 |
| P_ref（我们） | GEFS 31 成员 | 452.3 | 601.3 |
| P_ref（队友） | GEFS 31 成员 | 451.5 | 591.2 |
| 队友最佳模型 | GEFS + 历史 | **272.0** | **434.8** |

![Frozen comparison](../../results/block1_compare_frozen_20261129/figures/fig06_frozen_compare.png)

## 2. 解读

1. **同一天气下物理基线可以对到 2% 以内**：我们与队友的 GEFS P_ref 差 +0.2%（K）/ +1.7%（P）。
2. **天气换错会严重高估物理**：ERA5 完美气象下 P_ref 是 416 / 413，换成 GEFS 变成 452 / 601；Penmanshiel 沿海对预报误差最敏感（+45.6%）。
3. **模型相对物理的增量**：Kelmarsh 272 vs 452（−40%），Penmanshiel 435 vs 601（−28%）。Kelmarsh 的历史功率信息价值更大；Penmanshiel 物理本身已接近模型。
4. **persistence 是最弱下界**（529 / 673），但 Kelmarsh 的物理基线也只比它好 15%——没有历史校正时，物理曲线并不稳。

## 3. 为什么还没有“我们的 GEFS 模型”

训练需要 2023 全年 GEFS。当前从 dynamical.org 冰chunk 按 init 读取的实际速度约 **0.5 天/分钟**（每天约 9 MB、多次 S3 请求），全年要 10 小时以上，已停止。两条可行路径：

1. 用队友在 FlyGCL 上的 GEFS 缓存（需访问方式）；
2. 让归档端按“单点全时序”导出一次，或分批夜间拉取。

在拿到全年 GEFS 前，任何“我们的模型 vs 272/435”的对比都会混入训练天气差异，不宜下结论。

## 4. 结论

- 口径、物理链路、天气链路都已对齐，这张表可以直接用于说明“同一天气下物理 vs 模型的差距”。
- 我们自己的 GEFS 训练模型尚未产出；下一步优先解决全年 GEFS 的获取，而不是继续调模型。
