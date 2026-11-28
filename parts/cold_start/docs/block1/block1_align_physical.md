# Block 1 · 路线 A：用队友口径跑厂家曲线物理基线

> 脚本：[scripts/align_teammate_physical.py](../../code/scripts/align_teammate_physical.py)
> 评分：直接调用队友的 `kp_basefit/score.py`（逐机 → 场内等权、lead 分段、common mask）
> 窗口：队友冻结评测的 4 天（2023-02-08 / 05-08 / 08-08 / 11-08），每天 24 个逐时起报，24 h×144 点

## 1. 做了什么

1. 用队友的 `manufacturer_curves.json`（MM82/MM92 厂家曲线）；
2. 按他们的 `physical_reference.reference_power` 复现物理链路：80 m → 轮毂用固定切变 1/7，温度线性梯度、理想气体密度、windpowerlib 密度修正、切出/切入；
3. 天气换成我们的 ERA5：100 m 风按 1/7 切变降到 80 m，2 m 温度/地面气压按梯度抬到 80 m；
4. 生成逐机预测长表，直接调用他们的 `score.py` 输出指标。

**实现校验**：在相同输入数组上，我们的 `reference_power` 与他们的 `physical_reference.reference_power` 最大绝对差 **0.0 kW**——链路完全一致，差异只来自天气。

## 2. 结果（逐机 RMSE，场内等权，4 个冻结日）

| 场站 | 我们的 P_ref（ERA5） | 队友 P_ref（GEFS） | 队友最佳模型 | ERA5 vs GEFS |
|---|---|---|---|---|
| Kelmarsh | **416.1 kW**（MAE 310.3） | 451.5 kW（MAE 334.7） | 272.0 kW | −7.8% |
| Penmanshiel | **412.9 kW**（MAE 318.8） | 591.2 kW（MAE 440.6） | 434.8 kW | −30.2% |

![Route A](../../results/block1_align_physical_20261129/figures/fig04_align_physical.png)

## 3. 解读

1. **口径通了**：同一份 score.py、同一窗口、同一厂家曲线，我们能复现他们的参考功率链路（数值差 0）。
2. **差异几乎全来自天气**：ERA5 是“完美气象”，比 GEFS 预报低 7.8%（K）和 30.2%（P）。Penmanshiel 靠海岸，GEFS 的 80 m 风误差明显更大，物理参考被拖到 591 kW。
3. **物理 vs 模型的相对关系因场而异**：
   - Kelmarsh：模型 272 kW 远好于物理 416 kW（−35%），说明历史功率/残差信息价值很大；
   - Penmanshiel：完美气象下的物理 413 kW 反而好于他们的模型 435 kW；但一旦换成 GEFS，物理退化到 591 kW，模型的价值就体现出来。
4. 这也解释了为什么不能拿我们之前的 491.7 kW（nowcast、SCADA 拟合曲线）去和他们的 332 比：曲线、天气、粒度、聚合全都不同。

## 4. 局限

- 只有 4 个冻结日，不能代表全年；季节/天气型覆盖有限。
- 天气是 ERA5 完美气象，不是 GEFS；所以“我们物理更好”只在完美气象前提下成立。
- 我们的 P_ref 用 Zenodo 静态表的逐台轮毂高（Kelmarsh 两台 68.5 m），队友的静态字段是否完全一致未逐台核对。
- 评分用 `own_mask`；他们的主表可能用 `common_mask`，分母略有差异。

## 5. 下一步

1. 用队友的 `acquire_gefs.py` 拉 2023 的 4 个冻结日 GEFS（31 成员、80 m），把我们的 P_ref 天气换掉，目标复现 451.5 / 591.2 kW；复现成功即证明天气链路也对齐。
2. 同一 GEFS 天气下，跑我们的 LGBM/残差模型，和他们的 272/435 同表。
3. 扩到全年 2023（或至少 Sep–Oct），再谈稳定性。
