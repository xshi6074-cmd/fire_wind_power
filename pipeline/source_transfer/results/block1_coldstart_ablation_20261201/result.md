# 20261201_coldstart_ablation 结果记录

- 问题／假设：冷启动结果对随机种子有多敏感；把 P_phy 作为模型特征是否有正贡献。
- 产生结果的代码提交：随本结果记录一同提交（`scripts/coldstart_gefs.py` 的 `--seed/--no-phy`、`scripts/summarize_coldstart_grid.py`、`scripts/check_ablation_pair.py`）。
- 入口、命令与配置：
  - `python scripts/coldstart_gefs.py --seed 0|1|2`
  - `python scripts/coldstart_gefs.py --seed 0|1|2 --no-phy`
  - `python scripts/summarize_coldstart_grid.py`
- 数据版本／指纹、预处理、筛选及划分：GEFS 2023（31 成员、init+7 h）；W0–W3 来自 `splits_v1.json`；冷曲线 `data/physical_coldstart/<window>`。
- 依赖、设备、必要环境及随机种子：Python 3.12、LightGBM 4.7；种子 0/1/2。
- 指标定义、单位、样本范围与聚合：场站级 RMSE/MAE/Bias（kW）；先按窗口，再对 3 seeds × 4 windows 求均值±std。
- 直接对照与实际变化：C2 3,534±520 → 3,385±456（−4.2%）；D 3,709±602 → 3,568±544（−3.8%）；B 6,096 → 5,665（−7.1%）；C 基本不变。
- 主要结果：见 `summary_grid.csv`、`paired_ablation.csv`、`metrics_seed*.csv`。
- 主图、汇总表与绘图入口：`figures/fig13_coldstart_ablation.png`；`code/scripts/summarize_coldstart_grid.py`。
- 外部详细产物位置与获取方式：GEFS 缓存与冷曲线在仓库外；逐窗口指标已入库。
- 实际检查及其范围：3 seeds × 2 消融 × 4 窗口 = 24 次运行；逐窗口配对比较；确认 A 线不受消融影响。
- 状态（有效／待复核／被替代）、原因与去向：有效（消融结论），但 std 较大、P_phy 未接尾流；下一步残差版与补风向。
