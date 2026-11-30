# 20261130_gefs_model_144_v2 结果记录

> **历史结果，待修复后重算。** 沿用了 v1 的训练天气索引错位；边界标签交叠。原数字和图保留，不是修复版成绩。
> 修复内容、共同口径及验证范围见 [时间对齐修复说明](../../docs/block1/gefs_timefix.md)。
> 2023 年 11–12 月已被 v1/v3 用于评估，不再称为全项目未查看的封存测试。

- 问题／假设：补上集合离散度特征、改分场站模型、加大容量后，能否缩小与队友 CatBoost base（346.5 / 426.9 kW）的差距。
- 产生结果的代码提交：`796f72749312d024a096eed1b4da915e0c197352`（产出方记录，未独立重放）（`scripts/fetch_gefs_std.py`、`scripts/gefs_model_144_v2.py`）。
- 入口、命令与配置：
  - `python scripts/fetch_gefs_std.py`（366 天集合离散度缓存）
  - `python scripts/gefs_model_144_v2.py --period val`（分场站 + std）
  - `python scripts/gefs_model_144_v2.py --period val --pooled`（池化 + std）
  - `python scripts/gefs_model_144_v2.py --period val --pooled --tune`（调参）
- 数据版本／指纹、预处理、筛选及划分：GEFS 2023 全年 366 个 init；train 01-01→08-15、stop 08-15→09-01、report 09-01→11-01；SCADA 同前。
- 依赖、设备、必要环境及随机种子：Python 3.12、LightGBM 4.7、icechunk 2.4、zarr 3.4；随机种子 0。
- 指标定义、单位、样本范围与聚合：逐机 RMSE/MAE（kW），场内等权；144 个 10 min lead。
- 直接对照与实际变化：v1 389.0/487.6；v2 分场站 413.3/499.9；v2 池化 396.9/492.8；v2 池化调参 396.8/489.6。
- 主要结果：见 `comparison.csv`、`metrics_farm_tuned_pooled.csv`、`metrics_turbine_tuned_pooled.csv`。
- 主图、汇总表与绘图入口：无数值图；表格见 `comparison.csv`。
- 外部详细产物位置与获取方式：离散度缓存 `data/raw/gefs_2023_std/`（仓库外）；逐点预测 `data/features/_gefs_model_144_v2_val_predictions.parquet`（仓库外）。
- 原运行方记录的检查（后经代码复核发现上述问题）：三种变体均在 Sep–Oct 报告段评估；std 缓存 366 天完整；早停仍用 08-15→09-01。
- 状态（有效／待复核／被替代）、原因与去向：**待重算**。当前源码已修时间口径，尚未重训；不得将本目录旧分数作为修复后或单因素消融结论。
