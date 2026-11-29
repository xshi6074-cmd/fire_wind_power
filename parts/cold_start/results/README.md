# 冷启动 results

当前主结果入口。每个目录是一轮可复现的运行，指标口径与代码提交见各自的 `result.md`。

| 运行 | 内容 | 状态 | 记录 |
|---|---|---|---|
| `block1_20261129/` | Block 1 管线 + 暖启动/冷启动/对齐 forecast v0 | 待复核（P_phy 有轻度泄漏） | [result.md](block1_20261129/result.md) |
| `block1_align_physical_20261129/` | 队友口径：厂家曲线 + ERA5 物理基线（4 冻结日） | 有效（口径校验通过） | [result.md](block1_align_physical_20261129/result.md) |
| `block1_gefs_align_20261129/` | 队友口径：厂家曲线 + GEFS 物理基线（4 冻结日） | 有效（与队友差 <2%） | [result.md](block1_gefs_align_20261129/result.md) |

说明：

- 目录里只放主图、汇总指标和运行记录；原始数据、逐点预测、模型权重在仓库外。
- `metrics_turbine.csv` 是逐机汇总（每机 × lead 分段），不是逐点预测。
- 图由 `../code/scripts/make_*_figure.py` 生成。
