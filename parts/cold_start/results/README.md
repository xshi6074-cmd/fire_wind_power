# 冷启动 results

**2026-11-30：GEFS v1/v2/v3 已修时间口径，旧分数待重算。修复版只有合成验证，尚无新模型成绩。** 见[修复说明](../docs/block1/gefs_timefix.md)。

当前主结果入口。每个目录是一轮可复现的运行，指标口径与代码提交见各自的 `result.md`。

| 运行 | 内容 | 状态 | 记录 |
|---|---|---|---|
| `block1_gefs_model_144_20261129/` | GEFS v1 | 待重算：天气错位、标签交叠 | [result.md](block1_gefs_model_144_20261129/result.md) |
| `block1_gefs_model_144_v2_20261130/` | GEFS v2 | 待重算：同上 | [result.md](block1_gefs_model_144_v2_20261130/result.md) |
| `block1_gefs_model_144_v3_20261130/` | GEFS v3 | 待重算：标签交叠、归因未隔离 | [result.md](block1_gefs_model_144_v3_20261130/result.md) |
| `block1_coldstart_v2_20261130/` | 30天物理标定 + W0–W3 | 产出方已运行；ERA5口径，真实24h预报待核查 | [result.md](block1_coldstart_v2_20261130/result.md) |
| `block1_20261129/` | Block 1 管线 + 暖启动/冷启动/对齐 forecast v0 | 待复核（P_phy 使用测试期；影响程度未量化） | [result.md](block1_20261129/result.md) |
| `block1_align_physical_20261129/` | 队友口径：厂家曲线 + ERA5 物理基线（4 冻结日） | 有效（口径校验通过） | [result.md](block1_align_physical_20261129/result.md) |
| `block1_gefs_align_20261129/` | 队友口径：厂家曲线 + GEFS 物理基线（4 冻结日） | 有效（与队友差 <2%） | [result.md](block1_gefs_align_20261129/result.md) |

说明：

- 目录里只放主图、汇总指标和运行记录；原始数据、逐点预测、模型权重在仓库外。
- `metrics_turbine.csv` 是逐机汇总（每机 × lead 分段），不是逐点预测。
- 图由 `../code/scripts/make_*_figure.py` 生成。
