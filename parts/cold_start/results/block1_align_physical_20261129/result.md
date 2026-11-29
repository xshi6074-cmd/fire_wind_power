# 20261129_align_physical 结果记录

- 问题／假设：同一厂家曲线 + 密度修正的物理基线，在队友的窗口与评分口径下，能否与他们的参考功率对齐；ERA5 完美气象与 GEFS 预报的差距有多大。
- 产生结果的代码提交：`c2d34fb`（冷启动：路线 A 队友口径物理基线与对齐结果）。
- 入口、命令与配置：`python scripts/align_teammate_physical.py`；配置为队友 `kp_basefit/config.json`（4 冻结日、24 逐时起报/日、24 h×144 点）与 `configs/manufacturer_curves.json`。
- 数据版本／指纹、预处理、筛选及划分：Kelmarsh v4 / Penmanshiel v3（Zenodo）；2023 年 4 个冻结日（02-08/05-08/08-08/11-08）；ERA5 派生逐时（Open-Meteo），100 m→80 m 固定切变 1/7，2 m→80 m 温度/气压梯度。
- 依赖、设备、必要环境及随机种子：Python 3.12，windpowerlib 0.2.2，无随机性。
- 指标定义、单位、样本范围与聚合：功率 RMSE/MAE（kW），先逐机、再场内等权；lead 分段 (0,1]/(1,6]/(6,12]/(12,24]；own_mask。
- 直接对照与实际变化：与队友 `kp_physics_20261126` 的 `reference_RMSE/MAE` 对照；实现层面 `reference_power` 与队友数值最大差 0.0 kW。
- 主要结果：Kelmarsh 416.1 kW（MAE 310.3），Penmanshiel 412.9 kW（318.8）；队友 GEFS 参考为 451.5 / 591.2 kW。
- 主图、汇总表与绘图入口：`figures/fig04_align_physical.png`；`comparison.csv`、`metrics_farm.csv`、`metrics_turbine.csv`；绘图 `code/scripts/make_align_figure.py`。
- 外部详细产物位置与获取方式：逐点预测未入库；由脚本重跑生成（`data/features/_align_physical_predictions.parquet`）。
- 实际检查及其范围：参考功率实现与队友逐值一致（最大差 0.0）；`score.py` 输出与直接逐机计算一致（416.07 / 412.94）。
- 状态（有效／待复核／被替代）、原因与去向：有效（口径校验通过）。天气为 ERA5 完美气象，不能当作预报精度；下一步换 GEFS，见 `block1_gefs_align_20261129`。
