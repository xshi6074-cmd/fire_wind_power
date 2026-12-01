# 20261129_compare_frozen 结果记录

- 问题／假设：在同一窗口、同一评分口径、同一天气（GEFS）下，物理参考、persistence 与队友模型的差距有多大；我们的物理链路是否与队友一致。
- 产生结果的代码提交：`acc545f`（口径与入口补齐）；物理实现来自 `9917af0`，对比表由本记录对应的提交新增。
- 入口、命令与配置：P_ref 由 `scripts/gefs_p_ref.py`、`scripts/align_teammate_physical.py` 生成；persistence 由 `scripts/make_frozen_compare_figure.py` 同窗口计算；评分 `kp_basefit/score.py`。
- 数据版本／指纹、预处理、筛选及划分：Kelmarsh v4 / Penmanshiel v3；GEFS `noaa-gefs-forecast-35-day` v0.2.0（31 成员）；2023 年 4 个冻结日，24 逐时起报/日，24 h×144 点。
- 依赖、设备、必要环境及随机种子：Python 3.12、windpowerlib 0.2.2、icechunk 2.4；无随机性。
- 指标定义、单位、样本范围与聚合：逐机 RMSE（kW），场内等权；4 个冻结日全部 144 点。
- 直接对照与实际变化：persistence 529.2/672.9；我们的 P_ref（ERA5）416.1/412.9；我们的 P_ref（GEFS）452.3/601.3；队友 P_ref（GEFS）451.5/591.2；队友最佳模型 272.0/434.8。
- 主要结果：见 `comparison.csv` 与图 6。
- 主图、汇总表与绘图入口：`figures/fig06_frozen_compare.png`；`comparison.csv`；`code/scripts/make_frozen_compare_figure.py`。
- 外部详细产物位置与获取方式：各方法的逐点预测未入库，分别由 `gefs_p_ref.py`、`align_teammate_physical.py` 重跑生成。
- 实际检查及其范围：同一天气下我们的 P_ref 与队友差 +0.2%/+1.7%，口径与天气链均已核对；persistence 用同窗口同 mask 重算。
- 状态（有效／待复核／被替代）、原因与去向：有效（对比表）；“我们的 GEFS 模型”尚缺，原因是全年 GEFS 归档拉取过慢，见报告第 3 节。
