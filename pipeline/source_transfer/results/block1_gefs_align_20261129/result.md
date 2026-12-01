# 20261129_gefs_align 结果记录

- 问题／假设：把物理参考的天气从 ERA5 换成真实 GEFS 集合预报，能否复现队友的参考功率指标（451.5 / 591.2 kW），从而确认天气链与评分口径都对齐。
- 产生结果的代码提交：`9917af0`（冷启动：GEFS 天气链对齐与物理参考复现）。
- 入口、命令与配置：`python scripts/gefs_p_ref.py`；GEFS 可用性按冻结档 init+6 h（00–05Z 回退前一日 00Z）；`kp_basefit/config.json` 的 4 冻结日与 lead 分段。
- 数据版本／指纹、预处理、筛选及划分：dynamical.org `noaa-gefs-forecast-35-day` v0.2.0 冰chunk（31 成员、80 m 的 u/v/T/P、3 h 步长、0–72 h）；4 个冻结日，每日 24 逐时起报、24 h×144 点；SCADA 同 `block1_align_physical`。
- 依赖、设备、必要环境及随机种子：icechunk 2.4.0、zarr 3.4.2、xarray、windpowerlib 0.2.2；无随机性。
- 指标定义、单位、样本范围与聚合：功率 RMSE/MAE（kW），逐机后场内等权；lead 分段同上；own_mask。
- 直接对照与实际变化：对照队友 `kp_physics_20261126` 的 `reference_RMSE/MAE`（451.5/334.7、591.2/440.6）。
- 主要结果：Kelmarsh 452.3 kW（MAE 335.2，+0.2%）；Penmanshiel 601.3 kW（449.0，+1.7%）。相对 ERA5，GEFS 使 RMSE 升 8.7%（K）/45.6%（P）。
- 主图、汇总表与绘图入口：`figures/fig05_gefs_align.png`；`comparison.csv`、`metrics_farm.csv`、`metrics_turbine.csv`；绘图 `code/scripts/make_gefs_figure.py`。
- 外部详细产物位置与获取方式：GEFS 逐日缓存 `data/raw/gefs_frozen/series_v2.npz`（仓库外，可由 `gefs_p_ref.py` 重拉）；逐点预测未入库。
- 实际检查及其范围：与队友参考 RMSE 差 0.2%/1.7%，在 2% 口径门槛内；确认 6 h 可用性（非 7 h）时 Kelmarsh 才对齐。
- 状态（有效／待复核／被替代）、原因与去向：有效。仅 4 个冻结日、每日 00Z run；全年与模型对比待做。
