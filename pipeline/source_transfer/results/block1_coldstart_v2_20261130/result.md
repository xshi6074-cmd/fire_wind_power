# 20261130_coldstart_v2 结果记录

- 问题／假设：去掉 P_phy 的全量标定泄漏后，冷启动各条线在 W0–W3 上表现如何；迁移相对“目标场 30 天从零”还有多少增量。
- 产生结果的代码提交：随本结果记录一同提交（`scripts/build_coldstart_physical.py`、`scripts/coldstart_v2.py`、`scripts/make_coldstart_v2_figure.py`）。
- 入口、命令与配置：
  - `python scripts/build_coldstart_physical.py --window all`
  - `python scripts/coldstart_v2.py`
- 数据版本／指纹、预处理、筛选及划分：Kelmarsh v4 / Penmanshiel v3；窗口来自 `configs/coldstart_v1.yaml`（W0–W3，30 天可见 = 25 天 adapt + 5 天 calib）；测试段见报告表。
- 依赖、设备、必要环境及随机种子：Python 3.12、LightGBM 4.7；随机种子 0。
- 指标定义、单位、样本范围与聚合：场站级 RMSE/MAE/Bias（kW），每窗口独立测试，W0–W3 均值±std。
- 直接对照与实际变化：A 4062±122；B 5478±750；C 3156±465；C2 3131±318；D 3286±340。
- 主要结果：见 `metrics.csv`、`summary.csv`。
- 主图、汇总表与绘图入口：`figures/fig11_coldstart_v2.png`；`code/scripts/make_coldstart_v2_figure.py`。
- 外部详细产物位置与获取方式：冷 P_phy 在 `data/physical_coldstart/<window>/penmanshiel/`（仓库外，可重建）；源场特征在 `data/features_frozen/kelmarsh/`（仓库外）。
- 实际检查及其范围：确认 P_phy 的曲线/标定/因子只用可见 30 天；测试段不参与任何拟合；W0–W3 全部运行。
- 状态（有效／待复核／被替代）、原因与去向：有效（去泄漏版），替代旧 `block1_coldstart.md` 的 1,246 kW。天气仍为 ERA5 代理，GEFS 版与多种子待做。
