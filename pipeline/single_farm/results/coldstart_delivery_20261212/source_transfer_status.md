# 跨场迁移复算

每个随机种子的降幅 = 100 × (1 − source_init / target_only)。原矩阵 delta_pct 表示误差增幅。场均风速，24 h，目标场适配 30 天。

原表位于 pipeline/source_transfer/results/era5_transfer_20261209/matrix*seed*.json。20 个有向对，共 52 次记录。Hill of Towie 相关方向各 2 次，其余各 3 次。

以 Penmanshiel 为目标时，La Haute Borne 初始化平均降低 RMSE 2.78%，Hill of Towie 初始化平均增加 0.61%。