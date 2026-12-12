# GEFS 天气特征与未来风速相关性（展示图）

数据：`pipeline/single_farm/results/coldstart_delivery_20261212/input_correlations.csv`（2023 Sep–Oct，K/P，H=1/4/24h）。

- 左图：7 个天气特征 × 2 场站 × 3 个预测时长的 Pearson r。
- 右图：H=24h 的 K/P 对比。

关键读数：

- 中心点风速：K 0.81 / P 0.78（24h）；
- 9×9 区域平均：0.80 / 0.79；
- 集合标准差、P90−P10、未来 3h 变化：0.10–0.38；
- 顺风/横风梯度在 P 上为负（−0.20 ~ −0.27）。

注意：这是**特征与未来风速的相关性**，不是模型增益；不能直接当作“加了就涨点”。

文件：`fig_weather_corr.png`、`fig_weather_corr.svg`、`weather_corr_matrix.csv`。
