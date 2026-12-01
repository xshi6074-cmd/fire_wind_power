# 冷启动 code

冷启动方向的代码入口。当前包含两块：**Block 1 数据/物理/特征管线**，以及**与 `wind_prediction` 对齐的实验脚本**。

## 入口

| 内容 | 命令 |
|---|---|
| 原始数据下载/登记 | `python -m src.block1.download zenodo`、`era5`、`openmeteo`、`ingest`、`status` |
| 三层清洗 → P_clean | `python -m src.block1.cleaning --site all --years 2016-2024` |
| 功率曲线 / 尾流表 / P_phy | `python -m src.block1.physical wake-table --site all`；`p-phy --site all --years 2016-2024` |
| 场站特征表 | `python -m src.block1.features --site all --years 2016-2024` |
| 合成源域 | `python -m src.block1.synthetic --farms 12 --hours 17520 --seed 7` |
| 暖启动基线 | `python scripts/baseline_lgbm.py` |
| 30 天冷启动对照 | `python scripts/coldstart_experiment.py` |
| 对齐 forecast v0（ERA5） | `python scripts/aligned_forecast_baseline.py` |
| 队友口径物理基线（ERA5） | `python scripts/align_teammate_physical.py` |
| GEFS 天气链物理基线 | `python scripts/gefs_p_ref.py` |
| 冷启动切分清单 | `python splits.py --config coldstart_v1.yaml --root <数据根目录>` |

绘图：`scripts/make_*_figure.py`，输出到 `docs/block1` 引用的 `results/<run>/figures/`。

## 环境

- Python 3.12，依赖见 `requirements.txt`；关键版本：LightGBM 4.7、pandas 3.1、xarray 2026.9、windpowerlib 0.2.2、icechunk 2.4、zarr 3.4。
- 外部路径通过参数/配置传入；数据、权重、逐点预测不入库。
- GEFS 读取 dynamical.org 的 `noaa-gefs-forecast-35-day` 冰chunk 归档，缓存到仓库外 `data/raw/gefs_*`。

## 需要的数据

```
data/raw/kelmarsh|penmanshiel/...                      # Zenodo v4/v3 原始
data/raw/era5/openmeteo_<site>_2016_2024.parquet       # ERA5 派生逐时
data/cleaned/<site>/<site>_10min_<year>.parquet
data/physical/<site>/...                               # 曲线、尾流表、P_phy
```

## 状态

- 数据/清洗/物理/特征/合成：已实现并全量运行（report 见 `../docs/block1/`）。
- 暖启动、冷启动、对齐 forecast v0、队友口径物理基线、GEFS 天气链：已运行，结果见 `../results/`。
- B0–B8 冷启动模型：尚未实现；下一步在同一 GEFS 天气下训练并和 `wind_prediction` 同表。
