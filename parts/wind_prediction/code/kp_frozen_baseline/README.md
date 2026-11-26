# Kelmarsh / Penmanshiel评测源码

2026-11-26新增[物理参考功率和残差模块](physics.md)，对应[新结果](../../results/kp_physics_20261126/README.md)。公共适配器的带符号目标开关默认关闭；原U/M用法保持。下文描述11月25日基线快照，该历史版本可在Git中查询。

本目录保留2026-11-25导出时的本地源码、原评测表和环境清单，供核查本次[阶段结果](../../results/kp_frozen_baseline_20261125/README.md)。**原运行未登记Git提交；本次上传提交用于归档，不能冒充原运行提交。** 上游代码版本、模型版本及输入指纹见结果目录的运行记录。

| 工作 | 入口 |
| --- | --- |
| 下载与必要清洗 | `acquire.py`、`clean_scada.py`、`verify_clean.py` |
| 冻结模型及20台U组评测 | `prepare_benchmark_models.py`、`run_comparison.py`、`run_farm_benchmark.py`、`run_gpu_benchmark.py` |
| GEFS及M组输入、推理 | `acquire_gefs.py`、`prepare_multivariate.py`、`verify_multivariate.py`、`run_multivariate.py` |
| 评分 | `score_comparison.py`、`score_farm_benchmark.py`、`score_multivariate.py` |
| 四张主图 | `export_four_figures.py` |
| 静态数值能否保留的诊断 | `check_static_information.py` |

上述脚本均在`src/`，使用相对目录，不含数据和权重。`run_multivariate_suite.py`是会启动完整推理的入口，查阅结果无需执行。

## 复现前需要准备

原始数据、清洗Parquet、完整预测和权重尚无共享下载地址。它们位于产出者本地工作目录`research/cold_start_power/baseline/`；接手时需获取这些文件，或按公开来源重新下载。仓库内的CSV只有场均指标，不能独自重建预测折线。

脚本以本目录为根，预期存在`data/raw/`、`data/clean/`、`data/weather/gefs/`、`models/`、`third_party/`、`outputs/`。U/M完整结果子目录分别为`all_turbines_seasonal_v1`、`multivariate_seasonal_v1`；它们包含逐模型Parquet、输入、清单和核验记录。应保持目录结构。

`requirements.lock.txt`记录原CPU环境；GPU实际使用PyTorch 2.14.1+cu130覆盖层，天气下载另需icechunk、xarray等，版本见运行记录。字体沿用原Windows微软雅黑路径，其他系统需换成本机中文字体。此快照尚未在干净新环境中完整重跑。

拿到完整外部产物后，在本目录使用相应Python环境执行：

```text
python src/export_four_figures.py
```

输出到`outputs/four_figures_20261125/`。原始推理命令、数据和模型版本见[运行记录](../../results/kp_frozen_baseline_20261125/records/run_record.json)；新建环境应核对这些版本，不直接使用模型仓库的最新权重。
