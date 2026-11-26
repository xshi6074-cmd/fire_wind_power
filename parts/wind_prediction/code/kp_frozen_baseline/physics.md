# 物理参考功率与残差实验入口

本页对应[两种方案的实际结果](../../results/kp_physics_20261126/README.md)。原U/M基线继续使用本目录已有实现；本轮新增物理参考和残差模块，只给公共适配器增加默认关闭的带符号目标选项。原调用的非负设置不变。

| 工作 | 入口 |
| --- | --- |
| 参考功率计算 | `src/physical_reference.py` |
| 直接组准备、推理、评分 | `prepare_reference_input.py`、`run_reference_suite.py`、`score_reference_input.py` |
| 残差组准备、推理、评分 | `prepare_residual_input.py`、`run_residual_suite.py`、`score_residual_input.py` |
| 全六模型折线 | `export_reference_forecast_panels.py`、`export_residual_forecasts.py` |
| Excel构建与独立核对 | `report/build_reference_report.mjs`、`report/verify_reference_report.py` |

上述Python脚本均在`src/`。制造商曲线数字作为模型配置保存在`config/manufacturer_curves.json`，包含原文链接与SHA；它不是SCADA观测数据。运行前复制到本目录外部数据树的`data/physical/manufacturer_curves.json`。新增Python依赖见`requirements.physics.txt`，其余环境和模型版本继承[U/M入口](README.md)及[本轮环境记录](../../results/kp_physics_20261126/records/environment.json)。

## 外部文件

脚本以本目录为根。需要原M的`outputs/multivariate_seasonal_v1/`完整输入与预测；直接组输出为`physical_reference_seasonal_v1`，残差组输出为`physical_residual_seasonal_v1`，两者都在`outputs/`。还需对应`models/`、`third_party/`与依赖环境；保持原目录结构。字体沿用Windows微软雅黑路径，其他系统需调整。

这些文件仍在产出者本地`research/cold_start_power/baseline/`，没有共享下载地址。仓库的汇总CSV不能重建折线；查阅主结果无需重新执行推理。

取得完整外部产物后，可在相应环境中执行：

```text
python src/prepare_reference_input.py
python src/run_reference_suite.py
python src/prepare_residual_input.py
python src/run_residual_suite.py
```

这些命令会启动完整计算。仅重画已保存的全部六模型折线可运行：

```text
python src/export_reference_forecast_panels.py
python src/export_residual_forecasts.py
```

Excel工具依赖已配置的`@oai/artifact-tool`，不由本仓库提供。直接组构建命令为`node report/build_reference_report.mjs`，残差组追加`--residual`；Python核对脚本也使用同一选项。

原运行未登记Git提交，当前是归档实现，未在干净新环境完整重跑。预测脚本及适配器的执行时哈希见残差运行记录；本次仅做语法、文件/数值一致性和链接检查，没有借上传重新推理。
