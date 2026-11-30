# GEFS 144 点实验：时间对齐修复

**状态：代码修复和合成回归测试完成；未重训，尚无新的 MAE/RMSE。**
范围为 `gefs_model_144.py`、`gefs_model_144_v2.py`、`gefs_model_144_v3.py`；不改队友正在运行的 `coldstart_v2.py`，也不把它的 ERA5 同刻回归当作 24h GEFS 预测。

## 修改

| 问题 | 修复 |
|---|---|
| v1/v2 的 70min 功率配到 20min 天气 | 按 `lead-1` 取天气；v3 也显式使用相同索引 |
| 标签跨训练/早停/报告/测试边界 | 整个 24h 窗口必须落在分区，最后标签严格早于右边界；稀疏训练步同样按完整 24h 检查 |
| SCADA 可用时刻没有落实 | 训练与推理统一为 `记录时间+延迟<=起报`；默认 +10min，仍是未由发布方确认的假设 |
| 不同变体、val/test 可能覆盖旧文件 | 新目录带 `timefix1`、天气/SCADA 延迟及变体；val/test 分开；已有文件拒绝覆盖 |
| 无效输入被删掉，无法看见失败 | 保留每次起报的 144 行；真值有效性与预测成功分开记录 |
| 旧成绩被用于证明单一训练策略 | 保留旧结果并标待重算；撤回单因素归因；11–12 月登记为已使用的评估期 |

## 本组共同口径

- UTC，逐机功率 kW；逐时起报，未来 10min 至 24h，共 144 点。v1/v2 训练逐时采样部分 lead，v3 训练每 6h 采样全部 lead，其他修复规则相同。
- 训练 `[2023-01-01,08-15)`，早停 `[08-15,09-01)`，报告 `[09-01,11-01)`，已使用评估 `[11-01,2024-01-01)`。全部要求 `origin+24h < end`，允许输入历史早于分区。
- 天气使用起报时可用的同一批 GEFS 00Z 预报；默认初始化 +7h 可用，仍待核实归档实际发布延迟。旧冻结实验采用 +6h，不能直接视为同输入。
- 默认过去 1h/6h 的功率和风速均值只读起报前已可用记录。标签仍按清洗表的原始时间戳；区间起止语义仍待发布方证实。
- 真值缺失保留标记，不插值评分。复用 `kp_basefit/score.py`：逐机 MAE/RMSE、按额定功率归一化 nRMSE，再场内等权，两个风场分别报告。
- 各方法比较前核对共同键、真值、额定功率及有效标签；拒绝悄悄取交集。`common_mask` 成绩须同时报告失败数。实际天气和历史输入是否相同，还需核对输入产物。

## 验证与执行

仓库根目录运行合成测试（需要 numpy、pandas、pyarrow，无需 LightGBM、原始数据或网络）：

```bash
python -m unittest discover -s parts/cold_start/code/tests -v
```

已运行 16 项测试，覆盖三个实际样本构造入口、GEFS 7h 发布边界、历史可用性、全部分区边界、重复键/错标签/残缺时域，以及三个 main 的五种调用模式。main 冒烟使用假估计器和人工数据；不是实际模型训练或精度验证。环境 Python 3.12.14、numpy 2.3.5、pandas 3.0.1、pyarrow 26.0.1。

完整重跑需原维护环境的清洗数据、GEFS 缓存及训练依赖。进入 `parts/cold_start/code/`，先对照修正版 v1 与 v3：

```bash
python scripts/gefs_model_144.py --period val --gefs-delay-hours 7 --scada-delay-minutes 10
python scripts/gefs_model_144_v3.py --period val --gefs-delay-hours 7 --scada-delay-minutes 10
```

默认是 val，不自动重评 11–12 月。模型结构、种子和优化参数沿用原版；v1/v3 仍同时改变起报与 lead 采样，因此比较的是两种训练采样方案，不是单独一个因素。

逐点输出为 `data/features/_<版本>_timefix1_g7_s10_val_predictions.parquet`；指标与 `run_contract.json` 在 `results/block1/<版本>_timefix1_g7_s10/val/`。运行记录包含时间规则、源码 SHA256、训练行数和预测失败数；原数据版本/哈希仍须随正式重跑记录补全。

对齐后评分（两份文件必须来自明确约定的同一批样本）：

```bash
python scripts/compare_gefs_predictions.py <v1逐点.parquet> <v3逐点.parquet> --period val --out <仓库外新目录>
```

这轮没有修 `splits.py` 的冷启动清单边界/覆盖率，也没有验收 `coldstart_v2.py` 的真实预报可用性。应分别处理，不能据本次测试声称整个项目无泄漏。
