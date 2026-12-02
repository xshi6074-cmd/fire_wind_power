# 实验流水线与方法包

输入→物理→风速→功率是单场主线；源场迁移独立。现有方法各有真实运行方式，本次保留各方法脚本和环境，提供统一的定位/启动入口。

| 方法包 | 当前内容 | 原始说明 |
| --- | --- | --- |
| single_farm/code | FM、冷启动D/H、物理清洗配对、十月结构、冻结参考 | [交接](single_farm/handoff.md) |
| source_transfer/code | Block1数据物理、GEFS对齐、源场迁移/目标适配 | [方法说明](source_transfer/code/README.md) |
| 各模块 code | 输入下载、CNC风速、功率base | 根目录五块README |

队友接续单场24h、尾流与清洗配对实验：[运行交接（含数据、权重下载、配置和调度命令）](single_farm/docs/kp_24h_extension_handoff.md)。

## 启动已有入口

在仓库根目录运行；launcher 给子进程设置包搜索路径，方法脚本和退出码保持自己的行为。它不自动授予训练、下载或占卡权限。

```bash
python pipeline/run.py --module kp_basefit.checks
python pipeline/run.py --module unittest -- discover -s wind/code/wind_forecast/tests
python pipeline/run.py --script pipeline/single_farm/code/scripts_24h/reproduce_figures.py -- --data-dir pipeline/single_farm/results/kp_coldstart_grid_20261201 --output-dir /external/figures
```

Block1 的部分旧入口按 code 所在目录定位 data/results；运行前设置所需参数或在隔离部署副本运行，产物必须在仓库外。其旧默认路径本轮未统一改造。完整的可插拔训练器/自动排全网格尚未实现；使用既有调度入口，不另造调度器。

## 每次实验

实验卡→全网格依赖预检→代表性真实首件（读取、训练/推理、保存、重载、评分、收集）→授权预算内运行→同协议评分→汇总/图表→审查和交接。新方法自带脚本也须履行此链条。输入/物理变化后的重训范围写在实验卡；按协议复用已有基线产物。
