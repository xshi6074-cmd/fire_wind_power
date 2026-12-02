# 24h 扩展与两路消融：运行交接

按新仓库结构更新于 2026-12-03。单场方法包位于 `pipeline/single_farm/`；
清洗与机型配置来源位于 `pipeline/source_transfer/`，功率 base 位于
`power/code/kp_basefit/`。从[流水线入口](../../README.md)或
[单场交接](../handoff.md)进入本说明。

默认清洗口径：**teammate**（`pipeline/source_transfer` 硬规则，
l1_gap 因果化适配注明、L3 仅诊断）+ **original** 无新增清洗对照
（原始列基础有效性）；每个物理功率格在同数据同清洗内配 physical
on/off。本方法沿用原实验的 GEFS +7h、标签/mask 与划分；全队候选
口径见 [Protocol](../../../Protocol/README.md)，目录迁移不改变原结果协议。

## 0. 环境

```bash
cd <repo>
export KP_COLDSTART_REPO="$PWD"                   # 仓库根，定位清洗/机型配置
export KP_CODE_DIR="$PWD/pipeline/single_farm/code"
cd "$KP_CODE_DIR"
python -m venv .venv && source .venv/bin/activate   # Python 3.11
pip install -r requirements-24h.txt                  # 实际验证版本
cp configs/extension.env my.env                      # 先编辑为本机数据/权重/输出绝对路径
source my.env                                        # 导出全部 KP_* 变量
export PYTHONPATH="$KP_CODE_DIR:$KP_COLDSTART_REPO/power/code${PYTHONPATH:+:$PYTHONPATH}"
```

`extension.env` 中的 `/data2/zian/...` 是我方服务器示例，换机器需要修改。
以下命令均在 `$KP_CODE_DIR` 下运行。也可从仓库根通过 `pipeline/run.py`
启动同一脚本，详见[流水线说明](../../README.md)；两种入口共用环境变量。

## 1. 数据、底座与已训练权重

- SCADA→`$KP_DATA_ROOT/scada_keepfirst/<Turbine>.parquet`、GEFS→
  `$KP_DATA_ROOT/gefs/`：转换器一条命令（显式列映射、00Z 单起报约束、
  保留原始列与 row_source、已清洗输入拒绝）:
  ```bash
  python scripts_24h/prepare_data.py --scada-in <每机parquet目录> \
      --gefs-in <gefs.parquet>            # 产出+prepare_report.json
  ```
  Greenbyte zip→每机 parquet 用仓库
  [cleaning.py](../../source_transfer/code/src/block1/cleaning.py) 的
  `read_zip` / `load_site_year`。
- 权重：TimesFM2.5 = HF `google/timesfm-2.5-200m-transformers`@
  `5a9806b9b291fad9233b5249d88263f1846304d3`;Chronos2 = HF
  `amazon/chronos-2`@`29ec3766d36d6f73f0696f85560a422f50e8498c`
  （放 `$KP_MODELS_ROOT/hub/models--<org>--<name>/snapshots/<rev>/`)。
  **TimesFM3 无确认公开 revision**:需离线提供源码目录+checkpoint,
  `model.safetensors` sha256 =
  `a7592b0a8432baee54483254e5647856911ce69e09d09a9bb65904b2d98f17da`,
  `config.json` sha256 =
  `ff17bbc07b792c5a904cca265b8468579d736a4fe84981da25eb871b0a125bc6`;
  路径由 `KP_TF3_SRC`/`KP_TF3_CKPT` 指定，缺失时 preflight 阻断 TFM3 格。
- 已训练适配器：[62份 LoRA 清单与加载说明](../results/kp_lora_adapters_20261201/README.md)
  · [Release 下载](https://github.com/xshi6074-cmd/fire_wind_power/releases/tag/lora-adapters-20261201)。
  底座需另备，按每份适配器的任务、D、时长和预算选择；旧权重不替代
  队友自己数据上的训练。尚未完成实验的权重未纳入本次 Release。
- 旧功率残差 LoRA 配套的 [CatBoost base](../../../power/results/kp_catboost_base_20261202/README.md)
  · [Release 下载](https://github.com/xshi6074-cmd/fire_wind_power/releases/tag/catboost-base-20261202)。
  包含最终模型和3个 OOF 模型；原 OOF/power_val 契约预测表未打包，
  需按原数据重建或另取，不能把模型目录直接作为 `KP_BASE_CONTRACT`。
- 尾流表（物理臂基线，本地 CPU 数分钟）:
  `python scripts_24h/gen_wake_tables.py`（需 py_wake==2.6.20；输出至
  `$KP_WAKE_DIR`,sha 记录 meta.json)。

## 2. 参考与清单

```bash
python scripts_24h/build_report_reference.py   # $KP_RUN_DIR 下共同键+
    # float64 真值/mask+注册 sha256;评分用 KP_LABEL_REF 指向它
python scripts_24h/build_manifests_h144.py     # D7/14/30/90×H6/24/144及DFULL_H144
python scripts_24h/prep_october_h144.py        # 十月结构D7/14/30/90的24h张量与统计
```

新数据需先准备本机的共同起报清单与数据覆盖；`KP_RUN_DIR` 指向本机
对应运行目录，不能沿用我方路径来代替队友的数据。

## 3. 队列（配对：physical on/off × teammate/original）

```bash
python scripts_24h/build_queue_24h.py          # 主线(no-physics 对照)
python scripts_24h/finalize_queue_24h.py       # 整场功率+October 对照
python scripts_24h/build_paired_grid.py --run-root $KP_COLD_RUN_ROOT \
    --cleaning teammate --append               # 尾流臂+其对照(含功率派生)
python scripts_24h/build_paired_grid.py --run-root $KP_COLD_RUN_ROOT \
    --cleaning original --append               # original 口径配对
python scripts_24h/preflight.py --smoke-window # CPU 预检(路径/导入/
    # 清单/队列 schema/dry-run/真实小窗;失败给可读原因)
```

## 4. 运行与恢复（GPU)

```bash
# 单卡直接跑一个分片(有专属卡时):
KP_COLD_GPU=0 KP_COLD_QUEUE=queue_w1.json KP_COLD_STATE=state_w1.json \
    KP_COLD_LOCK=dispatch_w1.lock python -m coldstart.dispatch
# 第二个worker使用queue_w2.json/state_w2.json/dispatch_w2.lock和另一张卡。
# KP_COLD_DRYRUN=1只预演，不启动训练。
# 或按我方规则等空闲卡(最多 2 张真实空卡、不共卡、可调整):
nohup python scripts_24h/monitor_24h.py > monitor.log 2>&1 &
```
首件按 `(wind_arm, cleaning)` 分组检查：每个受门控的组先完成
D7/D14 × Chronos2/TimesFM3 × 训练/评测，共8个步骤，H=144。
通过后 `release_arm_gate.py`（监视器每轮自动调）只释放该组其余格。恢复=
重跑同一命令（state_w{1,2}.json 续跑，done 不重跑；监视器单例锁）。

`finalize_queue_24h.py` 中十月结构 FULL 的复用记录对应我方原数据；
队友换数据时不能直接把该记录当成自己的完成结果。

## 5. 评分（风速 RMSE m/s、整场功率 RMSE kW)

```bash
# 单格评分在 eval 各自目录 score_val.json(dispatcher 门控自动核)
python scripts_24h/score_paired.py --run-root $KP_COLD_RUN_ROOT \
    --model chronos2 --D 7 --H 144 --physics wake --cleaning teammate
# 共同键、参考 sha256 断言、两臂风速 delta + 整场功率 kW delta
python scripts_24h/verify_cleaning_modes.py   # 清洗三模式行为自检
python scripts_24h/arm_check.py               # 臂因果/恒等/边界自检
```

## 服务器侧需自行确认

确认数据覆盖（暖机72h＋报告期）、TFM3离线来源、温度/气压列及服务器
资源。我方“最多2张真实空卡”是本机调度约定，队友可按自己的机器分配
资源；直接用两个 worker 时需分别指定可用卡。

原交付已做CPU数据行为和代表性重载检查，具体范围见各结果/权重记录；
新机器仍需先过路径与数据预检，再验收实际设备首件。本文是运行说明，
实时进度以本机 `monitor_status.json`、`state_w1.json`、`state_w2.json`
及对应产物为准。
