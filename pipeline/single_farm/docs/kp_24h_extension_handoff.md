# 24h 扩展与两路消融：运行交接（2026-12-01 最终版，原位替换旧稿）

读者只有本仓库。默认清洗口径：**teammate**（仓库 parts/cold_start 硬
规则，l1_gap 因果化适配注明、L3 仅诊断）+ **original** 无新增清洗对照
（原始列基础有效性）；每个物理功率格在同数据同清洗内配 physical
on/off。协议沿用 Protocol/ 与 parts/wind_prediction 既有约定。

## 0. 环境

```bash
cd <repo>/pipeline/single_farm/code
python -m venv .venv && source .venv/bin/activate   # Python 3.11
pip install -r requirements-24h.txt                  # 实际验证版本
cp configs/extension.env my.env                      # 改数据/权重/输出路径
source my.env                                        # 导出全部 KP_* 变量
export PYTHONPATH=$PWD
```

## 1. 数据与权重（自备，不分发）

- SCADA→`$KP_DATA_ROOT/scada_keepfirst/<Turbine>.parquet`、GEFS→
  `$KP_DATA_ROOT/gefs/`：转换器一条命令（显式列映射、00Z 单起报约束、
  保留原始列与 row_source、已清洗输入拒绝）:
  ```bash
  python scripts_24h/prepare_data.py --scada-in <每机parquet目录> \
      --gefs-in <gefs.parquet>            # 产出+prepare_report.json
  ```
  Greenbyte zip→每机 parquet 用仓库
  `pipeline/source_transfer/code/src/block1/cleaning.py` 的 `read_zip`(L116)/
  `load_site_year`(L152)(main@eb39457 已核存在）。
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
- 尾流表（物理臂基线，本地 CPU 数分钟）:
  `python scripts_24h/gen_wake_tables.py`（需 py_wake==2.6.20；输出至
  `$KP_WAKE_DIR`,sha 记录 meta.json)。

## 2. 参考与清单

```bash
python scripts_24h/build_report_reference.py   # $KP_RUN_DIR 下共同键+
    # float64 真值/mask+注册 sha256;评分用 KP_LABEL_REF 指向它
python scripts_24h/build_manifests_h144.py     # D7/14/30/90×H6/24/144及DFULL_H144
```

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
首件=D7+D14×chronos2/timesfm3×wake/causal×H144 的 8 训练+8 评测；
通过后 `release_arm_gate.py`（监视器每轮自动调）释放其余臂格。恢复=
重跑同一命令（state_w{1,2}.json 续跑，done 不重跑；监视器单例锁）。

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

数据覆盖（暖机 72h+报告期）、TFM3 离线来源、GPU 规则（我方"最多 2
真实空卡"是资源约束非协议）、October 结构需温度/气压列（缺失时
preflight 拒绝对应格）。已核=CPU 行为（缺陷清洗三模式差异、issue 7h
边界、因果/恒等、端到端小样本管线）；未核=GPU 训练/评测（队列门控，
首件先行）——CPU 通过不代表训练已完成。
