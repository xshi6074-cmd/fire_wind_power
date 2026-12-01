新24h重训、冷启动与物理／清洗配对实验见[运行交接](../../docs/kp_24h_extension_handoff.md)。以下为原24h／300步实验的历史入口。

# fm_finetune:基础模型 LoRA 微调与完整验证评测

风速/功率预测三条路线(W_DIRECT / W_NWP_ERROR / P_BASE_RESIDUAL)× 两底座(TimesFM2.5、Chronos2)× 两臂(attn_qkvo、out_proj)的训练、冻结对照与全量验证评测实现。来源:远端训练提交 `b391cf9`、评测提交 `3ef5461`;本目录 11 个 .py 与评测提交逐文件 SHA-256 一致(见 `results/kp_fm_lora_20261127/provenance.json`)。`summarize_full_eval.py` 为本发布新增的汇总/绘图入口。

## 运行环境

- Linux(FlyGCL 5090-2 实测),conda env `flygcl`:python 3.11.15、torch 2.11.0+cu128、transformers 5.24.1、peft 0.22.0、chronos 2.3.2;另需 pandas、pyarrow、numpy、matplotlib(仅汇总脚本)。
- 底座权重为本地 snapshot(HF_HUB_OFFLINE=1),revision 固定在 configs.py:timesfm-2.5 `5a9806b9…`、chronos-2 `29ec3766…`。
- 数据与权重在仓库外:运行目录 `KP_RUN_DIR`(manifest、runs、full_eval),功率 base 契约 `KP_BASE_CONTRACT`。

## 关键环境变量

| 变量 | 含义 |
| --- | --- |
| `KP_RUN_DIR` | 运行根目录(manifest/、val_subsets/、runs/、full_eval/) |
| `KP_DATA_ROOT` | SCADA与GEFS数据根目录（默认 `/data2/zian/kp_data`） |
| `KP_BASE_CONTRACT` | 功率 base(CatBoost)契约目录,仅 P_BASE_RESIDUAL 需要 |
| `HF_HUB_OFFLINE=1` | 离线加载底座 snapshot |
| `KP_GIT_HEAD` | 写入 meta 的代码提交标识 |
| `CUDA_VISIBLE_DEVICES` | 训练/评测用卡 |
| `KP_CANDIDATE_GPUS` `KP_MAX_GPUS` `KP_SHARE_MODE` `KP_SHARE_MEM_FREE_MIB` | gpu_watch 训练调度:候选卡、项目卡数上限、共卡模式与共卡剩余显存门限 |
| `KP_EVAL_GPU` `KP_EVAL_MEM_FREE_MIB` `KP_EVAL_BATCH_SIZE` | eval_dispatch 评测调度:用卡、共卡门限、批大小 |

## 常用命令(在仓库代码目录下)

```bash
PY=/data2/zian/miniconda3/envs/flygcl/bin/python   # 按实际环境
export KP_RUN_DIR=/data2/zian/kp_runs/fm-finetune-20261126-share3
export KP_BASE_CONTRACT=/data2/zian/kp_runs/KP-2026-11-26-basefit-01
# 上述已完成批次供读取/复算；重新训练或推理请另建输出目录并保留所需manifest/权重。
# 数据契约与 manifest
$PY -m fm_finetune.cli verify-contract --contract-root "$KP_BASE_CONTRACT"
$PY -m fm_finetune.cli manifest --blocks all  # 构建三块共同训练/验证交集
$PY -m fm_finetune.cli verify-manifest     # 校验指纹与抽验窗口
# 单配置训练(12 配置 = 3 块 × 2 底座 × 2 臂)
$PY -m fm_finetune.cli train W_NWP_ERROR__chronos2__attn_qkvo
# 训练调度器(flock 单例、共卡门限、队列与 state.json)
$PY -m fm_finetune.gpu_watch
# 冻结预测与评分(小范围/旧入口)
$PY -m fm_finetune.cli predict-frozen W_DIRECT timesfm25 --device cuda
$PY -m fm_finetune.cli evaluate /path/to/points.parquet W_DIRECT
# 全量验证评测:单项导出逐点 parquet + 官方口径评分
$PY -m fm_finetune.cli eval-export W_NWP_ERROR__chronos2__attn_qkvo --device cuda --batch-size 16
# 评测调度器(18 项 = 6 冻结 + 12 adapter,单项串行,STOP 文件可停)
$PY -m fm_finetune.eval_dispatch
# 汇总表与主图(只读外部 score json,不重算指标)
$PY -m fm_finetune.summarize_full_eval \
    --scores-dir <full_eval>/scores --baselines-dir <full_eval>/baselines \
    --out-dir parts/wind_prediction/results/kp_fm_lora_20261127
```

## 从外部产物恢复

1. 准备运行目录:从 `full_eval/retrieval_20261127/points.sha256` 等哈希清单核对逐点 parquet、scores、meta 的完整性;manifest 指纹在各项 meta 的 `manifest_fingerprint`。
2. adapter 权重:`runs/<配置>/best_adapter/`(adapter_model.safetensors + adapter_config.json,md5 见 provenance.json);加载方式 `PeftModel.from_pretrained(base, adapter_dir)`。
3. 评分:统一 `fm_finetune.evaluate.score`(逐机 RMSE/MAE→场内等权、四时效段、功率 nRMSE=RMSE/2050 kW);残差路线经 `full_eval` 的 restore 列加回后评分,残差与恢复误差在同 mask 下等价(实测 ≤1.14e-13)。
4. 逐点数据不在仓库;复算基线或抽查请在有 parquet 的机器上进行。

## 注意

- 训练与评测结果由上述远端提交产生;本仓库快照用于复现与审查,不冒充结果的产生提交。
- gpu_watch / eval_dispatch 均为 flock 单例;重复启动会拒绝或等待,不要并行跑两份调度。
- TimesFM 预测 144 步 = 原生 128 + 16 步自回归;Chronos 原生 144 步;两者点输出含义不同(原生点头 vs P50),见 configs.py 声明。
- 底座snapshot路径在configs.py，调度器Python路径也保留本批FlyGCL配置；迁移机器时先核对并修改路径、记录差异与新版本。训练/推理命令会使用GPU，需先核实项目合计不超过两卡；纯汇总绘图不使用GPU。
