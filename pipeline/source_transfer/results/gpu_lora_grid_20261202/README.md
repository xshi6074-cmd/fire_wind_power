# GPU LoRA 网格与 D 网格：在本地数据契约上的复现（2026-12-02）

> 目的：用统一后的 `pipeline/single_farm` 代码和 release 权重，在我们的 SCADA/GEFS 契约上复现
> 12 配置 LoRA 网格与 D=7/14/30/90 冷启动曲线，确认相对提升方向与队友一致。
> 本目录只放汇总表；逐点预测、权重、日志在服务器 `/data/dj/wind-agent/runs/`。

## 1. 数据与口径

| 项目 | 值 |
|---|---|
| 目标场 | Kelmarsh、Penmanshiel |
| 时间 | 2023，UTC，10 min |
| 训练 | 2023-03-01~09-01（manifest 共同键 **7,911** 窗） |
| 验证 | 2023-09-01~11-01（**26,167** 窗，0 失败） |
| 预测 | H=144（24 h），未来 10 min~24 h |
| 模型 | Chronos2 (`amazon/chronos-2`)、TimesFM2.5 (`google/timesfm-2.5-200m`) |
| LoRA | r8 / alpha16 / dropout0，QKVO 或 out_proj，300 optimizer steps，lr 1e-5，有效 batch 32，seed 42 |
| 指标 | 逐机 RMSE/MAE，场内等权；风速 m/s，功率 kW |

**注意**：我们的共同窗集合是 26,167，队友报告的是 24,775；绝对数不可直接对比，只能看相对方向。

## 2. 12 配置结果（冻结 vs LoRA）

| 任务 | 底座 | 冻结 | attn_qkvo | out_proj |
|---|---|---|---|---|
| W_DIRECT | Chronos2 | 2.471 / 3.728 | **2.248 / 3.243** | 2.458 / 3.702 |
| W_DIRECT | TimesFM2.5 | 2.381 / 3.457 | **2.325 / 3.360** | 2.381 / 3.457 |
| W_NWP_ERROR | Chronos2 | 1.910 / 2.700 | **1.758 / 2.411** | 1.902 / 2.686 |
| W_NWP_ERROR | TimesFM2.5 | 1.833 / 2.537 | **1.798 / 2.478** | 1.833 / 2.537 |
| P_BASE_RESIDUAL | Chronos2 | 354.2 / 438.6 | **334.2 / 406.0** | 353.4 / 437.2 |
| P_BASE_RESIDUAL | TimesFM2.5 | 353.7 / 430.6 | **347.1 / 418.6** | 353.6 / 430.6 |

（Kelmarsh / Penmanshiel；W 为 m/s，P 为 kW。详见 `metrics_full_grid.csv`）

相对提升：

- Chronos2 W_NWP QKVO：**−8.0% / −10.7%**；W_DIRECT：**−9.0% / −13.0%**；
- Chronos2 P_BASE QKVO：**−5.6% / −7.4%**；
- TimesFM2.5 的 QKVO 只有 −2%~−3%；两个 `out_proj` 臂基本为 0（TimesFM 的输出头 LoRA 300 步未产生有效更新）。

## 3. D 网格（W_NWP_ERROR，QKVO）

| D | Chronos2 K / P | TimesFM2.5 K / P |
|---|---|---|
| 7 | 1.886 / 2.560 | **1.835 / 2.537** |
| 14 | **1.818 / 2.470** | 1.852 / 2.529 |
| 30 | **1.784 / 2.440** | 1.825 / 2.507 |
| 90 | **1.767 / 2.417** | 1.802 / 2.480 |

**交叉**：D=7 时 TimesFM 更好（长 lead 尤其明显）；D≥14 后 Chronos 反超，D90 领先 2.0%/2.5%。

## 4. D 网格（P_BASE_RESIDUAL，Chronos2 QKVO）

| D | Kelmarsh (kW) | Penmanshiel (kW) |
|---|---|---|
| 7 | 349.2 | 424.4 |
| 14 | 342.8 | 417.6 |
| 30 | 336.9 | 413.6 |
| 90 | **334.0** | **407.1** |

D=30 基本饱和；D7→D30 是主要收益段。TimesFM 在功率 D7 没有风速那样的优势（350.9/422.5 vs Chronos 349.2/424.4）。

## 5. 种子稳定性（W_NWP QKVO，全量 D）

| 底座 | seed 42 | 43 | 44 | 均值±std |
|---|---|---|---|---|
| Chronos2 K | 1.758 | 1.760 | 1.758 | 1.759 ± 0.001 |
| Chronos2 P | 2.411 | 2.412 | 2.409 | 2.411 ± 0.001 |
| TimesFM K | 1.798 | 1.799 | 1.799 | 1.799 ± 0.000 |
| TimesFM P | 2.478 | 2.479 | 2.479 | 2.479 ± 0.000 |

种子方差可忽略，后续 D 网格每格 1 seed 足够。

## 6. 限制与未决

1. **P_BASE 的基座是我们自训的 CatBoost base**（`kp_basefit` 在本数据上重训），`verify-contract` 仍有 1/200 SCADA label mismatch；队友官方 `catboost-base-20261202` 只含 `.cbm`，不含 OOF/power_val 契约表，尚未替换。
2. 我们的 GEFS/SCADA 契约由本地缓存导出，和队友的 24,775 窗不是同一集合；绝对数不互比。
3. TimesFM3 未参与（需要离线权重）；`out_proj` 的零效果是负结果，未做学习率/步数敏感性。
4. 训练/评测脚本与数据在服务器，仓库只保留汇总；复现需按 `pipeline/single_farm` 的 `fm_finetune` 入口准备同契约数据。

## 7. 复现入口

服务器 `/data/dj/wind-agent`：

```bash
cd repo/pipeline/single_farm/code
export PYTHONPATH=$PWD KP_MODELS_ROOT=/data/dj/wind-agent/models \
       KP_DATA_ROOT=/data/dj/wind-agent/data/kp KP_RUN_DIR=<run>
python -m fm_finetune.cli train <config> --device cuda:0 --micro-batch 8
python -m fm_finetune.cli eval-export <config> --device cuda:0
```

12 配置：`<block>__<base>__<arm>`；D 网格通过只保留训练 manifest 中最后 D 天的 origin 实现。
