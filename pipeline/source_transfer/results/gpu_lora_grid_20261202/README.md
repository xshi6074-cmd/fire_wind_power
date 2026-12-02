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

1. **P_BASE 已换用官方 CatBoost base**：用 `catboost-base-20261202` 的 4 个 `.cbm` 在我们的 features 上生成 OOF/val 契约（`basefit_official`），见第 8 节；自训 base 的结果保留作对照。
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


## 8. 官方 CatBoost base 复跑（同源 base）

用 release `catboost-base-20261202` 的 `base_oof1/2/3 + base_final`，在本地 features 上生成
`oof/power_oof{1,2,3}.parquet` 与 `pred/power_val.parquet`（`runs/basefit_official/`），
再重建 all-block manifest 并重跑 P_BASE。

### 8.1 全量 D（kW，Kelmarsh / Penmanshiel）

| 底座 | 冻结 | attn_qkvo | out_proj |
|---|---|---|---|
| Chronos2 | 352.4 / 451.0 | **332.1 / 420.5** | 351.6 / 449.7 |
| TimesFM2.5 | 352.2 / 440.1 | **344.2 / 429.9** | 352.2 / 440.1 |

相对冻结：Chronos2 QKVO **−5.8% / −6.8%**；TimesFM2.5 QKVO **−2.3% / −2.3%**；out_proj ≈0。

### 8.2 D 网格（QKVO）

| D | Chronos2 K / P | TimesFM2.5 K / P |
|---|---|---|
| 7 | 345.5 / 434.3 | 347.2 / 432.7 |
| 14 | 339.4 / 432.9 | 346.4 / 431.1 |
| 30 | 335.2 / 428.6 | 344.4 / 429.6 |
| 90 | 332.0 / 421.4 | 343.4 / 429.0 |
| 全量 | 332.1 / 420.5 | 344.2 / 429.9 |

官方 base 下，Chronos2 仍在 D30 后饱和；TimesFM 在功率 D7 没有风速任务里的短窗口优势。
明细见 `metrics_pbase_official.csv`。

**口径说明**：官方 base 契约的共同键为 7,911 训练窗 / 4,030 验证窗；与自训 base（12,831 / 4,030）
的 P_BASE 训练窗不同，两组 P_BASE 数字不直接互比。


## 9. 30 天 CatBoost + 30 天 LoRA（真正的冷启动）

前面 D=30 的 P_BASE 用的是**全量 base**（CatBoost 训练到 9 月 1 日，已见过目标期），因此偏乐观。
本节把 base 也限制在目标场最后 30 天（2023-08-02~09-01）重训 CatBoost，再用同一 30 天训练 LoRA。

| 设置 | Kelmarsh (kW) | Penmanshiel (kW) |
|---|---|---|
| 30 天 CatBoost，不微调 | 386.4 | 453.4 |
| **30 天 CatBoost + 30 天 LoRA（Chronos2 QKVO）** | **377.8** | **429.1** |
| 30 天 CatBoost + 30 天 LoRA（TimesFM2.5 QKVO） | 391.9 | 439.8 |
| 参考：全量 base + 30 天 LoRA（Chronos2） | 335.2 | 428.6 |
| 参考：全量 base + 全量 LoRA（Chronos2） | 332.1 | 420.5 |

- 30 天 base 的 LoRA 相对自身冻结：Chronos2 **−2.2% / −5.4%**；TimesFM2.5 −？/ −3.0%（K 反而变差）。
- 和全量 base 的 D30 比，Kelmarsh 差 **+42.6 kW**（377.8 vs 335.2），Penmanshiel 只差 +0.5 kW。
- 说明**冷启动瓶颈主要在 base 的 30 天样本量**，LoRA 只能部分补偿；此前“全量 base + D30 LoRA”的 335.2 不是严格冷启动数字。

明细见 `metrics_30d_base.csv`。30 天 base 用 `kp_basefit` 同一套特征，CatBoost 600 iter，未做超参搜索。


## 10. 物理约束 base 与标签预算分配

### 10.1 物理约束 base（30 天）

在 30 天 CatBoost 上加 `nwp_ws_mean` 单调约束，并把预测裁剪到 `[0, rated]`、25 m/s 以上置 0：

| 设置 | Kelmarsh | Penmanshiel |
|---|---|---|
| 30 天 base（原始） | **386.4** | **453.4** |
| 30 天 base（单调+裁剪） | 391.3 | 455.0 |
| + 30 天 LoRA（原始 base） | **377.8** | **429.1** |
| + 30 天 LoRA（单调+裁剪 base） | 388.7 | 451.5 |

**负结果**：单调约束 + 裁剪没有帮助，LoRA 后反而更差（尤其 Penmanshiel +22.4 kW）。可能原因：NWP 风速误差使单调约束把偏差固化；切出置 0 与真实限电/停机不一致。

### 10.2 标签预算 b（base 天数）+ a（LoRA 天数），b+a=30

| 设置 | base K/P | +LoRA K/P |
|---|---|---|
| b30 / a0（仅 base） | 386.4 / 453.4 | — |
| b21 / a9 | 410.4 / 475.8 | 398.6 / 445.5 |
| b14 / a16 | 389.4 / 507.2 | **372.3** / 466.6 |
| b7 / a23 | 469.6 / 572.0 | 449.4 / 552.1 |

- **Kelmarsh 最优在 b14/a16（372.3）**，比 30 天 base + 30 天 LoRA（377.8）还好；
- **Penmanshiel 最优在 b21/a9（445.5）或 b30/a0（453.4）**，b14/a16 的 base 太差（507.2），LoRA 补不回来；
- b7/a23 两边都显著变差。

**结论**：K/P 的最优预算分配不一致，不存在单一“30 天怎么分”的答案；这支持“按任务/场站做预算路由”，而不是固定 30+30。明细见 `metrics_budget_physics.csv`。

**口径**：b+a=30 的格子总标签预算 30 天；“30 天 base + 30 天 LoRA”参考是 60 天（base 30 + adapter 30），不与预算格子直接互比。
