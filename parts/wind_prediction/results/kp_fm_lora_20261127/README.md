# kp_fm_lora_20261127 结果记录:基础模型 LoRA 微调的风速与功率预测

- 问题:在 Kelmarsh / Penmanshiel 两风电场上,比较冻结基础模型(FM)与普通 LoRA 微调在三条预测路线上的 0–24h 误差:直接风速(W_DIRECT)、风速−NWP 误差(W_NWP_ERROR)、功率−base 残差(P_BASE_RESIDUAL)。
- 产生结果的代码提交:训练 `b391cf9`、评测 `3ef5461`(远端仓库,非本发布提交;见 provenance.json)。代码快照在 `parts/wind_prediction/code/fm_finetune/`(11 个 .py,SHA-256 与评测提交一致)。
- 配置:seed 42;LoRA r=8、alpha=16、dropout=0;AdamW lr=1e-5;有效 batch 32 窗(micro 8 × accum 4);300 个优化步,每 50 步用共同 256 窗选轮(12 臂全部选在第 300 步，尚不能判断是否收敛)。TimesFM2.5 原生训练覆盖前 128 个未来时点、预测 144=128+16 时点自回归;Chronos2 原生覆盖 144 个未来时点。两底座点输出不同:TimesFM 原生点头,Chronos 取原生分位的 P50;均用原生损失。
- 数据:共同验证 24,775 窗(2023-09-01–11-01,两场 20 台,历史 432 点/未来 144 点,10 分钟步长);共同训练交集 75,015 窗(2023-03-01–09-01);Nov–Dec 测试封存未读。功率 base 为 NWP+静态机型参数的 CatBoost(见 kp-base-fit 分支提交 `6307a8c`,main 尚未合并)。GEFS 起报 +7h 可用。
- 评测口径:逐机 RMSE/MAE → 场内等权,两场分开;时效段 (0,1]/(1,6]/(6,12]/(12,24]h;残差路线加回 NWP/base 后在原尺度评分(同 mask 下残差与恢复误差等价,已实测 ≤1.14e-13);功率 nRMSE=RMSE/2050 kW;不截断预测(Chronos 风速含少量负值,如实保留)。预测失败率 0/24,775(全部 18 项)。
- 对照:同块同底座的冻结 FM 是直接对照;另加四个同 mask 传统对照——NWP 单用(2.3440/3.0144 m/s)、风速持续性(2.5351/3.7475)、前日同刻(3.1400/4.5591)、功率 base 单用(346.48/426.94 kW)。功率持续性/前日同刻因缓存无观测功率历史未算(缺口)。

## 主要结果(场内等权 RMSE,Kelmarsh / Penmanshiel)

风速(m/s):最佳为 **W_NWP_ERROR + Chronos2 + QKVO 注意力 LoRA:1.7786 / 2.3860**,相对自身冻结(1.9282/2.6999)降低 **7.8% / 11.6%**,相对 NWP 单用降低 24.1% / 20.8%。冻结 TimesFM 残差路线(1.8584/2.5255)已优于 NWP 单用；直接路线最佳(Chronos2 QKVO,2.2812/3.2983)在 Kelmarsh 优于 NWP 单用，在 Penmanshiel 仍较差。三块的注意力 LoRA 臂均为 Chronos 更好；冻结及输出层臂均为 TimesFM 更好，不能概括为底座全面胜出。

功率(kW):最佳为 **P_BASE_RESIDUAL + Chronos2 + QKVO:332.13 / 419.93(nRMSE 0.1620 / 0.2048)**,相对 base 单用(346.48/426.94)降低 **4.14% / 1.64%**。**负结果:冻结 FM 恢复后(352.19/438.91)反而差于 base 单用(+1.65%/+2.80%)**,本轮仅Chronos注意力LoRA在两场均超过base;TimesFM QKVO(343.74/428.31)与 base 单用基本持平。

两臂对比:QKVO 注意力臂一致优于输出投影臂;输出投影臂收益很小,TimesFM 上几乎等于冻结(<0.01%),Chronos 上 ≤0.71%。

## 主图与汇总表

![三块×两场:冻结/QKVO/输出层三臂 RMSE 与 NWP、base 单用参考线](kp_fm_lora_main.png)

- [metrics.csv](metrics.csv):22 项目标(18 模型 + 4 传统对照)的逐机/场内/时效段 RMSE/MAE 及功率 nRMSE；`unit` 明确物理单位，`nrmse` 为额定功率上的比值（乘100为百分数），`n_points` 为该范围有效点数。每项目标共有3,567,600点，其中3,549,843点有效、17,757点被掩码排除。
- 生成入口:`parts/wind_prediction/code/fm_finetune/summarize_full_eval.py`(只重排外部 score json,不引入第二套评分公式)。

## 外部详细产物

- FlyGCL `/data2/zian/kp_runs/fm-finetune-20261126-share3/full_eval/`:逐点 parquet(18 份 ~1.1 GiB,pred/label/mask/restore,SHA-256 登记于 `retrieval_20261127/points.sha256`)、scores/meta、调度状态与日志;adapter 权重在 `runs/<配置>/best_adapter`(md5 见 provenance.json)。
- 功率 base 契约:`/data2/zian/kp_runs/KP-2026-11-26-basefit-01`；[已发布的base拟合与冻结基线交接](https://github.com/xshi6074-cmd/fire_wind_power/blob/6307a8cd7b8a513ea758358737a8385625464c86/parts/wind_prediction/docs/kp_frozen_baseline_handoff.md)保留在既有分支提交。
- 获取需要有权限的FlyGCL SSH账号：例如 `scp -r FlyGCL:/data2/zian/kp_runs/fm-finetune-20261126-share3/full_eval/scores ./scores`。服务器路径保留为本批复现入口，另有产出者本地副本；尚未约定长期保留期限，无公共下载链接，移动或清理前需同步此记录。访问凭据不入库。
- 仓库不收录逐点数据与权重;复现需要上述外部位置与 `code/fm_finetune/README.md` 的命令。

## 实际检查与范围

- Codex 独立复算 18 项逐机/场内/时效段指标,最大差 1.71e-13;运输哈希通过。
- 执行侧 CPU 复核:18/18 复算差 0.0;18 项共同键一致;同块 label/mask/restore 逐点相同;恢复恒等偏差 0.0。
- 评测 18/18 rc=0、零失败、零重试(GPU5 单项串行,2026-11-27 10:01–14:31 SGT)。

## 限制与状态（评分及发布产物已核验；推理重放仍待补）

- 单 seed(42)、仅验证集;测试集封存。当前预算为300个优化步，选轮落在预算末端；未做更长预算或多seed验证，是否续训未决。
- checkpoint→预测逐点重放本轮未抽验(训练期保存/重载检查存在)。
- SCADA 时间戳 start 的发布方语义待确认;功率传统对照缺持续性/前日同刻。
- 与队友冻结/物理参考结果(kp_frozen_baseline_20261125、kp_physics_20261126)口径不同:本结果为2023年 Sep–Oct 共同窗、逐机场内等权,不能与四日起报的冻结表直接比数值。
