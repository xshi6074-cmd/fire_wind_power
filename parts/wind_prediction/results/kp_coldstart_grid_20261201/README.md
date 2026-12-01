# 冷启动网格 + 24h 扩展结果入口（kp_coldstart_grid_20261201）

两风场 Kelmarsh/Penmanshiel。本目录只放主表与关键图；逐点预测/权重/日志
留服务器（run 根见 handoff）。方法名称沿用讨论叫法。

## 已完成（本目录表）

- **冷启动风速**(wind_results.csv,46 行）:D=7/14/30/90 × 未来 1h/4h,
  TimesFM2.5/Chronos2/TimesFM3 冻结与 QKVO LoRA(TFM3 含输出头 LoRA)、
  十月最优结构的单点GEFS适配版（本站/邻机GRU+MLP，逐 D 从头训练）;
  预算 ep30p5min3cap30000(epoch 遍历+D 内 256 窗选轮早停，≤30000 步）,
  冻结与 D 无关按 H 缓存复用；报告集 Sep–Oct 24,775 共同起报窗、原
  float64 标签、lead<H。图 figures/fig_wind_rmse_1h/4h.png。
- **冷启动场总功率**(power_common_key_results.csv,224 行正式 +
  power_original_scores.csv):①逐机风速→功率(D 内拟合固定映射，逐机
  求和）、②直接预测整场功率（功率 base 残差加回，D 内分箱曲线 base)、
  ③逐机直接/残差功率头 × 功率损失回传开关；主指标整场 RMSE(kW),
  共同有限键集；**全部 240 行（224 正式 + 16 简化GRU整场残差探索）见
  power_all_240_with_exploration.csv**——探索项为单通道场残差 GRU32+MLP,
  非十月 WindNetSP 结构、未保存权重、不可 checkpoint 重放，作为有效数值
  的探索对照保留阅读，不参与正式结论。图 figures/fig_power_rmse_1h/4h.png。
- **原 24h 整场功率**(power_24h_farm_total.csv):由原 24h 逐机预测求和
  重算（完整场 mask),与原逐机口径（仓库 kp_fm_lora_20261127，旧 300 步
  预算）分列不混轴。

## 就地注明的问题与版本

- 旧路线①/exp1 的功率映射拟合含选轮窗（D 内污染）:旧数字保留不改；
  新 24h 功率全部使用 v2 拟合（cutoff=select_from，缓存键含 D/H/fit_end),
  新旧不直接归因比较。
- TimesFM25 训练/评测版本 shortctx448_lossrecon_v1 / shortctx448_prefix_v1
  (24h 为 shortctx448_ar144_v1，末 16 点真实受监督）；TimesFM3 以权重
  文件 sha256 为版本：model.safetensors sha256
  a7592b0a8432baee54483254e5647856911ce69e09d09a9bb65904b2d98f17da、
  config.json sha256 ff17bbc07b792c5a904cca265b8468579d736a4fe84981da25
  eb871b0a125bc6；我方为本地离线副本（源码目录+checkpoint)，未能确认
  公开 HF revision 与许可条款——接手者须自行提供同哈希离线权重与源码，
  或向来源方获取；preflight 对缺失的 TFM3 明确阻断对应模型格。
- 旧 24h FM 12 臂结果为 300 步旧预算，标历史对照；**24h 重训
  (ep30p5min3cap30000)与两路消融（NWP+尾流校正 / 数据清洗）正在排队
  等空卡，本目录不含其未跑结果**。

## 复现/接续

代码 parts/wind_prediction/code/{fm_finetune,coldstart,october_supplement,
scripts_24h};配置 configs/extension.env;步骤见
docs/kp_24h_extension_handoff.md。本目录数据可由队列产物重生成
(scripts_24h 内的构建脚本）。
