# K&P 冻结模型基线准备

首跑用 `amazon/chronos-2`，同时跑持续性和前一天同时刻两个 CPU 对照。在同一个 K&P 小批次复测 `google/timesfm-3.0-pytorch`。Chronos‑2 原生接收历史与已知未来协变量，并支持 1008 点历史和 144 点输出。已有公开风功率结果对 Chronos‑2 有利，但比较对象为 TimesFM 2.5，时效也短于本任务。版本、权重和包版本在加载时落盘。

- [Chronos‑2 模型卡](https://huggingface.co/amazon/chronos-2)
- [TimesFM 3.0 模型卡](https://huggingface.co/google/timesfm-3.0-pytorch)
- [短期单机风功率对照](https://doi.org/10.1016/j.engappai.2026.116152)
- [Energy-EVA 风功率对照](https://github.com/antgroup/Energy-EVA#wind-power-generation-forecasting)

## 数据准备

用同一仓库版本执行，`DATA_ROOT` 指向仓库外可写目录。Python 3.11+，依赖见 `requirements.txt`。

```bash
python prepare_kp.py fetch --root "$DATA_ROOT"
python prepare_kp.py audit --root "$DATA_ROOT"
```

下载清单固定 Kelmarsh v4 与 Penmanshiel v3 的 9 个 SCADA 包及两场的静态表和字段映射。2022 全年包仅用于取得 2022 年末的历史。下载可断点续传，保存完整包前核对 Zenodo MD5。审核按机组和月份记录原始到达量、有效数据量、重复冲突及各字段覆盖率。核实原始 SCADA 时间戳是区间起点或终点后，分别选 `--timestamp-label start` 或 `--timestamp-label end` 生成区间末端对齐的 parquet。

Penmanshiel 年度文件清单未单列 WT01–10 的 1 月包，2 月包内文件名从 2 月 1 日开始。用逐机逐月报告确认实际范围。缺段保留缺失掩码，有效的零风速、零功率和负功率读数保留。

GEFS 先用两天小批次验证读取与最近格点。坐标取静态机组表的场站中心，以下 `K_LAT K_LON P_LAT P_LON` 指调用方从静态表取得的四个值。

```bash
python fetch_gefs.py --root "$DATA_ROOT" \
  --kelmarsh "$K_LAT" "$K_LON" --penmanshiel "$P_LAT" "$P_LON" \
  --start 2023-06-01 --stop 2023-06-03
```

GEFS 按初始化日存储原始 31 成员的 80m 风分量、温度和气压。保留最近格点、初始化和有效时间，并物化每个起报时刻选择的循环。依据归档方的验证报告，暂按 00 UTC 初始化后 7 小时可得。首版在 48 小时预报年龄内回退到最近可用、且全时效插值端点齐全的循环。在进入 M 档前，根据 `run_coverage.csv` 和 `*_issue_runs.parquet` 检查缺失及回退。模型端按选中循环逐成员插值到 10 分钟，再计算风速及集合摘要。年末评分只使用 UTC 2023 年内的标签。

- [Kelmarsh v4](https://zenodo.org/records/16807551)
- [Penmanshiel v3](https://zenodo.org/records/16807304)
- [GEFS 归档说明](https://dynamical.org/catalog/noaa-gefs-forecast-35-day/)
- [GEFS 验证报告](https://dynamical.org/catalog/noaa-gefs-forecast-35-day/validation/)

## 历史对照和首跑顺序

历史 CNC 回归锚点是 2023 探索集 23,620 个有效点。已从发布表的 MSE 和混淆矩阵复核原模型 RMSE 2.413065 节、强风召回 58.90%，NAM RMSE 2.662525 节、召回 47.65%。旧代码的 6 项合成输入检查通过。用冻结预测和原标签掩码复算逐点指标仍需要服务器上的历史资产。详细目标、20 分钟分辨率及原标签处理见 [CNC 历史结果](../results/README.md)。

1. 两场各一台机组，一到两天，3 天历史，24 小时 × 144 点。CPU 两个朴素对照与 Chronos‑2 U、M 共用起报和标签掩码。核对首末时点、分位数、失败率和显存。
2. TimesFM 3.0 用同一小批次对照。对比 10 分钟 MAE/RMSE，概率比较仅使用双方原生交集 P10–P90，并单列该 WQL 口径。两种模型采用冻结权重。静态参数对照按模型能否有效承载静态信息决定。
3. 小批次通过后扩到各场所有可用机组以及 1/2/3/7 天历史。先单卡测吞吐，必要时按互斥的机组或日期分片上第二张卡。合并预测后逐机评分，再做场内等权平均。

以 20 台机组和 8,760 个小时起报估算，每个历史长度、每个输入档位、两种目标共约 35 万条预测窗口。一个模型跑完 U/M 两档与四个历史长度约 280 万条窗口，实际数量取决于统一掩码及天气预报可用性。SCADA 包合计约 3.7 GB，GEFS 网络耗时以小批次测量。

预检已用合成 SCADA ZIP 检查了时间边界、冲突、有效性和保留零值，GEFS 选择已验证可用时间边界和缺批次回退。真实 GEFS 读取、实际样本质量与模型推理待 FlyGCL 可达后验证。
