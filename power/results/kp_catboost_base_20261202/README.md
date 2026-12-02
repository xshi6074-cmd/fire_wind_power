# CatBoost 功率 base 发布包(2026-12-02)

[下载模型和配置](https://github.com/xshi6074-cmd/fire_wind_power/releases/tag/catboost-base-20261202) · [配套 LoRA](https://github.com/xshi6074-cmd/fire_wind_power/releases/tag/lora-adapters-20261201)

原 KP-2026-11-26-basefit-01 的正式功率 base：4 个 CatBoost 回归模型 +
配置与轻量元数据。**不含**原始 SCADA、样本级输入/标签、全量预测
parquet、风速 contract 表、日志、pilot 或 FM 底座。

## 模型与适用时段（两场跨机组 pooled,无 turbineID 特征）

下表日期均为左闭右开区间。

| 模型 | 拟合段 | 预测段 |
|---|---|---|
| base_oof1.cbm | 2023-01-01~03-01 | 2023-03-01~05-01 |
| base_oof2.cbm | 2023-01-01~05-01 | 2023-05-01~07-01 |
| base_oof3.cbm | 2023-01-01~07-01 | 2023-07-01~09-01 |
| base_final.cbm | 2023-01-01~09-01 | **2023-09-01~11-01(Sep–Oct 报告期用这份）** |

## 特征与输出契约（config.json 为准）

- 13 特征按序：nwp_ws_mean, nwp_ws_std, nwp_u_mean, nwp_v_mean,
  nwp_temp_c, nwp_pres_pa, lead_hours, rated_power_kw, hub_height_m,
  rotor_diameter_m, **model（类别列）**, latitude, longitude
- NWP 风速口径：每个集合成员先把 3h 网格的 u/v 线性插值到 10min 标签
  时刻，成员风速 = √(u²+v²),再对成员求 mean/std——**不是**先平均
  u/v 矢量再取模；起报选择按冻结 issue_runs(+7h 可用）
- 输出 = P/rated_power;**恢复 kW = 预测 × rated_power_kw,不截断**
  （负值/超额定原样保留）
- 静态机型元信息：static_turbines.csv(20 机，发布方静态表原值）
- CatBoost 版本 1.2.10(kp 环境）；加载示例：

```python
import json
from pathlib import Path
from catboost import CatBoostRegressor
cfg = json.loads(Path("config.json").read_text(encoding="utf-8"))
FEATURES = cfg["features"]
m = CatBoostRegressor(); m.load_model("models/base_final.cbm")
p_base_kw = m.predict(df[FEATURES]) * df.rated_power_kw.to_numpy()
```

新仓库入口：训练/契约代码 `power/code/kp_basefit/`;LoRA 侧契约读取器
`pipeline/single_farm/code/fm_finetune/data.py::PowerBase`。

## 与 LoRA(P_BASE_RESIDUAL 4 份 adapter)的关系

- 未来段取当前 origin 对应的 base。历史时刻 s 按 PowerBase.hist_point
  选择最新的存档 origin o≤s−10min，且其24h窗口覆盖 s；边界缺口沿旧
  规则回退，保留实际 origin 和 lead。每个 origin 的 GEFS 再按 +7h
  可用性选择。不要把历史 base 换成当前 origin 对历史的回算。
- 本包提供模型≠提供 OOF/power_val 那四张契约预测表；用自己的
  NWP/机型输入即可生成 base
- 若要原样运行旧 verify-contract，需原数据按旧流程重建/获取原契约
  parquet(contract/manifest.json 中引用的 parquet **未打包**，其 md5
  仅供核对）;单个 cbm 不等于完整 KP_BASE_CONTRACT

## 验证（evidence/replay_evidence.json,kp 环境 CPU)

4 模型逐一：原 MD5 对拍 manifest 全过；feature_names/类别列与
config 一致；各取 200 键（farm/turbine/origin/valid_time 与存档
p_base_kw 严格一对一）CPU 重放，最大差 **0.0 kW**（容差 1e-6，未放宽）;
交付副本与服务器原件 sha256 全等。样例数据未传出服务器。
