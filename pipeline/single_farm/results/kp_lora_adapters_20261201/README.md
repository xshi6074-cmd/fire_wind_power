# LoRA 权重复用说明

[下载权重与清单](https://github.com/xshi6074-cmd/fire_wind_power/releases/tag/lora-adapters-20261201)。权重放在 Release，Git 中只保存本说明、清单和校验记录。

配套的4个原 CatBoost base 现可从[独立 Release](https://github.com/xshi6074-cmd/fire_wind_power/releases/tag/catboost-base-20261202)获取，含模型、特征配置和原版本记录；原 OOF/power_val 契约预测表仍需按原数据重建或另取。本 LoRA 发布包保持原样。

62 份已完成 LoRA adapter(62 个唯一权重哈希，共 333.8MB；清单
inventory.csv/json，逐份 sha256)。tar 内布局:
`adapters/<组>__<run>/`(PEFT 原生 adapter_model.safetensors +
adapter_config.json + README + 训练 summary.json)+
`mapping_caches/power_map_D{7,14,30,90}.json`(powerB 适配器的恢复基准,
训练时实际使用的 D 内分箱曲线)。**底座权重/原始数据/训练缓存/优化器
不在包内**。

## 底座与版本（加载前提）

- TimesFM2.5:HF `google/timesfm-2.5-200m-transformers` @
  `5a9806b9b291fad9233b5249d88263f1846304d3`
- Chronos2:HF `amazon/chronos-2` @
  `29ec3766d36d6f73f0696f85560a422f50e8498c`
- TimesFM3：离线源码目录 + checkpoint（无确认公开 revision):
  - model.safetensors sha256 =
    `a7592b0a8432baee54483254e5647856911ce69e09d09a9bb65904b2d98f17da`
  - config.json sha256 =
    `ff17bbc07b792c5a904cca265b8468579d736a4fe84981da25eb871b0a125bc6`
  加载入口：仓库 `pipeline/single_farm/code/coldstart/timesfm3_adapter.py`
  (env `KP_TF3_SRC` / `KP_TF3_CKPT` 指向离线目录）

## 加载（权威入口）

```bash
cd <repo>/pipeline/single_farm/code
export PYTHONPATH=$PWD
export ADAPTER_ROOT=/absolute/path/to/extracted/package
```
```python
from peft import PeftModel
import os
from pathlib import Path
root = Path(os.environ["ADAPTER_ROOT"])
# fm 系(TimesFM2.5 / Chronos2,PEFT 标准格式):
from fm_finetune.models import load_base_model
from fm_finetune import configs as C
m = load_base_model("chronos2", C.MODELS["chronos2"]["snapshot"],
                    device="cpu")
m = PeftModel.from_pretrained(
    m, root / "adapters/cold__W_NWP_ERROR__chronos2__attn_qkvo__D7_H6__ep30p5min3cap30000")
m.eval()
# TimesFM3(自定义底座入口,adapter 同为 PEFT 格式):
from coldstart.timesfm3_adapter import load_tf3
_, m3, _ = load_tf3("cpu")
m3 = PeftModel.from_pretrained(
    m3, root / "adapters/cold__W_NWP_ERROR__timesfm3__attn_qkvo__D7_H6__ep30p5min3cap30000")
m3.eval()
```

## 输入预处理与恢复口径（错配会静默出错）

- 风速 NWP 误差臂：输入 = 432 点（72h）观测风速 − 同可用性 NWP 风速
  (issue+7h)；预测加回**同一** NWP 风速。
- 整场功率残差臂(powerB__*)：输入 = 场总功率 − base 序列；恢复基准 =
  **随包 mapping_caches/power_map_D{D}.json**——这是这些权重训练时实际
  使用的 D 内分箱曲线(legacy D-only 拟合)。**不要**用后续 v2 重拟合
  曲线替换旧权重的恢复基准；v2 只约束未来新训练。该口径含选轮窗统计的
  影响范围在结果 README 就地注明，旧数字保留。
- 原 24h 三任务(fm24h__*)：直接风速 / NWP 误差 / 功率base残差。
  **功率base残差臂的 base 是 CatBoost**(NWP+静态机型参数，Jan–Aug
  拟合）,**未随包分发**——获取入口：仓库 kp_basefit 流程
  (`power/code/kp_basefit/README.md`；原契约运行根
  `/data2/zian/kp_runs/KP-2026-11-26-basefit-01`，需向产出方获取原模型与契约）;
  不带 SCADA/逐点预测大表。缺该 base
  时这 4 份功率残差 adapter 只能加载不能完整恢复评分（partial 依赖，
  已在 inventory.extra_dependencies 标注）。
- **同底座不同任务/时长/预算不可互换**;300 步旧预算与
  ep30p5min3cap30000 分列；24h 新预算权重尚不存在（等空卡）。

## 已验证（evidence/，CPU)

- 62/62 原件↔交付件 sha256 全等（local_sha.json vs server_sha.json)
- 62/62 safetensors 可读、lora_A 形状与 r 一致、模块数与臂声明一致
- 代表样例重载与存档点比较（输入=固定报告窗前 4 窗/2 origin）:
  tfm25/chronos2/tf3-QKVO/tf3-输出头 冷启动 D7H6(24 点，最大差
  3.3e-6/4.8e-7/1.7e-6/1.4e-6，容差 1e-4);chronos2 旧 24h NWP 误差
  (24 点，7.2e-7)，这五个风速样例通过 1e-4 容差。
- Chronos2 整场功率 D7H6 已实际加载，12 点重放最大差 **2.5415 kW**。
  差异原因待核，不能归因于设备漂移，也不以事后放宽阈值判通过。
  该族权重和原映射仍完整提供，清单标注历史预测重放待核。
- 其余权重已做完整性和张量结构检查，未逐份重放。核验范围见 verification.json。
