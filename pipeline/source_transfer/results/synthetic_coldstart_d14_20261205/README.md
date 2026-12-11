# 14 天 vs 30 天冷启动：合成预训练对照（2026-12-05）

目标场 Penmanshiel，LoRA 3000 步，合成初始化用 mix25 adapter。

| 可见天数 | 初始化 | seed | RMSE (m/s) |
|---|---|---|---|
| 14 | target-only | 42 | 2.686 |
| 14 | synth mix25 | 911 | **2.492** |
| 14 | synth mix25 | 909 | 2.682 |
| 14 | synth mix25 | 912 | 2.574 |
| 30 | target-only | 42 | 2.693 |
| 30 | synth mix25 | 909 | 2.553 |
| 30 | synth mix25 | 911 | 2.483 |
| 30 | synth mix25 | 912 | 2.531 |

- D14 synth 均值 2.583（−3.9%），D30 synth 均值 2.523（−6.3%）；
- D14 target-only 2.686，略好于 D30 的 2.693；
- 本组实验里 **D30 的合成增益更大**，D14 不是更优的 sweet point（至少对合成预训练）。
