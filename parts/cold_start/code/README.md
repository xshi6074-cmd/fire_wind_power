# 冷启动 code

目前只有一件东西：**切分清单生成器**。它把协议落成机器可读的窗口表，并在生成时做数据检查——很多窗口错误是在这一步暴露的，而不是训练时。

## 入口

```bash
python splits.py --config coldstart_v1.yaml --root <数据根目录>
# 可选：--no-availability 跳过覆盖率检查（快，适合改窗口时反复跑）
#      --out <目录>      覆盖默认输出位置
```

## 需要的数据

脚本只读，不改数据。根目录下需要：

```
<root>/data/cleaned/<site>/<site>_10min_<year>.parquet     # 列：timestamp_utc, turbine_id, valid
<root>/data/raw/era5/openmeteo_<site>_2016_2024.parquet    # 列：timestamp_utc, ws100_ms（气候态参考）
```

缺后者时脚本跳过气候态分位，不影响其余输出。

## 产出

```
<root>/data/coldstart/splits_v1.json   窗口、起报网格、覆盖率、气候态分位、配置哈希、30 项校验
<root>/data/coldstart/splits_v1.md     同一内容的人读版
```

JSON 里每个窗口包含 `visible / adapt / calib / test / origins`、逐机覆盖率、低覆盖机组、气候态分位与 flags；`checks` 里是起止顺序、封存隔离、起报非空、覆盖率四类断言。

## 当前结果（2026-11-28 本地跑出）

5 个窗口，30 项校验：失败 0，警告 1（W2 的 T04/T10 覆盖率 0.52/0.90）。两个被数据否掉的预设：

- 2023-01 作为窗口起点不成立：该月 Penmanshiel 只有 T11–T15 五台有记录（覆盖率 99.9%，其余整月缺），低于 `min_turbines: 10`；
- 2023-05 的 T10 只有 52%，是停机不是随机缺测。

## 还没做的

B0–B8 的实现（持续、物理曲线、目标 30 天从零、源域零样本/适配/残差/物理归一化/选源），以及与之配套的评分适配层（把预测写成 `kp_basefit/score.py` 认的长表）。这部分会在协议冻结后进本目录。
