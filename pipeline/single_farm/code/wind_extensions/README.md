当前运行范围：D7/14/30/90；①③=1/4/24h，②=4/24h，共112个独立训练配置，TimesFM3冻结另作对照。服务器调度允许5/6/7全空时用三卡，其余最多两卡。

# 网格信息、长时递归、尖峰旁路

三条独立实验的本地代码。配置生成只写文件，训练命令只运行指定单格；没有SSH、GPU监视或自动派发。现有训练/评测队列不受影响。

## 已实现的方法

| 路线 | 实现与对照 |
| --- | --- |
| 新信息 | 冻结FM预测＋直接修正头；中心、中心成员分歧、原始9×9空间场、两者。空间场用小CNN编码u/v/温度/气压及相对坐标，成员使用中心标准差/分位数及逐成员变化标准差摘要。原始成员序列编码尚未实现 |
| 显式编码 | 固定信息后加入上游减下游、沿/横风梯度、温度/气压梯度、中心减邻格，以及FM预测的斜率/曲率；另保留9×9均值摘要对照 |
| 直接递归 | Chronos-2 QKVO，原生单patch前向只消费P50第一点；预测残差回填432点滑窗，再预测下一点。每点计算仍有16点原生头开销，不能宣称原生单点头 |
| 递归修正 | 冻结FM整段预测＋GRU修正状态/前一步修正，输出每步绝对修正量；对照为同输入直接修正。修正量不跨步累加 |
| 尖峰旁路 | 原FM、自然频率的普通修正、显式局部形态输入；可另设修正幅度正则。全时段MSE，无真实尖峰触发、尾部过采样或Brier主loss |

首轮全部是物理m/s下的点预测。直接递归以P50的多步MSE训练，与原FM原生分位数训练存在loss差异，R0/R1属于方法对照，不是纯递归结构消融。`detach_every=6`截断反馈梯度但保留全部24/144步的loss，选轮使用完整自由推演。所有未来天气固定在本次起报已经可用的批次。

`shape`是一个编码组，包含上述显式变量；组内变量的单独贡献需要另立配置，不能从该组收益归因到某一个梯度。第一轮网格/成员信息都走新增旁路，尚未实现把多变量直接塞进FM底座。

## 数据、权重与缓存

复用`fm_finetune.data.WindowMaker`的W_NWP_ERROR、432点历史、原标签/mask及7h规则。沿用它的数据环境变量和静态参数，不另造SCADA清洗流程。先提供每个H的train/select/report keys JSON，格式为`[{"farm":"Kelmarsh","turbine":"Kelmarsh_01","origin":"2023-08-01T00:00:00Z"}]`。原有coldstart manifest可复用，但必须为所用预测长度分别准备。

修正头训练需要**时间外推的FM训练预测**。不能把最终D90模型对自身训练样本的拟合作为旁路训练基线。`baseline`入口用已有时间折权重生成预测；各折训练仍复用原`coldstart.train_lora`入口和原始底座，**本包不会自动训练时间折**。先锁定各折keys及标签截止时间。最早没有可训练前缀的折可使用原始冻结FM，其余模型共享相同有效keys。不得静默缩短D预算或只为某一臂删点。

folds.json为列表，每折含`keys`、本地`snapshot`、可选`adapter`、`fit_start`和`fit_end`。`fit_end`必须包含该权重训练和选轮看过的最后标签；fit_start则为最早标签，不是checkpoint保存时间。基础模型权重和LoRA都由操作者提供，不自动下载。所有路径由JSON显式传入，不能靠服务器默认目录推断。

```json
[{"keys":"/data/fold1_keys.json","snapshot":"/models/chronos2",
  "adapter":"/runs/fold1/best_adapter","fit_start":"2023-06-03T00:00:00Z","fit_end":"2023-07-01T00:00:00Z"}]
```

基线parquet列为farm/turbine/origin/lead_idx/pred/fit_start/fit_end，pred是**加回NWP后的风速**。`prepare`逐键对齐，缺预测/重复键报错。网格目录为`<grid-root>/<farm>/YYYYMMDD.npz`，init_time及wind_u_80m/wind_v_80m/temperature_80m/pressure_80m/latitudes/longitudes使用原下载格式。每个样本只读取WindowMaker选中的起报批次；目标时刻取其所在原生3h格，保留不同lead，不制造10min天气观测。

缓存NPZ保存hist/label（NWP残差）、restore、base（还原风速）、mask、features、grid及逐窗farm/turbine/origin_ns/init_ns/base_fit_start_ns/base_fit_end_ns。grid形状N×H×6×9×9，features为N×H×12，字段顺序见`core.FEATURE_NAMES`。原标签及restore保留双精度，网络计算float32；报告用缓存原精度真值。只在train拟合输入标准化参数，缺失摘要保留NaN并向网络提供可用标记，原始网格要求有限。缺资料时准备失败，不删除报告样本。

## 命令

在仓库根目录运行，环境依赖：numpy/pandas/pyarrow/torch；真实FM另需原环境的chronos-forecasting、peft及其兼容transformers版本。优先使用已有FM环境。本地验证使用PyTorch 2.10 CPU；不通过设置KMP_DUPLICATE_LIB_OK绕过OpenMP冲突。

```bash
# 1. 已有时间折权重生成基线；H=6/24/144分别执行
python pipeline/run.py --module wind_extensions.baseline -- --folds folds.json --horizon 24 --out /data/base_H24.parquet
# 2. train/select/report分别建立缓存，示例为train
python pipeline/run.py --module wind_extensions.prepare -- --keys /data/H24/train_keys.json --baseline /data/base_H24.parquet --grid-root /data/gefs-grid --horizon 24 --out /data/cache/D90/H24/train.npz
# 3. 生成三条路线配置（四档D，1/4/24h），不启动作业
python pipeline/run.py --module wind_extensions.plan -- --cache /data/cache --snapshot /models/chronos2 --out /data/configs
# 4. 单格训练→D内选轮→最佳权重重载→完整报告集导出
python pipeline/run.py --module wind_extensions.run -- --config /data/configs/D90_N2_H24_recursive_correction.json --out /runs/N2_H24
# 5. 同一checkpoint独立重评
python pipeline/run.py --module wind_extensions.run -- --config /data/configs/D90_N2_H24_recursive_correction.json --checkpoint /runs/N2_H24/checkpoint.pt --out /runs/N2_H24_replay
# 6. 五点形态、匹配平稳窗及代价；物理阈值必须沿用该结果的原协议
python pipeline/run.py --module wind_extensions.analyze -- --points /runs/N2_H24/points.parquet --threshold 1.0 --out /runs/N2_H24_fivepoint
```

`plan`生成112个独立配置（每D 28个），索引中给出C0/S1复用关系，避免重复训练；R0/S0基线存在每份cache并在每格同时评分。默认CPU，实际设备由单格config设置。正式超参数默认30epoch/min3/patience5/30000步，D90标签区间检查和train/select/report标签purge均在训练前检查。这里的“配置存在”不代表数据准备完成。

每格输出checkpoint.pt、points.parquet、summary.json；禁止覆盖已有目录。直接递归只保存可训练LoRA参数，加载时需要相同原始快照/初始化adapter；旁路保存完整小网络及train标准化参数。输出风速按原`fm_finetune.evaluate.score`逐机再场内等权，不重新定义排名。预测不裁剪，不靠丢非有限值改善分数。逐点表可继续接原功率映射管线；本包尚未新增整场功率训练或评分。

五点表包含有符号峰/谷、原/新中心误差、极值偏移及G（平方误差改善）。平稳窗按同风场/机组/月/lead及肩部风速2m/s箱确定性无放回匹配，不使用模型预测挑控制组；未匹配事件保留。重叠窗计数不当作独立天气事件，尚未实现天气过程bootstrap及显著性判断。

## 验证与范围

```bash
python pipeline/run.py --module wind_extensions.test_contracts
python pipeline/run.py --module wind_extensions.smoke -- --out /tmp/wind-extension-smoke
```

行为测试覆盖逐点自身反馈、跨步梯度、未来标签不进入推演、6/24/144点长度、mask、未来天气/基线截止时间拒绝、原始空间信息实际影响预测、摘要信息消融及重载。CPU冒烟用合成数据跑直接/递归修正的6格，真实训练、选轮、保存重载、parquet导出与既有评分全链路。它不是实验效果。

服务器仅允许的CPU核验已验证本地core源码在真实Chronos-2上的两步自由递归、LoRA梯度、一次优化与重载；不等于24h真实数据训练、全管线数据接通或GPU效率已验收。完整真实数据仍需准备时间折预测及相应缓存；没有启动服务器训练或改动队列。

冻结底座未使用目标场标签时，fit_start/fit_end均填本轮D起点；有目标场适配时必须完整声明训练/选轮标签范围，D预算检查同时约束基线拟合范围。

批量入口先检查全计划cache与split，再按格顺序执行并保存独立日志；只在配置、缓存哈希和checkpoint哈希均匹配时跳过已完成格，半成品目录报错待处理：

```bash
python pipeline/run.py --module wind_extensions.pipeline -- --plan /data/configs --out /runs/extensions
# 检查通过后，显式加 --execute 才开始本地运行
```

raw-grid对原中心均值臂同时新增空间与气象变量信息。另给center_field对照：同一网络、同一u/v/温度/气压变量，只将天气场替为中心值广播、保留坐标。grid对center_field才能单独检验周边空间信息；grid对center仍是整组信息实验。成员变化标准差包含逐成员时间配对信息，固定放在members/both信息组，不能作为仅编码变化冒称无信息增量。
