# 四参数校准：原源码快照

`site_calibration.py` 是已运行实验中的原样副本，SHA256 见结果来源记录。保留它是为了核查公式和拟合边界；这是依赖原目录的历史实现，尚不是可从本仓库根目录直接启动的正式接口。

它依赖原实验的 `physics_power.py`、本地 `physics_fix_20261201` 数据与尾流表，以及 `coldstart.arm_blocks.ArmWindowMaker`。当前仓库的对应入口已移至 `pipeline/single_farm/code`；不要为了运行快照恢复整套旧目录或覆盖公共代码。完整 6 份源码及拟合参数仍在[外部资料包清单](../../docs/site_calibration_20261203/external_artifacts.json)中，尚无团队共享下载地址。

拟合逻辑：`features` 生成四个特征 → `main` 在训练截止前做有界正则最小二乘 → `CalibratedMaker._wake_b` 同时校准历史／未来参考风速。详细接入和可用边界见[公式说明](../../docs/site_calibration_20261203/formulas.md)。

本次只进行语法和原文件一致性检查，没有运行这个依赖不完整的快照，也没有新做训练或推理。移植完成后仍须在统一协议中做真实首件验证。
