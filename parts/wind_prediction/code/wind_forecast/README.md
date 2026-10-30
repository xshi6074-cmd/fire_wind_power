# 风速代码

本目录整理了已有网格研究中可复用的核心实现。`model.py`保留原网格／历史CNN、GRU和MLP的参数名称及计算，另外提供概率输入列、强风概率头及直接概率投票；`losses.py`、`training.py`分别实现强风低估惩罚、BCE、融合目标与单步训练。`grid.py`处理已发布预报的时间插值、缺失标志与标准化；`metrics.py`按节计算误差和强风分类指标；`plot_results.py`绘制主结果。

这些模块从历史实验实现提取并重新组织。`training.fit_wind`接收调用方提供的已处理batch、采样和优化器，执行训练、按验证损失早停并恢复最佳权重；`training.vote_step`提供概率投票的训练步骤。原始数据准备、窗口生成、样本池及专项选轮流程没有整体迁入，完整复现原训练需要自行补齐。整理代码的提交不是产生历史结果的训练提交。

## 数据接口

基线模型的batch以m/s为风速单位，包含：

| 键 | 形状和含义 |
|---|---|
| `grid_surface` | `[B,72,12,11,11]`，地面6变量值及缺失标志 |
| `grid_upper` | `[B,72,6,3,5,5]`，高层3变量值及缺失标志 |
| `x` | `[B,144,S,至少15]`，过去48小时的站点字段；第0／7／14列为风速、缺报和年龄 |
| `geometry` | `[B,S,3]`，本站和邻站相对位置 |
| `past_time`／`future_time` | `[B,144,D]`／`[B,72,D]`，已知时间特征 |
| `ids` | `[B,S]`，第0列为目标站点ID |
| `grid_prior` | `[B,72]`，已发布NAM中心风速模长 |
| `y`／`mask` | `[B,72]`，目标与有效观测标志；用于训练和评分 |

`WindNet.forward`返回残差；`predict_speed`返回残差加中心先验。概率输入方法将q追加到144维表示，新增权重初始化为0；直接投票使用`(1−q)×保守+q×激进`。概率头的前预测必须是同次起报可用的模型预测，并用训练段统计标准化。训练样本不能使用未来验证标签路由。

## 环境与调用

安装`requirements.txt`；本次CPU验证使用Python环境，PyTorch 2.11.0、NumPy 2.0.2、Matplotlib 3.9.4。建议在本目录上一级 `code/` 执行：

```bash
python -m unittest discover -s wind_forecast/tests -p 'test_*.py'
python -m wind_forecast.plot_results \
  --curves /path/to/cnc_curves.npz \
  --day /path/to/day_predictions.npz \
  --output /输出目录 --font /支持中文的字体文件
```

绘图输入是完整预测，不提交Git。原始网格、观测、归一化统计及训练权重均需自行提供；当前主结果保留连续预测，历史实验可能使用3节发布阈值。

## 验证与来源

已核验整理后的基线模型与原冻结checkpoint的键、参数数目及一组CPU合成输入输出；概率列零初始化保持原输出。已检查阈值、mask、空mask、投票端点、训练步骤和预报时间插值。该检查覆盖核心计算，不代表已用整理版重新训练或对整年原始数据重跑。

原任务、数据范围和结果记录见[来源记录](../../results/provenance.json)。
