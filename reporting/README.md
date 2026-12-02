# 新方法的风速／功率折线图交付

**改输入、预处理、物理风速基线、风速模型／微调／loss，都要交付本次改动的风速图和整场功率图。** 横轴D＝7/14/30/90；每个预测时长1h/4h/24h分别出图；场站分面，已有基线和新方法同图。风速变化通过约定功率映射评估整场功率。

## 第一次贡献怎么做

Python环境需numpy和matplotlib，可运行 `python -m pip install -r reporting/requirements.txt` 安装到自己的环境。检查/生成空表只用Python标准库。

仍用自己的训练/评测脚本。绘图只接收已评分汇总表，不读权重、不训练、不从预测重新评分。先选定已有基线、共同协议、真值、report mask、功率曲线与训练/冻结范围，跑出两者评分，再导入表。

1. 在仓库根目录创建本次交付骨架，放仓库外：

```bash
python reporting/init_grid.py --output-dir /external/my-change --method wake_noj --label "NWP尾流校正"
```

生成完整网格空表，没有示例分数。编辑 `figure.json` 的中文标题、实际协议版本、基线名称、场站与固定颜色。新增方法加methods条目和对应表格行，无需改绘图Python。探索性子网格在实验卡声明，不宣称完整覆盖。

2. 把自己评分器的输出写入 `scores.csv`，一行是一个目标×场站×D×H×方法×seed的RMSE；三个seed写三行。

| 列 | 含义 |
| --- | --- |
| target | wind＝风速RMSE m/s；power＝整场功率RMSE kW |
| farm | 配置里的场站，分别报告 |
| D / H | 天数 / 10分钟预测点数，H＝6/24/144 |
| method | methods配置里的ID，如baseline、wake_noj |
| seed | 实际seed；确定性方法用固定标识，配对规则一致 |
| status | scored / missing / failed / pending_audit |
| value | 实际分数；非scored留空，不填0 |
| n | 指标实际有效分母；power填整场有效点数 |
| comparison_id | 共同评分契约ID，绑定已核查的真值、键集、mask、后处理与聚合记录 |
| record | 具体评分记录位置/URI，可追到预测哈希、契约和分母 |

同格同seed的基线/变体必须有相同comparison_id和n；风速/功率各自有契约，二者n无需相同。ID和分母一致只是必要检查，不能代替实际核验逐点产物。不得改ID硬凑旧结果；不兼容就重跑对应基线。风速聚合尚待定时，明确沿用哪个已审实验协议。

字段不同可以在自己的脚本中做适配输出，不在绘图中另算评分。不能挑最好seed、复制确定性分数伪装多seed，或把预测集成当seed均值。

3. 检查并生成，输出到新的仓库外空目录：

```bash
python reporting/plot_grid.py --config /external/my-change/figure.json --scores /external/my-change/scores.csv --output-dir /external/my-change/figures --check-only
python reporting/plot_grid.py --config /external/my-change/figure.json --scores /external/my-change/scores.csv --output-dir /external/my-change/figures
```

完整网格输出六图：`fig_wind_rmse_H6.png`、`fig_power_rmse_H6.png`及H24/H144版本；另有 `plot_summary.csv` 与输入/脚本/输出SHA256清单 `manifest.json`。

上排为RMSE折线，下排为相对基线的配对ΔRMSE，负值表示改善；场站分面，基线虚线，颜色固定。多seed画均值±样本标准差，单seed无误差带。缺格断线，不插值，不拿某D缓存自动延长成水平线。

检查拒绝：重复行、未声明缺格、NaN/Inf分数、同配对不同seed集合/契约/分母、变体有分但基线缺失。未跑格也要列status；同格部分seed失败则整格标pending_audit，不展示筛选后的均值。全空骨架不出结果图。

4. 打开实际图片检查文字、基线、曲线与单位。选定主图、小型汇总表、figure.json和结果记录入库；完整预测/权重留外部。更新模块参考图与handoff，说明本轮改动、对照、风速/功率收益和退步、缺格及核验范围。缺少双目标图的改进标为未完成交付。

## 脚本具体做什么

`init_grid.py`铺出空网格；`plot_grid.py`先检查配对元数据，再按实际seed计算均值、样本标准差和配对差值，最后画D折线并保存来源。方法、场站、H都来自配置，没有固定模型白名单。

功率映射、预算和report mask按实验卡固定。上游改变需要下游重训时，双方按相同规则重训。纯功率方法的风速支路未变则保留已有对照并注明；确实不适用的目标先声明、审查，不制造分数。

## 旧评测复现

`python reporting/build.py --output-dir /external/old-report`只重画旧K&P冷启动1h/4h四图。其CSV位置、模型名单和H写死，不负责新方法；底层为 [reproduce_figures.py](../pipeline/single_farm/code/scripts_24h/reproduce_figures.py)。其他旧协议见 [结果索引](../results/README.md)。`catalog.py --check`只检查入口可达。新方法从本页上方开始，历史结果不自动升级为新协议结果。
