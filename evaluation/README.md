# 评分入口与边界

| 任务/历史协议 | 权威评分实现 |
| --- | --- |
| K&P base-fit 原xlsx协议（逐机再场内等权） | [kp_basefit.score](../power/code/kp_basefit/score.py) |
| FM 风速和历史功率评分 | [fm_finetune.evaluate](../pipeline/single_farm/code/fm_finetune/evaluate.py) |
| 物理/清洗风速配对 | [score_paired](../pipeline/single_farm/code/scripts_24h/score_paired.py) |
| 冷启动功率路线与整场汇总 | [power_route](../pipeline/single_farm/code/coldstart/power_route.py) |
| CNC 既有风速 | [wind_forecast.metrics](../wind/code/wind_forecast/metrics.py) |

不能把上述历史评分器当作同一口径。本次不修改其数值公式，不追认历史对照已通过新门槛。score_paired 的键交集也不自动证明共同人群完整或预测全有限。

新正式比较检查：相同协议和数据、起报/机组/lead键、真值、mask、单位、后处理、聚合、选轮规则；拒绝重复键、未解释的缺预测、非有限预测及零分母。记录候选/有效/排除数量。清洗改变训练输入时，report人口保持固定。

按 Protocol/consensus 审定新基准后再选择或扩展对应评分入口。已有不同协议分别出表，绘图不重算指标。报告中的整场RMSE来自逐机求和后的逐起报/目标时刻整场误差，不能平均逐机RMSE代替。
