[2026-12-12 完成结果与评分更正](../coldstart_delivery_20261212/README.md)。93/96管线完成，81组报告评分。下方保留原设计。

# 季节研究进行中

[季节对照与设计](season_review.html)，[部署方案demo](../../../../demo/wind_planner/README.md)。

四季固定2023年2/5/8/11月15–21日，D14/30×H1/4/24h，两场独立训练；另做同场春→夏、夏→秋的前季充分训练、零样本与适配。共96任务，GPU1/4/6最多三卡。完整秋2022→冬2023因天气缺失暂未排入。

截至本次推送仅首两格冬季D14/1h完成并验收，其余运行中。本目录为设计及描述性季节分析，不能当作全网格预测收益。实时状态为`/data2/zian/kp_runs/seasonal-20261211/status.json`，CPU功率状态为`power_status.json`。

实现见[seasonal_study](../../code/seasonal_study/README.md)。demo为规则和证据驱动的可编辑方案原型，尚未接LLM服务、自动源场检索或执行器。后续结果继续更新本目录。
