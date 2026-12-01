# 绘图与结果的一站式入口

贡献者提交实验卡、现有评分器产物、小型汇总表和结果记录；服务复用已有绘图，生成可读结果索引。方法允许自带脚本，但新增绘图优先扩展模块参考图。

## 一条命令生成已有参考图

`ash
python reporting/build.py --output-dir /external/new-report
`

输出到仓库外空目录，先校验结果索引，再生成四张既有参考图与输入/输出SHA256清单；不会覆盖已有发布。需要matplotlib、pandas、numpy。适用范围仅为已登记K&P冷启动1h/4h，其他协议仍走各方法入口。

## 已经可用

1. [结果总索引](../results/README.md)：按协议进入历史主图/主表，不混榜。
2. [冷启动参考图生成器](../pipeline/single_farm/code/scripts_24h/reproduce_figures.py)：读已入库风速/共同键功率表，重画1h/4h四张参考图；命令见 pipeline README。24h尚无同套图，勿补演示数字。
3. Block1绘图仍在 [scripts](../pipeline/source_transfer/code/scripts/)，FM主图入口 [summarize_full_eval](../pipeline/single_farm/code/fm_finetune/summarize_full_eval.py)，CNC [plot_results](../wind/code/wind_forecast/plot_results.py)。各按原协议运行。
4. `python reporting/catalog.py --check` 校验人工登记的结果入口；不读取数据/权重，不证明科学收益。

## 每个新结果的交付顺序

实验卡→共同评分和分母核对→结果记录→更新模块参考图→检查最终图片→模块handoff。记录模板在 Protocol/templates/result.md。贡献者承担产物完整性；审查者复算关键引用指标、按风险抽样checkpoint重放。

模块参考图固定基线/默认方法位置、方法颜色、D和H顺序、单位与误差带定义；绝对分数和配对增量一起报告。每图一份小型绘图配置，声明纳入/排除哪些结果、协议、来源表、误差带及输出。历史发布图保留，新版本有替换原因。

五模块参考图的统一长表适配和自动发布目前待实现；不能声称已经一条命令重跑全仓科学结果。现阶段一站式入口覆盖已有图表再生成与结果定位；新方法按统一规范接入已有绘图。
