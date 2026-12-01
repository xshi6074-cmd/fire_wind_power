# 2026-12-01 仓库整理与验收

基准 main：`b6186999a1b6428f9b9b7b4f14845405e7b405b3`。本轮变更为组织结构、协作协议候选及入口服务；没有训练新模型，没有重算历史科学结论。

## 路径迁移

| 原位置 | 当前位置 |
| --- | --- |
| parts/wind_prediction | pipeline/single_farm（跨模块方法包、文档和历史结果） |
| parts/cold_start | pipeline/source_transfer（Block1及迁移方法包、文档和历史结果） |
| 原 wind_prediction/code/kp_baseline | inputs/code/kp_baseline |
| 原 wind_prediction/code/wind_forecast | wind/code/wind_forecast |
| 原 wind_prediction/code/kp_basefit | power/code/kp_basefit |
| parts/wake | physics/wake_research（原占位方向） |
| parts/data_quality | inputs/quality_research（原占位方向） |
| parts/hardware、grid、decision | applications 中同名目录 |

完整逐文件映射见 [path-map.json](path-map.json)。五个根模块给出轮子、基线、接口、消融和交接。耦合的FM/冷启动方法及Block1暂保留完整包，通过模块入口按阶段定位；并非把所有源文件都强拆进五个目录。

迁移修复队友源码定位、功率base路径、风速包依赖和文档链接。科学数组、汇总CSV、已有图片、权重来源记录和机器provenance保留原字节；历史记录中的旧路径通过path-map解释，不伪造新训练提交。源码路径修复后哈希变化不意味着旧训练使用过新代码。

## 协议范围

[consensus](../Protocol/consensus.md) 区分用户明确与候选/未决；[contribution](../Protocol/contribution.md) 约束正式方法的基线消融和合入。方法仍可自带脚本。PR模板用于交付审查；服务器分支保护未修改。

## 已做检查

- 已运行结果目录检查：6组登记入口可读；检查不代表科学有效性。
- 新目录检查器2项反例测试通过；已有CNC契约6项测试通过，验证launcher及跨包路径。
- 迁移后已有冷启动绘图脚本成功生成1h/4h风速、功率四张图，输出在仓库外QA目录。已查看四张图：文字、单位、基线和曲线可读；风速图长标题与外置图例较密，保留原样式，未宣称达到新五模块统一样式。
- 全部Python源码进行语法解析；Markdown本地文件链接扫描并修复继承的失效路径。
- 435个原文件有逐文件迁移映射；176个非Markdown历史结果文件与基准Git对象逐字节相同，134个Python文件原字节保留，14个Python文件仅做路径/依赖定位调整。
- kp_basefit完整检查因本地无原服务器数据/运行目录未完成；不宣称完整科学重放。改用原手算检查核对评分入口。
- 原手算评分检查通过：A机组有效点3个，场内等权RMSE为2.4090284374857003（该样例是旧逐机评分协议，不冒充整场功率主指标）。
- `reporting/build.py`已从空的仓库外目录成功生成四图和输入/输出哈希清单；没有重新评分或训练。Git差异空白检查通过。

## 尚未完成的能力

五模块统一长表适配、自动参考图发布、协议统一后的单一评分器尚未实现。现有服务提供真实方法启动、评分定位、已有图表再生成、结果登记和模板，不冒称可一键运行全仓。

Block1部分入口默认向code下data/results输出；重新运行前必须隔离部署或配置仓库外位置。历史机器默认值未全局替换，先读方法说明。GEFS延迟、SCADA时间语义、风速聚合、审查分工待定；未决项影响的比较不进入共同排行榜。
