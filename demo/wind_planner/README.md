# 风场预测部署方案演示

K/P×D14/30×H1/4/24共12配置，天气输入形成64种可切换组合。已有数据勾选控制区域网格、31条集合预报与功率记录，方案、曲线、评分和导出同步变化。

展示源场方向性迁移与合成配比、真实9×9天气格点、连续三天10分钟预测、QKVO LoRA及修正结构、功率曲线与独立监督对照、同场跨季三方案和耗时参考。跨场实验固定30天适配与24h，独立于侧栏本站预测预算。

曲线按观测连续性和小时均值起伏选取连续72h，两档D和三个H共用日期。每H小时重新起报，分段展示同次起报的完整预测。指标对应9–10月完整共同窗口。已验证64组合指标、曲线、导出与移动端布局。

取得外部demo_data.json后，在仓库根目录运行以下命令生成离线HTML。

    python demo/wind_planner/build.py --data /external/demo_data.json --output /external/demo.html

源码为index.html、app.js、style.css，证据包不进Git。[结果与外部产物索引](../../pipeline/single_farm/results/coldstart_delivery_20261212/README.md)。
