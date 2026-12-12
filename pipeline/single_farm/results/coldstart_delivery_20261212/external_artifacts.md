# 外部逐点产物

逐点文件在发布者桌面 wind_delivery_20261212，演示证据在 wind_seasonal_demo/demo_data.json。文件大小和 SHA256 见 external_manifest.json。

input_origins.csv 由 FlyGCL /data2/zian/kp_runs/seasonal-20261211/corr_v3.csv 的 report 子集转换日期并增加变化绝对值。three_days.csv 从同服务器目录 grid_v3.json 展开。grid_snapshots.json 对应 snap_v3.json，从 wind-extensions-20261203/gefs-grid 提取当次可用预报。31个成员平均、北侧朝上。

重新提取用该目录 extract_v3.py，源码见 ../../code/seasonal_study/extract_v3.py。默认执行 recover()、correlations()；另调用 demo() 导出两场12配置连续三天曲线。demo_data.json 为12配置完整证据包，含曲线、聚合评分、功率曲线、源场特征与耗时。取得后用 demo/wind_planner/build.py 生成离线HTML。
