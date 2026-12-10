# 数据来源与许可（Data Sources）

> 原则：每个进入特征表/训练/评测的数据集，都记录**原始来源、版本、许可、本地路径、获取方式**。
> 机器可读版本：`data/data_sources.csv`。

---

## 1. 场站 SCADA

| 数据集 | 内容 | 原始来源 | 版本 | 许可 | 本地路径 | 备注 |
|---|---|---|---|---|---|---|
| **Kelmarsh** | 6 × Senvion MM92，12.3 MW，10 min，2016–2024 | Zenodo: https://doi.org/10.5281/zenodo.16807551 | v4 | CC-BY-4.0 | `data/raw/kelmarsh/`、`data/cleaned/kelmarsh/` | 二级 SCADA（Greenbyte）；无 NWP；本实验用 2023 |
| **Penmanshiel** | 14 台（WT03 缺失，13 台可用），Senvion MM82，28.7 MW，10 min，2016–2024 | Zenodo: https://doi.org/10.5281/zenodo.16807304 | v3 | CC-BY-4.0 | `data/raw/penmanshiel/`、`data/cleaned/penmanshiel/` | 本实验用 2023 |
| **La Haute Borne** | 4 × Senvion MM82，8.2 MW，10 min，2014–2015 | ENGIE Open Data（原门户）；OpenOA 镜像: https://github.com/NatLabRockies/OpenOA `examples/data/la_haute_borne.zip` | OpenOA main（2026-12 下载） | Etalab 2.0（与 CC-BY-4.0 兼容） | `data/external/lahauteborne/`、`data/cleaned/lahauteborne/` | 原始门户 `opendata-renewables.engie.com` 已不稳定；用 OpenOA 镜像 |
| **EDP Portugal** | 4 台（T01/T06/T07/T11），10 min，2016 | Zenodo: https://doi.org/10.5281/zenodo.17668278 | v1（2016） | CC-BY-4.0 | data/external/edp/、data/cleaned/edp/ | 无布局/经纬度，NWP 待补 |
| **GEFCom2014 Wind** | 10 个风区，逐时，归一化出力 + NWP U/V 10/100m | GEFCom2014: https://doi.org/10.1016/j.ijforecast.2016.02.001 | 竞赛公开版 | 竞赛/公开数据 | data/raw/gefcom2014/、data/cleaned/gefcom/ | 无布局/坐标，无实测风速 |
| **Hill of Towie** | 21 × Siemens SWT-2.3-VS-82，2.3 MW，10 min，2023 | Zenodo: https://doi.org/10.5281/zenodo.22662930 | v2.1.0 | CC-BY-4.0 | data/external/hill_2023.zip、data/cleaned/hill_of_towie/ | 有坐标/布局；无 NWP |
| **SDWPF** | 134 × 1.5 MW（Sinovel SL1500/82，风轮 82.9 m，轮毂约 80 m），10 min，2020-01–2022-01 | SDWPF / Baidu KDD Cup 2022: https://arxiv.org/abs/2208.04360 | KDD Cup 2022 发布版 | 竞赛条款（**待核实，不复分发**） | `data/raw/sdwpf/`、`data/cleaned/sdwpf/` | 含 `Wspd_w` 天气场；经纬度/轮毂待补 |

> K/P 的“2023 年清洗数据”是从上述 Zenodo 原始文件按本项目 QA 流程生成；清洗规则见 `docs/` 与 `src/block1/qa/`。

---

## 2. 气象 / NWP

| 数据集 | 内容 | 来源 | 许可 | 本地路径 | 备注 |
|---|---|---|---|---|---|
| **ERA5** | 10 m/100 m 风、2 m 温、地面气压、湿度等，逐时 | Copernicus CDS: https://doi.org/10.24381/cds.adbb2d47；下载经 Open-Meteo Archive API | Copernicus Licence | `data/raw/era5/openmeteo_*_2016_2024.parquet` | 用于剪切、密度、LHB/SDWPF 迁移的公共 NWP |
| **GEFS** | 00Z 31 成员，u/v/t/p，3 小时，2023 | NOAA NCEP GEFS，AWS Open Data `noaa-gefs-pds` | NOAA open data | `data/kp_contract/gefs/` | K/P 的 `W_NWP_ERROR`；+7 h 可用性假设 |
| **SDWPF 天气场** | `Wspd_w`/`Wdir_w`/`T2m`/`Sp`/`RelH` | SDWPF 数据包 | 同上（竞赛条款） | `data/raw/sdwpf/sdwpf_2001_2112_full.parquet` | 作为 SDWPF 的 NWP 代理 |

---

## 3. 地理 / 地形 / 土地覆盖

| 数据集 | 用途 | 来源 | 许可 | 本地路径 | 备注 |
|---|---|---|---|---|---|
| **Open-Meteo Elevation API** | 5×5 网格高程、坡度、TRI | https://open-meteo.com/en/docs/elevation-api （底层 Copernicus DEM） | 免费 API，署名 | 运行时请求，无本地缓存 | 约 2 km 网格、25 点，非完整 DEM |
| **OpenStreetMap** | 土地覆盖比例、粗糙度 z0 | © OpenStreetMap contributors，Overpass API `https://overpass-api.de/api/interpreter` | ODbL 1.0 | `data/geo/osm_*.json` | 5 km 半径；类别为 landuse/natural |
| **Natural Earth** | 离岸距离 | https://www.naturalearthdata.com/ `ne_10m_coastline` | Public Domain | `data/geo/ne_10m_coastline.geojson` | 10m 海岸线，最近距离 |

---

## 4. 物理仿真 / 基础模型

| 资源 | 用途 | 来源 | 许可 | 备注 |
|---|---|---|---|---|
| **PyWake** | Jensen 尾流、场站物理表 | https://github.com/DTUWindEnergy/PyWake | MIT | `data/physical/_summary.csv` |
| **FLORIS** | 尾流对照表 | https://github.com/NREL/floris | Apache-2.0 | `_summary_floris.csv` |
| **Chronos-2** | 时序基础模型 | https://github.com/amazon-science/chronos-forecasting | Apache-2.0 | `amazon/chronos-2@29ec3766` |
| **TimesFM 2.5** | 时序基础模型 | https://github.com/google-research/timesfm | Apache-2.0 | `google/timesfm-2.5-200m-transformers@5a9806b9` |
| **TimesFM 3.0** | 时序基础模型 | https://github.com/google-research/timesfm | Apache-2.0 | `google/timesfm-3.0-pytorch@6455822f...` |

---

## 5. 使用规则

1. **不复分发** SDWPF 原始数据；论文只放聚合结果与代码。
2. K/P、LHB 的原始 SCADA 不进入 git；仓库只放清洗脚本、特征表、聚合指标。
3. 任何图表/表格若用了上述数据，在图注或表注写“数据来源：见 `docs/data_sources.md`”。
4. 新增数据必须先补 `data/data_sources.csv` 一行，再进入特征表。
