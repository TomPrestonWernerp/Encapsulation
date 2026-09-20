# 东阳0917/衢州0920算法流程与服务封装审计

审计范围：“颗粒物浓度反演封装-东阳0917”和“颗粒物浓度反演封装-衢州0920”的代码、配置、权重、归一化、标定/遮挡参数和测试数据。原文件未改写，东阳留存副本的SHA256在 `vendor/source_manifest.json`，衢州19份源码的SHA256在 `vendor/quzhou/source_manifest.json`。

公开接口不新增 `region`。多模型注册器先用已必填的 `LidarSN` 选中东阳或衢州适配器，再执行各自的输入选择、预处理和网络。

## 实际程序链

| 脚本 | 主要职责 | 在线服务使用方式 |
| --- | --- | --- |
| 01 Json2Excel | RAW JSON按Date排序，组合距离×角度信号 | 内存复制相同数据整理，不落Excel |
| 02 BlockedAngleAnalysis | 离线生成遮挡角 | 只读已交付JSON |
| 03 DataCorrection | 离线标定背景、后脉冲、重叠函数等 | 只读已交付标定参数 |
| 04 FeatureFusion | 前250门、信号取整、角度插值到500门；信号校正；两站19维特征与扇区信号 | 在线调用原方法 |
| 05 PseudoLabelGenerator | 差分进化生成S/k伪标签 | 不在线执行 |
| 06 PretrainModel | 训练 `CombinedActor`，产生 `pretrained_combined.pth` | 在线仅严格加载权重 |
| 08 HybridInference | 站点级混合推理和统计 | 不是网格JSON主入口 |
| 09 GridInversion | 两站参数预测、k精调、融合、约束和逐角度反演 | 在线调用原 `run_grid_inversion` |
| 10 Visualization | 极坐标图、GIF和评估CSV | 不在线执行 |
| 11 ModelTest | RAW到逐帧三数组JSON的完整测试入口 | 封装忠实性的可执行基准 |

旧版 `RLTraining_07.py` 仍在vendor留档用于架构审计，但0917包未将其作为本次预训练权重的在线推理入口。07的 `actor_head/mu_layer` 与06/09结构不同，服务不用 `strict=False` 混加载。

## 一次API请求的完整路径

1. 固定密钥鉴权，然后执行请求大小、并发和三部分合同校验。
2. 确认同一LidarSN/PeriodId/PPI周期已收齐。保留原始重复HAngle记录，与0917加载器一致。
3. 按Date排序RAW，距离和角度以float32组矩阵，信号取整，调用04原角度插值。
4. 调用04原 `RadarSignalCorrector.apply_corrections`，校正失败则停止，不以RAW冒充校正结果。
5. 从当前请求选取配置指定的两个空气站和一个气象站，按名称构建19维特征和两个扇区信号。
6. 加载训练时归一化。`signal_mean/std` 保持numpy.float32，特征均值/标准差保持Python list，与 `processed_data.pkl` 一致。
7. 以 `weights_only=True` 且 `strict=True` 加载真实权重，模型为eval模式，不在线训练。
8. 创建请求独享的 `GridInverter`，把当前RAW前250门设给 `inverter.distances`，注入当前站点特征和扇区信号，调用09原反演。
9. 将250×500的Alpha、PM2.5、PM10矩阵转成500条角度记录。输出距离为当前RAW前250门；三数组和距离保留4位，角度2位；仅NaN转null，有限0/负值保留。

服务不采集、不查询上游、不入库、不缓存拼接周期、不在线训练。重试会重新计算。

## 衢州0920运行路径

1. 保留原RAW射线顺序，将每条前250个 `ValueArray` 按最近原生角度填入250×500矩阵；与交付加载器一致，原始 `DistanceArray` 不参与该版计算。
2. 调用衢州04源码的信号校正，使用交付的背景、后脉冲、重叠函数和遮挡区间。
3. 按 manifest 选取5个区域锚点和1个气象站，为A/B/C类站分别构建18/18/16维特征。
4. 严格加载区域感知 `CombinedActor`，对A～E五个扇区预测参数并用站点PM反推精调。
5. 调用衢州09源码的区域融合、平滑、物理约束和Fernald反演，输出0～7.5km原生250门×500角度的三数组。

衢州B类锚点14华友钴新材料的交付Excel没有SO2/NO2，原特征构建器将对应两个特征固定为0。服务明确复制该版行为，不要求调用方伪造观测值。

## 当前东阳模型的固定输入

两个空气站各需PM2.5、PM10、CO、NO2、O3、SO2；一个气象站需temperature、relative_humidity、wind_speed、wind_direction。特征顺序为：PM2.5、PM10、CO、NO2、O3、SO2、Temp、RH、WS、WD、VPD、High_RH、Polluted、SO2_NO2_ratio、Hour、Is_Morning_Peak、Is_Evening_Peak、Season、WS_category。

`CO*10`/`CO×10` 先除10转为CO（mg/m³），其余污染物为μg/m³。降水和气压可接收，但当前19维模型不使用。

## 验证结论与边界

0917真实权重、RAW、站点和气象数据的5个周期已做双路径回归：同一Windows环境中HTTP结果与 `ModelTest_11.py` 现场生成的JSON逐字段相等，三数组最大误差均为0；Linux容器对Windows基准的跨平台最大误差为0.0001。随包旧JSON在少数格点与当前重跑结果不同，所以验收应使用同代码、同资产和明确运行平台现场生成的基准。

这一结论证明封装未改发算法结果，不代表模型相对真实大气颗粒物的科学精度已完成评估。具体证据见 [TEST_REPORT.md](TEST_REPORT.md) 和 [真实输出一致性与服务器配置评估](output/真实输出一致性与服务器配置评估.md)。
