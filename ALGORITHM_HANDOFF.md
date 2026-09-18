# 0917算法包复核与对接待确认项

已收到并复核“颗粒物浓度反演封装-东阳0917”中的完整推理入口、配置、预处理参数、训练归一化和权重。服务与 `ModelTest_11.py` 现场重跑的5个真实周期已在同一Windows环境中逐值对齐；Linux容器对Windows基准的跨平台最大误差为0.0001。不再需要补发算法生成代码来解决封装差异。

## 已确认并固化的口径

- 距离：输入前250门同时用于站点精调、物理积分和输出，不重采样、不换标为0～7.5km。
- 配置：`USE_SEGMENTED_INVERSION=true`，`MOLECULAR_LIDAR_RATIO=8*pi/3`，PyTorch CPU线程数为4。
- 统计量：`signal_mean/std` 保持numpy.float32，特征均值/标准差保持pickle中的Python list口径。
- 输出：角度网格500条，每条250门，Alpha/PM2.5/PM10及距离保留4位小数；只有NaN转null，有限0和负值保留。
- 重复角：保留RAW中的重复HAngle记录，与0917 `JsonRadarLoader` 一致，服务不擅自去重。

## 只剩下的对接项

1. 请平台方确认上游真实编号与 `AIR_DONGYANG_ENV_BUILDING`、`AIR_GUANGSHA_COLLEGE`、`WEATHER_DONGYANG` 的映射。这不改变算法，但会影响请求是否通过必需站点校验。
2. 请算法方确认12个未落入 `occlusion_intervals_geo` 的遮挡角是否继续使用原04的0.3km回退；当前服务已显式复制该原始行为。
3. 如要把 `reviewed_by_algorithm_owner` 改为true，请算法方对上述两项书面确认，不应为消除警告直接修改标志。

## 旧结果文件的使用限制

随包保存的部分历史JSON与同一包当前重跑的 `ModelTest_11.py` 结果存在少量差异。新鲜基准与HTTP服务完全一致，因此后续验收应保存“生成代码SHA256+模型/配置SHA256+环境+基准JSON”整套证据，不再只发一份无版本信息的输出JSON。

其他地区的站点和特征数可不同，需同时交付该地区必需站点/指标/单位、特征顺序、预处理、归一化、匹配网络和权重，再做独立数值回归。不能只修改接口字段数量就宣称新地区模型已适配。
