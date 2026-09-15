# 原代码完整阅读与服务化审计

审计范围：算法代码目录全部 10 个 Python 文件，合计 14,380 行，含训练、命令行入口和绘图代码；另完整阅读 2026-09-04 补充的 config.py。原文件未改写；项目 vendor/original 为逐字节副本，vendor/provided/config.py 为补充配置副本。运行 `python -m scripts.audit_sources` 可复查散列、行数和缺失的配置符号。

## 结论

这是一套离线研究流水线，不是“只有输入输出接口”的现成推理包。在线服务应调用 04 的校正/特征构建和 09 的模型/网格反演，不应每次请求重新标定、生成伪标签、训练或绘图。现有 config.py 补足了大部分静态参数，但没有携带训练权重与历史标定产物，且与现有脚本存在版本差异。

旧 Encapsulation v1 的 station-anchored-physics-runtime 是简化物理计算，没有运行这些神经网络，不能作为原模型实现交付。v2 已停用 v1 计算入口，旧代码保存在 archive/v1（不进入 Docker 镜像）。旧 local_test_output.json 只是旧引擎测试结果，不作为模型验收依据。

## 10 个脚本的实际输入、调用与输出

| 脚本 | 实际过程 | 产物/在线边界 |
|---|---|---|
| 01 Json2Excel，213行 | JSON 射线列表按 Date 排序；第一条 DistanceArray 为行轴，HAngle 为列，ValueArray 为信号 | RAW Excel；在线直接在内存组矩阵，不写 Excel。其命令行入口会递归删除硬编码输出目录，不在服务执行 |
| 02 BlockedAngleAnalysis，714行 | 历史信号阈值、零/NaN比例、连续距离门判定遮挡；合并角度与距离区间，转换雷达/地理角 | blocked_angles.json；离线标定资产，不从单次请求临时估计 |
| 03 DataCorrection，3080行 | 选择洁净时段；分析背景、后脉冲、区域重叠函数与雷达常数；读站点历史数据辅助标定 | calibration_params.pkl/json；离线。其 JSON 解析并非直接支持当前射线列表，通常经01转Excel |
| 04 FeatureFusion，1675行 | 至少400个角度；取前250门、信号取整、角度线性插值到500门；遮挡→死时间→后脉冲→背景→量子效率→重叠→r²校正；两站各取±15°扇区和19维特征 | processed_data.pkl（样本与归一化统计量）；在线复用计算方法，仅用本次请求站点值和既有训练统计量 |
| 05 PseudoLabelGenerator，990行 | 过滤站点与信号质量；差分进化求 S/k；Fernald 计算拟合站点 PM，保存参数伪标签与置信度 | pretrain_data.pkl；离线训练输入，非可部署权重 |
| 06 PretrainModel，984行 | 雷达CNN与站点支路融合；独立 S 分支与 k 分支；监督训练预测归一化 S/k25/k10 | pretrained_combined.pth；推理可选择预训练模式 |
| 07 RLTraining，774行 | 定义另一套 actor_head/mu_layer 网络；以浓度/物理奖励训练区域A/B | model_A.pth/model_B.pth；与06/08/09架构不一致，不能直接接入当前09 |
| 08 HybridInference，1293行 | 加载06架构模型；按站点扇区预测参数；单角度反演与站点距离±5门均值；偏差大时精调k | 站点级参数/浓度 CSV、统计与图；不是网格JSON。09不依赖08输出，而是独立重复站点精调 |
| 09 GridInversion，3181行 | 两站网络预测→站点k精调→物理权重融合→保护区角度平滑→物理约束→逐角度Fernald/斜率/分段反演 | alpha_grid、pm25_grid、pm10_grid，矩阵为距离×角度；离线存PKL/CSV，服务转为射线JSON |
| 10 Visualization，1476行 | 读09结果绘极坐标三图、GIF；提取站点时间序列、小时平均与误差评估 | 图片/GIF/CSV，不是在线计算必要步骤。当前 plot_single_frame 不再次应用遮挡掩码 |

## 一次在线请求的实际路径

1. 固定密钥鉴权 → 请求大小/并发限制 → 三部分结构与完整周期检查。
2. 严格匹配设备、气象站及两个参考站编号；检查训练资产和版本。
3. 按01/04口径组 RAW 矩阵，取前250门、取整、原04方法角度插值。
4. 原04 `RadarSignalCorrector.apply_corrections` 校正；失败时停止，禁止使用其异常分支返回的未校正信号。
5. 原04 `StationFeatureBuilder.build_features` 构造两站19维特征；`SectorSignalExtractor` 提取两扇区。
6. 加载训练时归一化统计量。原09 `CombinedActor` 严格加载真实权重，eval 模式，不在线训练。
7. 创建请求独享 `GridInverter`。只将磁盘 processed_data.pkl 查找方法替换为本次已验证的站点数据；调用原 `run_grid_inversion`。
8. 将三个250×500矩阵按角度转置为500条记录，返回AlphaArray、PM25Array、PM10Array。结果非有限值、负值及三项均为全零的失败列设为null，不再重套04校正掩码。当前结果和距离精度4位、角度2位；外部距离沿用参考JSON的0～7.5km标签，内部仍使用原始前250门。此为历史导出兼容行为，尚未通过数值一致性验收，详见output/真实输出一致性与服务器配置评估.md。

服务没有数据库、上游查询、轮询、周期缓存或历史结果缓存。重试是重新计算，不是任务查询。

## 19维特征与单位

顺序固定：PM2.5、PM10、CO、NO2、O3、SO2、Temp、RH、WS、WD、VPD、High_RH、Polluted、SO2_NO2_ratio、Hour、Is_Morning_Peak、Is_Evening_Peak、Season、WS_category。

`CO*10`/`CO×10` 先除10转为 CO（mg/m³）；其余污染物 μg/m³。降水与气压虽按原输入清单接收，原19维特征没有使用。不能把两个站点所有数据平均成一条，更不能以缺失值补0代替真值。分钟级对齐规则由最新聊天要求引入，区别于原04离线按小时查找的实现。

## 必须向算法方明确的差异

1. **配置版本不齐**：补充 config.py 没有09导入的 `USE_SEGMENTED_INVERSION`。03命令行入口另引用缺失的 `RADAR_DATA_DIR_8_10` 和 `ATMOSPHERE_DATA_DIR_8_10`。后两者不影响本服务在线路径；前者必须确认 true/false 或提供配套新版09。
2. **v6说明与09实际逻辑不同**：新配置写“统一使用站点PM反推法，不再区分斜率法”；现有09仍有核心区±5°、过渡区±5～10°、其他区斜率/分段。说明文字不能替代新版算法实现。
3. **网络结构不一致**：06/08/09使用 station_S_fc/S_head/k_head；07使用 actor_head/mu_layer/log_std，且 forward 返回(mu,std)。07严格加载06权重与09严格加载07权重都不匹配。不能用 `strict=False` 掩盖未加载参数。07环境还将二维sector_signal传入按一维写的Fernald逻辑，训练全流程需算法方修正/提供配套版本。
4. **分子参数存在代码/注释矛盾**：config 的 `MOLECULAR_LIDAR_RATIO = 8.0 / 3.0` 实际为2.6667，注释写“约8.44”。模板按代码实际值登记，没有擅自乘π；需作者确认与训练权重一致的真实定义。09又硬编码 alpha_mol_km=3.6e-4，与config的 MOLECULAR_EXTINCTION_1550NM 不同，不可宣称完全来自配置。
5. **距离轴混用**：04不裁去负距离，只取前250门；09 `self.distances` 用 linspace(0,7.5,250)，但部分分支使用 radar_data.distances。8月1日 RAW 首250门为 -0.24..7.23km；11月示例结果为0..7.5km、250点。30m间隔250点从0开始应到7.47，而linspace含两端间隔约30.1205m。两个政策见 API.md，均不偷偷重采样，也不承诺复现11月输出。
6. **注释不等于执行**：09头部写核心范围精调，实际精调取中心单角度并在站点距离±5门平均；04有效信号重叠校正统一用 r0_other；03的雷达常数未被04在线链路使用。服务保留实际执行逻辑，不能按标题另写一套公式。
7. **无效值处理**：09会在一些失败分支填0，或把NaN转小正值；v2输出层恢复校正掩码并统一null。这是明确披露的质量标识变更，不是替代算法。有效网格数值除指定精度取整外不再修改。

## 20251117 文件夹是什么

已提供的样例结构为 Date/HAngle/DistanceArray/AlphaArray/PM25Array/PM10Array；是计算后的网格结果，不是原始输入，也不是训练权重。聊天确认这三个Array就是此前笼统说的 valuearray1/2/3。单文件500角度×250门。原09保存PKL而非此JSON，故仅从结果文件不能确认其生成版本；需配对同周期 RAW、两站、气象、模型及配置做数值回归。

## 验证边界

工程测试使用临时目录里的合成输入和明确标识的非训练权重，覆盖真实04/09方法调用、输出序列化、错误拒绝与鉴权。这些测试资产不在 model_bundle，不进入镜像，不能用作精度验证或生产部署。模型包检查通过也只说明可加载；上线前仍需算法方提供配对真实样本与误差容限验收。
