# 工程与算法一致性验证报告

## 0.1.9 / 衢州1026（2026-11-02）

- 原有完整pytest：88 passed；新增1026测试：9 passed。新增覆盖资产缺失/散列不符/非有限因子/非法距离轴拒绝就绪、版本资产混用拒绝、稀疏帧null保持、训练站点保护、截断数组不能通过参考比对。
- 东阳源码与衢州0920/1026源码审计通过；1026按原始字节保留21份代码/说明，独立SHA256清单。模型两套严格加载成功，权重没有随机初始化或strict=False。
- 同一真实衢州周期 `20260827000808_252` 和指标重排变体，经交付方**原始** `ModelTester.process_one_frame` / `save_frame_json` 现场重跑，与Windows适配器逐值一致（最大误差0、null差异0）。原入口直接从1026交付pkl读取标定/训练归一化；API读取离线转换的JSON。
- Windows与随包同周期预生成JSON：最大绝对误差0.0001、超容差单元0、null差异0。Linux/amd64容器同周期：最大误差0.0001、超容差单元0、null差异0。跨运行时四位小数末位差异如实保留，未放宽原有容差。
- Linux容器HTTP预检：两模型就绪、无密钥/错误密钥401、鉴权状态200、Swagger轻量化设置保持；真实周期、指标重排、东阳联调、衢州可选缺项请求均200，均为500×250三数组。指标重排结果一致；东阳结果与warnings均与0.1.8基线完全相同。
- 交付源注释存在一项与实现不符：二维密度构造器总返回数组，无足够数据的角度因子取1；当前不会按低覆盖率触发静态兜底分支。测试以代码实际行为为准，未改动原算法。
- 配套JSON采用固定LF编码并记录散列；原始交付资产散列另见provenance。Git不提交pth、pickle或新增现场请求/响应。

生产验收：0.1.9镜像已按摘要发布，服务器候选/正式服务均通过鉴权、两模型就绪、真实周期及缺项变体HTTP验收。候选与旧0.1.8东阳结果及提示相同；正式服务与本地镜像的衢州结果在0.0001容差内、null差异0，东阳结果相同。容器healthy，`.env`校验值未变，旧模型目录保留。详见server-candidate-verification.json、server-production-verification.json和server-release.json。

证据：`output/release-0.1.9/native-reference-comparison.json`、`provided-reference-comparison.json`、`linux-reference-comparison.json`、`linux-preflight-verification.json`，以及本地pytest日志。
1026交付包没有RAW和微站工作簿，因此两次重跑属于**一个真实周期的两种排列**，不能视为两个观测周期；东阳联调使用示例站点数值，也不构成科学精度验收。下面保留旧版本历史验证记录。

验证日期：2026-09-20
基准版本：算法方交付的“颗粒物浓度反演封装-东阳0917”和“颗粒物浓度反演封装-衢州0920”完整包。

## 验收结论

当前服务已与0917包中的 `ModelTest_11.py` 在线计算口径对齐。共选取5个真实PPI周期，先直接运行0917入口现场生成基准JSON，再向Windows HTTP服务提交同一RAW、站点和气象数据。两条路径的响应都为500角度×250距离门×3结果数组，逐值完全相同：

| 周期 | Alpha最大误差 | PM2.5最大误差 | PM10最大误差 | null位置差异 |
| --- | ---: | ---: | ---: | ---: |
| 20251116000742 | 0 | 0 | 0 | 0 |
| 20251116010711 | 0 | 0 | 0 | 0 |
| 20251116020640 | 0 | 0 | 0 | 0 |
| 20251116021509 | 0 | 0 | 0 | 0 |
| 20251116022339 | 0 | 0 | 0 | 0 |

正式Linux镜像 `particle-grid-inversion-api:2.2.0` 也已构建、健康运行并调用真实周期。Linux响应相对Windows新鲜基准的坐标和null位置完全相同，三数组最大绝对误差均为0.0001。两边PyTorch版本都为2.14.0、NumPy都为2.5.2，但Windows和Linux轮子使用的MKL/编译器不同；关闭MKLDNN并开启确定性模式后仍是同等的最后一位差异。因此跨平台验收绝对容差定为0.0001，同平台要求逐值一致。

这证明封装层已忠实调用当前0917算法版本，不再存在先前由距离轴、配置和输出后处理造成的系统性差异。这是“封装忠实性”结论，不等于模型相对真实大气浓度的科学精度已验收。

## 衢州0920一致性

使用周期 `20260827000808_252`、495条真实RAW、5个训练站的同分钟数据和14华友钴新材料气象数据完成三组比较：

- 封装服务与交付源码 `ModelTest_11.py` 当前环境现场重跑：HAngle、DistanceArray、AlphaArray、PM25Array、PM10Array逐值完全一致，null位置差异为0。
- 五天各抽取1个周期与随包预生成JSON比较：5个周期共1428个格点有最后一位差异，最大绝对误差0.0001；超出容差的格点为0，null位置差异为0。
- FastAPI真实HTTP链路：`/ready` 报告2个模型，`/validate` 自动选中 `quzhou-pretrain-20260920`，`/api/v2/inversions` 返回200、500×250网格。

因此衢州封装以“当前源码现场重跑逐值一致”为主验收证据，随包旧JSON使用0.0001绝对容差。可复跑报告见 `output/quzhou-reference-comparison.json`。

## 自动化和容器验证

- `python -X utf8 -m pytest`：73项通过，1条依赖库弃用提示。
- `python -m scripts.check_bundle --directory model_bundles`：通过，同时严格加载东阳与衢州模型。
- `python -m scripts.audit_sources`：11份留存源码散列和配置符号通过。
- 0.1.6多模型Linux/amd64镜像已构建并在本机以 `127.0.0.1:14541` 健康运行。构建时Docker Hub发生连续EOF，因依赖清单未变化，本次使用已验证的2.2.0 Linux镜像作为离线依赖底座，并完整覆盖当前app、vendor、scripts、端口、健康检查和启动命令；正式Dockerfile仍保留从Python 3.12官方基础镜像完整重建路径。
- 0.1.6镜像已推送至华为云SWR `zetc/particle-grid-inversion-api:0.1.6`，远端为Docker manifest v2、linux/amd64，digest为 `sha256:06e77a13d629d40499afd83bd7b694658f9d328690b54efb0f968a5f1b22617c`。
- `/health`、`/ready`、`/docs`、`/api/v2/model/status`：均为200；版本为0.1.6，就绪引擎为 `multi-model-registry`，同时加载东阳、衢州两个模型，且确认不需要region字段。
- Linux容器真实周期 `20251116020640`：200，492条RAW原样保留，500×250三数组输出，处理约4.13秒，请求后容器空闲内存约316MiB。

## 先前不一致的根因与修复

1. 未把当前帧RAW前250门距离设给 `GridInverter.distances`，导致站点精调和物理积分使用错误坐标。已按 `TestGridInverter.set_frame()` 修复。
2. 输出曾将实际-0.24～7.23km的结果换标为0～7.5km。现在计算和输出均使用当前帧源距离轴。
3. 旧配置猜测 `USE_SEGMENTED_INVERSION=false`且分子雷达比为 `8/3`。0917 config已明确分别为 `true` 和 `8*pi/3`，模型清单已更正。
4. 射线角曾以float64参与插值。现在与0917入口一样使用float32，消除取整边界差异。
5. 旧服务额外将全零列或校正掩码改成null。现在只将NaN转为null，有限0和负值均保留。
6. 运行线程、数值类型和输出精度已统一为0917的4线程、原pickle统计量类型和4位小数。
7. 0917入口保留RAW中重复HAngle，现在API也保留，覆盖检查则基于唯一角度序列。

## 旧预生成结果说明

随0917包保存的旧JSON并不总能由同包 `ModelTest_11.py` 在当前环境重现。第一帧的新鲜基准与旧JSON仅有少量第4位小数漂移；其他部分帧在少数格点有更大差异。但对相同的新鲜基准，HTTP服务始终逐值完全一致。因此，旧JSON可用于结构联调，不能在没有生成环境和资产版本证据时单独当作当前0917的数值真值。

## 资产和源码核对

- `pretrained_combined.pth`、标定JSON和遮挡JSON与0917包SHA256一致。
- `normalization.json` 与2.3GB `processed_data.pkl` 尾部统计量逐项一致。
- 原04/09文件未改动；新增留存 `ModelTest_11.py`、新0917 `Json2Excel_01.py` 和 `config.py`，均有SHA256清单。
- 权重通过 `weights_only=True` 和 `strict=True` 严格加载，不存在随机初始化或 `strict=False` 漏加载。

## 尚待部署方确认

- 三个服务站点编号是当前稳定别名，需与上游真实编号做最终映射。
- 12个遮挡角未落入区间表，当前显式复制原04源码的0.3km回退。
- 未做目标Linux服务器的长时间并发压测、内存峰值及HTTPS反向代理验收。

服务器建议与复跑命令见 [真实输出一致性与服务器配置评估](output/真实输出一致性与服务器配置评估.md)。
