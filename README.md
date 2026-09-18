# 扫描激光雷达网格反演服务 v2.2

当前已封装原算法04/09的在线调用链，三部分输入、三数组输出、固定密钥、Linux Docker部署、合同校验与测试均已实现。

本次接口修订支持可变数量的空气质量/气象站点及指标，气象推荐数组并兼容旧单对象。监测项目附件仅为参考，不是完整清单或白名单。当前东阳模型按部署配置使用两个参考站、一个气象站和19维特征；缺少必需输入返回422，额外输入通过warnings提示未使用。其他地区不同网络结构需另行适配、验证。`/api/v2/model/status` 的 `input_contract` 提供当前必需输入和运行假设。

新调用统一使用英文气象标识：temperature、relative_humidity、wind_speed、wind_direction；precipitation、pressure可选。中文名称仅保留为旧接口兼容别名，由适配层转换到原算法内部列名。同一指标不可同时提交中英文两种名称；当前文档请求示例只列四项必需气象指标。

本轮以桌面文件“光量子雷达算法接口对接V1.2（环科）.pdf”为合同，当前可编辑实现文档为 [API.md](API.md)。`output` 下旧V2.0快照不再作为本次实现依据。

算法方 0917 完整包中的 `ModelTest_11.py`、`config.py`、权重、归一化、标定和遮挡资产已全部复核。服务现与该入口使用相同的四线程 CPU 路径、运行类型和距离轴。5 个真实周期在同一Windows运行环境中与现场重跑 `ModelTest_11.py` 逐字段完全一致；Linux容器对Windows基准的跨平台最大绝对误差为0.0001，坐标和null位置完全一致。这是Windows/Linux的MKL编译后端差异，不是封装逻辑差异。随包旧预生成 JSON 在少数格点与同版本当前重跑结果不同，不再作为唯一判错基准。Git 仓库不提交 `.pth` 权重，部署时须按 `model_bundle/README.md` 核对 SHA256。

## 文档入口

- [API文档与调用命令](API.md)：第三方对接看这份。
- [Linux部署命令](DEPLOYMENT.md)：服务管理员看这份。
- [算法完整流程与问题](ALGORITHM_FLOW.md)：10脚本的实际执行与服务边界。
- [转发算法方的交付清单](ALGORITHM_HANDOFF.md)：需要提供哪些训练/标定产物。
- [工程测试报告](TEST_REPORT.md)：通过了什么、尚未验证什么。

## 项目结构

```text
app/                 接口、合同校验、固定密钥、原算法适配与模型包检查
vendor/original/     0917主要算法脚本与测试入口，逐字节留存
vendor/provided/     0917 config.py，留档但不直接执行
bundle_templates/   新地区模型包模板
model_bundle/       当前东阳真实权重、归一化、标定、遮挡及清单，只读挂载
scripts/            输入包装、模型检查、静态审计、可信pickle离线转换
examples/           v2客户端；旧v1示例只供历史参考
archive/v1/         旧简化引擎的完整备份，不在新镜像中
```

在线链路：完整PPI周期 → 原04校正/特征 → 训练归一化和真实权重 → 原09网格反演 → AlphaArray/PM25Array/PM10Array。

不采集、不查询上游、不入库、不缓存拼接周期、不在线训练。调用方必须等同一PeriodId消息收齐再请求。原20251117数据是**计算结果样例**，不是RAW或权重。

## 快速启动

```bash
cp -n .env.example .env
# 编辑 .env 中 API_KEY，已有密钥可沿用
docker compose up -d --build
curl -i http://127.0.0.1:8000/health
curl -i http://127.0.0.1:8000/ready
```

新接口/api/v2/inversions；旧/api/v1/inversions返回410，避免继续把简化物理结果冒充原模型。现有.env密钥未修改；迁移服务器只要配置相同密钥即可沿用。正式公网须HTTPS。

当前部署标识为 `DONGY_322100_03_03`、`AIR_DONGYANG_ENV_BUILDING`、`AIR_GUANGSHA_COLLEGE`、`WEATHER_DONGYANG`。后三者是本服务的稳定对接标识；上游确定真实编号后只需更新 manifest、示例和对接配置并重建容器。
