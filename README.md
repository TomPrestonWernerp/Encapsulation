# 扫描激光雷达多地区网格反演服务 v2.3

当前已同时封装东阳0917与衢州0920两套原算法，共用三部分输入、三数组输出、固定密钥和 Linux Docker 服务。两套模型网络结构和特征不同，由独立运行时适配器严格加载。

请求不新增 `region`。现有合同中每条雷达射线已必填 `LidarSN`，服务用该唯一设备号自动路由到对应模型，避免“区域与设备号互相冲突”。`/api/v2/model/status` 的 `input_contracts` 列出所有已部署设备号、站点及必需指标。未知 `LidarSN` 返回 422，不猜测地区。

新调用统一使用英文气象标识：temperature、relative_humidity、wind_speed、wind_direction、precipitation、pressure。各指标是否必需由所选 `LidarSN` 的 `input_contract` 决定：东阳不使用 pressure，衢州必须提供 pressure。中文名称仅保留为旧接口兼容别名，由适配层转换到原算法内部列名；同一指标不可同时提交中英文两种名称。

本轮以桌面文件“光量子雷达算法接口对接V1.2（环科）.pdf”为合同，当前可编辑实现文档为 [API.md](API.md)。`output` 下旧V2.0快照不再作为本次实现依据。

东阳 5 个真实周期与现场重跑逐值一致。衢州首个真实周期与当前交付源码在同一环境现场重跑逐值完全一致；五天各抽一个周期与随包预生成JSON比较，所有格点均在0.0001绝对容差内，null掩码差异为0。Git 不提交 `.pth` 权重，部署前须通过 manifest SHA256 检查。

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
vendor/quzhou/       0920衢州交付的19份源码，带SHA256清单
vendor/provided/     0917 config.py，留档但不直接执行
bundle_templates/   新地区模型包模板
model_bundles/      多模型根目录；dongyang/、quzhou/分别只读加载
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
curl -i http://127.0.0.1:14541/health
curl -i http://127.0.0.1:14541/ready
```

新接口/api/v2/inversions；旧/api/v1/inversions返回410，避免继续把简化物理结果冒充原模型。现有.env密钥未修改；迁移服务器只要配置相同密钥即可沿用。正式公网须HTTPS。

当前雷达路由标识：东阳 `DONGY_322100_03_03`，衢州 `ZJQZKC_330803_06_01`。站点对接编号是各模型 manifest 中的部署映射；上游编号确定后可独立更新，无需改公开请求结构。
