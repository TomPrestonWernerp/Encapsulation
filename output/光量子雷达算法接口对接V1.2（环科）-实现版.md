# 光量子雷达算法接口对接文档（接口 v2，实现版本 2.1.0）

## 服务范围与当前状态

本服务只做算法计算，不查询外部平台、不入库、不缓存零散周期消息。调用方必须收齐同一设备、同一 PeriodId 的全部 PPI 消息再调用。

输入仍为三个部分：radar、air_quality、weather。输出是模型计算后的 AlphaArray、PM25Array、PM10Array，三者不是RAW的三个输入通道。

算法方交付的预训练权重、训练归一化、标定和遮挡资产已经装入模型包，权重与原 `GridInversion_09.CombinedActor` 严格匹配，真实模型链路已通过本地HTTP测试。GET /health=200 只代表进程存活；GET /ready=200 表示部署资产可加载，仍不等于算法科学精度已由双方验收。

## 固定密钥

请求头二选一：

```http
X-API-Key: 你在服务器上设置的API_KEY
```

或

```http
Authorization: Bearer 你在服务器上设置的API_KEY
```

服务器和调用方使用同一个固定值，不绑定本机、不必因迁移服务器而重新生成。修改服务器密钥后，须重建容器使环境变量生效，再通知第三方更新。密钥本质上是访问凭证，不是请求内容加密；公网必须配合 HTTPS。不要把密钥放 URL、示例仓库、网页前端或日志。已在公开群聊/截图泄露的正式密钥应轮换；不要把 .env 整个发给第三方。

## 接口

| 方法/路径 | 鉴权 | 用途 |
|---|---|---|
| GET /health | 否 | 存活状态 |
| GET /ready | 否 | 模型就绪200/未就绪503 |
| GET /api/v2/model/status | 是 | 当前模型版本、运行假设及input_contract输入配置 |
| POST /api/v2/validate | 是 | 只校验输入合同，不计算浓度 |
| POST /api/v2/inversions | 是 | 三部分JSON，同步计算 |
| POST /api/v2/inversions/files | 是 | 同一合同，以三个JSON文件上传 |
| POST /api/v1/inversions（含/files） | 是 | 已停用，410，不再运行旧简化引擎 |

启用 ENABLE_DOCS=true 后可访问 /docs、/openapi.json；Swagger右上角Authorize填密钥。正式公网建议关闭这些页面。所有业务接口在读取请求体前鉴权。

## 请求JSON

以下为**结构示意，不可直接调用**：rays省略了完整周期及每条至少250门。当前部署编号可通过 `/api/v2/model/status` 查询。

```json
{
  "radar": {
    "complete": true,
    "expected_ray_count": 500,
    "rays": [
      {
        "LidarSN": "DONGY_322100_03_03",
        "PeriodId": "20251117010011_84",
        "ScanMode": "PPI",
        "HAngle": -90,
        "VAngle": 90.2,
        "Date": "2025-11-17T01:00:11+08:00",
        "DistanceArray": [
          0,
          0.03012048,
          0.06024096
        ],
        "ValueArray": [
          1200,
          1180,
          1130
        ],
        "ValueArray2": null
      }
    ]
  },
  "air_quality": [
    {
      "AirSN": "AIR_DONGYANG_ENV_BUILDING",
      "PeriodId": "20251117010011_84",
      "Date": "2025-11-17T01:00:00+08:00",
      "AirArray": [
        "SO2",
        "NO2",
        "CO*10",
        "O3",
        "PM25",
        "PM10"
      ],
      "ValueArray": [
        9,
        37,
        5,
        11,
        38,
        62
      ]
    },
    {
      "AirSN": "AIR_GUANGSHA_COLLEGE",
      "PeriodId": "20251117010011_84",
      "Date": "2025-11-17T01:00:00+08:00",
      "AirArray": [
        "SO2",
        "NO2",
        "CO*10",
        "O3",
        "PM25",
        "PM10"
      ],
      "ValueArray": [
        10,
        30,
        6,
        15,
        42,
        67
      ]
    }
  ],
  "weather": [
    {
      "WeatherSN": "WEATHER_DONGYANG",
      "PeriodId": "20251117010011_84",
      "Date": "2025-11-17T01:00:00+08:00",
      "WeatherArray": [
        "temperature",
        "relative_humidity",
        "wind_speed",
        "wind_direction"
      ],
      "ValueArray": [
        13.2,
        68,
        1.7,
        75
      ]
    }
  ]
}
```

### radar

- complete 必须为 true，代表**调用方确认完整**，不是服务自动发现的设备结束标记。
- expected_ray_count 为调用方从设备协议/消息总数获知的本周期总射线数，必须等于 rays 数量；不得用已收条数冒充预期总数。
- rays 400～2000条；全部为同一LidarSN/PeriodId/PPI；HAngle唯一、范围-90..270°，端部允许5°差、内部角度缺口≤3°，不应补造为500条。目录内491条RAW样例含3组重复角，去重后为488条。
- 同周期DistanceArray必须相同，严格递增，单位km；每条250～5000门，ValueArray同长度，有限非负值。模型只使用前250门，不自动按7.5km截断。
- ValueArray2 仅接受缺省或null；当前原算法只定义ValueArray，不能默默丢弃第二通道再称已处理。
- VAngle保留用于固定俯仰PPI检查（同周期极差≤1°），不重新解释为HAngle。
- 原始信号必须小于20,000,000，避免原50ns死时间公式奇点。全零RAW、校正后无有效信号、两站中心有效门不足时拒绝计算。
- PeriodId格式：14位起始时间 + 下划线 + 设备/周期后缀。Date是每条射线采集时间，不必全部相同；允许起始前60秒至后30分钟，拒绝跨周期误拼。该范围是接口防错边界，不证明设备周期完整。

### air_quality

空气质量站点数组，1～256条；各站AirSN唯一。每站AirArray及ValueArray各1～256项且等长，按名称匹配指标，不依赖顺序；指标名称非空、无首尾空白、长度不超过128，名称和规范化后的别名不能重复。数值必须为有限非负JSON数值，不接受null、布尔值或数字字符串。

SO2、NO2、CO、O3、PM2.5、PM10、TSP、PM1.0、VOCs均为参考项，不是完整清单，也不是字段白名单。未知指标可提交，其单位与含义由地区配置另行确认。当前已适配模型中PM2.5、PM10、SO2、NO2、O3使用μg/m³，CO使用mg/m³。PM25映射为PM2.5；CO*10或CO×10表示CO放大10倍，服务除10。每项指标的别名二选一/三选一；PM2.5与PM10同时提供时，PM2.5不得更大。

### weather

推荐气象站点数组，1～256条，各站WeatherSN唯一；兼容旧版单个对象。每站WeatherArray与ValueArray各1～256项且等长。名称规则同上，数值必须为有限JSON数值；缺测的非必需项同时省略名称和值，不得补零。

降水量、气压、相对湿度、风速、风向角度、温度仅为参考气象项，不是完整清单。若提交这些已知项：降水量mm≥0，气压hPa满足0＜值≤1200，相对湿度%为0～100，风速m/s≥0，风向角度°为0～360（来向），温度°C为-90～65。其他指标的单位由地区输入配置确认，不猜测或静默换算。

### 当前算法使用的英文指标

对外请求统一使用英文指标标识；中文仅用于文档解释。空气质量继续使用 PM2.5、PM10、CO、NO2、O3、SO2 等已有英文/化学标识。当前原模型按配置选择两个参考站，每站须提供这六项污染物；指定气象站须提供下表四项必需指标。字段顺序可变，但名称和值必须逐项对应。

| WeatherArray标识 | 中文含义 | 单位 | 当前算法要求 |
| --- | --- | --- | --- |
| temperature | 温度 | °C | 必需，-90～65 |
| relative_humidity | 相对湿度 | % | 必需，0～100 |
| wind_speed | 风速 | m/s | 必需，≥0 |
| wind_direction | 风向角度（来向） | ° | 必需，0～360 |
| precipitation | 降水量 | mm | 可选，≥0；当前模型不使用 |
| pressure | 气压 | hPa | 可选，0＜值≤1200；当前模型不使用 |

新调用请使用上述英文标识，区分大小写。服务端将英文标识映射为原算法内部列名，原算法不改动。为兼容旧调用，仍接受相应的中文旧名称；同一记录不能同时传一个指标的英文标识和中文别名。model/status 的 input_contract 对外列出英文必需指标，缺失指标提示也使用英文标识。

本版先满足当前 original-04-09 算法输入，不新增地区网络或推测尚未确定的参数。可变站点和指标的通用接收能力保留，但当前模型未使用的项目仍会在 warnings 中提示。

### 地区模型输入适配说明

站点监测项目列表仅提供参考项，并非完整清单，也不是接口字段白名单。不同地区的站点数量、站点编号、监测指标数量和种类可以不同，尚未确定的项目不在本版提前固定。

服务方在每个地区模型交付、部署和联调前，确认该地区的设备编号、必需站点、必需指标、单位、时间对齐规则、预处理方式及模型版本。通用接口保持 radar、air_quality、weather 三部分；参数“种类可变”指指标名称可变，ValueArray 仍须为 JSON 数值数组。

服务端按部署配置中的编号选择站点，按指标名称映射特征，不依赖数组顺序；不将多个站点擅自平均或合并。缺少当前模型必需站点或指标时，正式计算返回 HTTP 422（INPUT_CONTRACT_ERROR），details 列出缺失项，不补零、不使用其他站点替代。额外站点和指标可提交，当前适配器不使用的部分通过 warnings 明确提示；结构、数值和周期校验仍覆盖全部提交记录。

**当前已适配模型的限制：**现有 original-04-09 引擎仍使用部署配置中的两个参考站和一个气象站，构建19维特征。两参考站各需 PM2.5、PM10、CO、NO2、O3、SO2；指定气象站需 temperature、relative_humidity、wind_speed、wind_direction。precipitation、pressure及其他指标不是该引擎必需输入。接口能够接收更多数据，不表示现有网络会使用全部数据，或已经支持所有地区模型。

当前单个服务实例加载一个模型包，使用 LidarSN 核对适用设备，不自动为任意地区切换模型。其他网络结构需交付匹配的权重、归一化和预处理配置并完成适配、验证；内部算法变化不要求改变通用接口，但必须更新该地区模型的输入配置清单。通过鉴权接口 GET /api/v2/model/status 的 input_contract 查询当前引擎所需站点、指标、单位、网格尺寸和运行假设。

**工程保护上限：**空气质量、气象各允许1～256个站点，每站1～256项指标，名称长度1～128字符，不得为空或带首尾空白。该上限用于保护服务资源，不是已确定的地区业务数量。不能提交空数组、NaN、Infinity、null、布尔值或数字字符串作为监测值。缺测的非必需项应同时省略其名称和值，不能用0冒充观测；必需项缺测则不能完成当前模型计算。新增指标名称区分大小写，单位须在地区输入配置清单中约定，服务不会猜测或自动转换未知单位。

### 时间规则

三部分使用同一PeriodId；空气质量和气象Date均须匹配PeriodId起始时间所在**分钟**。例如20251117010011_84对应01:00分钟，不是01:08扫描结束分钟。

支持ISO日期时间（带时区会转换至UTC+8）；无时区按UTC+8解释；也支持原RAW的2025/8/1 0:05:01。不接受2025-11-17T01这样的仅小时数据。当前约定不做小时平均、最近值查找或插值。若平台只能提供小时数据，应双方先修改对接合同，不能改写小时观测时间冒充分钟观测。

### 距离政策（服务器模型配置，不由调用者选择）

1. require_native_grid：RAW前250距离必须与linspace(0,7.5,250)一致（容差0.00005km）。不一致返回422，不做偷偷插值。
2. legacy_first_250_mixed_axes：明确复现现有04/09的历史混合距离口径；前250门保留输入坐标，同时09站点精调及输出仍用内部均匀轴。响应标明此政策及警告，不可据此宣称全网格距离已统一。

当前东阳模型包采用第二种政策，因为交付源码确实取输入前250门，而交付结果使用0..7.5km输出轴。此兼容选择及其他未确认项会在状态接口中以 `reviewed_by_algorithm_owner=false` 和 `assumptions` 返回。

## 返回JSON

```json
{
  "request_id": "请求追踪ID",
  "period_id": "20251117010011_84",
  "lidar_sn": "实际雷达编号",
  "algorithm": {
    "engine": "original-04-09",
    "model_id": "dongyang-pretrain-20260706",
    "model_type": "pretrain",
    "bundle_sha256": "模型清单散列",
    "distance_policy": "legacy_first_250_mixed_axes",
    "reviewed_by_algorithm_owner": false,
    "output_mask_policy": "model-grid-invalid-v1"
  },
  "grid": {
    "angle_count": 500,
    "distance_count": 250,
    "valid_cells": 120000,
    "input_ray_count": 500,
    "distance_unit": "km",
    "alpha_unit": "km^-1",
    "pm_unit": "ug/m^3",
    "angle_coordinate": "radar",
    "yaw_angle": 84,
    "timezone": "UTC+08:00",
    "pm_decimals": 4,
    "alpha_decimals": 4,
    "angle_decimals": 2,
    "distance_decimals": 4,
    "output_axis_policy": "legacy-reference-json-labels",
    "calculation_distance_first_km": -0.24,
    "calculation_distance_last_km": 7.23
  },
  "results": [
    {
      "Date": "2025-11-17 01:00:11",
      "HAngle": -90,
      "DistanceArray": [
        0,
        0.03012,
        0.060241
      ],
      "AlphaArray": [
        0.00036,
        0.05,
        null
      ],
      "PM25Array": [
        0.18,
        25,
        null
      ],
      "PM10Array": [
        0.3,
        41.6667,
        null
      ]
    }
  ],
  "warnings": [
    "此处仅为结构示意，数值并非真实模型结果"
  ],
  "processing_ms": 1234.56
}
```

网格尺寸以grid.angle_count、grid.distance_count及实际数组长度为准。当前引擎results有500条，每条DistanceArray和三个结果Array均为250个元素，同一下标对应同一距离。输出HAngle是雷达角，不是正北地理角；地理方位角=(HAngle+yaw_angle)%360。两端-90与270按原网格保留。Date为周期起始时间，LidarSN/PeriodId位于外层，不对每条射线重复。

AlphaArray消光系数km⁻¹；PM25Array、PM10Array浓度μg/m³。三个结果数组和距离坐标的小数位由OUTPUT_PRECISION设置，当前为4；角度保留2位。grid.alpha_decimals和pm_decimals披露实际精度。

模型结果中的非有限值、负值及三项均为全零的失败列，三数组同步为null。当前不再额外覆盖04校正掩码。null不是0；valid_cells仅表示可序列化门数，不代表通过科学精度验收。

2026-09-15实测补充：参考PKL保留输入前250门的-0.24～7.23km轴，参考JSON将同组结果标注为0～7.5km。当前服务计算继续使用原始距离，外部沿用参考JSON标签，未进行空间重采样。grid.output_axis_policy及calculation_distance_first_km/last_km披露这一历史行为；其物理含义须由算法方确认。30周期数值回归尚未通过，详见output/真实输出一致性与服务器配置评估.md。

下游若需要原20251117那样的**顶层数组文件**，保存响应的results字段即可，不保存整个响应对象。

## 错误格式与重试

```json
{"error":{"code":"MODEL_NOT_READY","message":"缺少或不兼容的模型包，不能进行真实模型计算","request_id":"...","details":null}}
```

| HTTP | code | 处理 |
|---|---|---|
| 400 | INVALID_JSON / INVALID_CONTENT_LENGTH | 修复编码、重复键、NaN或非法长度 |
| 401 | AUTHENTICATION_ERROR | 提供正确固定密钥 |
| 410 | API_VERSION_RETIRED | 改用v2合同 |
| 413 | REQUEST_TOO_LARGE | 总请求默认不超过64MB，含三个上传文件 |
| 422 | VALIDATION_ERROR / INPUT_CONTRACT_ERROR | 修复数据、周期、设备/站点或距离轴，不盲目重试 |
| 429 | BUSY | 每worker一个计算槽，按Retry-After退避重试 |
| 503 | MODEL_NOT_READY | 部署资产缺失/不兼容，管理员处理后重试 |
| 500 | COMPUTATION_FAILED | 保留X-Request-ID并联系管理员 |

重复请求会重新计算，不提供持久化幂等、异步任务ID或结果查询。客户端超时不保证后台已经停止；应设置足够超时并限制重试，避免同时重发大量请求。每个worker的模型在启动时加载，更新模型包后须重建容器。

## 调用命令

Linux终端安全读入密钥；替换URL为实际HTTPS地址。不要在共享文档中放真实密钥。

```bash
read -rsp 'API key: ' API_KEY; export API_KEY; echo
API_BASE=http://127.0.0.1:8000
curl --fail-with-body "$API_BASE/api/v2/model/status" -H "X-API-Key: $API_KEY"
curl --fail-with-body "$API_BASE/api/v2/validate" \
  -H "X-API-Key: $API_KEY" -H 'Content-Type: application/json' \
  --data-binary @request.json
curl --fail-with-body --max-time 300 "$API_BASE/api/v2/inversions" \
  -H "X-API-Key: $API_KEY" -H 'Content-Type: application/json' \
  --data-binary @request.json -o response.json
```

三个文件方式：radar_cycle.json内容是包含complete/expected_ray_count/rays的对象，air_quality.json是空气质量站点数组，weather.json推荐气象站点数组（兼容旧版单对象），两类站点均可变数量，指标也可变。

```bash
curl --fail-with-body --max-time 300 "$API_BASE/api/v2/inversions/files" \
  -H "X-API-Key: $API_KEY" \
  -F radar_file=@radar_cycle.json \
  -F air_quality_file=@air_quality.json \
  -F weather_file=@weather.json -o response.json
```

已有原始RAW列表可用脚本包装（预期射线数须由调用方确认）：

```bash
python -m scripts.build_request \
  --radar /data/complete_raw.json --air /data/air_quality.json \
  --weather /data/weather.json --expected-ray-count 500 --output request.json
```

目录内联调RAW含3组重复HAngle，确认属于重复消息后可执行：

```bash
python -m scripts.build_request \
  --radar ../20250801000501_84_PPI.json --air examples/air_quality.json \
  --weather examples/weather.json --deduplicate-angles keep-first \
  --expected-ray-count 488 --output request.json
```

Python标准库客户端见 examples/client_v2.py。不要拿20251117的三结果数组当radar RAW输入；它们不包含ValueArray。
