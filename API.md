# 光量子雷达算法接口对接文档（接口 v2，发布版本 0.1.9）

## 服务范围与当前状态

本服务只做算法计算，不查询外部平台、不入库、不缓存零散周期消息。调用方必须收齐同一设备、同一 PeriodId 的全部 PPI 消息再调用。

输入仍为三个部分：radar、air_quality、weather。输出是模型计算后的 AlphaArray、PM25Array、PM10Array，三者不是RAW的三个输入通道。

0.1.9 使用东阳0917与衢州1026两套模型；0920源码和适配器保留用于回滚。GET /health=200 只代表进程存活；GET /ready=200 表示所有配置模型资产均可加载。这一结论确认封装忠实性，不等于模型相对真实大气浓度的科学精度已验收。

**0.1.9 已发布（2026-11-02）：** 输入、URL、固定密钥、站点编号和别名不变，更新衢州算法及配套模型资产。原有88项测试及新增9项测试通过；Windows原入口重跑逐值一致，Linux真实周期与交付JSON在0.0001容差内，null掩码差异0。1026交付未附RAW/微站工作簿，目前是一个真实周期及兼容变体的工程验收，不是多周期科学精度验收。

1026 启用参考点共享、角度平滑及二维逐帧浓度去偏。响应的 `algorithm` 增加 `density_debiased`（布尔）、`density_debias_mode`（当前实际为 `frame2d`）、`alpha_policy`。AlphaArray 保留物理消光，PM25Array/PM10Array 采用交付算法去偏后的浓度，不能用原k将PM直接反算为Alpha。三个结果数组及单位保持原合同。源注释所称的“低有效度切换静态因子”未在当前二维构造器中触发：无足够数据的角度因子取1；接口忠实保留实际代码行为。缺失原始观测仍按原遮挡/NaN规则处理，未生成观测值。

**历史版本 0.1.8 已发布（2026-09-29）：** 保留 0.1.7 的衢州真实设备编号及实测指标缺项适配；本次仅优化 Swagger 页面展示，不改变请求合同或算法计算。调用方仍需提供当前模型要求的 5 个站点记录及各站实际可测指标；具体规则见下文，并可通过 `/api/v2/model/status` 查询。对接方的 `inversion_request(1).json` 在线上容器内部鉴权实测返回 HTTP 200、500 条结果与 17 条提示，`results` 与 `warnings` 均与本地 0.1.8 逐项一致。

线上容器已核对为0.1.9且healthy。两模型就绪、固定密钥鉴权及三个完整请求（衢州真实周期、东阳联调、衢州可选缺项变体）通过；每次返回500×250网格。线上/本地衢州最大绝对差0.0001、null差异0，东阳结果完全一致。端口14541及原密钥沿用。

### 当前部署实例（2026-11-02 更新）

| 项目 | 实际值 |
|---|---|
| 服务器 | `47.114.39.208` |
| 服务端口 | `14541` |
| HTTP基础地址 | `http://47.114.39.208:14541` |
| Swagger | `http://47.114.39.208:14541/docs`（本次部署已启用） |
| 主接口 | `POST http://47.114.39.208:14541/api/v2/inversions` |

已从本机通过公网地址验证 `/health`、`/ready`；鉴权 `/api/v2/model/status` 和衢州完整周期反演通过服务器内部访问验证，避免经公网明文传送密钥。这里的 HTTP 地址只是部署实例的直连地址，不提供传输加密。向第三方发送真实密钥和数据前，建议配置正式 HTTPS 域名与反向代理，并将其 HTTPS 地址作为对外 `BASE_URL`；本次未修改服务器上已有的 Web 服务或代理。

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
| GET /api/v2/model/status | 是 | 已部署模型、LidarSN路由及input_contracts输入配置 |
| POST /api/v2/validate | 是 | 只校验输入合同，不计算浓度 |
| POST /api/v2/inversions | 是 | 三部分JSON，同步计算 |
| POST /api/v2/inversions/files | 是 | 同一合同，以三个JSON文件上传 |
| POST /api/v1/inversions（含/files） | 是 | 已停用，410，不再运行旧简化引擎 |

启用 ENABLE_DOCS=true 后可访问 /docs、/openapi.json；Swagger右上角Authorize填密钥。自0.1.8起默认关闭大响应语法高亮、自动展开模型与接口，以降低浏览器展示完整周期结果时卡顿的概率；这不改变接口执行耗时或响应体大小。正式公网建议关闭这些页面。所有业务接口在读取请求体前鉴权。

### 模型选择（不新增 region 字段）

请求不需要也不接受额外的 `region`。`radar.rays` 中已有必填且同周期一致的 `LidarSN`，它是比“地区名”更精确的模型路由键：

| 地区 | LidarSN | 运行时适配器 | 模型 |
| --- | --- | --- | --- |
| 东阳 | `DONGY_322100_03_03` | `dongyang_0917` | `dongyang-pretrain-20260706` |
| 衢州 | `ZJQZKC_330803_06_01` | `quzhou_1026` | `quzhou-pretrain-20261026` |

服务只按 `LidarSN` 选择模型；未部署的编号返回 HTTP 422，不根据站点数、区域名或输入指标猜测。这保持原请求结构兼容，也消除 `region` 与 `LidarSN` 冲突的双重真值。后续新地区只要新增带唯一 `lidar_sn` 的模型包和适配器，不改 API 主体。

## 请求JSON

以下为**结构示意，不可直接调用**：rays省略了完整周期及每条至少250门。当前部署编号可通过 `/api/v2/model/status` 的 `models` 和 `input_contracts` 查询。下例是东阳请求；衢州仅替换雷达号并按它的 input_contract 提供 5 个站点数据，不增加地区字段。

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
- rays 400～2000条；全部为同一LidarSN/PeriodId/PPI；HAngle范围-90..270°，端部允许5°差、唯一角度序列内部缺口≤3°，不应补造为500条。0917入口保留原始报文中的重复HAngle，因此接口也不去重；expected_ray_count应包含这些原始记录。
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

对外请求统一使用英文指标标识；中文仅用于文档解释。空气质量继续使用 PM2.5、PM10、CO、NO2、O3、SO2 等已有英文/化学标识。东阳模型按配置选择两个参考站，每站须提供这六项污染物；衢州模型使用五个区域锚点，具体必需项见下文的地区模型输入适配说明。字段顺序可变，但名称和值必须逐项对应。

| WeatherArray标识 | 中文含义 | 单位 | 当前算法要求 |
| --- | --- | --- | --- |
| temperature | 温度 | °C | 必需，-90～65 |
| relative_humidity | 相对湿度 | % | 必需，0～100 |
| wind_speed | 风速 | m/s | 东阳必需；衢州14号站可选，缺失用原算法默认值；≥0 |
| wind_direction | 风向角度（来向） | ° | 东阳必需；衢州14号站可选，缺失用原算法默认值；0～360 |
| precipitation | 降水量 | mm | 可选，≥0；当前模型不使用 |
| pressure | 气压 | 按模型合同 | 东阳可选；衢州14号站可选，缺失用原算法默认值，提供时须使用训练数据原值尺度；0＜值≤1200 |

新调用请使用上述英文标识。衢州现支持 `so2`、`no2`、`VOCs`/`vocs`/`VOCS`、`pm2.5`、`pm10` 及 `humidity`（等同 `relative_humidity`）这些实际设备常用写法；同一记录不能同时传同一指标的多种别名。服务端将标识映射为原算法内部列名，原算法不改动。为兼容旧调用，仍接受相应的中文旧名称。model/status 的 input_contract 对外列出英文必需指标，缺失指标提示也使用英文标识。

东阳适配器使用 2 个参考站、19 维特征；衢州适配器使用 5 个区域锚点和 A/B/C 三种 18/18/16 维特征。通用接口保留可变站点和指标的接收能力，但每个模型未使用的项目仍会在 `warnings` 中提示。

### 地区模型输入适配说明

站点监测项目列表仅提供参考项，并非完整清单，也不是接口字段白名单。不同地区的站点数量、站点编号、监测指标数量和种类可以不同，尚未确定的项目不在本版提前固定。

服务方在每个地区模型交付、部署和联调前，确认该地区的设备编号、必需站点、必需指标、单位、时间对齐规则、预处理方式及模型版本。通用接口保持 radar、air_quality、weather 三部分；参数“种类可变”指指标名称可变，ValueArray 仍须为 JSON 数值数组。

服务端按部署配置中的编号选择站点，按指标名称映射特征，不依赖数组顺序；不将多个站点擅自平均或合并。缺少当前模型**真正必需**的站点或指标时，计算仍返回 HTTP 422（INPUT_CONTRACT_ERROR），details 列出缺失项。衢州原特征构建器有特定缺项回退，详见下文；不能将其理解为所有监测数据都可缺失。额外站点和指标可提交，当前适配器不使用的部分通过 warnings 明确提示；结构、数值和周期校验仍覆盖全部提交记录。

**东阳 input_contract：**2 个参考站各需 PM2.5、PM10、CO、NO2、O3、SO2；指定气象站需 temperature、relative_humidity、wind_speed、wind_direction。

**衢州 input_contract：**仅 5 个预训练锚点分别对应 A～E 区；其余设备无需提交，提交后不会参与当前模型计算并在 warnings 中提示。03、12（A 型）必需 PM2.5、PM10、SO2、NO2、VOCs；14（B 型）和 16、20（C 型）必需 PM2.5、PM10、VOCs。五站 PM1_0、TSP 可选：缺失时原特征构建器在对应特征位填 0，并返回 warnings；14 的 SO2/NO2 同样由原算法填 0。指定气象记录为 **14 号站**，必需 temperature、relative_humidity（也可写 humidity）；pressure、wind_speed、wind_direction 可选，缺失时原构建器分别用 101.3、2.0、180.0，返回 warnings。下表真实设备编号为首选 AirSN/WeatherSN；旧 `QZ_*` 别名仍兼容。

据对接方说明，16 号站可能提供 pressure、wind_speed、wind_direction；但当前预训练算法取 14 号站的气象数据，**不会自动拿 16 号站替换**；把 16 号数据作为额外 weather 记录提交会被忽略并提示。若希望改用 16 号实测值，需要算法方确认跨站拼接的科学有效性及 `pressure` 单位/尺度，然后更新模型输入策略并重新验收。14 号站若自行提供 pressure，则必须按训练 Excel 的原值尺度传入（样例约 99.0），服务不自动乘除 10 或 100。缺项回退虽然避免相应 422，但结果不能视为与完整训练输入等价，需算法方验收。

| 衢州角色 | 模型站点类型 | 更新后首选设备编号 |
| --- | --- | --- |
| A区锚点（14华友钴新材料） | B | `02260800014` |
| B区锚点（12建橙新材） | A | `02260800012` |
| C区锚点（03康鹏化学） | A | `02260800003` |
| D区锚点（20城市森林公园） | C | `02260800020` |
| E区锚点（16智造新城管委会） | C | `02260800016` |
| 气象源（14华友钴新材料） | weather | `02260800014`（位于独立的 `weather` 数据段） |

仅更改设备编号并不足以替代真实监测值：上述各站和气象源必须在同一周期提交对应必需指标。缺少必需项仍返回 422；仅上文明确列出的衢州可选特征会按原算法规则回退并提示。接口不根据“固定站／移动站”标签推断模型 A/B/C 类型，训练模型仍按上述五站已确定的站点类型及坐标工作。

当前单个服务实例加载多个已验证模型包。新地区需交付匹配的源码、权重、归一化、标定和预处理配置，新增独立适配器并通过数值回归；只增加站点或修改字段数量不等于模型已支持。

**工程保护上限：**空气质量、气象各允许1～256个站点，每站1～256项指标，名称长度1～128字符，不得为空或带首尾空白。该上限用于保护服务资源，不是已确定的地区业务数量。不能提交空数组、NaN、Infinity、null、布尔值或数字字符串作为监测值。缺测的非必需项应同时省略其名称和值，不能用0冒充观测；必需项缺测则不能完成当前模型计算。新增指标名称区分大小写，单位须在地区输入配置清单中约定，服务不会猜测或自动转换未知单位。

### 时间规则

三部分使用同一PeriodId；空气质量和气象Date均须匹配PeriodId起始时间所在**分钟**。例如20251117010011_84对应01:00分钟，不是01:08扫描结束分钟。

支持ISO日期时间（带时区会转换至UTC+8）；无时区按UTC+8解释；也支持原RAW的2025/8/1 0:05:01。不接受2025-11-17T01这样的仅小时数据。当前约定不做小时平均、最近值查找或插值。若平台只能提供小时数据，应双方先修改对接合同，不能改写小时观测时间冒充分钟观测。

### 距离政策（服务器模型配置，不由调用者选择）

1. require_native_grid：仅用于新模型的可选严格政策；RAW前250距离必须与模型原生轴一致。
2. source_frame_first_250：计算、站点精调、Fernald积分和输出均使用RAW当前帧前250个距离门，不做距离重采样。
3. native_grid_ignore_source_distance：按衢州 ModelTest_11 原入口将各射线前250个 ValueArray 映射到0～7.5km原生250门；原始DistanceArray只做结构校验，不参与该版模型计算。

当前东阳0917模型包采用第二种政策。例如已验证数据的前250门为-0.24～7.23km，响应 `DistanceArray` 也是-0.24～7.23km，不再换标为0～7.5km。
衢州1026模型包采用第三种政策，响应 `DistanceArray` 为0～7.5km的250个等距门。距离政策是模型入口的一部分，不由调用方传参切换。

**雷达到站点的距离不需要对方传。**衢州五个训练锚点的 `station_distance` 与 `station_azimuth` 已固定在服务端模型包配置中，由服务端用于站点精调。它们不同于每条雷达射线的 `DistanceArray`：后者仍是请求结构必填字段，当前衢州模型只做结构校验、不用其数值计算。若“移动站”实际位置发生变化，不能仅更换设备编号沿用固定距离/方位；必须由算法方重新确认坐标、距离、方位以及模型适用性后更新配置。

## 返回JSON

```json
{
  "request_id": "请求追踪ID",
  "period_id": "20251117010011_84",
  "lidar_sn": "实际雷达编号",
  "algorithm": {
    "engine": "model-test-11-compatible",
    "runtime_adapter": "dongyang_0917",
    "region_id": "dongyang",
    "model_id": "dongyang-pretrain-20260706",
    "model_type": "pretrain",
    "bundle_sha256": "模型清单散列",
    "distance_policy": "source_frame_first_250",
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

为严格对齐 `ModelTest_11.py`，只有NaN输出转为JSON `null`；算法计算出的有限零值或负值原样保留。服务不额外重套04校正掩码，也不将全零列改成null。

2026-09-18实测补充：以0917完整包的 `ModelTest_11.py` 现场生成基准，5个真实周期在Windows同环境中逐字段完全一致；Linux容器的坐标和null位置相同，三数组跨平台最大绝对误差0.0001。随包预先保存的部分JSON与同源码当前重跑结果在少数格点不同，验收时应记录生成代码、资产SHA256、运行平台并采用绝对容差0.0001，不应只依赖旧JSON。

2026-09-20衢州实测补充：周期 `20260827000808_252` 的 HTTP 封装结果与当前交付 `ModelTest_11.py` 现场重跑结果五个字段逐值完全一致。另对2026-08-27～31每日各1个周期与随包预生成JSON比较，共5个周期、null位置差异为0、超出0.0001绝对容差的格点为0。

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

Linux终端安全读入密钥。下面通过 SSH 本地隧道加密测试当前线上实例；第三方正式调用时，将 `API_BASE` 替换为后续配置的 HTTPS 地址。不要在共享文档中放真实密钥，也不要通过公网 HTTP 发送密钥。

```bash
# 在另一个终端建立隧道（需要服务器SSH权限）
ssh -N -L 14541:127.0.0.1:14541 root@47.114.39.208

# 在调用终端执行
read -rsp 'API key: ' API_KEY; export API_KEY; echo
API_BASE=http://127.0.0.1:14541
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

复跑比较默认保留RAW中的重复HAngle，与0917入口一致：

```bash
python -m scripts.build_request \
  --radar ../20250801000501_84_PPI.json --air examples/air_quality.json \
  --weather examples/weather.json \
  --expected-ray-count 491 --output request.json
```

Python标准库客户端见 examples/client_v2.py。不要拿20251117的三结果数组当radar RAW输入；它们不包含ValueArray。
