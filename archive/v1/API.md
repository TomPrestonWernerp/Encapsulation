# API 接口文档

## 1. 基本信息

- 默认地址：`http://<host>:8000`
- API 版本：`v1`
- 数据编码：UTF-8 JSON
- 浓度单位：μg/m³
- 距离单位：km
- 角度单位：度
- 在线文档：`GET /docs`

每个响应都包含 `X-Request-ID` 响应头。调用方可传入不超过 64 个 ASCII 字符的 `X-Request-ID`，用于双方排查同一次请求。

## 2. 固定密钥鉴权

除 `/health`、`/ready` 和文档地址外，算法接口必须携带固定密钥。推荐方式：

```http
X-API-Key: <固定密钥>
```

也支持：

```http
Authorization: Bearer <固定密钥>
```

密钥不要放在 URL 查询参数中。缺失或错误时返回 HTTP 401：

```json
{
  "error": {
    "code": "AUTHENTICATION_ERROR",
    "message": "API 密钥缺失或无效",
    "request_id": "...",
    "details": null
  }
}
```

## 3. JSON 请求接口

### `POST /api/v1/inversions`

`Content-Type: application/json`

请求体由三个必需数据块和一个可选配置块构成：

```json
{
  "radar": [
    {
      "LidarSN": "DONGY_322100_03_03",
      "PeriodId": "20250801000501_84",
      "ScanMode": "PPI",
      "HAngle": -88.01,
      "VAngle": 90.2,
      "Date": "2025-08-01T00:05:01",
      "DistanceArray": [-0.24, -0.21, 0.0, 0.03],
      "ValueArray": [9, 6, 11, 4],
      "ValueArray2": null
    }
  ],
  "air_quality": {
    "AirSN": "330783002",
    "PeriodId": "20250801000501_84",
    "Date": "2025-08-01T00",
    "AirArray": ["SO2", "NO2", "CO*10", "O3", "PM25", "PM10"],
    "ValueArray": [9, 37, 5, 11, 38, 62]
  },
  "weather": [
    {
      "WeatherSN": "58558",
      "PeriodId": "20250801000501_84",
      "Date": "2025-08-01T00",
      "WeatherArray": ["降水量", "气压", "相对湿度", "风速", "风向角度", "温度"],
      "ValueArray": [0, 1008, 78, 1.7, 75, 13.2]
    }
  ],
  "options": {
    "pollutants": ["PM25", "PM10"],
    "max_range_km": 7.5,
    "output_precision": 3
  }
}
```

说明：示例为展示结构而缩短了雷达数组；实际每条径向记录至少需要 10 个距离门。`air_quality` 和 `weather` 均可传单个对象或对象数组，多站点数据会按本次请求进行聚合。

### 必需校验

- 三部分数据中的 `PeriodId` 必须完全一致；
- 一个请求内全部雷达记录的 `PeriodId` 必须一致；
- `DistanceArray` 与同条记录的 `ValueArray` 必须等长；
- 真实 PPI 样例中的可选 `ValueArray2` 可以为 `null` 或有限数值数组；该字段不参与反演并在输出中保留；
- `AirArray`、`WeatherArray` 必须分别与对应 `ValueArray` 等长；
- 空气质量必须包含 `PM25` 与 `PM10`；
- 气象数据必须包含温度、相对湿度、风速和风向角度；
- 所有数值必须是有限值，不能是 `NaN` 或无穷大；
- 相对湿度范围为 0–100，风速不能为负；
- 雷达每条记录在 0 到 `max_range_km` 之间至少保留 10 个距离门。

`CO*10` 会按原算法规则除以 10。服务会比较 `HAngle`、`VAngle` 的离散度，自动识别真实扫描角字段；两个字段始终原样保留在输出中。

### curl 调用

先把三个文件合成一个请求体：

```bash
jq -n \
  --slurpfile radar examples/radar.json \
  --slurpfile air examples/air_quality.json \
  --slurpfile weather examples/weather.json \
  '{radar:$radar[0],air_quality:$air[0],weather:$weather[0]}' \
  > request.json

curl --fail-with-body \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${API_KEY}" \
  --data-binary @request.json \
  http://127.0.0.1:8000/api/v1/inversions \
  -o output.json
```

## 4. 三文件上传接口

### `POST /api/v1/inversions/files`

`Content-Type: multipart/form-data`

表单字段：

| 字段 | 类型 | 必填 | 内容 |
|---|---|---:|---|
| `radar_file` | JSON 文件 | 是 | 雷达记录数组 |
| `air_quality_file` | JSON 文件 | 是 | 单条空气质量记录或记录数组 |
| `weather_file` | JSON 文件 | 是 | 单条气象记录或记录数组 |

调用命令：

```bash
curl --fail-with-body \
  -H "X-API-Key: ${API_KEY}" \
  -F "radar_file=@examples/radar.json;type=application/json" \
  -F "air_quality_file=@examples/air_quality.json;type=application/json" \
  -F "weather_file=@examples/weather.json;type=application/json" \
  http://127.0.0.1:8000/api/v1/inversions/files \
  -o output.json
```

该接口按默认选项同时输出 PM25、PM10，最大距离 7.5 km，小数位数 3。需要自定义 `options` 时使用 JSON 请求接口。

## 5. 成功响应

响应结构（浓度数组已缩略）：

```json
{
  "request_id": "ba8f...",
  "period_id": "20250801000501_84",
  "algorithm": {
    "name": "physics-guided-fernald-grid-inversion",
    "version": "1.0.0",
    "mode": "station-anchored-physics-runtime"
  },
  "input_summary": {
    "lidar_sn": ["DONGY_322100_03_03"],
    "scan_mode": ["PPI"],
    "scan_angle_field": "HAngle",
    "ray_count": 491,
    "air_station_count": 1,
    "weather_station_count": 1,
    "retained_distance_gates_min": 250,
    "retained_distance_gates_max": 250,
    "max_range_km": 7.5,
    "mean_signal_quality": 0.83,
    "mean_reference_distance_km": 6.42
  },
  "parameters": {
    "aerosol_type": "硫酸盐",
    "lidar_ratio_s_sr": 52.4,
    "k_pm25_m2_g": 3.3,
    "k_pm10_m2_g": 2.02,
    "reference_pm25_ug_m3": 38.0,
    "reference_pm10_ug_m3": 62.0,
    "relative_humidity_percent": 78.0,
    "temperature_c": 13.2,
    "wind_speed_m_s": 1.7,
    "wind_direction_deg": 75.0
  },
  "results": {
    "PM25": [
      {
        "LidarSN": "DONGY_322100_03_03",
        "PeriodId": "20250801000501_84",
        "ScanMode": "PPI",
        "HAngle": -88.01,
        "VAngle": 90.2,
        "Date": "2025-08-01T00:05:01",
        "DistanceArray": [0.0, 0.03, 0.06],
        "ValueArray": [0.109, 14.532, 18.617]
      }
    ],
    "PM10": ["与 PM25 相同的雷达记录结构，ValueArray 为 PM10 浓度"]
  },
  "warnings": ["..."],
  "processing_ms": 527.318
}
```

`results.PM25` 与 `results.PM10` 分别是完整雷达记录数组。输出会删除负距离门，并按 `max_range_km` 截断，因此 `DistanceArray` 通常短于输入；`ValueArray` 与新的 `DistanceArray` 始终等长。

## 6. 状态码与错误格式

| HTTP 状态 | `error.code` | 含义 |
|---:|---|---|
| 400 | `INVALID_CONTENT_LENGTH` | 请求头中的长度非法 |
| 401 | `AUTHENTICATION_ERROR` | 固定密钥缺失或错误 |
| 413 | `REQUEST_TOO_LARGE` | 请求体超过服务限制 |
| 422 | `VALIDATION_ERROR` | JSON 结构、字段类型或数组长度错误 |
| 422 | `INPUT_CONTRACT_ERROR` | 三部分 `PeriodId` 不一致或业务字段不合法 |
| 500 | `Internal Server Error` | 未预期的服务端错误；使用 `X-Request-ID` 排查 |

标准业务错误示例：

```json
{
  "error": {
    "code": "INPUT_CONTRACT_ERROR",
    "message": "雷达、空气质量和气象数据的 PeriodId 必须完全一致",
    "request_id": "4c7d...",
    "details": null
  }
}
```

## 7. 系统接口

- `GET /health`：进程存活；无需密钥。
- `GET /ready`：配置与算法就绪；无需密钥。
- `GET /docs`：Swagger UI；可通过 `ENABLE_DOCS=false` 关闭。
- `GET /openapi.json`：机器可读 OpenAPI 规范；随文档开关关闭。
