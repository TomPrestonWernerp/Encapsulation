# v2对接示例

新调用的WeatherArray使用英文：temperature、relative_humidity、wind_speed、wind_direction（当前模型必需）；precipitation、pressure可选但当前模型不使用。中文指标仅作旧调用兼容，同一记录中英文别名不得重复。

client_v2.py 是当前客户端。air_quality.json 和 weather.json 是针对目录内 20250801000501_84_PPI.json 的接口联调值，只验证程序链路，不是该时刻的权威实测站点数据，不能用于科学精度验收。

先取得真实完整RAW列表及同分钟空气质量、气象站点数组（气象兼容旧单对象），再运行。站点数量和指标种类可变，必须包含已部署模型的必需输入；当前原模型仍需要配置中的两个参考站及一个气象站。附件监测项仅为参考，允许其他指标，但未使用的输入会在计算响应warnings中提示。

```bash
python -m scripts.build_request --radar /data/raw.json --air /data/air.json --weather /data/weather.json --expected-ray-count 500 --output request.json
python examples/client_v2.py request.json --validate
python examples/client_v2.py request.json --output response-v2.json
```

expected-ray-count必须等于去重后的实际射线数。当前目录的491条RAW样例含3组重复HAngle，可在确认属于重复消息后使用 `--deduplicate-angles keep-first --expected-ray-count 488` 生成联调请求。生产调用方仍应在提交前完成周期聚合和去重。调用前设置API_KEY环境变量，不要把真实密钥硬编码进客户端。

当前模型包已可加载；`validate` 只验证结构，`inversions` 才会计算三组网格。验证成功不会证明设备消息已无遗漏地发齐。
