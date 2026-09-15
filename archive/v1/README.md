# 光量子雷达颗粒物浓度网格化反演 API

这是根据项目《交底书》、10 个算法脚本、PPI 样例及《模型输入输出数据清单》整理出的 Linux API 项目。服务接收同一 `PeriodId` 下的三部分 JSON 数据：

1. 雷达 PPI 原始径向信号；
2. 空气质量监测站数据；
3. 气象监测站数据。

服务输出 PM2.5 和 PM10 两套结果。每套结果均保留雷达记录的 `LidarSN`、`PeriodId`、`ScanMode`、`HAngle`、`VAngle`、`Date`，将 `DistanceArray` 截取到有效反演距离，并将 `ValueArray` 替换为对应颗粒物浓度（μg/m³）。

## 当前封装边界

原算法目录未提供其全部运行依赖：`config.py`、雷达标定产物、遮挡角文件、预训练权重、区域 A/B 强化学习权重及站点空间配置均缺失。为保证项目现在即可独立部署和调用，本封装实现了现有代码中可复现的在线主链路：

- 自动识别真实扫描角字段（兼容样例中 `HAngle` 变化、`VAngle` 固定的情况）；
- 死时间、后脉冲、背景噪声、量子效率、几何重叠和距离平方校正；
- 基于 PM2.5/PM10 比值与湿度的气溶胶类型识别；
- 动态 Lidar 比 `S` 与质量消光效率 `k` 约束；
- 地面站 PM 真值锚定的 Fernald 后向积分；
- PM2.5、PM10 全扫描径向浓度输出。

响应中的 `algorithm.mode` 固定为 `station-anchored-physics-runtime`，不会误报为已加载缺失的神经网络模型。后续取得训练权重、标定文件和原 `config.py` 后，可以在 `app/services/inversion.py` 中替换参数预测器，而无需改变 API 契约。

## 快速启动（Docker）

```bash
cd Encapsulation
cp .env.example .env
KEY="$(openssl rand -hex 32)"
sed -i "s|^API_KEY=.*|API_KEY=${KEY}|" .env
chmod 600 .env
docker compose up -d --build
curl http://127.0.0.1:8000/health
```

调用三个文件上传接口：

```bash
curl --fail-with-body \
  -H "X-API-Key: ${KEY}" \
  -F "radar_file=@examples/radar.json;type=application/json" \
  -F "air_quality_file=@examples/air_quality.json;type=application/json" \
  -F "weather_file=@examples/weather.json;type=application/json" \
  http://127.0.0.1:8000/api/v1/inversions/files \
  -o output.json
```

完整说明见 [DEPLOYMENT.md](DEPLOYMENT.md) 和 [API.md](API.md)。启动后也可访问 `http://服务器:8000/docs` 查看 OpenAPI 文档。
