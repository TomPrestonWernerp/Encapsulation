# 工程验证报告

验证日期：2026-09-15
验证环境：Windows 主机、Docker Desktop Linux Engine 28.3.3、Docker Compose 2.39.2、Python 3.12、CPU PyTorch 2.14.0。

## 验收结论

接口封装、真实模型资产装载、固定密钥鉴权、JSON/三文件请求、Linux 镜像构建和容器内真实反演链路均已通过工程验收。容器当前运行于 `127.0.0.1:8000`，状态为 `healthy`。

本结论是工程可运行性结论，不替代算法方对下述科学口径假设及反演精度的签字确认。

## 模型包检查

- 模型编号：`dongyang-pretrain-20260706`
- 模型结构：原 `GridInversion_09.CombinedActor`
- 权重参数量：2,120,675
- 权重加载：使用 `torch.load(..., weights_only=True)`，并通过严格结构匹配
- 模型包完整性：`python -m scripts.check_bundle --directory model_bundle` 通过
- 模型包摘要：`8528596d4e62a0fb0721bc7f693c904df2ccb5fd6e31f6869cf01ac624a47b40`
- 归一化参数：从算法方 `processed_data.pkl` 尾部安全提取，没有反序列化整个 2.46 GB pickle
- 标定参数及遮挡角度：结构校验通过；共 283 个遮挡角、39 个区间

## 自动化测试

- `python -X utf8 -m pytest`：70 项通过，1 条 Starlette TestClient/httpx 弃用提示
- `python -m compileall -q app scripts tests examples/client_v2.py`：通过
- `python -m scripts.audit_sources`：通过；10 个原算法脚本共 14,380 行
- 原算法目录与 `vendor/original` 中 10 个脚本 SHA256 一致，封装没有改写算法方源码
- API 固定密钥、Bearer、鉴权先于请求解析、错误密钥 401、请求过大 413、繁忙 429、旧接口 410、模型未就绪 503 等分支均有测试覆盖
- 周期完整性、射线计数、设备/周期混入、重复角度、时区、站点/气象必需特征、额外监测项兼容、输出形状及空值同步均有测试覆盖

## Docker 与真实 HTTP 验收

- 镜像：`particle-grid-inversion-api:2.1.0`
- `docker compose build`：通过
- 容器内模型包检查：通过
- `GET /health`：200，`status=ok`
- `GET /ready`：200，`status=ready`
- 不带密钥访问 `GET /api/v2/model/status`：401
- 带密钥访问模型状态：200，模型编号正确
- `POST /api/v2/validate`：200，周期编号 `20250801000501_84`
- `POST /api/v2/inversions`：200
- `POST /api/v2/inversions/files`：200
- 两种反演方式均输出 500 个角度，每个角度 250 个距离点，并同时返回 `AlphaArray`、`PM25Array`、`PM10Array`
- 使用算法方 PPI 样例去除 3 个重复角后提交 488 条射线；有效网格数 94,302
- 容器实测 JSON 请求处理时间约 1.68 秒，三文件请求约 1.98 秒；此数据仅代表当前电脑单次 CPU 验证，不是生产性能保证

## 已知提示与待算法方确认项

1. 算法源码引用了未提供的 `USE_SEGMENTED_INVERSION`；当前按关闭分段反演处理。
2. 原 04/09 脚本存在混合距离轴口径；当前保留原程序实际行为，没有擅自统一为另一套距离轴。
3. `MOLECULAR_LIDAR_RATIO` 实际代码值为 `8/3`，与源码注释中的近似值不一致；当前以实际代码为准。
4. 12 个遮挡角在区间配置中没有映射；当前显式使用原逻辑对应的 0.3 km 回退值。
5. 接口中的雷达、空气站和气象站采用稳定英文服务编号；第三方上线前需把其业务站点编号映射到这些服务编号。
6. 算法方尚未提供同周期“真实输入 + 标准期望输出”对照集，因此已验证程序链路和输出结构，但不能宣称完成科学精度或逐值一致性验收。
7. 原校正代码对全为空的距离列会产生一次 NumPy `Mean of empty slice` 警告；结果仍按原遮挡掩码输出，接口请求成功。

这些假设已写入 `model_bundle/manifest.json`，并通过模型状态和反演响应中的 `reviewed_by_algorithm_owner=false` 暴露，不会被隐藏。算法方确认后可将该字段改为 `true`，并同步修订假设清单及模型包摘要。

## 未包含在本次本地验收中的事项

- 未连接生产服务器，也未配置正式域名、HTTPS 证书、防火墙、反向代理、监控或生产限流。
- 未做持续并发压测、长时间稳定性测试或不同地区模型精度验证。
- 未把算法方 2.46 GB 的训练中间数据打入镜像；运行服务只挂载经过校验的必要模型资产。
# 2026-09-15 真实数据验收补充

最新包装代码70项工程测试通过。30个真实周期HTTP调用30/30成功，数值一致性0/30通过；不能用工程测试通过替代算法验收。详见[真实输出一致性与服务器配置评估](output/真实输出一致性与服务器配置评估.md)及[30周期结果](output/reference-comparison-30.json)。

本次30周期复测使用包含最新包装层代码的临时本地镜像，30/30 HTTP成功，数值一致性0/30；完整统计见`output/reference-comparison-30.json`。由于Docker Hub基础镜像元数据请求偶发EOF，正式`Dockerfile`尚未完成一次全新拉取构建；目标机部署时需按正式`Dockerfile`重建，不要把临时派生镜像当作发布基础镜像。内存峰值仍需在目标机记录，不能把容器限额当作实测占用。
