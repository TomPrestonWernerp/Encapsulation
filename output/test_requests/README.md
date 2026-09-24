# 线上接口测试请求（0.1.6）

测试日期：2026-09-23。线上地址：`http://47.114.39.208:14541`；接口版本：`/api/v2`。

| 文件 | 用途 | PeriodId | 原始射线 | 站点 | 本次结果 |
| --- | --- | --- | ---: | --- | --- |
| `quzhou-reference.json` | 衢州真实周期，与原算法参考输出对照 | `20260827000808_252` | 495 | 空气质量 5、气象 1 | 校验 200，反演 200，500×250 |
| `quzhou-reordered.json` | 同一衢州周期，将各站的指标名和对应数值同步倒序，测试指标顺序无关性 | `20260827000808_252` | 495 | 空气质量 5、气象 1 | 校验 200，反演 200，与上一份完整 `results` 逐值相同 |
| `dongyang-demo.json` | 东阳完整雷达周期 + 联调站点值，测试路由和计算链路 | `20250801000501_84` | 491 | 空气质量 2、气象 1 | 校验 200，反演 200，500×250 |

三份文件均为完整请求体，可直接提交到 `POST /api/v2/validate` 或 `POST /api/v2/inversions`，不是文档中省略射线的结构示意。模型按雷达射线中的 `LidarSN` 自动选择，无需地区字段。`quzhou-reordered.json` 与 `quzhou-reference.json` 不是两个独立观测周期。

`results/quzhou-online-response.json` 和 `results/dongyang-online-response.json` 是本次经系统 OpenSSH 隧道取得的完整线上响应，便于查看实际输出字段和网格数据；它们不是请求体。

## 输出核对结论

- 公网 `GET /health`、`GET /ready`、`GET /docs`、`GET /openapi.json` 均为 200；`/ready` 报告两套模型就绪。公网缺失或错误密钥访问 `/api/v2/model/status` 均为 401。
- 经 SSH 加密转发，鉴权后的 `/api/v2/model/status` 返回东阳和衢州模型；三份请求的 `/api/v2/validate`、`/api/v2/inversions` 均为 200。三次反演输出均为 500 行，每行 `DistanceArray`、`AlphaArray`、`PM25Array`、`PM10Array` 各 250 项。
- 衢州真实周期对照 `tmp/qz-original-fresh.json`：500 行、距离轴与角度轴一致，空值位置差异 0，超过 `0.0001` 数值容差的单元 0，最大绝对差约 `0.0001`（浮点表示为 `0.0001000000000033`）。因此为**容差内一致**，不是严格逐字节相同。
- 东阳文件使用 `examples/air_quality.json`、`examples/weather.json` 中的联调值，不是该时刻的权威实测值；本次只证明接口路由、结构和完整计算链路正常，不构成东阳科学精度验收。
- 一次临时 Python SSH 转发工具在东阳重复请求上发生接收超时；服务器日志显示该请求已返回 200。改用系统 OpenSSH 端口转发后，东阳和衢州都再次完整收到了结果。这个超时不能直接归因于算法服务。

## 在本机安全复测（PowerShell）

在一个终端建立 SSH 加密转发，并保持窗口开启：

```powershell
ssh -N -L 127.0.0.1:14542:127.0.0.1:14541 root@47.114.39.208
```

在 `Encapsulation` 目录打开另一个终端。以下命令从本机 `.env` 读密钥，不把真实密钥写进测试文件；如果没有 `.env`，请自行将 `API_KEY` 设置为已分发的固定密钥。使用不同输出文件名，避免覆盖已有结果：

```powershell
$env:API_KEY = ((Get-Content -LiteralPath '.env' | Where-Object { $_ -match '^API_KEY=' } | Select-Object -First 1) -replace '^API_KEY=', '')
$env:NO_PROXY = '127.0.0.1,localhost'
python examples/client_v2.py output/test_requests/quzhou-reference.json --validate --url http://127.0.0.1:14542 --output qz-validate.json
python examples/client_v2.py output/test_requests/quzhou-reference.json --url http://127.0.0.1:14542 --output qz-response.json
python examples/client_v2.py output/test_requests/quzhou-reordered.json --url http://127.0.0.1:14542 --output qz-reordered-response.json
python examples/client_v2.py output/test_requests/dongyang-demo.json --url http://127.0.0.1:14542 --output dy-response.json
```

通过隧道打开 [Swagger](http://127.0.0.1:14542/docs) 也可以交互测试。当前公网 `14541` 仅提供 HTTP，**不要在公网 Swagger 页面输入正式密钥，也不要通过公网 HTTP 发送正式密钥或敏感观测数据**；面向第三方正式调用前应配置 HTTPS。
