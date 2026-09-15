# Linux 部署文档

## 1. 环境要求

推荐使用 Docker 部署：

- Linux x86_64/ARM64；
- Docker Engine 24+；
- Docker Compose v2；
- 单实例建议至少 2 vCPU、2 GB 内存、2 GB 可用磁盘。

项目不需要 GPU。一次完整 491 径向、每径向约 250 个有效距离门的请求属于 CPU 计算任务；生产环境建议从 `WEB_CONCURRENCY=1` 开始压测，每增加一个 worker 预留一份独立内存。

## 2. Docker Compose 部署（推荐）

将整个 `Encapsulation` 目录复制到 Linux 服务器，然后执行：

```bash
cd /opt/particle-inversion/Encapsulation
cp .env.example .env
KEY="$(openssl rand -hex 32)"
sed -i "s|^API_KEY=.*|API_KEY=${KEY}|" .env
chmod 600 .env
docker compose config
docker compose up -d --build
docker compose ps
curl --fail http://127.0.0.1:8000/health
```

`KEY` 就是提供给第三方的固定密钥。请通过密码管理器或受控密钥通道交付，不要写入邮件正文、代码仓库、镜像或工单截图。

查看运行日志：

```bash
docker compose logs -f --tail=200 inversion-api
```

停止与重新启动：

```bash
docker compose stop
docker compose start
```

升级代码：

```bash
docker compose up -d --build --remove-orphans
```

## 3. 配置项

| 环境变量 | 必填 | 默认值 | 说明 |
|---|---:|---:|---|
| `API_KEY` | 是 | 无 | 固定 API 密钥，至少 16 字符 |
| `API_KEY_FILE` | 否 | 无 | 从 Docker/Kubernetes secret 文件读取密钥；设置后优先于 `API_KEY` |
| `BIND_PORT` | 否 | `8000` | 宿主机监听端口 |
| `MAX_REQUEST_BODY_MB` | 否 | `64` | 最大 HTTP 请求体，范围 1–1024 MB |
| `DEFAULT_MAX_RANGE_KM` | 否 | `7.5` | 默认输出最大距离 |
| `OUTPUT_PRECISION` | 否 | `3` | 浓度小数位数 |
| `WEB_CONCURRENCY` | 否 | `1` | Uvicorn worker 数 |
| `ENABLE_DOCS` | 否 | `true` | 是否开放 `/docs`、`/redoc`、`/openapi.json` |
| `FORWARDED_ALLOW_IPS` | 否 | `127.0.0.1` | 信任的反向代理地址；不要无条件设为 `*` |

修改 `.env` 后执行：

```bash
docker compose up -d --force-recreate
```

## 4. 密钥轮换

当前契约是单个固定密钥。轮换会使旧密钥立即失效：

```bash
cd /opt/particle-inversion/Encapsulation
NEW_KEY="$(openssl rand -hex 32)"
sed -i "s|^API_KEY=.*|API_KEY=${NEW_KEY}|" .env
chmod 600 .env
docker compose up -d --force-recreate
```

先通过安全渠道把 `NEW_KEY` 交付第三方，再在约定窗口重启服务。服务只比较密钥，不会在正常日志中记录请求头。

## 5. 原生 Python 部署（不使用 Docker）

需要 Python 3.11+：

```bash
cd /opt/particle-inversion/Encapsulation
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
export API_KEY="$(openssl rand -hex 32)"
export WEB_CONCURRENCY=1
python -m app
```

生产环境应使用 systemd 或其他进程管理器保存环境变量并自动重启，不要在 shell 历史中直接粘贴生产密钥。可以将密钥放入权限为 `600` 的文件，并设置 `API_KEY_FILE=/run/secrets/particle_api_key`。

## 6. 反向代理与 HTTPS

向第三方开放时必须在 API 前放置 HTTPS 反向代理或云负载均衡器，否则固定密钥可能被网络窃听。Nginx 关键配置示例：

```nginx
server {
    listen 443 ssl http2;
    server_name api.example.com;

    ssl_certificate     /etc/letsencrypt/live/api.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/api.example.com/privkey.pem;

    client_max_body_size 64m;
    proxy_read_timeout 300s;
    proxy_send_timeout 300s;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header X-Request-ID $request_id;
    }
}
```

同时建议只在防火墙开放 443，将容器端口绑定到回环地址。若使用 Compose，可把端口映射改成 `127.0.0.1:${BIND_PORT:-8000}:8000`。

## 7. 健康检查与验收

无需密钥的存活检查：

```bash
curl --fail https://api.example.com/health
curl --fail https://api.example.com/ready
```

鉴权验收：

```bash
curl -i -X POST https://api.example.com/api/v1/inversions
# 预期：HTTP/1.1 401 Unauthorized
```

完整算法验收：

```bash
export API_BASE_URL=https://api.example.com
export API_KEY='第三方固定密钥'
bash scripts/smoke_test.sh
```

成功时会生成 `output.json`，并显示 `period_id`、算法模式和两类污染物记录数。

## 8. 故障排查

- 容器反复重启：执行 `docker compose logs inversion-api`；最常见原因是未设置密钥、密钥短于 16 字符或仍使用示例值。
- 返回 401：确认请求头为 `X-API-Key` 或 `Authorization: Bearer <key>`，并确认代理没有删除该请求头。
- 返回 413：同时调大服务的 `MAX_REQUEST_BODY_MB` 和 Nginx 的 `client_max_body_size`。
- 返回 422：查看响应中的 `error.code`、`error.message` 与 `error.details`；重点核对三个输入的 `PeriodId`、数组长度和字段名。
- 请求时间过长：先保持单 worker，使用真实 491×500 数据压测；必要时增加 CPU 和 worker，并让调用方设置 300 秒以上超时。
