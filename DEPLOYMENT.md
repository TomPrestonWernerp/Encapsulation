# Linux部署文档 v2

## 交付状态

源码、三部分输入/三数组输出合同、鉴权、部署文件和工程测试已实现。算法方交付的预训练权重、训练归一化、标定和遮挡资产已装入 `model_bundle`，权重严格匹配原09网络，本地真实模型HTTP链路已通过。启动后应为health=200、ready=200；若ready=503，按模型状态接口和容器日志排查。

Docker镜像不包含密钥、不包含模型权重、不包含archive/v1或测试合成资产。生产计算资产通过只读卷独立挂载。默认只绑定127.0.0.1，供本机HTTPS反向代理使用。

## 1. 环境

2026-09-18 复核：初始部署建议 4 vCPU/8GB/50GB SSD、CPU 单 worker。0917 真实周期在Windows HTTP路径约5.3～7.0秒/周期，Linux容器单帧约4.13秒。同平台结果逐值一致，Windows/Linux跨平台最大绝对误差0.0001。目标服务器仍须实测内存峰值和并发吞吐。详见[真实输出一致性与服务器配置评估](output/真实输出一致性与服务器配置评估.md)。

- Linux x86_64，Docker Engine + Compose插件；镜像采用Python3.12 CPU版本。
- 建议起始资源为4核/8GB内存；300秒客户端超时和最终吞吐须在目标机压测后确定。
- 单worker单计算槽，超出返回429。增加WEB_CONCURRENCY会复制模型及内存占用，不要未经压测无限加大。
- ARM/GPU环境本次未验证，当前CPU依赖锁定不要直接套用。
- 依赖首次下载需要访问PyPI及PyTorch CPU包源。上线前建议将已验证镜像推送到自己的镜像仓库并按digest固定。

## 2. 上传项目与配置密钥

把整个Encapsulation（不含Windows .venv）上传到服务器例如/opt/particle-api。不要上传无关1GB样例目录，不需要相邻的原算法目录，vendor已包含需要的源码。

```bash
cd /opt/particle-api
# 新环境才创建，已有 .env 不覆盖
cp -n .env.example .env
chmod 600 .env
# 编辑 .env，设置 API_KEY 为双方使用的固定密钥
nano .env
```

已有固定密钥可原样迁移，不要求重新生成。新密钥可使用：

```bash
python3 -c 'import secrets; print(secrets.token_hex(32))'
```

将生成值填入.env的API_KEY。仅将“HTTPS访问地址+密钥+API文档”通过安全渠道提供给第三方，不把整份.env交给对方。截图或公共群泄露过的正式密钥建议轮换。

.env关键字段：

| 变量 | 默认/说明 |
|---|---|
| API_KEY | 必填，至少16字符，无空白ASCII；建议32字节随机十六进制 |
| BIND_HOST | 127.0.0.1，只暴露给本机代理 |
| BIND_PORT | 8000 |
| OUTPUT_PRECISION | 三个结果数组及距离默让4位，与0917导出入口一致 |
| MAX_REQUEST_BODY_MB | 64，总请求体上限 |
| WEB_CONCURRENCY | 1 |
| TORCH_NUM_THREADS | 4，范围1～16；默认与0917 config一致 |
| ENABLE_DOCS | 新模板false；本地调试可true |
| FORWARDED_ALLOW_IPS | 默认127.0.0.1，按受信任代理实际IP配置，勿随意设* |
| MODEL_BUNDLE_DIR | 非Docker运行用；Compose内固定/models |

旧.env的DEFAULT_MAX_RANGE_KM不再参与原算法计算；v2尺寸由模型配置锁定。现有.env及真实密钥本次没有改动。

## 3. 模型包

当前 `model_bundle` 已准备完成。补充config留档在vendor/provided/config.py，服务不会直接import它执行目录创建操作。训练用的2.46GB processed_data.pkl、旧反演pkl和图片都不进入服务或镜像。

预训练模式布局：

```text
model_bundle/
  manifest.json
  pretrained_combined.pth
  normalization.json
  calibration.json
  blocked_angles.json
```

manifest已登记所有资产SHA256。完整0917 config已确认 `USE_SEGMENTED_INVERSION=true`、`MOLECULAR_LIDAR_RATIO=8*pi/3`，输入和输出均使用RAW前250门的距离轴。当前 `reviewed_by_algorithm_owner=false` 只保留两项对接待确认：服务站点别名到上游编号的映射，以及12个未落入遮挡区间的角度按原源码回退0.3km。

新地区/RL模型仍须按 `bundle_templates` 制作独立模型包并完成严格结构和科学验收，不允许缺权重时随机初始化。

算法只接受训练集原有normalization，禁止用当次输入计算新均值标准差。可信pickle转换命令见交接文档。运行服务不接收文件路径、可执行配置或上传模型。

## 4. 构建、检查与启动

```bash
cd /opt/particle-api
docker compose build
# 这一命令不会启动HTTP，仅检查真实资产；缺文件时退出码1
docker compose run --rm --no-deps inversion-api python -m scripts.check_bundle --directory /models
docker compose up -d
docker compose ps
docker compose logs --tail=100 inversion-api
curl -i http://127.0.0.1:8000/health
curl -i http://127.0.0.1:8000/ready
```

Docker HEALTHCHECK检查/ready，资产缺失时容器会显示unhealthy，而不是误显示算法可用。仍可通过/health和鉴权后的/api/v2/model/status排查。只要容器进程未崩溃，Compose不会因为unhealthy自动重启。

`/api/v2/validate` 只检查通用输入合同，不返回浓度；正式验收必须调用 `/api/v2/inversions` 并核对三数组结果。

## 5. 公网HTTPS

不要直接用HTTP在公网传密钥。可在宿主机已有HTTPS反向代理后转发到127.0.0.1:8000；以下仅为Nginx location示意，证书、域名、防火墙由服务器管理员配置：

```nginx
location / {
    client_max_body_size 64m;
    proxy_connect_timeout 10s;
    proxy_read_timeout 300s;
    proxy_send_timeout 300s;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_pass http://127.0.0.1:8000;
}
```

建议再配置每个客户的请求限流、访问IP控制和日志脱敏。当前共享固定密钥不能区分不同第三方，也不能单独撤销某一家；需要分别授权时，应另行扩展为多密钥管理。本次按单固定密钥实现。

## 6. 更新/停机

```bash
# 修改代码后
docker compose build
docker compose up -d --force-recreate
# 修改 .env 密钥或替换模型包后（先保留旧版本备份）
docker compose up -d --force-recreate
# 排查
docker compose logs --tail=200 inversion-api
# 停机；不删除宿主机模型文件
docker compose down
```

不能只docker compose restart来期待.env新值生效；必须重建容器。模型也是进程启动时加载。更新前等待正在计算的请求结束；服务没有持久化队列或断点续算。保留以前的镜像标签及模型包可用于回退，但v1不是原模型实现，不应用其结果作为v2等价回退。

## 7. 不使用Docker（Linux Python3.12）

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-model.txt
python -m pip install -r requirements.txt
# 仅加载自己管理、可信的 .env；shell source 会执行其中的内容
set -a
. ./.env
set +a
python -m scripts.check_bundle
python -m app
```

程序不自动读取.env；Compose会注入环境变量，裸Python需如上导出变量。API_KEY_FILE也可供裸进程读取受控secret文件。正式裸部署需用自己的服务管理器守护进程，不要把交互终端当长期部署方式。

## 8. 工程验证与上线验收

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
python -m scripts.audit_sources
```

tests含临时合成权重，只验证工程流程，绝不是已训练模型。实际验收应提供配对真实数据，分别检查：三个数组形状/坐标/单位、null掩码、站点结果、全网格误差、分钟对齐、多周期隔离、压力与超时、断网/重启恢复、安全日志。

本地Python、真实模型及Docker验证结果见TEST_REPORT.md。上线前仍需用同周期真实站点/气象观测做科学精度验收；示例站点数值只用于链路联调。

模型使用weights_only=True、strict=True加载，仍只应加载可信管理员提供的资产；这是缩小加载范围，不是任意模型文件安全的保证。参见[PyTorch官方torch.load文档](https://docs.pytorch.org/docs/2.14/generated/torch.load.html)。
