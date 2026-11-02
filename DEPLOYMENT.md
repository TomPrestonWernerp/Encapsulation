# Linux部署文档 v2

## 当前线上版本0.1.9 / 衢州1026（2026-11-02，已发布）

代码分支 `release/quzhou-1026-0.1.9`，镜像目标
`swr.cn-east-3.myhuaweicloud.com/zetc/particle-grid-inversion-api:0.1.9`。
依赖版本未变，使用 `Dockerfile.release-0.1.9` 从已验证0.1.8不可变摘要增量构建。
已按GitHub新分支推送→镜像构建/本地验收→华为云推送→服务器候选验收→单服务切换顺序完成。
镜像构建源码提交为 `69a388fb157754b5faa3803fd439f3943c9c0550`；运行时依赖未变。
实际不可变镜像：
`swr.cn-east-3.myhuaweicloud.com/zetc/particle-grid-inversion-api@sha256:812022b6944df44304c78017e4a14bc3adc78af05abe1d92d574d5c9ffbdb070`。

服务器工作目录 `/opt/Encapsulation`；仅重建 `inversion-api`。新模型只读挂载源为
`/opt/Encapsulation/releases/0.1.9/model_bundles`，旧 `model_bundles` 未覆盖。
原Compose备份：`/opt/Encapsulation/archive/release-0.1.9-20261102-144312/docker-compose.yml`。
密钥文件校验值未变，原0.1.8镜像及模型保留。候选与线上真实请求验证均通过，容器healthy。
标准衢州请求返回500行/3条提示，可选缺项兼容变体返回500行/17条提示；
与本地Linux镜像比较，衢州最大绝对差0.0001且null差异0；东阳结果/提示与0.1.8基线一致。

回滚命令（只恢复目标服务）：
```bash
cd /opt/Encapsulation
cp -p /opt/Encapsulation/archive/release-0.1.9-20261102-144312/docker-compose.yml ./docker-compose.yml
docker compose -f /opt/Encapsulation/docker-compose.yml --project-directory /opt/Encapsulation up -d --no-build --no-deps --force-recreate --timeout 180 inversion-api
curl -fsS http://127.0.0.1:14541/health
curl -fsS http://127.0.0.1:14541/ready
```
回滚镜像/模型保留并已核对；本次没有执行实际回滚切换演练。
服务器旧版Docker的容器停止参数使用 `docker stop -t 180`；`docker stop --timeout` 不受支持。

本次必须同时更新代码和衢州模型包，不能只替换镜像。1026权重SHA256：
`67924ef86fd43cd8319cd68bfe412d9e3b1695ce2ffb8b4e5a72b9c3cb1335da`。
配套JSON：manifest、normalization、calibration、blocked_angles、density_radial_profile，
来源见 `model_bundles/quzhou/provenance.json`。训练归一化来自
`processed_data.pkl:metadata.normalization`，不是训练指标 `pretrain_stats.json`。

模型采用独立版本目录部署，保留旧 `model_bundles` 和旧镜像。先在服务器回环地址启动候选容器，
通过两模型就绪、鉴权、真实周期、可选缺项请求及东阳0.1.8输出对照后，
备份原Compose，再仅切换 `inversion-api` 的镜像摘要和模型挂载源。
重建使用 `--no-build --no-deps --force-recreate --timeout 180`，为在途请求保留退出时间。
不得覆盖 `.env`，不得对服务器其他服务运行 `down` 或镜像清理。

本地及生产验收记录：88项现有测试+9项新增测试通过；Windows原入口重跑逐值一致；
Linux容器与交付参考JSON在0.0001绝对容差内，null差异0；东阳结果/提示与0.1.8一致。
1026包缺少RAW和微站工作簿，目前仅能复用一个可配对真实周期及兼容变体，
不代表已完成多周期或科学精度验收。细节见 TEST_REPORT.md 和 output/release-0.1.9。

## 交付状态

源码、三部分输入/三数组输出合同、鉴权、部署文件和工程测试已实现。东阳0917与衢州1026的预训练权重、训练归一化、标定和遮挡资产分别放在 `model_bundles/dongyang` 和 `model_bundles/quzhou`，衢州另含配套密度修正JSON。两套权重均按各自网络结构严格加载。启动后应为health=200、ready=200；任一已配置模型加载失败时ready=503。

Docker镜像不包含密钥、不包含模型权重、不包含archive/v1或测试合成资产。生产计算资产通过只读卷独立挂载。默认只绑定127.0.0.1，供本机HTTPS反向代理使用。

## 历史线上版本：0.1.8（2026-09-29）

服务器 `47.114.39.208` 的服务目录仍为 `/opt/Encapsulation`，仅重建 Compose 服务 `inversion-api`，监听公网 `14541`。当时镜像为 `swr.cn-east-3.myhuaweicloud.com/zetc/particle-grid-inversion-api:0.1.8`，不可变摘要为 `sha256:5e1810195cd9af305a2d66234ac9245d18fbc9543a255b0e3855922f6646c402`。0.1.8 仅修改 Swagger 页面设置和应用版本；模型权重只读卷、`.env`、其他服务均未修改。

上线前原 Compose 备份：`/opt/Encapsulation/archive/release-0.1.8-20260929-021000/docker-compose.yml`；原 `particle-grid-inversion-api:0.1.7` 镜像标签仍保留。需要回退时，仅将此备份复制回 `/opt/Encapsulation/docker-compose.yml`，随后运行 `docker compose -f /opt/Encapsulation/docker-compose.yml --project-directory /opt/Encapsulation up -d --no-build --no-deps --force-recreate inversion-api`；不要执行 `down` 或清理其他容器。

上线验收：目标容器 `healthy`，公网 `/health` 返回版本 `0.1.8`，`/ready` 返回两套模型就绪；服务器内部鉴权 `/api/v2/model/status` 返回 HTTP 200，实际 `inversion_request(1).json` 返回 HTTP 200、500 条结果、17 条提示，`results` 与 `warnings` 的 SHA256 均与本地 0.1.8 一致。公网 `/docs` 已确认采用轻量化展示设置。此验收说明部署及接口输出一致，不代表模型科学精度已验收。

公网地址目前是明文 HTTP。正式向第三方传输密钥和数据前，应配置 HTTPS 或等效加密通道；本次未修改现有代理、域名或其他服务。

## 历史线上版本：0.1.7（2026-09-28）

服务器 `47.114.39.208` 的服务目录为 `/opt/Encapsulation`，Compose 仅更新了 `inversion-api`，监听公网 `14541`。当时镜像为 `swr.cn-east-3.myhuaweicloud.com/zetc/particle-grid-inversion-api:0.1.7`，发布时的不可变摘要为 `sha256:54f14b54ecd9497d9ecc8f0654b1b2ca63a6aece885b42c73b9e68d843ddd07c`。模型权重仍保存在原只读卷；仅更新了衢州 manifest 的真实设备编号映射与说明文件，`.env` 和其他服务未修改。

上线前备份位于 `/opt/Encapsulation/archive/release-0.1.7-20260928-161933`，包含原 Compose 配置和衢州 manifest、README；原 `particle-grid-inversion-api:0.1.6` 镜像标签仍保留。回退时仅恢复这三个文件，再运行 `docker compose up -d --no-build --no-deps inversion-api`，无需执行 `down` 或清理其他容器。

上线验收：容器 `healthy`，公网 `/health` 返回版本 `0.1.7`，`/ready` 返回两套模型就绪，鉴权 `/api/v2/model/status` 返回两套模型；对接方实际 `inversion_request(1).json` 通过公网接口返回 HTTP 200，衢州周期 `20260926175543_252` 输出 500 条结果、17 条提示。此验收说明接口运行和请求兼容，不代表第三方已完成科学精度验收。

公网地址目前是明文 HTTP。正式向第三方传输密钥和数据前，应配置 HTTPS 或等效加密通道；本次未修改现有代理、域名或其他服务。

## 首次部署记录：0.1.6（2026-09-23，历史）

本次已在指定服务器的 `/opt/Encapsulation` 单独部署 `inversion-api`，没有停止、重建或删除已有服务。服务器原先没有 Docker；本次安装 Docker Engine 24.0.9 与 Compose 插件 2.26.1。该实例 `.env` 中 `BIND_HOST=0.0.0.0`、`BIND_PORT=14541`、`ENABLE_DOCS=true`，仅此实例覆盖下文的默认本机绑定与文档关闭设置。固定 API 密钥保存在该目录的 `.env`（权限 0600）；不要把整个文件交给第三方。

本次从华为云 SWR 按不可变摘要拉取 `swr.cn-east-3.myhuaweicloud.com/zetc/particle-grid-inversion-api@sha256:06e77a13d629d40499afd83bd7b694658f9d328690b54efb0f968a5f1b22617c`，本机标记为 `particle-grid-inversion-api:0.1.6` 供现有 Compose 文件使用；模型权重独立保存在只读挂载的 `model_bundles`。已验证容器 healthy、本机 `/health=200`、`/ready=200`、鉴权模型状态返回两套模型，以及衢州 495 射线完整周期返回 500 条结果，与参考输出比较无超出容差的值、无空值掩码差异。

```bash
cd /opt/Encapsulation
docker compose ps
docker compose logs --tail=100 inversion-api
curl -fsS http://127.0.0.1:14541/health
curl -fsS http://127.0.0.1:14541/ready
# 只重建本项目的服务；不操作服务器其他容器
docker compose up -d --no-build --no-deps inversion-api
```

直连地址为 `http://47.114.39.208:14541`，Swagger 为 `/docs`。首次部署时外网验证尚未通过；2026-09-28 的 0.1.7 发布已从本机通过公网地址完成外网调用验证。公网 HTTP 不会加密 API 密钥，不应直接作为第三方正式调用地址；第三方接入前应配置 HTTPS 反向代理或等效加密通道。未擅自修改现有 80/443 代理、域名或云安全组。

## 1. 环境

2026-09-20 复核：初始部署建议 4 vCPU/8GB/50GB SSD、CPU 单 worker。东阳周期约5.3～7.0秒，衢州本机真实周期约4～9秒（含接口序列化时间）。两套模型同时常驻会高于单模型内存，目标服务器仍须实测内存峰值和并发吞吐。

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
| BIND_PORT | 14541 |
| OUTPUT_PRECISION | 三个结果数组及距离默让4位，与0917导出入口一致 |
| MAX_REQUEST_BODY_MB | 64，总请求体上限 |
| WEB_CONCURRENCY | 1 |
| TORCH_NUM_THREADS | 4，范围1～16；默认与0917 config一致 |
| ENABLE_DOCS | 新模板false；本地调试可true |
| FORWARDED_ALLOW_IPS | 默认127.0.0.1，按受信任代理实际IP配置，勿随意设* |
| MODEL_BUNDLE_DIR | 非Docker运行用；Compose内固定/models |

旧.env的DEFAULT_MAX_RANGE_KM不再参与原算法计算；v2尺寸由模型配置锁定。现有.env及真实密钥本次没有改动。

## 3. 模型包

当前 `model_bundles` 下已准备两个模型包。服务不执行模型包内的 Python 配置，只读取本地受信任 manifest/JSON/权重并校验SHA256。东阳和衢州的巨型训练pkl、全量RAW、Excel和图片都不进入服务或镜像。

预训练模式布局：

```text
model_bundles/
  dongyang/
    manifest.json
    pretrained_combined.pth
    normalization.json
    calibration.json
    blocked_angles.json
  quzhou/
    manifest.json
    pretrained_combined.pth
    normalization.json
    calibration.json
    blocked_angles.json
```

manifest已登记所有资产SHA256。东阳使用RAW前250门的源距离轴；衢州按原 ModelTest_11 入口使用0～7.5km原生250门。两个模型包的 `reviewed_by_algorithm_owner=false` 表示英文站点别名到上游真实编号的映射仍待联调确认，不影响当前算法数值回归。

新地区仍须制作独立模型包、声明唯一 `lidar_sn` 和 `runtime_adapter`，并完成严格结构与数值验收。启动时会拒绝重复 `lidar_sn`；不允许缺权重时随机初始化或 `strict=False` 加载。

算法只接受训练集原有normalization，禁止用当次输入计算新均值标准差。可信pickle转换命令见交接文档。运行服务不接收文件路径、可执行配置或上传模型。

## 4. 构建、检查与启动

已发布的 Linux/amd64 镜像：

```text
swr.cn-east-3.myhuaweicloud.com/zetc/particle-grid-inversion-api:0.1.9
sha256:812022b6944df44304c78017e4a14bc3adc78af05abe1d92d574d5c9ffbdb070
```

可按不可变摘要拉取：

```bash
docker pull swr.cn-east-3.myhuaweicloud.com/zetc/particle-grid-inversion-api@sha256:812022b6944df44304c78017e4a14bc3adc78af05abe1d92d574d5c9ffbdb070
```

镜像不内置 `.pth` 权重；仍须按第3节准备 `model_bundles` 并只读挂载到 `/models`。

```bash
cd /opt/particle-api
docker compose build
# 这一命令不会启动HTTP，仅检查真实资产；缺文件时退出码1
docker compose run --rm --no-deps inversion-api python -m scripts.check_bundle --directory /models
docker compose up -d
docker compose ps
docker compose logs --tail=100 inversion-api
curl -i http://127.0.0.1:14541/health
curl -i http://127.0.0.1:14541/ready
```

Docker HEALTHCHECK检查/ready，资产缺失时容器会显示unhealthy，而不是误显示算法可用。仍可通过/health和鉴权后的/api/v2/model/status排查。只要容器进程未崩溃，Compose不会因为unhealthy自动重启。

`/api/v2/validate` 只检查通用输入合同，不返回浓度；正式验收必须调用 `/api/v2/inversions` 并核对三数组结果。

## 5. 公网HTTPS

不要直接用HTTP在公网传密钥。可在宿主机已有HTTPS反向代理后转发到127.0.0.1:14541；以下仅为Nginx location示意，证书、域名、防火墙由服务器管理员配置：

```nginx
location / {
    client_max_body_size 64m;
    proxy_connect_timeout 10s;
    proxy_read_timeout 300s;
    proxy_send_timeout 300s;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_pass http://127.0.0.1:14541;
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
