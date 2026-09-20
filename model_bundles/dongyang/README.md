# 东阳预训练模型部署包

本目录包含算法提供者交付的 `pretrained_combined.pth`、标定参数、遮挡角和从
`processed_data.pkl` 原始 pickle 尾部无反序列化提取的训练归一化统计量。服务只读
加载这些文件，不在线加载 pickle，也不在线训练。

出于模型资产保密，Git 仓库通过 `.gitignore` 排除 `pretrained_combined.pth`；从仓库
部署时须由管理员通过安全渠道复制权重到本目录，并核对 `manifest.json` 中登记的
SHA256（当前值为 `c3cc14fbe334294808566644f0a48f093dcbc726c8155468e78e17173d77384f`）。

`manifest.json` 固定登记资产 SHA256、设备/站点映射及当前源代码兼容假设。权重已用
`torch.load(weights_only=True)` 读取，并已严格匹配原 `GridInversion_09.CombinedActor`。

当前 `reviewed_by_algorithm_owner=false` 是有意保留的事实状态：程序可运行，但
0917已确认 `USE_SEGMENTED_INVERSION=true`、分子激光雷达比为 `8*pi/3`、使用源帧前250距离门。尚待确认的只有上游真实站号映射和12个遮挡角的0.3km回退。
仍需算法方/对接方确认。假设会通过模型状态接口和计算响应警告公开，不会伪装成已签字。

检查全部已部署模型：`python -m scripts.check_bundle --directory model_bundles`
