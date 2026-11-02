# 衢州1026 / 0.1.9 审计完成记录

2026-11-02。基线master=32f7437eaa129c10e95eeef0eec5e751b9ee1d94，git fetch后与origin/master一致；新分支release/quzhou-1026-0.1.9。DSH初始审计因沙箱ACL错误停止，用户明确指定Codex接管后已完成实现与验证。

变更：新版参数范围、分子消光和雷达比、参考点共享、信号及输出角度平滑、二维逐帧PM密度去偏；全部采用交付原代码，未重新训练/拟合。新增21份字节保真源码/说明，见vendor/quzhou_1026/source_manifest.json。旧0920运行时与源码保留。

1026配套pth与旧版不同；训练归一化源是processed_data.pkl:metadata.normalization（pretrain_stats.json是训练指标，不是归一化数据）。标定、遮挡、密度JSON与权重按manifest验证，原始资产散列在provenance.json。

设备路由、五站编号/兼容别名、三块输入/三数组输出、固定密钥、Swagger设置不变。新增algorithm去偏元数据；Alpha保留物理消光。源码二维构造器不因低覆盖率转静态分支，无支持角度因子取1，不能照旧注释宣称已验证自动静态兜底。

验收97项测试通过，原入口现场逐值一致；Linux输出与交付JSON在0.0001容差内。当前仅一个可配对真实周期及重排/缺项变体，1026包没有RAW和微站工作簿，不宣称多周期或科学精度验收。详见verification.json与TEST_REPORT.md。

发布按GitHub新分支→华为云镜像→服务器候选验证→单服务切换执行，保留旧Compose、模型目录和镜像；现已全部完成；实际摘要、版本目录与回滚路径见server-release.json。
