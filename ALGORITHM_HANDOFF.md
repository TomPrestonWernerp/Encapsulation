# 给算法提供者的交付清单（可直接转发）

我们已完整阅读10个脚本和您补充的 config.py，并已封装为 Linux HTTP 计算服务。第三方负责收齐同一 PeriodId 的雷达周期、站点和气象数据，我们只接收输入并返回 AlphaArray / PM25Array / PM10Array，不负责采集或入库。

预训练权重、processed_data.pkl、标定JSON和遮挡JSON已经收到，权重已与09网络严格匹配并完成真实模型链路测试。为完成科学口径签字，请确认以下事项：

1. **分段开关**：config缺09所需 `USE_SEGMENTED_INVERSION`。当前服务显式采用false，即非站点区强制走单段斜率法；请确认是否与生成交付结果时一致。
2. **分子参数**：`MOLECULAR_LIDAR_RATIO` 代码值8/3与注释“约8.44”矛盾；当前服务按可执行代码值8/3，请确认。
3. **距离口径**：04取RAW前250门（8月例子为-0.24～7.23km），09站点精调及输出使用0～7.5km均匀250点。当前服务明确复现该混合口径，请确认或提供缺失的裁剪/重采样代码。
4. **遮挡映射**：交付JSON有12个 `blocked_angles` 不属于任何 `occlusion_intervals_geo`。当前服务显式复现原04默认0.3km遮挡起点，请确认或补齐区间。
5. **站点设备映射**：雷达暂用实际 `DONGY_322100_03_03`；另外三个稳定接口标识为 `AIR_DONGYANG_ENV_BUILDING`、`AIR_GUANGSHA_COLLEGE`、`WEATHER_DONGYANG`。请提供上游真实编号后替换。
6. **验收样本**：请提供至少一组同周期完整RAW、真实站点/气象输入和预期三数组结果，注明允许误差。已有20251117文件是输出，没有配套RAW和输入，因此不能做逐格回归。
7. **参考结果生成版本（当前阻塞项）**：对20251101000544和20251117010011逐格回放后，现有 `算法代码/GridInversion_09.py` 的输入校正、网络参数、站点精调剖面均已对齐，但网格反演有限值和部分遮挡 null 掩码仍不一致。交付 PKL 还包含 `case_A_count`、`case_B_count` 等当前源码未生成的字段，说明参考结果由另一版本或额外后处理生成。请提供生成 `grid_inversion_pretrain*.pkl` 和 JSON 的实际源码快照（含提交号/压缩包校验值），否则不能安全修改物理计算去“拟合”参考文件。

## 不同地区模型的补充交付要求

站点监测项目列表仅为参考，并非完整项目表或所有地区的必传清单。各地区模型确定后，请提供设备与站点编号、实际必需指标名称与单位、缺测处理规则、特征顺序及预处理、归一化、匹配的网络结构和权重、实际网格尺寸及验收样本。暂未确定的项目无需现在枚举。

接口已支持可变数量的站点和指标，额外项可接收并提示未使用；但原04/09适配器仍受其两参考站、一个气象站、19维网络约束。不能只修改输入维数或特征名单就加载不同地区的新网络。其他模型需配套适配与验证，保持三部分业务输入、三数组结果输出的公共接口；当前单服务实例只加载一个模型包，设备编号不匹配会拒绝。

如果只能提供 pickle，我们有仅供管理员离线使用的转换工具：

```bash
python -m scripts.export_statistics \
  --processed-pkl /trusted/processed_data.pkl \
  --calibration-pkl /trusted/calibration_params.pkl \
  --output-dir ./converted-statistics \
  --i-trust-these-files
```

注意：pickle可执行代码，只能处理确认可信来源的文件，不能接收第三方接口上传。转换不会训练模型，也不会补造缺失统计量。

**可直接转发给算法方的核对请求**

```text
请提供生成 grid_inversion_pretrain.pkl（以及 20251117/*.json）的完整、可运行版本：
1) 实际调用的 GridInversion_09.py 和批处理入口；
2) PKL 到 JSON 的导出脚本；
3) 实际使用的 config.py；
4) requirements.txt 或 conda environment；
5) 代码版本号/提交号和文件 SHA256。

当前收到的 GridInversion_09.py 与参考结果不是同一生成版本：参考记录有
case_A_count、case_B_count，现有源码没有。我们已核对输入 RAW 插值、遮挡校正信号、站点特征、归一化和模型参数；差异集中在网格反演分支及部分遮挡值处理。请不要只补发输出文件，需要补发生成代码和依赖环境。
```

随后按 bundle_templates/manifest.example.json 填写模型清单，把真实资产放 model_bundle，用 `sha256sum model_bundle/*.json model_bundle/*.pth` 获取散列并填写。选择模式、确认算法口径后才将 reviewed_by_algorithm_owner 设为 true。运行 `python -m scripts.check_bundle` 检查。

**不需要第三方调用者提供权重**；权重和标定是我们服务器部署所需，由算法提供者一次性交付。第三方每次只提供三部分业务数据和固定密钥。
