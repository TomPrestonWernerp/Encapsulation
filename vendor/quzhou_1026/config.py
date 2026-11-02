#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
全局配置参数模块
包含雷达参数、站点信息、物理参数约束、数据路径等

更新说明 (2026-08):
- 偏航角更新为252°
- 数据时间范围：标定 2026-08-07 ~ 08-16、训练 2026-08-17 ~ 08-26、
  测试 2026-08-27 ~ 2026-10-12（测试期已延长）
- 站点更新为14个微站点（根据衢州数据说明.md）
- 数据目录结构更新
"""
import os
import math
import torch

# ==================== 项目根目录 ====================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ==================== 数据路径 ====================
# 雷达数据目录结构（按数据划分规则组织）
RADAR_DATA_ROOT = os.path.join(PROJECT_ROOT, "1数据", "1雷达数据")
CALIBRATION_DATA_DIR = os.path.join(RADAR_DATA_ROOT, "1标定数据")    # 标定数据（2026-08-07 ~ 2026-08-16）
TRAINING_DATA_DIR = os.path.join(RADAR_DATA_ROOT, "2训练数据")       # 训练数据（2026-08-17 ~ 2026-08-26）
TESTING_DATA_DIR = os.path.join(RADAR_DATA_ROOT, "3测试数据")        # 测试数据（2026-08-27 ~ 2026-10-12）

# 微站数据目录
MICROSTATION_DATA_DIR = os.path.join(PROJECT_ROOT, "1数据", "2微站数据")

# 训练站点和验证站点子目录
TRAINING_STATIONS_DIR = os.path.join(MICROSTATION_DATA_DIR, "训练站点")
VALIDATION_STATIONS_DIR = os.path.join(MICROSTATION_DATA_DIR, "验证站点")

# 兼容旧代码的别名
RADAR_DATA_DIR = RADAR_DATA_ROOT
ATMOSPHERE_DATA_DIR = MICROSTATION_DATA_DIR

# ==================== 输出目录配置 ====================
INTERMEDIATE_DIR = os.path.join(PROJECT_ROOT, "3中间结果")
os.makedirs(INTERMEDIATE_DIR, exist_ok=True)

TEST_RESULTS_DIR = os.path.join(PROJECT_ROOT, "4测试结果")
os.makedirs(TEST_RESULTS_DIR, exist_ok=True)

LOG_DIR = os.path.join(PROJECT_ROOT, "5运行日志")
os.makedirs(LOG_DIR, exist_ok=True)

OUTPUT_DIR = INTERMEDIATE_DIR

INVERSION_RESULTS_DIR = os.path.join(TEST_RESULTS_DIR, "反演结果")
os.makedirs(INVERSION_RESULTS_DIR, exist_ok=True)

# ==================== 设备配置 ====================
device = torch.device("cpu")
torch.set_num_threads(4)

# ==================== 雷达系统参数 ====================
RADAR_RANGE = 7.50           # 探测范围 (km)
RADAR_RESOLUTION = 0.03      # 距离分辨率 (km, 30m)
DISTANCE_GATES = int(RADAR_RANGE / RADAR_RESOLUTION)  # 距离门数量 250
ANGLE_RESOLUTION = 0.72      # 角度分辨率 (度)
ANGLE_GATES = int(360 / ANGLE_RESOLUTION)  # 角度门数量 500
YAW_ANGLE = 252              # 偏航角（雷达0°相对正北的偏角）

# 雷达位置（根据衢州数据说明.md）
RADAR_LON = 118.905271       # 雷达经度
RADAR_LAT = 28.894573        # 雷达纬度

# 雷达角度范围
ANGLE_MIN = -90              # 最小角度 (度)
ANGLE_MAX = 270              # 最大角度 (度)

# ==================== 微站点配置 ====================
# 根据衢州数据说明.md中的经纬度计算得到
# 距离和雷达角度通过Haversine公式和方位角计算得出

MICROSTATIONS = {
    '01兆和化工': {
        'distance': 5.771,           # 距雷达距离 (km)
        'azimuth': 36.6,             # 雷达角度 (度)
        'geo_azimuth': 288.6,        # 地理方位角 (度)
        'sector_width': 15.0,
        'type': 'validate',          # 验证站点
        'station_type': 'A',         # 站点数据类型（A型：完整型）
        'region': 'A',
        'data_file': '验证站点/01兆和化工.xlsx',  # 相对于2微站数据目录
        'lon': 118.8490872,
        'lat': 28.91113686,
    },
    '02元立金属制品': {
        'distance': 6.050,
        'azimuth': 29.3,
        'geo_azimuth': 281.3,
        'sector_width': 15.0,
        'type': 'validate',
        'station_type': 'A',
        'region': 'B',
        'data_file': '验证站点/02元立金属制品.xlsx',
        'lon': 118.8443236,
        'lat': 28.90521588,
    },
    '03康鹏化学': {
        'distance': 5.287,
        'azimuth': 30.9,
        'geo_azimuth': 282.9,
        'sector_width': 15.0,
        'sector_start': 24.0,        # 区域起始角度（五区域划分方案）
        'sector_end': 51.0,          # 区域结束角度
        'type': 'train',             # 训练站点
        'station_type': 'A',         # A型站点（有SO2、NO2）
        'region': 'C',
        'data_file': '训练站点/03康鹏化学.xlsx',
        'lon': 118.8523219,
        'lat': 28.90515956,
    },
    '04硅宝化工': {
        'distance': 4.461,
        'azimuth': 31.1,
        'geo_azimuth': 283.1,
        'sector_width': 15.0,
        'type': 'validate',
        'station_type': 'A',
        'region': 'D',
        'data_file': '验证站点/04硅宝化工.xlsx',
        'lon': 118.8606422,
        'lat': 28.90368702,
    },
    '05浙大衢州研究院': {
        'distance': 5.678,
        'azimuth': 30.0,
        'geo_azimuth': 282.0,
        'sector_width': 15.0,
        'type': 'validate',
        'station_type': 'A',
        'region': 'E',
        'data_file': '验证站点/05浙大衢州研究院.xlsx',
        'lon': 118.8482128,
        'lat': 28.90517833,
    },
    '07胡涂硅科技': {
        'distance': 5.074,
        'azimuth': 18.1,
        'geo_azimuth': 270.1,
        'sector_width': 15.0,
        'type': 'validate',           # 验证站点
        'station_type': 'C',          # C型站点（无SO2、NO2）
        'region': 'F',
        'data_file': '验证站点/07胡涂硅科技.xlsx',
        'lon': 118.8531526,
        'lat': 28.89467512,
    },
    '10衢州英特高分子材料': {
        'distance': 5.357,
        'azimuth': 38.8,
        'geo_azimuth': 290.8,
        'sector_width': 15.0,
        'type': 'validate',
        'station_type': 'A',
        'region': 'G',
        'data_file': '验证站点/10衢州英特高分子材料.xlsx',
        'lon': 118.8538213,
        'lat': 28.91168001,
    },
    '12建橙新材': {
        'distance': 5.276,
        'azimuth': 16.9,
        'geo_azimuth': 268.9,
        'sector_width': 15.0,
        'sector_start': 1.0,         # 区域起始角度（五区域划分方案）
        'sector_end': 24.0,          # 区域结束角度
        'type': 'train',              # 训练站点
        'station_type': 'A',          # A型站点（有SO2、NO2）
        'region': 'H',
        'data_file': '训练站点/12建橙新材.xlsx',
        'lon': 118.8510854,
        'lat': 28.89367165,
    },
    '14华友钴新材料': {
        'distance': 5.008,
        'azimuth': -15.5,
        'geo_azimuth': 236.5,
        'sector_width': 15.0,
        'sector_start': -31.0,       # 区域起始角度（五区域划分方案）
        'sector_end': 1.0,           # 区域结束角度
        'type': 'train',              # 训练站点
        'station_type': 'B',          # B型站点（有SO2、NO2 + 完整气象数据）
        'is_meteorology_source': True, # 气象数据来源站点
        'region': 'I',
        'data_file': '训练站点/14华友钴新材料.xlsx',
        'lon': 118.8624066,
        'lat': 28.86968238,
    },
    '15杭氧气体': {
        'distance': 4.834,
        'azimuth': 28.9,
        'geo_azimuth': 280.9,
        'sector_width': 15.0,
        'type': 'validate',
        'station_type': 'A',
        'region': 'J',
        'data_file': '验证站点/15杭氧气体.xlsx',
        'lon': 118.8565008,
        'lat': 28.90277373,
    },
    '16智造新城管委会': {
        'distance': 5.347,
        'azimuth': 96.6,
        'geo_azimuth': 348.6,
        'sector_width': 15.0,
        'sector_start': 81.0,        # 区域起始角度（五区域划分方案）
        'sector_end': 111.0,         # 区域结束角度
        'type': 'train',              # 训练站点
        'station_type': 'C',          # C型站点（无SO2、NO2）
        'region': 'K',
        'data_file': '训练站点/16智造新城管委会.xlsx',
        'lon': 118.8943678,
        'lat': 28.94170506,
    },
    '17豪邦化工': {
        'distance': 4.461,
        'azimuth': 36.1,
        'geo_azimuth': 288.1,
        'sector_width': 15.0,
        'type': 'validate',
        'station_type': 'C',          # C型站点（无SO2、NO2）
        'region': 'L',
        'data_file': '验证站点/17豪邦化工.xlsx',
        'lon': 118.8617204,
        'lat': 28.90704649,
    },
    '19建华南杭药业': {
        'distance': 5.144,
        'azimuth': 35.2,
        'geo_azimuth': 287.2,
        'sector_width': 15.0,
        'type': 'validate',
        'station_type': 'A',
        'region': 'M',
        'data_file': '验证站点/19建华南杭药业.xlsx',
        'lon': 118.8547896,
        'lat': 28.90823203,
    },
    '20城市森林公园': {
        'distance': 3.504,
        'azimuth': 70.2,
        'geo_azimuth': 322.2,
        'sector_width': 15.0,
        'sector_start': 51.0,        # 区域起始角度（五区域划分方案）
        'sector_end': 81.0,          # 区域结束角度
        'type': 'train',              # 训练站点
        'station_type': 'C',          # C型站点（无SO2、NO2）
        'region': 'N',
        'data_file': '训练站点/20城市森林公园.xlsx',
        'lon': 118.8832237,
        'lat': 28.91948792,
    }
}

# 训练站点（type='train'）
STATIONS = {k: v for k, v in MICROSTATIONS.items() if v['type'] == 'train'}

# 验证站点（type='validate'）
VALIDATION_STATIONS = {k: v for k, v in MICROSTATIONS.items() if v['type'] == 'validate'}

# 训练站点区域角度配置（五区域划分方案，详见0说明文档/五区域角度划分方案.md）
TRAINING_STATION_SECTORS = {
    '14华友钴新材料': {
        'azimuth': -15.5,           # 站点雷达方位角
        'sector_start': -31.0,      # 区域起始角度
        'sector_end': 1.0,          # 区域结束角度
        'sector_width': 32.0,       # 区域宽度
        'station_type': 'B',        # 站点数据类型
        'region_code': 'A',         # 区域编号
    },
    '12建橙新材': {
        'azimuth': 16.9,
        'sector_start': 1.0,
        'sector_end': 24.0,
        'sector_width': 23.0,
        'station_type': 'A',
        'region_code': 'B',
    },
    '03康鹏化学': {
        'azimuth': 30.9,
        'sector_start': 24.0,
        'sector_end': 51.0,
        'sector_width': 27.0,
        'station_type': 'A',
        'region_code': 'C',
    },
    '20城市森林公园': {
        'azimuth': 70.2,
        'sector_start': 51.0,
        'sector_end': 81.0,
        'sector_width': 30.0,
        'station_type': 'C',
        'region_code': 'D',
    },
    '16智造新城管委会': {
        'azimuth': 96.6,
        'sector_start': 81.0,
        'sector_end': 111.0,
        'sector_width': 30.0,
        'station_type': 'C',
        'region_code': 'E',
    },
}

# 区域角度范围汇总
SECTOR_ANGLES = {
    'A': {'start': -31.0, 'end': 1.0, 'station': '14华友钴新材料'},
    'B': {'start': 1.0, 'end': 24.0, 'station': '12建橙新材'},
    'C': {'start': 24.0, 'end': 51.0, 'station': '03康鹏化学'},
    'D': {'start': 51.0, 'end': 81.0, 'station': '20城市森林公园'},
    'E': {'start': 81.0, 'end': 111.0, 'station': '16智造新城管委会'},
}

# 总覆盖范围
TOTAL_SECTOR_COVERAGE = (-31.0, 111.0)  # 共142°

# 站点数据类型分类（根据特征构建方式_QZ.md）
STATION_DATA_TYPES = {
    'A': ['03康鹏化学', '12建橙新材', '01兆和化工', '02元立金属制品', '04硅宝化工',
          '05浙大衢州研究院', '10衢州英特高分子材料', '15杭氧气体', '19建华南杭药业'],
    'B': ['14华友钴新材料'],
    'C': ['16智造新城管委会', '20城市森林公园', '07胡涂硅科技', '17豪邦化工']
}

# 气象数据来源站点
METEOROLOGY_SOURCE_STATION = '14华友钴新材料'
METEOROLOGY_FEATURES = ['Temp', 'RH', 'Pressure', 'WS', 'WD']  # 温度、湿度、气压、风速、风向

# ==================== 物理参数约束 ====================
# 【放宽 2026-10】为配合拉平校正后上移的 k 需求而放宽。
# ⚠ 本组常量参与网络输出的反归一化：k = mu·(MAX−MIN)/2 + (MAX+MIN)/2，
#   修改后必须重跑 PseudoLabelGenerator_05 与 PretrainModel_06，否则口径不一致。
# 物理依据：PM2.5 在 1550nm 的质量消光效率，干态约 1~4 m²/g，高湿可达 6~8 m²/g。
S_MIN = 10
S_MAX = 100
K_PM25_MIN = 0.5
K_PM25_MAX = 9.0
K_PM10_MIN = 0.3
K_PM10_MAX = 6.0

# ==================== 反演浓度物理范围 ====================
# 用于反推 α/β 的上下限，抑制反演伪迹
#   α = PM·k/1000  ⇒  α 上限 = PM_MAX_PHYSICAL·k/1000
#                     β 上限 = α_max/S + β_mol
# 替代原先写死的 clip(0.01, 0.35) 与"参考点 2 倍"的相对上限
PM_MIN_PHYSICAL = 1.0      # μg/m³ 反演浓度下限
PM_MAX_PHYSICAL = 500.0    # μg/m³ 反演浓度上限（全局兜底）
# 剖面浓度相对锚点（站点实测 PM / 区域加权 PM_ref）的最大放大倍数。
# β 上限取「PM_MAX_PHYSICAL 反推值」与「PM_GROWTH_FACTOR × 锚点 β」的较小者；
# 取 2.0 与改动前的 beta_ref*2 等价，防止剖面脱离锚点自由膨胀。
PM_GROWTH_FACTOR = 2.0

# ==================== 气溶胶类型S范围 ====================
AEROSOL_S_RANGES = {
    '海盐': (10, 30),
    '硫酸盐': (20, 40),
    '沙尘': (30, 50),
    '工业混合': (40, 60),
    '生物质燃烧': (50, 70),
    '黑碳主导': (70, 100),
    '混合型': (30, 70),
}

# ==================== 站点特征维度 ====================
# 根据特征构建方式_QZ.md，不同类型站点特征维度不同
STATION_FEATURE_DIM = 18  # 默认特征维度（A型、B型）

# A型站点特征顺序（18维）- 有SO2、NO2，气象数据来自14华友钴新材料
FEATURE_ORDER_TYPE_A = [
    'PM25', 'PM10', 'SO2', 'NO2', 'VOCs', 'PM1_0', 'TSP',
    'Temp', 'RH', 'Pressure', 'WS', 'WD',
    'VPD', 'High_RH', 'Polluted', 'SO2_NO2_ratio',
    'Hour', 'Season'
]

# B型站点特征顺序（18维）- 有SO2、NO2 + 完整气象数据
FEATURE_ORDER_TYPE_B = [
    'PM25', 'PM10', 'SO2', 'NO2', 'VOCs', 'PM1_0', 'TSP',
    'Temp', 'RH', 'Pressure', 'WS', 'WD',
    'VPD', 'High_RH', 'Polluted', 'SO2_NO2_ratio',
    'Hour', 'Season'
]

# C型站点特征顺序（16维）- 无SO2、NO2
FEATURE_ORDER_TYPE_C = [
    'PM25', 'PM10', 'VOCs', 'PM1_0', 'TSP',
    'Temp', 'RH', 'Pressure', 'WS', 'WD',
    'VPD', 'High_RH', 'Polluted', 'PM25_PM10_ratio',
    'Hour', 'Season'
]

# 各类型特征维度
FEATURE_DIM_BY_TYPE = {
    'A': 18,
    'B': 18,
    'C': 16
}

# ==================== 预训练参数 ====================
PRETRAIN_EPOCHS = 300
PRETRAIN_BATCH_SIZE = 64
PRETRAIN_LR = 5e-4

# ==================== 文件路径配置 ====================
BLOCKED_ANGLES_FILE = os.path.join(INTERMEDIATE_DIR, "blocked_angles.json")
CALIBRATION_PARAMS_FILE = os.path.join(INTERMEDIATE_DIR, "calibration_params.pkl")
PROCESSED_DATA_FILE = os.path.join(INTERMEDIATE_DIR, "processed_data.pkl")
PRETRAIN_DATA_FILE = os.path.join(INTERMEDIATE_DIR, "pretrain_data.pkl")
PRETRAINED_MODEL_FILE = os.path.join(INTERMEDIATE_DIR, "pretrained_combined.pth")

# ==================== 距离剖面拉平校正（径向经验校正因子）====================
# 【2026-10 决策：关闭】信号层拉平会把 α_site 整体抬高约 1.6 倍，匹配 PM 所需的
#   k 被推到 13~17 m²/g（物理不可行），大量样本撞 k 的实际上限，
#   实测 PM2.5 MAPE 35% vs 不拉平 25%。「远高近低」虽属仪器距离响应残差，
#   但不该在【信号层】用乘因子补偿 —— 那会同时改变 X_site/X_ref，污染 α/k 的
#   物理标定。改为在 GridInversion 出平面浓度后对【浓度场】做径向去偏（见下一节）。
# 当前 RANGE_FLAT_ENABLE=False，本组参数仅供 FeatureFusion_04 保留的拉平路径使用。
RANGE_FLAT_ENABLE = False            # 总开关：先置 True 跑 FeatureFusion_04 才能生成拉平后的数据
RANGE_FLAT_PROFILE_FILE = os.path.join(INTERMEDIATE_DIR, "range_flat_profile.json")
RANGE_FLAT_GAMMA = 1.0                # 拉平强度：0=不校正，1=完全拉平；F_raw = P_norm^(-γ)
RANGE_FLAT_NORM_BAND = (3.5, 6.05)    # 保幅段(km)：使该段因子中位数=1，站群数值水平不变
RANGE_FLAT_MAX_FACTOR = 6.0           # 因子上限（近场放大保护；改 3.0 即为「限幅拉平」）
RANGE_FLAT_MIN_FACTOR = 0.4           # 因子下限（远场压低保护）

# ==================== 浓度场径向去偏（信号层拉平的替代方案）====================
# 背景：信号层拉平会同时改变 X_site/X_ref，污染 α/k 的标定（A/B 对照已验证：
#       拉平后 PM2.5 MAPE 35% vs 不拉平 25%，且 k 被推到 13~17 m²/g 的非物理值），
#       故改为在 GridInversion_09 输出的【浓度网格】上乘一个只随距离变化的因子。
# 依据：DiagnoseDensityRadial_12 实测 —— 浓度场的「远高近低」主体是真实空间结构
#       （清洁时段 σ(lnC)=0.031 vs 全时段 0.102），因此因子只用【清洁时段】标定，
#       避免把真实结构当伪迹抹掉。
# 硬约束：5 个训练站点距离处 G 严格为 1（保护带内浓度逐位不变）。
# 标定：静态因子存于 density_radial_profile.json（仅在逐帧有效度不足时兜底）
# 作用范围：只改 pm25_grid / pm10_grid，alpha_grid 保持不变（保持 α 的物理可追溯性），
#           因此输出的 PM ≠ α×1000/k 属预期，JSON 里用 DensityDebiased 字段标记。
#
# 【逐帧模式】静态因子只能修正「平均形状」，修不了逐帧形状：同一因子在
#   「近场本就偏低」的帧上是修正，在「近场本就正常」的帧上却会过校正成近高远低。
#   故改为在 run_grid_inversion 内对【每一帧】用该帧自己的径向剖面构造因子。
#   静态因子（density_radial_profile.json）仅在该帧有效度不足时兜底。
DENSITY_DEBIAS_ENABLE = True
# 【2026-10 重新启用】二维逐帧拉平：只保护「站点扇区 × 站点距离段」，其余角度在
# 整个径向上完全拉平 —— 保护带只影响站点所在的方位，不会形成贯穿全图的同心圆环。
# 首次启用失败（PM2.5 破 1000）的两个原因现已处理：
#   · α 已封顶 ALPHA_ABS_MAX=0.6；
#   · 输入信号与输出浓度都做了角度平滑，逐角度剖面的噪声大幅降低。
DENSITY_DEBIAS_FILE = os.path.join(INTERMEDIATE_DIR, 'density_radial_profile.json')

DENSITY_DEBIAS_GAMMA = 0.85          # 拉平强度：1.0=完全拉平；0.7 保留约 30% 真实径向结构
DENSITY_DEBIAS_R_PROTECT_KM = 0.15  # 站点保护半径（> 站点评估窗口 ±0.09 km）
DENSITY_DEBIAS_D0_KM = 0.50         # 保护带外的 smoothstep 过渡宽度
                                    # （0.25 时台阶压在 8 个门内，会在 3.4~3.7 / 4.9~5.5 km
                                    #   形成肉眼可见的亮环；放大到 0.5 可摊平到 17 个门）
DENSITY_DEBIAS_MAX_GAIN = 2.0       # 因子上限（近场放大保护）
                                    # 3.0 时近场 0.3~0.5 km 会把原本偏高的离群点
                                    # 放大到 142~196 μg/m³（超色阶上限 100，图上成片饱和），
                                    # 故收紧到 2.0；代价是近场只拉到 0.28×2.0≈0.55（原 0.84）。
DENSITY_DEBIAS_MIN_GAIN = 0.5       # 因子下限（远场压低保护）
DENSITY_DEBIAS_REF_BAND = (3.5, 5.5)  # 逐帧剖面的归一化参考段
                                      # 必须覆盖站群距离区间（训练站点 3.50~5.35 km）。
                                      # 原 (3.0,5.0) 会把 5.0~6.0 km 整体当成「偏高」压到 G≈0.88，
                                      # 而 4 个训练站点正住在 5.0~5.35，保护带又把 G 硬拉回 1，
                                      # 于是 4.9~5.5 km 出现亮环（实测确认）。
                                      # 改成 (3.5,5.5) 后站群区间内 G_raw 波动仅 ±2%，台阶不可见。
DENSITY_DEBIAS_SMOOTH_GATES = 11    # 逐帧剖面平滑：滑动中值窗口（门）；不加高斯
DENSITY_DEBIAS_MIN_VALID_FRAC = 0.40  # 该帧平均有效角度占比低于此值时不拉平（用静态因子兜底）
DENSITY_DEBIAS_ANGLE_SMOOTH_GATES = 7  # 角度方向 uniform 平滑窗口（抑制单角度噪声，二维因子用）
DENSITY_DEBIAS_ANGLE_MARGIN_DEG = 3.0  # 站点扇区边界的角度过渡宽度（度）

# ==================== 浓度场角度平滑（抑制逐角度锯齿）====================
# 逐角度独立反演会让 α 在相邻角度间出现 20~30% 的锯齿
# （DiagnoseAngularSpikes_13 实测 30.5% 的相邻角度对相对差 >30%，
#   而 k/S 层的突变率仅 0.15~0.29%，说明问题在反演层而非参数层）。
# 这里沿角度轴对 alpha_grid 做中值平滑，再用它重算 PM，
# 保证 PM = α×1000/k 仍然严格成立（自洽性检查不会报偏差）。
# 训练站点扇区内逐位保持原值，不改变 5 个训练站点的浓度。
ANGULAR_SMOOTH_WINDOW = 3          # 中值窗口（距离门数，1 门 ≈ 0.72°）；1 = 关闭
ANGULAR_SMOOTH_MARGIN_DEG = 2.0    # 站点扇区边界外扩多少度开始平滑

# 输入信号的角度平滑窗口（门）。这是抑制角度锯齿的治本手段：
# 输出的中值平滑只能抹平"已经算错的剖面"（P99 从 59 降到 16，但突变占比只从
# 30.5% 降到 28.0%），而输入平滑让相邻角度共享一致的输入，锯齿根本不会产生。
# 窗口 3 = ±1 门 ≈ ±0.72°，方位分辨率从 0.72° 降到约 2.2°。
# 注意：Step 5.5 的参考点搜索与 Step 6 的反演必须同时使用平滑后的信号。
INPUT_ANGLE_SMOOTH_WINDOW = 3      # 1 = 关闭

# ==================== 浓度场径向拉平（强行全域拉平 · 逐帧）====================
# 【用户明确要求：逐帧拉平】对【每一帧】用该帧自己的跨角度平均径向剖面构造
# 一维因子 G(r)，把【该帧】的浓度场沿距离拉平 —— 不是用全时段平均剖面标定。
# 因此每一帧的因子都不同：近场本就正常的帧会自动得到 G≈1，
# 不存在「用全时段标定导致清洁时段过校正」的问题。
# 与之前失败的两版相比，这里避开两个已知陷阱：
#   1. 一维因子（与角度无关）→ 不会出现扇形圆环；
#   2. 软锚定而非硬保护带：G 除以一条经过 5 个训练站点距离的插值曲线 A(r)，
#      使站点处 G≡1 且 G 连续 → 不会形成同心台阶。
# 代价：真实径向结构会被压平；alpha_grid 改为由拉平后的浓度反算，不再是物理消光系数。
DENSITY_RADIAL_FLATTEN_ENABLE = False
# 【已关闭】一维径向拉平（全角度统一 G(r)）会在站点保护距离形成贯穿全图的同心圆环
# （实测 5~6 km 有明显圆环带）。改用上面的二维逐帧拉平：保护只作用于站点扇区。
DENSITY_RADIAL_FLATTEN_GAMMA = 1.0        # 1.0 = 完全拉平
DENSITY_RADIAL_FLATTEN_MAX_GAIN = 3.0     # 近场放大保护
DENSITY_RADIAL_FLATTEN_MIN_GAIN = 0.5     # 远场压低保护
DENSITY_RADIAL_FLATTEN_REF_BAND = (3.5, 5.5)  # 归一化参考段（覆盖站群）
DENSITY_RADIAL_FLATTEN_SMOOTH_GATES = 11  # 剖面平滑：滑动中值（门），不加高斯

# ==================== Fernald 反演：参考点角度共享 ====================
# 逐角度独立选参考点会让相邻角度的 dr 跳变 → α 出现角度锯齿。
# DiagnoseAngularSpikes_13 实测：PM/α 层 44% 的相邻角度对相对差 >30%，
# 而 S/k 层只有 0.15~0.25%，说明锯齿来自反演层（参考点跳动），不是参数融合。
# 这里对 ref_idx 做角度中值平滑（角度是循环的 360°），再统一喂给反演。
REF_SHARE_WINDOW = 5          # ±5 个角度门 ≈ ±3.6°
# 参考点处的 α 边界由【站点处】的 α 反解（锚点重定位），使站点浓度与 ref_idx 解耦。
# 见 GridInversion_09.FernaldInversionEngine._invert_with_station_anchor

INVERSION_PARAMS_FILE = os.path.join(TEST_RESULTS_DIR, "inversion_params.csv")

# ==================== 硬件参数 (1550nm雷达) ====================
HARDWARE_PARAMS = {
    'wavelength_nm': 1550.0,
    'detector_quantum_efficiency': 0.10,
    'detector_noise_max_hz': 3000.0,
    'average_power_max_mw': 800.0,
    'pulse_energy_max_uj': 35.0,
    'power_instability_percent': 4.0,
    'repetition_rate_max_hz': 20000.0,
    'beam_divergence_urad': 60.0,
    'telescope_diameter_m': 0.2,
    'optical_efficiency': 0.5,
    'pulse_width_ns': 10.0,
    'detector_area_mm2': 1.0
}

# ==================== 分子参数 ====================
MOLECULAR_EXTINCTION_1550NM = 3.6e-4 #分子消光系数（1550nm, km-1）
MOLECULAR_LIDAR_RATIO = 8.0*math.pi/ 3.0


def print_config():
    """打印配置信息"""
    print("=" * 70)
    print("全局配置参数")
    print("=" * 70)
    print(f"雷达位置: 经度={RADAR_LON}, 纬度={RADAR_LAT}")
    print(f"偏航角: {YAW_ANGLE}°")
    print(f"距离分辨率: {RADAR_RESOLUTION*1000} m")
    print(f"角度分辨率: {ANGLE_RESOLUTION}°")
    print(f"\n数据时间范围: 2026-08-07 ~ 2026-10-12")
    print(f"  标定数据: 2026-08-07 ~ 2026-08-16 (10天)")
    print(f"  训练数据: 2026-08-17 ~ 2026-08-26 (10天)")
    print(f"  测试数据: 2026-08-27 ~ 2026-10-12 (47天)")
    print(f"\n微站数量: {len(MICROSTATIONS)}")
    print(f"  训练站点: {len(STATIONS)} 个")
    print(f"  验证站点: {len(VALIDATION_STATIONS)} 个")
    print(f"\n站点数据类型分类:")
    print(f"  A型（18维，有SO2/NO2）: {len(STATION_DATA_TYPES['A'])} 个")
    print(f"  B型（18维，有气象）: {len(STATION_DATA_TYPES['B'])} 个")
    print(f"  C型（16维，无SO2/NO2）: {len(STATION_DATA_TYPES['C'])} 个")
    print(f"  气象数据来源: {METEOROLOGY_SOURCE_STATION}")
    print("\n五区域角度划分方案:")
    print("-" * 70)
    print(f"{'区域':<6} {'站点名称':<18} {'方位角':<10} {'角度范围':<20} {'宽度':<8}")
    print("-" * 70)
    for region_code, sector_info in SECTOR_ANGLES.items():
        station_name = sector_info['station']
        station_info = MICROSTATIONS.get(station_name, {})
        azimuth = station_info.get('azimuth', 0)
        angle_range = f"{sector_info['start']}° ~ {sector_info['end']}°"
        width = sector_info['end'] - sector_info['start']
        print(f"{region_code:<6} {station_name:<18} {azimuth:<10.1f} {angle_range:<20} {width:<8.0f}°")
    print(f"\n总覆盖范围: {TOTAL_SECTOR_COVERAGE[0]}° ~ {TOTAL_SECTOR_COVERAGE[1]}° (共{TOTAL_SECTOR_COVERAGE[1]-TOTAL_SECTOR_COVERAGE[0]}°)")
    print("\n站点详情:")
    print("-" * 70)
    print(f"{'站点名称':<20} {'距离(km)':<10} {'雷达角度':<12} {'类型':<8} {'数据类型':<8}")
    print("-" * 70)
    for name, info in MICROSTATIONS.items():
        station_type = info.get('station_type', 'A')
        print(f"{name:<20} {info['distance']:<10.3f} {info['azimuth']:<12.1f} {info['type']:<8} {station_type:<8}")
    print("=" * 70)


if __name__ == "__main__":
    print_config()