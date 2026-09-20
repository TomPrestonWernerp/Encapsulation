#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
全局配置参数模块
包含雷达参数、站点信息、物理参数约束、数据路径等

更新说明 (2026-08):
- 偏航角更新为252°
- 数据时间范围更新为2026年8月
- 站点更新为14个微站点（根据衢州数据说明.md）
- 数据目录结构更新
"""
import os
import torch

# ==================== 项目根目录 ====================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ==================== 数据路径 ====================
# 雷达数据目录结构（按数据划分规则组织）
RADAR_DATA_ROOT = os.path.join(PROJECT_ROOT, "1数据", "1雷达数据")
CALIBRATION_DATA_DIR = os.path.join(RADAR_DATA_ROOT, "1标定数据")    # 标定数据（2026-08-07 ~ 2026-08-16）
TRAINING_DATA_DIR = os.path.join(RADAR_DATA_ROOT, "2训练数据")       # 训练数据（2026-08-17 ~ 2026-08-26）
TESTING_DATA_DIR = os.path.join(RADAR_DATA_ROOT, "3测试数据")        # 测试数据（2026-08-27 ~ 2026-08-31）

# 微站数据目录
MICROSTATION_DATA_DIR = os.path.join(PROJECT_ROOT, "1数据", "2微站数据")
MICROSTATION_INFO_FILE = os.path.join(MICROSTATION_DATA_DIR, "微站点位信息.xlsx")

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
S_MIN = 10
S_MAX = 100
K_PM25_MIN = 0.5
K_PM25_MAX = 6.0
K_PM10_MIN = 0.3
K_PM10_MAX = 3.5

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
STATION_FEATURE_DIM_TYPE_C = 16  # C型站点特征维度（无SO2、NO2）

# 特征顺序（8维，兼容旧代码）
FEATURE_ORDER = [
    'PM10', 'PM25', 'SO2', 'NO2', 'VOCs', 'PM1_0', 'TSP', 'Hour'
]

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

# ==================== 强化学习超参数 ====================
BATCH_SIZE = 128
LEARNING_RATE = 1e-6
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPSILON = 0.15
UPDATE_EPOCHS = 4
MAX_GRAD_NORM = 0.3
ENTROPY_COEF = 0.02
MAX_EPISODES = 50
EPISODE_LENGTH = 100

# ==================== 预训练参数 ====================
PRETRAIN_SAMPLES = 1200
PRETRAIN_EPOCHS = 300
PRETRAIN_BATCH_SIZE = 64
PRETRAIN_LR = 5e-4

# ==================== 物理约束惩罚权重 ====================
LAMBDA_TYPE = 0.02
LAMBDA_RH = 0.015
LAMBDA_K = 0.01
LAMBDA_K_RATIO = 0.005

# ==================== 奖励函数权重 ====================
REWARD_WEIGHT_CONCENTRATION = 0.6
REWARD_WEIGHT_SIGNAL = 0.3
REWARD_WEIGHT_PHYSICAL = 0.1

# ==================== 文件路径配置 ====================
BLOCKED_ANGLES_FILE = os.path.join(INTERMEDIATE_DIR, "blocked_angles.json")
CALIBRATION_PARAMS_FILE = os.path.join(INTERMEDIATE_DIR, "calibration_params.pkl")
PROCESSED_DATA_FILE = os.path.join(INTERMEDIATE_DIR, "processed_data.pkl")
PRETRAIN_DATA_FILE = os.path.join(INTERMEDIATE_DIR, "pretrain_data.pkl")
PRETRAINED_MODEL_FILE = os.path.join(INTERMEDIATE_DIR, "pretrained_combined.pth")
MODEL_A_FILE = os.path.join(INTERMEDIATE_DIR, "model_A.pth")
MODEL_B_FILE = os.path.join(INTERMEDIATE_DIR, "model_B.pth")
TRAINING_LOG_A_FILE = os.path.join(INTERMEDIATE_DIR, "training_log_A.json")
TRAINING_LOG_B_FILE = os.path.join(INTERMEDIATE_DIR, "training_log_B.json")

INVERSION_PARAMS_FILE = os.path.join(TEST_RESULTS_DIR, "inversion_params.csv")
GRID_INVERSION_FILE = os.path.join(TEST_RESULTS_DIR, "grid_inversion.pkl")
EVALUATION_RESULT_FILE = os.path.join(TEST_RESULTS_DIR, "evaluation_result.csv")
STATION_TIMESERIES_FILE = os.path.join(TEST_RESULTS_DIR, "station_timeseries.csv")

DIAGNOSIS_LOG_FILE = os.path.join(LOG_DIR, "diagnosis_log.txt")
DEBUG_DATA_FILE = os.path.join(LOG_DIR, "debug_data.pkl")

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
MOLECULAR_EXTINCTION_1550NM = 1.79e-8
MOLECULAR_LIDAR_RATIO = 8.0 / 3.0


def radar_to_geo(radar_angle: float) -> float:
    """雷达角度转地理角度"""
    geo = radar_angle + YAW_ANGLE
    return (geo + 360) % 360


def geo_to_radar(geo_azimuth: float) -> float:
    """地理方位角转雷达角度"""
    radar = geo_azimuth - YAW_ANGLE
    while radar > 270:
        radar -= 360
    while radar < -90:
        radar += 360
    return radar


def get_region_for_station(station_name: str) -> str:
    """获取站点所属区域"""
    if station_name in MICROSTATIONS:
        return MICROSTATIONS[station_name].get('region', 'A')
    return 'A'


def print_config():
    """打印配置信息"""
    print("=" * 70)
    print("全局配置参数")
    print("=" * 70)
    print(f"雷达位置: 经度={RADAR_LON}, 纬度={RADAR_LAT}")
    print(f"偏航角: {YAW_ANGLE}°")
    print(f"距离分辨率: {RADAR_RESOLUTION*1000} m")
    print(f"角度分辨率: {ANGLE_RESOLUTION}°")
    print(f"\n数据时间范围: 2026-08-07 ~ 2026-08-31")
    print(f"  标定数据: 2026-08-07 ~ 2026-08-16 (10天)")
    print(f"  训练数据: 2026-08-17 ~ 2026-08-26 (10天)")
    print(f"  测试数据: 2026-08-27 ~ 2026-08-31 (5天)")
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