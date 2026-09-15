#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
全局配置参数模块
包含雷达参数、站点信息、物理参数约束、数据路径等
"""
import os
import torch

# ==================== 项目根目录 ====================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ==================== 数据路径 ====================
# 新版雷达数据目录结构（按数据划分规则组织）
RADAR_DATA_ROOT = os.path.join(PROJECT_ROOT, "1数据", "1雷达数据")
RADAR_DATA_DIR = RADAR_DATA_ROOT  # 兼容旧代码的别名
CALIBRATION_DATA_DIR = os.path.join(RADAR_DATA_ROOT, "1标定数据")    # 标定数据（2025-05-09 ~ 2025-08-31）
TRAINING_DATA_DIR = os.path.join(RADAR_DATA_ROOT, "2训练数据")       # 训练数据（2025-09-01 ~ 2025-10-31）
TESTING_DATA_DIR = os.path.join(RADAR_DATA_ROOT, "3测试数据")        # 测试数据（2025-11-01 ~ 2025-11-18）

# 标定数据Excel格式路径（用于DataCorrection_03.py）
CALIBRATION_DATA_EXCEL_DIR = os.path.join(RADAR_DATA_ROOT, "1标定数据_Excel")

# 空气质量数据
ATMOSPHERE_DATA_DIR = os.path.join(PROJECT_ROOT, "1数据", "2空气质量数据")

# 气象数据
METEOROLOGY_DATA_DIR = os.path.join(PROJECT_ROOT, "1数据", "3气象数据")

# ==================== 输出目录配置 ====================
# 【3中间结果】标定和训练阶段的输出
INTERMEDIATE_DIR = os.path.join(PROJECT_ROOT, "3中间结果")
os.makedirs(INTERMEDIATE_DIR, exist_ok=True)

# 【4测试结果】测试阶段的输出
TEST_RESULTS_DIR = os.path.join(PROJECT_ROOT, "4测试结果")
os.makedirs(TEST_RESULTS_DIR, exist_ok=True)

# 【5运行日志】调试、检查结果
LOG_DIR = os.path.join(PROJECT_ROOT, "5运行日志")
os.makedirs(LOG_DIR, exist_ok=True)

# 兼容旧代码的别名
OUTPUT_DIR = INTERMEDIATE_DIR

# 反演结果输出目录（测试阶段，JSON格式）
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
YAW_ANGLE = 84               # 偏航角（雷达0°相对正北的偏角）- 根据数据说明修改为84°

# 雷达角度范围
ANGLE_MIN = -90              # 最小角度 (度)
ANGLE_MAX = 270              # 最大角度 (度)

# ==================== 站点信息 ====================
# 省控站点（用于训练/测试）
STATIONS = {
    '东阳环保大楼': {
        'distance': 3.055,           # 距雷达距离 (km)
        'azimuth': 151.964,         # 相对雷达方位角 (度)
        'sector_width': 15.0,       # 扇形区域宽度 ±15°
        'type': 'train',            # 用于训练
        'region': 'A',              # 区域标识
        'data_file': '东阳环保大楼小时污染物时序2025-04-01 00~2026-04-30 23.xlsx'
    },
    '广厦学院': {
        'distance': 2.262,           # 距雷达距离 (km)
        'azimuth': 209.597,          # 相对雷达方位角 (度)
        'sector_width': 15.0,        # 扇形区域宽度 ±15°
        'type': 'train',             # 用于训练
        'region': 'B',               # 区域标识
        'data_file': '广厦学院小时污染物时序2025-04-01 00~2026-04-30 23.xlsx'
    }
}

# 乡镇站点（仅用于验证，不参与训练）
VALIDATION_STATIONS = {
    '吴宁街道': {
        'distance': 3.718,           # 距雷达距离 (km)
        'azimuth': 136.451,          # 相对雷达方位角 (度)
        'type': 'validate',          # 仅验证
        'data_file': None            # 暂无乡镇站点数据文件
    },
    '江北街道': {
        'distance': 0.977,           # 距雷达距离 (km)
        'azimuth': 191.198,          # 相对雷达方位角 (度)
        'type': 'validate',          # 仅验证
        'data_file': None            # 暂无乡镇站点数据文件
    }
}

# 气象站点
METEOROLOGY_STATION = {
    'data_file': None  # 暂无单独的气象站点数据文件
}

# ==================== 区域划分 ====================
# 区域A：东阳环保大楼 ±15°
REGION_A = {
    'center': STATIONS['东阳环保大楼']['azimuth'],
    'min': STATIONS['东阳环保大楼']['azimuth'] - 15,
    'max': STATIONS['东阳环保大楼']['azimuth'] + 15,
    'station': '东阳环保大楼'
}

# 区域B：广厦学院 ±15°
REGION_B = {
    'center': STATIONS['广厦学院']['azimuth'],
    'min': STATIONS['广厦学院']['azimuth'] - 15,
    'max': STATIONS['广厦学院']['azimuth'] + 15,
    'station': '广厦学院'
}

# ==================== 物理参数约束 ====================
# 气溶胶消光-后向散射比 (lidar ratio, sr)
S_MIN = 10
S_MAX = 100

# PM2.5质量消光效率 (m²/g)
K_PM25_MIN = 0.5
K_PM25_MAX = 6.0

# PM10质量消光效率 (m²/g)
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
STATION_FEATURE_DIM = 19

# 特征顺序（19维）
FEATURE_ORDER = [
    'PM2.5', 'PM10', 'CO', 'NO2', 'O3', 'SO2',  # 基础污染物特征 (6维)
    'Temp', 'RH', 'WS', 'WD',                     # 气象特征 (4维)
    'VPD', 'High_RH', 'Polluted', 'SO2_NO2_ratio', # 衍生特征 (4维)
    'Hour', 'Is_Morning_Peak', 'Is_Evening_Peak', 'Season', 'WS_category'  # 时间特征 (5维)
]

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
LAMBDA_TYPE = 0.02      # 类型偏离惩罚
LAMBDA_RH = 0.015       # 湿态偏离惩罚
LAMBDA_K = 0.01         # k值关联惩罚
LAMBDA_K_RATIO = 0.005  # k比值惩罚

# ==================== 奖励函数权重 ====================
REWARD_WEIGHT_CONCENTRATION = 0.6   # 浓度一致性奖励权重
REWARD_WEIGHT_SIGNAL = 0.3          # 信号重建奖励权重
REWARD_WEIGHT_PHYSICAL = 0.1        # 物理约束奖励权重

# ==================== 网格化反演参数 ====================
# v6版本：统一使用站点PM反推法，不再区分斜率法

# ==================== 文件路径配置 ====================
# --- 训练阶段文件（保存在3中间结果）---
BLOCKED_ANGLES_FILE = os.path.join(INTERMEDIATE_DIR, "blocked_angles.json")
CALIBRATION_PARAMS_FILE = os.path.join(INTERMEDIATE_DIR, "calibration_params.pkl")
PROCESSED_DATA_FILE = os.path.join(INTERMEDIATE_DIR, "processed_data.pkl")
PRETRAIN_DATA_FILE = os.path.join(INTERMEDIATE_DIR, "pretrain_data.pkl")
PRETRAINED_MODEL_FILE = os.path.join(INTERMEDIATE_DIR, "pretrained_combined.pth")
MODEL_A_FILE = os.path.join(INTERMEDIATE_DIR, "model_A.pth")
MODEL_B_FILE = os.path.join(INTERMEDIATE_DIR, "model_B.pth")
TRAINING_LOG_A_FILE = os.path.join(INTERMEDIATE_DIR, "training_log_A.json")
TRAINING_LOG_B_FILE = os.path.join(INTERMEDIATE_DIR, "training_log_B.json")

# --- 测试阶段文件（保存在4测试结果）---
INVERSION_PARAMS_FILE = os.path.join(TEST_RESULTS_DIR, "inversion_params.csv")
GRID_INVERSION_FILE = os.path.join(TEST_RESULTS_DIR, "grid_inversion.pkl")
EVALUATION_RESULT_FILE = os.path.join(TEST_RESULTS_DIR, "evaluation_result.csv")
STATION_TIMESERIES_FILE = os.path.join(TEST_RESULTS_DIR, "station_timeseries.csv")

# --- 日志文件（保存在5运行日志）---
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
MOLECULAR_EXTINCTION_1550NM = 1.79e-8  # 分子消光系数 (1550nm, m⁻¹)
MOLECULAR_LIDAR_RATIO = 8.0 / 3.0      # 分子消光-后向散射比 (≈8.44 sr)


def get_region_for_angle(angle: float) -> str:
    """
    根据角度判断所属区域

    Args:
        angle: 雷达角度 (度)

    Returns:
        'A', 'B', 'AB' (重叠), 或 'other'
    """
    # 调整角度范围到统一坐标系
    angle_normalized = angle

    in_A = REGION_A['min'] <= angle_normalized <= REGION_A['max']
    in_B = REGION_B['min'] <= angle_normalized <= REGION_B['max']

    if in_A and in_B:
        return 'AB'  # 重叠区域
    elif in_A:
        return 'A'
    elif in_B:
        return 'B'
    else:
        return 'other'


def get_station_sector_indices(angles: list, station_name: str) -> list:
    """
    获取站点扇形区域的角度索引

    Args:
        angles: 角度数组
        station_name: 站点名称

    Returns:
        角度索引列表
    """
    station = STATIONS.get(station_name)
    if station is None:
        return []

    center = station['azimuth']
    width = station['sector_width']

    min_angle = center - width
    max_angle = center + width

    indices = [i for i, a in enumerate(angles) if min_angle <= a <= max_angle]
    return indices


def print_config():
    """打印配置信息"""
    print("=" * 60)
    print("全局配置参数")
    print("=" * 60)
    print(f"偏航角: {YAW_ANGLE}°")
    print(f"距离分辨率: {RADAR_RESOLUTION*1000} m")
    print(f"角度分辨率: {ANGLE_RESOLUTION}°")
    print(f"\n训练站点:")
    for name, info in STATIONS.items():
        print(f"  {name}: 距离={info['distance']}km, 方位角={info['azimuth']}°, 区域={info['region']}")
    print(f"\n验证站点:")
    for name, info in VALIDATION_STATIONS.items():
        print(f"  {name}: 距离={info['distance']}km, 方位角={info['azimuth']}°")
    print(f"\n区域划分:")
    print(f"  区域A: [{REGION_A['min']}°, {REGION_A['max']}°]")
    print(f"  区域B: [{REGION_B['min']}°, {REGION_B['max']}°]")
    print(f"\n输出目录: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    print_config()