#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
全局配置参数模块
包含雷达参数、站点信息、物理参数约束、数据路径等
"""
import os
import math
import torch

# ==================== 项目根目录 ====================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ==================== 数据路径 ====================
# 雷达数据目录（Excel格式：每个日期一个 YYYYMMDD.xlsx，每个sheet为一帧）
RADAR_DATA_DIR = os.path.join(PROJECT_ROOT, "1数据", "1雷达数据", "雷达数据11月（Excel）")

# 8-10月雷达数据目录（仅用于 DataCorrection_03.py 的校正参数标定）
RADAR_DATA_DIR_8_10 = os.path.join(PROJECT_ROOT, "1数据", "1雷达数据", "雷达数据8-10月（Excel）")

# 空气质量/气象数据目录（省控站点污染物时序 + 气象站点数据报表）
# 说明：站点文件覆盖 2025-04-01 ~ 2026-04-30，标定期与训练期共用同一目录
ATMOSPHERE_DATA_DIR = os.path.join(PROJECT_ROOT, "1数据", "2空气质量数据")
ATMOSPHERE_DATA_DIR_8_10 = os.path.join(PROJECT_ROOT, "1数据", "2空气质量数据")

# ==================== 输出目录配置 ====================
# 标定、训练、测试各阶段的输出统一存放于【3中间结果】
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "3中间结果")
os.makedirs(OUTPUT_DIR, exist_ok=True)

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
# 注意：sector_width 字段只有 FeatureFusion_04.py:1370 读取（station_info['sector_width']）。
#       HybridInference_08.py:602 与 GridInversion_09.py:1481/2118/2121 都硬编码 15.0，
#       其 :374 / :1415 的默认参数同样是 15.0。04 按本值切出的扇形门数（±15° → 42 门，
#       见 GridInversion_09.py:2013 的占位张量 (DISTANCE_GATES, 42)）一旦与新值不符，
#       08/09 的角度反推就会整体错位，且全程不报错。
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
# 注意：1数据/2空气质量数据 下目前只有两个省控站点文件和气象报表，
#       尚无乡镇站点数据文件，因此 data_file 保持 None；
#       GridInversion_09.py 会以 if file_name 判断跳过，空间外推验证不会执行。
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

# 气象站点（文件与省控站点同目录，位于 ATMOSPHERE_DATA_DIR 下）
METEOROLOGY_STATION = {
    'data_file': '气象站点数据报表.xlsx'  # 温度/相对湿度/风速/风向角度
}

# ==================== 区域划分 ====================
# 注意：下面 ±15° 中的 15 是与 STATIONS[...]['sector_width'] 巧合相等的**独立字面量**，
#       不随 sector_width 变动；同时 GridInversion_09.py:954-955 内部另有
#       STATION_CORE_RANGE = 5.0（核心区 ±5°）与 STATION_TRANSITION_RANGE = 10.0（过渡区）
#       两级更细的角度尺度。三套角度尺度用途不同，改动其一需整体核对。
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

# 细/粗颗粒消光效率的物理关系：k_pm10 ≤ k_pm25 × 0.85
# 注意：比例 0.85 在代码中硬编码，没有任何模块从 config 读取它。硬编码位置：
#   PseudoLabelGenerator_05.py:513-514（惩罚项）、:588（优化上界）
#   HybridInference_08.py:660-662（最终裁剪）、:1242（打印；该处声称"与config.py文档一致"）
#   GridInversion_09.py:1552-1554、:1967-1969、:2255-2256、:2270-2271
# 本段仅为如实记录该约束；改动上述任一取值都需同步这 8 处。

# ==================== 气溶胶类型S范围 ====================
# 注意：本表仅供人工查阅，代码中没有任何模块读取它。
# PseudoLabelGenerator_05.py:423-435 内置了唯一的实际实现（硬编码），判定与取值如下：
#   沙尘      S_base ∈ [35, 55]   （PM2.5/PM10 < 0.4 且 PM10 > 100）
#   黑碳主导   S_base ∈ [45, 70]   （PM2.5/PM10 > 0.85 且 PM2.5 > 100）
#   硫酸盐    S_base ∈ [35, 50]   （RH > 75 且 PM2.5/PM10 > 0.5）
#   混合型    S_base ∈ [40, 60]   （其余情况）
# 上述区间随后经湿态修正（RH > 50 时乘 f_RH = (1-RH/100)^(-0.25)，上限 1.8），
# 并最终夹紧为 S_min ∈ [35, 45]、S_max ∈ [50, 70]（PseudoLabelGenerator_05.py:450-452）。
AEROSOL_S_RANGES = {
    '沙尘': (35, 55),
    '黑碳主导': (45, 70),
    '硫酸盐': (35, 50),
    '混合型': (40, 60),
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
# 注意：PretrainModel_06.py:609,626 将 epochs=500、lr=5e-5 写死在函数签名/优化器中，
#       实际只读取 PRETRAIN_BATCH_SIZE，下面两项当前不生效
PRETRAIN_EPOCHS = 500
PRETRAIN_BATCH_SIZE = 64
PRETRAIN_LR = 5e-5

# ==================== 奖励函数权重 ====================
REWARD_WEIGHT_CONCENTRATION = 0.6   # 浓度一致性奖励权重
REWARD_WEIGHT_SIGNAL = 0.3          # 信号重建奖励权重
REWARD_WEIGHT_PHYSICAL = 0.1        # 物理约束奖励权重

# ==================== 网格化反演参数 ====================
# 非站点角度区域的处理方式：
#   True  -> 自动判断是否需要分段处理（检测到突变点则分段，否则斜率法单段）
#   False -> 强制使用斜率法单段处理（不检测突变点）
USE_SEGMENTED_INVERSION = True

# ==================== 文件路径配置 ====================
# --- 标定/训练阶段文件 ---
BLOCKED_ANGLES_FILE = os.path.join(OUTPUT_DIR, "blocked_angles.json")
CALIBRATION_PARAMS_FILE = os.path.join(OUTPUT_DIR, "calibration_params.pkl")
PROCESSED_DATA_FILE = os.path.join(OUTPUT_DIR, "processed_data.pkl")
PRETRAIN_DATA_FILE = os.path.join(OUTPUT_DIR, "pretrain_data.pkl")
PRETRAINED_MODEL_FILE = os.path.join(OUTPUT_DIR, "pretrained_combined.pth")
# 以下四项均为已弃用的强化学习路线遗留：RLTraining_07.py 不再接入流水线，
# model_A.pth / model_B.pth / training_log_*.json 都没有任何产出者，
# 全流程只使用 PRETRAINED_MODEL_FILE。
# 说明：HybridInference_08.py:451-456/466-471 与 GridInversion_09.py:1036-1039 在模型
# 文件不存在时会回退到预训练模型（不报错），仅输出文件名会带上 _rl 后缀；
# 保留这些路径是为满足 import。
MODEL_A_FILE = os.path.join(OUTPUT_DIR, "model_A.pth")
MODEL_B_FILE = os.path.join(OUTPUT_DIR, "model_B.pth")
TRAINING_LOG_A_FILE = os.path.join(OUTPUT_DIR, "training_log_A.json")
TRAINING_LOG_B_FILE = os.path.join(OUTPUT_DIR, "training_log_B.json")

# --- 测试阶段文件 ---
# 注意：HybridInference_08.py 会在 .csv 前追加 _hybrid_{model_type}，
#       生成 inversion_params_hybrid_*.csv
INVERSION_PARAMS_FILE = os.path.join(OUTPUT_DIR, "inversion_params.csv")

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
# 分子消光系数 (1550nm)：3.6e-4 km⁻¹，与 05/06/08/09 四个 Fernald 引擎中
# 硬编码的 alpha_mol_km = 3.6e-4 保持一致。此处以 m⁻¹ 提供，因为
# DataCorrection_03.py:2454-2462 已把距离换算为米后再代入 exp(-2·α·r)。
MOLECULAR_EXTINCTION_1550NM = 3.6e-7  # = 3.6e-4 km⁻¹
MOLECULAR_LIDAR_RATIO = 8.0 * math.pi / 3.0  # 分子消光-后向散射比 (8π/3 ≈ 8.378 sr)


def print_config():
    """打印配置信息"""
    print("=" * 60)
    print("全局配置参数")
    print("=" * 60)
    print(f"偏航角: {YAW_ANGLE}°")
    print(f"距离分辨率: {RADAR_RESOLUTION*1000} m")
    print(f"角度分辨率: {ANGLE_RESOLUTION}°")
    print(f"\n数据目录:")
    print(f"  雷达数据(11月): {RADAR_DATA_DIR}")
    print(f"  雷达数据(8-10月): {RADAR_DATA_DIR_8_10}")
    print(f"  空气质量/气象数据: {ATMOSPHERE_DATA_DIR}")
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
