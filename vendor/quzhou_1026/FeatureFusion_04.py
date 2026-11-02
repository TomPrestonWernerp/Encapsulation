#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
雷达与站点特征拼接模块（衢州项目版本）
加载雷达数据、站点监测数据、气象数据，构建融合特征向量

主要修改：
1. 按分钟精确匹配时间（雷达时间戳与微站数据时间戳一致）
2. 五区域角度划分方案（不重叠，每区域≤30°）
3. 分类型特征构建（A型18维、B型18维、C型16维）
4. 统一使用14华友钴新材料的气象数据
"""
import os
import glob
import pickle
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from scipy import interpolate
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from collections import defaultdict

# 导入全局配置
from config import (
    TRAINING_DATA_DIR, ATMOSPHERE_DATA_DIR, OUTPUT_DIR, PROCESSED_DATA_FILE,
    CALIBRATION_PARAMS_FILE, BLOCKED_ANGLES_FILE,
    STATIONS, VALIDATION_STATIONS, TRAINING_STATION_SECTORS, STATION_DATA_TYPES,
    METEOROLOGY_SOURCE_STATION, METEOROLOGY_FEATURES,
    YAW_ANGLE, ANGLE_RESOLUTION, RADAR_RANGE, RADAR_RESOLUTION,
    DISTANCE_GATES, ANGLE_GATES, ANGLE_MIN, ANGLE_MAX,
    FEATURE_ORDER_TYPE_A, FEATURE_ORDER_TYPE_B, FEATURE_ORDER_TYPE_C,
    FEATURE_DIM_BY_TYPE, STATION_FEATURE_DIM, TRAINING_STATIONS_DIR,
    HARDWARE_PARAMS, print_config,
    RANGE_FLAT_ENABLE, RANGE_FLAT_PROFILE_FILE, RANGE_FLAT_GAMMA,
    RANGE_FLAT_NORM_BAND, RANGE_FLAT_MAX_FACTOR, RANGE_FLAT_MIN_FACTOR,
)

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150

# 合并所有站点（用于绘图）
ALL_STATIONS = {**STATIONS, **VALIDATION_STATIONS}


def radar_to_geo(radar_angle: float) -> float:
    """雷达角度转地理角度"""
    geo = radar_angle + YAW_ANGLE
    return np.mod(geo, 360)


def build_range_flat_factor(p_norm, r_km, gamma=None, norm_band=None,
                            max_factor=None, min_factor=None):
    """
    由平均径向剖面 P_norm(r) 构造「距离剖面拉平」因子 F(r)。

        F_raw(r) = P_norm(r)^(-γ)
        F_raw    = clip(F_raw, MIN_FACTOR, MAX_FACTOR)
        F(r)     = F_raw / median(F_raw over 保幅段)     ← 站群距离数值水平不变
        F(r)     = clip(F, MIN_FACTOR, MAX_FACTOR)

    保幅归一化让【保幅段（站群所在距离）内 signal 的数值水平基本不变】，
    这样 PseudoLabelGenerator_05 优化出的 S/k 与拉平前可比。

    未传参时取 config 中的默认值。FeatureFusion_04 应用因子、RangeFlatFactor_14
    标定扫描、DiagnoseRangeProfile_12 诊断拆解**必须共用这一套口径**，
    故统一在此实现，不要在别处另写一份。

    Args:
        p_norm: (n,) 归一化平均径向剖面（已平滑、已近场外推）
        r_km:   (n,) 对应的距离网格 (km)
        gamma:  拉平强度，0=不校正，1=完全拉平
    Returns:
        (n,) 因子数组（float64）
    """
    gamma = RANGE_FLAT_GAMMA if gamma is None else gamma
    norm_band = RANGE_FLAT_NORM_BAND if norm_band is None else norm_band
    max_factor = RANGE_FLAT_MAX_FACTOR if max_factor is None else max_factor
    min_factor = RANGE_FLAT_MIN_FACTOR if min_factor is None else min_factor

    p_norm = np.asarray(p_norm, dtype=np.float64)
    r_km = np.asarray(r_km, dtype=np.float64)

    f = np.power(np.maximum(p_norm, 1e-6), -float(gamma))
    f = np.clip(f, min_factor, max_factor)

    band = (r_km >= norm_band[0]) & (r_km <= norm_band[1])
    if np.any(band):
        k = float(np.median(f[band]))
        if k > 0:
            f = f / k
    return np.clip(f, min_factor, max_factor)


# ==================== 分类型特征构建器 ====================

class TypeAFeatureBuilder:
    """A型站点特征构建器（03康鹏化学、12建橙新材）
    特征维度：18维
    特点：有SO2、NO2数据，无气象数据，气象特征使用14华友钴新材料数据
    """
    FEATURE_ORDER = FEATURE_ORDER_TYPE_A

    def __init__(self):
        self.feature_dim = FEATURE_DIM_BY_TYPE['A']

    def build_features(self, station_row: pd.Series, meteorology_row: Optional[pd.Series],
                       time_str: str) -> Tuple[np.ndarray, List[str]]:
        """构建18维特征向量"""
        features = {}
        warnings = []

        # 1. 基础污染物特征（7维）
        features['PM25'] = self._safe_get(station_row, 'PM25', None, warnings)
        features['PM10'] = self._safe_get(station_row, 'PM10', None, warnings)
        features['SO2'] = self._safe_get(station_row, 'SO2', None, warnings)
        features['NO2'] = self._safe_get(station_row, 'NO2', None, warnings)
        features['VOCs'] = self._safe_get(station_row, 'VOCs', None, warnings)
        features['PM1_0'] = self._safe_get(station_row, 'PM1_0', None, warnings)
        features['TSP'] = self._safe_get(station_row, 'TSP', None, warnings)

        # 2. 气象特征（5维）- 使用14华友钴新材料数据
        if meteorology_row is not None:
            features['Temp'] = self._safe_get(meteorology_row, '温度', 20.0, warnings)
            features['RH'] = self._safe_get(meteorology_row, '湿度', 60.0, warnings)
            features['Pressure'] = self._safe_get(meteorology_row, '气压', 101.3, warnings)
            features['WS'] = self._safe_get(meteorology_row, '风速', 2.0, warnings)
            features['WD'] = self._safe_get(meteorology_row, '风向', 180.0, warnings)
        else:
            features['Temp'] = 20.0
            features['RH'] = 60.0
            features['Pressure'] = 101.3
            features['WS'] = 2.0
            features['WD'] = 180.0

        # 3. 衍生特征（4维）
        features['VPD'] = self._calculate_vpd(features['Temp'], features['RH'])
        features['High_RH'] = 1.0 if features['RH'] > 80 else 0.0
        features['Polluted'] = 1.0 if features['PM25'] and features['PM25'] > 75 else 0.0
        features['SO2_NO2_ratio'] = self._calc_so2_no2_ratio(features.get('SO2'), features.get('NO2'))

        # 4. 时间特征（2维）
        dt = self._parse_time(time_str)
        features['Hour'] = float(dt.hour)
        features['Season'] = self._get_season(dt.month)

        return self._build_vector(features), warnings

    def _safe_get(self, row: pd.Series, col_name: str, default: Optional[float], warnings: List[str]) -> Optional[float]:
        """安全获取数值"""
        try:
            possible_names = [col_name]
            name_mappings = {
                'PM25': ['PM25', 'pm25', 'PM2.5', 'PM2_5'],
                'PM10': ['PM10', 'pm10'],
                'PM1_0': ['PM1_0', 'PM1.0', 'PM1'],
                'NO2': ['NO2', 'no2', 'NO₂'],
                'SO2': ['SO2', 'so2', 'SO₂'],
                'VOCs': ['VOCs', 'vocs', 'VOC'],
                'TSP': ['TSP', 'tsp'],
                '温度': ['温度', 'Temp', '温度(℃)'],
                '湿度': ['湿度', 'RH', '相对湿度'],
                '气压': ['气压', 'Pressure'],
                '风速': ['风速', 'WS'],
                '风向': ['风向', 'WD']
            }
            possible_names.extend(name_mappings.get(col_name, []))

            for name in possible_names:
                if name in row.index:
                    val = row.get(name)
                    if not pd.isna(val) and val != '--' and val is not None:
                        return float(val)
            warnings.append(col_name)
            return default
        except:
            warnings.append(col_name)
            return default

    def _calculate_vpd(self, temp: float, rh: float) -> float:
        es = 6.11 * 10 ** (7.5 * temp / (237.3 + temp))
        ea = es * rh / 100
        return es - ea

    def _parse_time(self, time_str: str) -> datetime:
        try:
            if isinstance(time_str, str):
                return datetime.strptime(time_str[:16], '%Y-%m-%d %H:%M')
            return time_str
        except:
            return datetime.now()

    def _get_season(self, month: int) -> float:
        if month in [3, 4, 5]: return 0.0
        elif month in [6, 7, 8]: return 1.0
        elif month in [9, 10, 11]: return 2.0
        else: return 3.0

    def _calc_so2_no2_ratio(self, so2: Optional[float], no2: Optional[float]) -> float:
        if so2 is not None and no2 is not None and no2 > 0: return so2 / no2
        elif so2 is not None: return so2 / 1.0
        return 1.0

    def _build_vector(self, features: Dict) -> np.ndarray:
        return np.array([features.get(f, 0.0) or 0.0 for f in self.FEATURE_ORDER], dtype=np.float32)


class TypeBFeatureBuilder:
    """B型站点特征构建器（14华友钴新材料）
    特征维度：18维
    特点：有完整污染物数据 + 完整气象数据（气象数据来源站点）
    """
    FEATURE_ORDER = FEATURE_ORDER_TYPE_B

    def __init__(self):
        self.feature_dim = FEATURE_DIM_BY_TYPE['B']

    def build_features(self, station_row: pd.Series, time_str: str) -> Tuple[np.ndarray, List[str]]:
        """构建18维特征向量"""
        features = {}
        warnings = []

        # 1. 基础污染物特征（7维）
        features['PM25'] = self._safe_get(station_row, 'PM25', None, warnings)
        features['PM10'] = self._safe_get(station_row, 'PM10', None, warnings)
        features['SO2'] = self._safe_get(station_row, 'SO2', None, warnings)
        features['NO2'] = self._safe_get(station_row, 'NO2', None, warnings)
        features['VOCs'] = self._safe_get(station_row, 'VOCs', None, warnings)
        features['PM1_0'] = self._safe_get(station_row, 'PM1_0', None, warnings)
        features['TSP'] = self._safe_get(station_row, 'TSP', None, warnings)

        # 2. 气象特征（5维）- 本站数据
        features['Temp'] = self._safe_get(station_row, '温度', 20.0, warnings)
        features['RH'] = self._safe_get(station_row, '湿度', 60.0, warnings)
        features['Pressure'] = self._safe_get(station_row, '气压', 101.3, warnings)
        features['WS'] = self._safe_get(station_row, '风速', 2.0, warnings)
        features['WD'] = self._safe_get(station_row, '风向', 180.0, warnings)

        # 3. 衍生特征（4维）
        features['VPD'] = self._calculate_vpd(features['Temp'], features['RH'])
        features['High_RH'] = 1.0 if features['RH'] > 80 else 0.0
        features['Polluted'] = 1.0 if features['PM25'] and features['PM25'] > 75 else 0.0
        features['SO2_NO2_ratio'] = self._calc_so2_no2_ratio(features.get('SO2'), features.get('NO2'))

        # 4. 时间特征（2维）
        dt = self._parse_time(time_str)
        features['Hour'] = float(dt.hour)
        features['Season'] = self._get_season(dt.month)

        return self._build_vector(features), warnings

    def _safe_get(self, row: pd.Series, col_name: str, default: Optional[float], warnings: List[str]) -> Optional[float]:
        try:
            possible_names = [col_name]
            name_mappings = {
                'PM25': ['PM25', 'PM2.5', 'PM2_5'],
                'PM10': ['PM10'],
                'PM1_0': ['PM1_0', 'PM1.0', 'PM1'],
                'NO2': ['NO2', 'NO₂'],
                'SO2': ['SO2', 'SO₂'],
                'VOCs': ['VOCs', 'VOC'],
                'TSP': ['TSP'],
                '温度': ['温度', 'Temp'],
                '湿度': ['湿度', 'RH', '相对湿度'],
                '气压': ['气压', 'Pressure'],
                '风速': ['风速', 'WS'],
                '风向': ['风向', 'WD']
            }
            possible_names.extend(name_mappings.get(col_name, []))

            for name in possible_names:
                if name in row.index:
                    val = row.get(name)
                    if not pd.isna(val) and val != '--' and val is not None:
                        return float(val)
            warnings.append(col_name)
            return default
        except:
            warnings.append(col_name)
            return default

    def _calculate_vpd(self, temp: float, rh: float) -> float:
        es = 6.11 * 10 ** (7.5 * temp / (237.3 + temp))
        return es - es * rh / 100

    def _parse_time(self, time_str: str) -> datetime:
        try:
            if isinstance(time_str, str):
                return datetime.strptime(time_str[:16], '%Y-%m-%d %H:%M')
            return time_str
        except:
            return datetime.now()

    def _get_season(self, month: int) -> float:
        if month in [3, 4, 5]: return 0.0
        elif month in [6, 7, 8]: return 1.0
        elif month in [9, 10, 11]: return 2.0
        else: return 3.0

    def _calc_so2_no2_ratio(self, so2: Optional[float], no2: Optional[float]) -> float:
        if so2 is not None and no2 is not None and no2 > 0: return so2 / no2
        elif so2 is not None: return so2 / 1.0
        return 1.0

    def _build_vector(self, features: Dict) -> np.ndarray:
        return np.array([features.get(f, 0.0) or 0.0 for f in self.FEATURE_ORDER], dtype=np.float32)


class TypeCFeatureBuilder:
    """C型站点特征构建器（16智造新城管委会、20城市森林公园）
    特征维度：16维
    特点：无SO2、NO2数据，无气象数据，气象特征使用14华友钴新材料数据
    """
    FEATURE_ORDER = FEATURE_ORDER_TYPE_C

    def __init__(self):
        self.feature_dim = FEATURE_DIM_BY_TYPE['C']

    def build_features(self, station_row: pd.Series, meteorology_row: Optional[pd.Series],
                       time_str: str) -> Tuple[np.ndarray, List[str]]:
        """构建16维特征向量"""
        features = {}
        warnings = []

        # 1. 基础污染物特征（5维）- 无SO2、NO2
        features['PM25'] = self._safe_get(station_row, 'PM25', None, warnings)
        features['PM10'] = self._safe_get(station_row, 'PM10', None, warnings)
        features['VOCs'] = self._safe_get(station_row, 'VOCs', None, warnings)
        features['PM1_0'] = self._safe_get(station_row, 'PM1_0', None, warnings)
        features['TSP'] = self._safe_get(station_row, 'TSP', None, warnings)

        # 2. 气象特征（5维）- 使用14华友钴新材料数据
        if meteorology_row is not None:
            features['Temp'] = self._safe_get(meteorology_row, '温度', 20.0, warnings)
            features['RH'] = self._safe_get(meteorology_row, '湿度', 60.0, warnings)
            features['Pressure'] = self._safe_get(meteorology_row, '气压', 101.3, warnings)
            features['WS'] = self._safe_get(meteorology_row, '风速', 2.0, warnings)
            features['WD'] = self._safe_get(meteorology_row, '风向', 180.0, warnings)
        else:
            features['Temp'] = 20.0
            features['RH'] = 60.0
            features['Pressure'] = 101.3
            features['WS'] = 2.0
            features['WD'] = 180.0

        # 3. 衍生特征（4维）- 新增PM25_PM10_ratio替代SO2_NO2_ratio
        features['VPD'] = self._calculate_vpd(features['Temp'], features['RH'])
        features['High_RH'] = 1.0 if features['RH'] > 80 else 0.0
        features['Polluted'] = 1.0 if features['PM25'] and features['PM25'] > 75 else 0.0
        features['PM25_PM10_ratio'] = self._calc_pm_ratio(features.get('PM25'), features.get('PM10'))

        # 4. 时间特征（2维）
        dt = self._parse_time(time_str)
        features['Hour'] = float(dt.hour)
        features['Season'] = self._get_season(dt.month)

        return self._build_vector(features), warnings

    def _safe_get(self, row: pd.Series, col_name: str, default: Optional[float], warnings: List[str]) -> Optional[float]:
        try:
            possible_names = [col_name]
            name_mappings = {
                'PM25': ['PM25', 'PM2.5', 'PM2_5'],
                'PM10': ['PM10'],
                'PM1_0': ['PM1_0', 'PM1.0', 'PM1'],
                'VOCs': ['VOCs', 'VOC'],
                'TSP': ['TSP'],
                '温度': ['温度', 'Temp'],
                '湿度': ['湿度', 'RH', '相对湿度'],
                '气压': ['气压', 'Pressure'],
                '风速': ['风速', 'WS'],
                '风向': ['风向', 'WD']
            }
            possible_names.extend(name_mappings.get(col_name, []))

            for name in possible_names:
                if name in row.index:
                    val = row.get(name)
                    if not pd.isna(val) and val != '--' and val is not None:
                        return float(val)
            warnings.append(col_name)
            return default
        except:
            warnings.append(col_name)
            return default

    def _calculate_vpd(self, temp: float, rh: float) -> float:
        es = 6.11 * 10 ** (7.5 * temp / (237.3 + temp))
        return es - es * rh / 100

    def _parse_time(self, time_str: str) -> datetime:
        try:
            if isinstance(time_str, str):
                return datetime.strptime(time_str[:16], '%Y-%m-%d %H:%M')
            return time_str
        except:
            return datetime.now()

    def _get_season(self, month: int) -> float:
        if month in [3, 4, 5]: return 0.0
        elif month in [6, 7, 8]: return 1.0
        elif month in [9, 10, 11]: return 2.0
        else: return 3.0

    def _calc_pm_ratio(self, pm25: Optional[float], pm10: Optional[float]) -> float:
        if pm25 is not None and pm10 is not None and pm10 > 0:
            return pm25 / pm10
        return 0.6  # 默认值

    def _build_vector(self, features: Dict) -> np.ndarray:
        return np.array([features.get(f, 0.0) or 0.0 for f in self.FEATURE_ORDER], dtype=np.float32)


def get_feature_builder(station_name: str):
    """根据站点名称获取对应的特征构建器"""
    if station_name in STATION_DATA_TYPES['A']:
        return TypeAFeatureBuilder(), 'A'
    elif station_name in STATION_DATA_TYPES['B']:
        return TypeBFeatureBuilder(), 'B'
    elif station_name in STATION_DATA_TYPES['C']:
        return TypeCFeatureBuilder(), 'C'
    else:
        return TypeAFeatureBuilder(), 'A'


# 保留原StationFeatureBuilder类名作为别名（向后兼容）
StationFeatureBuilder = TypeAFeatureBuilder


class RadarSignalCorrector:
    """雷达信号校正器 - 使用DataCorrection_03.py输出的统一校正参数"""

    # 遮挡边缘缓冲区（km）：避免遮挡边缘衍射、部分遮挡等效应的影响
    OCCLUSION_BUFFER_KM = 0.5

    def __init__(self, strict_mode: bool = True):
        """
        初始化校正器，加载校正参数

        Args:
            strict_mode: 严格模式，校正参数缺失时报错
        """
        self.strict_mode = strict_mode
        self.hardware_params = HARDWARE_PARAMS.copy()
        self.calibration_params = {}
        self.param_warnings = []

        # 统一网格
        self.unified_angles = np.linspace(ANGLE_MIN, ANGLE_MAX, ANGLE_GATES)
        self.unified_distances = np.linspace(0, RADAR_RANGE, DISTANCE_GATES)

        # 加载校正参数
        self._load_calibration_params()

        # 解析校正参数（统一参数）
        self._parse_calibration_params()

        # 加载遮挡角度信息
        self._load_occlusion_info()

        # 加载「距离剖面拉平」经验因子 F(r)（未启用时为 None，等价 F≡1）
        self._load_range_flat_factor()

        # 打印校正状态
        self._print_correction_status()

    def _load_calibration_params(self):
        """加载校正参数文件"""
        if os.path.exists(CALIBRATION_PARAMS_FILE):
            try:
                with open(CALIBRATION_PARAMS_FILE, 'rb') as f:
                    self.calibration_params = pickle.load(f)
                print(f"[OK] 成功加载校正参数: {CALIBRATION_PARAMS_FILE}")
            except Exception as e:
                print(f"[警报] 校正参数文件存在但加载失败: {e}")
                if self.strict_mode:
                    raise RuntimeError(f"校正参数加载失败，请先运行DataCorrection_03.py")
        else:
            print(f"[警报] 校正参数文件不存在: {CALIBRATION_PARAMS_FILE}")
            if self.strict_mode:
                raise RuntimeError(f"校正参数文件缺失")
            print(f"[警告] 非严格模式：将使用默认参数")

    def _parse_calibration_params(self):
        """解析校正参数，统一加载（不再分区域）"""
        missing_params = []

        # ===== 背景噪声 =====
        if 'background_noise' in self.calibration_params:
            bg_params = self.calibration_params['background_noise']
            self.background_noise = bg_params.get('recommendation', {}).get('value', None)
            if self.background_noise is None:
                self.background_noise = bg_params.get('median', 0.0)
            if self.background_noise is None:
                missing_params.append('background_noise')
                self.background_noise = 0.0
        else:
            missing_params.append('background_noise')
            self.background_noise = 0.0

        # ===== 后脉冲概率 =====
        if 'afterpulse' in self.calibration_params:
            ap_params = self.calibration_params['afterpulse']
            self.afterpulse_probability = ap_params.get('final_afterpulse_probability', 0.001)
        else:
            missing_params.append('afterpulse')
            self.afterpulse_probability = 0.001

        # ===== 重叠函数参数（统一参数，不再分区域） =====
        self.overlap_r0_default = 600.0

        if 'overlap_function' in self.calibration_params:
            ol_params = self.calibration_params['overlap_function']

            # 直接读取统一的 r0 参数
            self.overlap_r0 = ol_params.get('r0', self.overlap_r0_default)

            print(f"[OK] 统一重叠参数加载成功:")
            print(f"     r0 = {self.overlap_r0:.1f} m")
        else:
            missing_params.append('overlap_function')
            self.overlap_r0 = self.overlap_r0_default

        # ===== 量子效率 =====
        self.quantum_efficiency = self.hardware_params.get('detector_quantum_efficiency', 0.1)
        if self.quantum_efficiency is None:
            missing_params.append('quantum_efficiency')
            self.quantum_efficiency = 0.1

        # ===== 死时间 =====
        self.dead_time = 50e-9  # 50ns

        # 处理缺失参数
        if missing_params:
            self.param_warnings.extend(missing_params)
            print(f"[警报] 校正参数缺失: {', '.join(missing_params)}")
            if self.strict_mode and len(missing_params) > 2:
                raise RuntimeError(f"校正参数缺失过多")

    def _load_occlusion_info(self):
        """加载遮挡角度信息"""
        self.blocked_angles_list = []
        self.occlusion_intervals = []

        if os.path.exists(BLOCKED_ANGLES_FILE):
            try:
                with open(BLOCKED_ANGLES_FILE, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                self.blocked_angles_list = data.get('blocked_angles', [])
                self.occlusion_intervals = data.get('occlusion_intervals_geo', [])

                print(f"[OK] 加载遮挡角度信息: {len(self.blocked_angles_list)} 个遮挡角度")

                # 构建角度到遮挡起始距离的映射
                self.angle_to_occl_start = {}
                for blocked_angle in self.blocked_angles_list:
                    blocked_geo = (blocked_angle + YAW_ANGLE) % 360
                    for interval in self.occlusion_intervals:
                        geo_start = interval.get('geo_start', 0)
                        geo_end = interval.get('geo_end', 0)
                        is_cross = geo_start > geo_end

                        if is_cross:
                            if blocked_geo >= geo_start or blocked_geo <= geo_end:
                                self.angle_to_occl_start[blocked_angle] = interval.get('occl_start', 0.3)
                                break
                        else:
                            if geo_start <= blocked_geo <= geo_end:
                                self.angle_to_occl_start[blocked_angle] = interval.get('occl_start', 0.3)
                                break

            except Exception as e:
                print(f"[警报] 加载遮挡角度文件失败: {e}")
        else:
            print(f"[警报] 遮挡角度文件不存在: {BLOCKED_ANGLES_FILE}")

    def _load_range_flat_factor(self):
        """
        加载/重建「距离剖面拉平」经验因子 F(r)

        背景：校正后信号 X = P·r²/O(r)/QE 仍存在系统性「远高近低」伪迹
        （Spearman ρ≈+0.93，近场/参考≈0.80，远场/参考≈1.88；详见
         5运行日志/range_profile_diag_summary.txt）。DiagnoseBackgroundAlt_13 已排除
        背景扣除这一成因（Δ 扫到最优后远场/参考仍为 1.606），故判为【仪器距离响应残差】，
        在既有 O(r) 模型之上叠加一个径向经验因子拉平。

        平均径向剖面 P_norm(r) 由 RangeFlatFactor_14.py 标定并存入
        RANGE_FLAT_PROFILE_FILE；本方法按 config 的 γ / 限幅 / 保幅段在运行时重建 F(r)：

            F_raw(r) = P_norm(r)^(-γ)
            F_raw    = clip(F_raw, MIN_FACTOR, MAX_FACTOR)
            F(r)     = F_raw / median(F_raw over 保幅段)   ← 站群距离数值水平不变
            F(r)     = clip(F, MIN_FACTOR, MAX_FACTOR)

        因此调整 γ 或限幅只需改 config，无需重跑标定脚本。
        未启用 / 文件缺失时置 None（完全向后兼容，等价 F≡1）。
        """
        self.range_flat_factor = None
        self.range_flat_meta = {}

        if not RANGE_FLAT_ENABLE:
            return

        if not os.path.exists(RANGE_FLAT_PROFILE_FILE):
            print(f"  [警报] 距离剖面拉平已启用，但剖面文件不存在: {RANGE_FLAT_PROFILE_FILE}")
            print(f"         请先运行 RangeFlatFactor_14.py；本次按未启用处理（F≡1）")
            return

        try:
            with open(RANGE_FLAT_PROFILE_FILE, 'r', encoding='utf-8') as fh:
                prof = json.load(fh)
            r_file = np.asarray(prof['r_km'], dtype=np.float64)
            p_norm = np.asarray(prof['p_norm'], dtype=np.float64)
        except Exception as e:
            print(f"  [警报] 距离剖面文件加载失败: {e}；本次按未启用处理（F≡1）")
            return

        if len(r_file) != len(p_norm) or len(r_file) < 2:
            print(f"  [警报] 距离剖面文件格式异常（长度不一致或过短）；本次按未启用处理（F≡1）")
            return

        # 按 config 重建因子（统一由模块级的 build_range_flat_factor 实现）
        f = build_range_flat_factor(p_norm, r_file)

        # 对齐到本次实际距离网格（通常两者都是 250 门 0~7.5km；
        # 插值是为了将来改 RADAR_RESOLUTION / RADAR_RANGE 时不会错位）
        f = np.interp(self.unified_distances, r_file, f)
        self.range_flat_factor = f.astype(np.float32)
        self.range_flat_meta = prof.get('meta', {}) or {}

        print("[OK] 距离剖面拉平因子加载成功")
        print(f"     γ = {RANGE_FLAT_GAMMA}，限幅 [{RANGE_FLAT_MIN_FACTOR}, {RANGE_FLAT_MAX_FACTOR}]，"
              f"保幅段 {RANGE_FLAT_NORM_BAND} km")
        print(f"     因子范围 [{self.range_flat_factor.min():.3f}, "
              f"{self.range_flat_factor.max():.3f}]")
        if self.range_flat_meta.get('n_times'):
            print(f"     剖面标定: {self.range_flat_meta['n_times']} 个时刻，"
                  f"{self.range_flat_meta.get('created_at', '未知时间')}")

    def _print_correction_status(self):
        """打印校正状态汇总"""
        print("\n雷达信号校正器状态:")
        print(f"  严格模式: {self.strict_mode}")
        print(f"  遮挡角度数: {len(self.blocked_angles_list)}")
        print(f"  背景噪声: {self.background_noise:.4f}")
        print(f"  后脉冲概率: {self.afterpulse_probability:.6f}")
        print(f"  重叠r0: {self.overlap_r0:.1f} m (统一参数)")
        print(f"  量子效率: {self.quantum_efficiency:.2f}")
        print(f"  死时间: {self.dead_time*1e9:.1f} ns")
        if self.range_flat_factor is not None:
            f = self.range_flat_factor
            print(f"  距离剖面拉平: 已启用 γ={RANGE_FLAT_GAMMA}, "
                  f"因子范围 [{f.min():.3f}, {f.max():.3f}], "
                  f"保幅段 {RANGE_FLAT_NORM_BAND} km")
        else:
            print(f"  距离剖面拉平: 未启用 (F≡1)")

    def apply_occlusion_mask(self, signal_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        应用遮挡掩码，将遮挡区域的信号标记为NaN

        改进方案（方案三）：
        - 在遮挡起始距离之前设置缓冲区（OCCLUSION_BUFFER_KM）
        - 缓冲区内的信号标记为无效，避免遮挡边缘衍射、部分遮挡等效应的影响

        Args:
            signal_matrix: 信号矩阵 (距离×角度)

        Returns:
            (处理后的信号矩阵, 遮挡掩码)
        """
        signal = signal_matrix.copy().astype(np.float32)
        blocked_mask = np.zeros(signal.shape, dtype=bool)

        angle_resolution = ANGLE_RESOLUTION
        buffer_km = RadarSignalCorrector.OCCLUSION_BUFFER_KM

        # 统计信息
        occl_angle_count = 0
        buffer_count = 0

        # 对每个遮挡角度，标记遮挡区域和缓冲区为无效
        for j, radar_angle in enumerate(self.unified_angles):
            for blocked_angle in self.blocked_angles_list:
                if abs(radar_angle - blocked_angle) <= angle_resolution * 0.5:
                    occl_start_km = self.angle_to_occl_start.get(blocked_angle, 0.3)

                    # 计算缓冲区起始距离（遮挡距离 - 缓冲区宽度）
                    buffer_start_km = max(0.0, occl_start_km - buffer_km)

                    # 缓冲区起始索引
                    buffer_idx_start = int(buffer_start_km / RADAR_RESOLUTION)
                    # 遮挡起始索引
                    occl_idx_start = int(occl_start_km / RADAR_RESOLUTION)

                    if buffer_idx_start < len(self.unified_distances):
                        # 标记缓冲区和遮挡区域为无效
                        # buffer_idx_start ~ 末尾 全部标记为NaN
                        signal[buffer_idx_start:, j] = np.nan
                        blocked_mask[buffer_idx_start:, j] = True

                        occl_angle_count += 1
                        buffer_count += (occl_idx_start - buffer_idx_start)
                    break

        blocked_count = np.sum(blocked_mask)
        total_count = blocked_mask.size
        print(f"  遮挡掩码应用: {blocked_count}/{total_count} ({blocked_count/total_count*100:.1f}%) 标记为无效")
        print(f"  遮挡角度数: {occl_angle_count}, 缓冲区范围: {buffer_km}km")

        return signal, blocked_mask

    def apply_corrections(self, signal_matrix: np.ndarray,
                          distances: np.ndarray,
                          apply_occlusion: bool = True,
                          visualize: bool = False,
                          sample_idx: int = 0) -> Tuple[np.ndarray, Optional[Dict]]:
        """
        按照标准顺序应用校正：
        1. 遮挡区域标记（可选）
        2. 死时间校正
        3. 后脉冲校正
        4. 背景噪声去除
        5. 量子效率校正
        6. 几何重叠校正
        7. 距离校正 (r²)
        8. 距离剖面拉平校正（径向经验因子 F(r)，可选，见 _load_range_flat_factor）

        Args:
            signal_matrix: 原始信号矩阵 (距离×角度)
            distances: 距离数组 (km)
            apply_occlusion: 是否应用遮挡掩码
            visualize: 是否生成可视化对比
            sample_idx: 样本索引

        Returns:
            (校正后的信号, 校正过程记录)
        """
        try:
            original_signal = signal_matrix.copy()
            correction_log = {}

            signal = signal_matrix.copy().astype(np.float32)

            # ===== 1. 遮挡区域标记 =====
            if apply_occlusion and self.blocked_angles_list:
                signal, blocked_mask = self.apply_occlusion_mask(signal)
                correction_log['blocked_mask'] = blocked_mask
                correction_log['blocked_ratio'] = np.sum(blocked_mask) / blocked_mask.size

            correction_log['after_occlusion'] = signal.copy()

            # ===== 2. 死时间校正 =====
            dt = self.dead_time
            max_count_rate = 0.9 / dt

            valid_mask = ~np.isnan(signal) & (signal > 0)
            corrected_rate = signal / (1 - signal * dt)
            signal = np.where(valid_mask, np.minimum(corrected_rate, max_count_rate), signal)

            correction_log['after_dead_time'] = signal.copy()

            # ===== 3. 后脉冲校正 =====
            r_km = distances
            afterpulse_decay = 0.15  # km

            angle_means = np.nanmean(signal, axis=0) * self.afterpulse_probability
            decay_factors = np.exp(-r_km / afterpulse_decay)
            afterpulse_correction = decay_factors[:, np.newaxis] * angle_means[np.newaxis, :]
            signal = signal - afterpulse_correction

            valid_mask = ~np.isnan(signal)
            signal = np.where(valid_mask, np.maximum(signal, 0), signal)

            correction_log['after_afterpulse'] = signal.copy()

            # ===== 4. 背景噪声去除 =====
            far_field_start_idx = int(4.0 / RADAR_RESOLUTION)
            if far_field_start_idx < signal.shape[0]:
                far_field_signal = signal[far_field_start_idx:, :]
                valid_far = far_field_signal[~np.isnan(far_field_signal) & (far_field_signal > 0)]
                if len(valid_far) > 0:
                    bg_estimated = np.percentile(valid_far, 4)
                    bg = min(self.background_noise, bg_estimated) if self.background_noise > 0 else bg_estimated
                else:
                    bg = self.background_noise
            else:
                bg = self.background_noise

            valid_mask = ~np.isnan(signal)
            signal = np.where(valid_mask, signal - bg, signal)
            signal = np.where(valid_mask & (signal < 0), 0, signal)

            correction_log['background_used'] = bg
            correction_log['after_background'] = signal.copy()

            # ===== 5. 量子效率校正 =====
            qe_correction = 1.0 / self.quantum_efficiency
            valid_mask = ~np.isnan(signal)
            signal = np.where(valid_mask, signal * qe_correction, signal)

            correction_log['qe_correction_factor'] = qe_correction
            correction_log['after_qe'] = signal.copy()

            # ===== 6. 几何重叠校正（统一参数） =====
            # 所有有效信号统一使用同一个 r0 参数进行校正
            # 遮挡区域已被标记为 NaN，不参与校正

            r_m = distances * 1000  # 米

            # 统一使用 overlap_r0 进行重叠校正
            overlap_r0 = self.overlap_r0
            overlap_factor = 1 - np.exp(-(r_m / overlap_r0) ** 2)
            overlap_factor = np.maximum(overlap_factor, 0.01)

            # 扩展到所有角度
            overlap_factor_matrix = np.tile(overlap_factor[:, np.newaxis], (1, ANGLE_GATES))

            print(f"  重叠校正使用统一参数 r0={overlap_r0:.1f}m")

            # 应用重叠校正（跳过NaN）
            valid_mask = ~np.isnan(signal)
            signal = np.where(valid_mask, signal / overlap_factor_matrix, signal)

            correction_log['overlap_r0_used'] = overlap_r0
            correction_log['overlap_factor_mean'] = np.mean(overlap_factor)
            correction_log['after_overlap'] = signal.copy()

            # ===== 7. 距离校正 (r²) =====
            r_squared = distances ** 2
            valid_mask = ~np.isnan(signal)
            signal = np.where(valid_mask, signal * r_squared[:, np.newaxis], signal)

            correction_log['after_range'] = signal.copy()

            # ===== 8. 距离剖面拉平校正（径向经验因子 F(r)）=====
            # 拉平 X 残余的「远高近低」伪迹（仪器距离响应残差），
            # 详见 _load_range_flat_factor 的说明。因子仅随距离变化，
            # 乘在这里等价于对整条校正链做一次总的距离响应修正。
            if self.range_flat_factor is not None:
                rf = self.range_flat_factor
                if len(rf) != signal.shape[0]:
                    # 距离网格与标定时不一致（如改了 RADAR_RESOLUTION/RADAR_RANGE），
                    # 按实际距离重采样
                    rf = np.interp(distances, self.unified_distances,
                                   rf).astype(np.float32)
                valid_mask = ~np.isnan(signal)
                signal = np.where(valid_mask, signal * rf[:, np.newaxis], signal)
                correction_log['range_flat_enabled'] = True
                correction_log['range_flat_factor'] = rf.copy()
            else:
                correction_log['range_flat_enabled'] = False

            correction_log['after_range_flat'] = signal.copy()

            # 可视化
            if visualize:
                self._visualize_correction_comparison(
                    original_signal, signal, distances,
                    correction_log, sample_idx
                )

            return signal, correction_log

        except Exception as e:
            print(f"校正过程失败: {e}")
            import traceback
            traceback.print_exc()
            return signal_matrix.astype(np.float32), None

    def _visualize_correction_comparison(self, original: np.ndarray,
                                          corrected: np.ndarray,
                                          distances: np.ndarray,
                                          correction_log: Dict,
                                          sample_idx: int):
        """可视化校正前后信号对比"""
        fig = plt.figure(figsize=(16, 10))
        gs = gridspec.GridSpec(2, 3)

        # 选择三个典型角度进行对比（示例角度，非特定遮挡区域）
        angle1 = 240.0   # 示例角度1
        angle2 = 100.0   # 示例角度2
        angle3 = 180.0   # 示例角度3

        idx1 = int((angle1 - ANGLE_MIN) / ANGLE_RESOLUTION)
        idx2 = int((angle2 - ANGLE_MIN) / ANGLE_RESOLUTION)
        idx3 = int((angle3 - ANGLE_MIN) / ANGLE_RESOLUTION)

        # ===== 1. 示例角度1信号 =====
        ax1 = plt.subplot(gs[0, 0])
        valid_orig = original[:, idx1]
        valid_corr = corrected[:, idx1]
        orig_non_nan = valid_orig[~np.isnan(valid_orig)]
        corr_non_nan = valid_corr[~np.isnan(valid_corr)]
        ax1.plot(distances[:len(orig_non_nan)], orig_non_nan, 'b-', linewidth=1, alpha=0.7, label='原始')
        ax1.plot(distances[:len(corr_non_nan)], corr_non_nan, 'r-', linewidth=1, alpha=0.7, label='校正后')
        ax1.set_xlabel('距离 (km)')
        ax1.set_ylabel('信号强度')
        ax1.set_title(f'示例角度1\n雷达角度~{angle1:.0f}°')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # ===== 2. 示例角度2信号 =====
        ax2 = plt.subplot(gs[0, 1])
        valid_orig = original[:, idx2]
        valid_corr = corrected[:, idx2]
        orig_non_nan = valid_orig[~np.isnan(valid_orig)]
        corr_non_nan = valid_corr[~np.isnan(valid_corr)]
        ax2.plot(distances[:len(orig_non_nan)], orig_non_nan, 'b-', linewidth=1, alpha=0.7, label='原始')
        ax2.plot(distances[:len(corr_non_nan)], corr_non_nan, 'r-', linewidth=1, alpha=0.7, label='校正后')
        ax2.set_xlabel('距离 (km)')
        ax2.set_ylabel('信号强度')
        ax2.set_title(f'示例角度2\n雷达角度~{angle2:.0f}°')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # ===== 3. 示例角度3信号 =====
        ax3 = plt.subplot(gs[0, 2])
        valid_orig = original[:, idx3]
        valid_corr = corrected[:, idx3]
        orig_non_nan = valid_orig[~np.isnan(valid_orig)]
        corr_non_nan = valid_corr[~np.isnan(valid_corr)]
        ax3.plot(distances[:len(orig_non_nan)], orig_non_nan, 'b-', linewidth=1, alpha=0.7, label='原始')
        ax3.plot(distances[:len(corr_non_nan)], corr_non_nan, 'r-', linewidth=1, alpha=0.7, label='校正后')
        ax3.set_xlabel('距离 (km)')
        ax3.set_ylabel('信号强度')
        ax3.set_title(f'示例角度3\n雷达角度~{angle3:.0f}°')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # ===== 4. 校正参数摘要 =====
        ax4 = plt.subplot(gs[1, :])
        ax4.axis('off')

        summary_text = f"""
        雷达信号校正参数摘要 (样本 #{sample_idx}):

        校正流程（按顺序执行）:
        1. 遮挡区域标记：{len(self.blocked_angles_list)} 个遮挡角度，缓冲区 {RadarSignalCorrector.OCCLUSION_BUFFER_KM} km
        2. 死时间校正: dt = {self.dead_time*1e9:.1f} ns
        3. 后脉冲校正: beta = {self.afterpulse_probability:.6f}
        4. 背景噪声去除: bg = {correction_log.get('background_used', 0):.2f}
        5. 量子效率校正: QE = {self.quantum_efficiency:.2f}
        6. 几何重叠校正: 统一使用 r0 = {self.overlap_r0:.1f} m
        7. 距离校正: 乘以 r²
        8. 距离剖面拉平: {'已启用 γ=%.2f' % RANGE_FLAT_GAMMA if self.range_flat_factor is not None else '未启用'}

        校正效果:
        - 原始信号均值: {np.nanmean(original):.2f}
        - 校正后信号均值: {np.nanmean(corrected):.2f}
        - 遮挡比例: {correction_log.get('blocked_ratio', 0)*100:.1f}%
        """

        ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes,
                 verticalalignment='top', fontsize=10,
                 bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.8))

        plt.suptitle(f'雷达信号校正前后对比 (样本 #{sample_idx})', fontsize=14, fontweight='bold')
        plt.tight_layout()

        output_path = os.path.join(OUTPUT_DIR, f'correction_comparison_sample_{sample_idx}.png')
        plt.savefig(output_path, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"  校正对比可视化已保存: {output_path}")


class CorrectedSignalVisualizer:
    """校正后信号可视化与分析"""

    def __init__(self):
        self.unified_angles = np.linspace(ANGLE_MIN, ANGLE_MAX, ANGLE_GATES)
        self.unified_distances = np.linspace(0, RADAR_RANGE, DISTANCE_GATES)
        self.angles_geo = radar_to_geo(self.unified_angles)

    def visualize_corrected_signal_plane(self, signal_matrix: np.ndarray,
                                          sample_idx: int = 0,
                                          time_str: str = "") -> str:
        """
        绘制校正后的雷达信号平面图（地理坐标系）

        Args:
            signal_matrix: 校正后的信号矩阵 (距离×角度)
            sample_idx: 样本索引
            time_str: 时间字符串

        Returns:
            保存的图像路径
        """
        print(f"\n[绘制校正后信号平面图] 样本 #{sample_idx}")

        # 按地理角度排序
        sort_idx = np.argsort(self.angles_geo)
        angles_geo_sorted = self.angles_geo[sort_idx]
        signal_geo = signal_matrix[:, sort_idx]

        # 创建极坐标图
        fig, ax = plt.subplots(figsize=(14, 14), subplot_kw={'projection': 'polar'})

        # 处理NaN（遮挡区域）
        signal_plot = signal_geo.copy()
        signal_plot = np.nan_to_num(signal_plot, nan=0)

        # 归一化用于显示
        valid_signal = signal_plot[signal_plot > 0]
        if len(valid_signal) > 0:
            vmax = np.percentile(valid_signal, 95)
            vmin = np.percentile(valid_signal, 5)
        else:
            vmax = 1
            vmin = 0

        # 颜色映射
        colors_list = [(0.2, 0.2, 0.2), (0.4, 0.4, 0.6), (0.6, 0.8, 0.6), (0.8, 1.0, 0.8), (1.0, 1.0, 0.4)]
        cmap = LinearSegmentedColormap.from_list('signal', colors_list)

        theta_plot = np.radians(angles_geo_sorted)
        r_grid, theta_grid = np.meshgrid(self.unified_distances, theta_plot)
        intensity_plot = signal_plot.T

        # 绘制信号
        im = ax.pcolormesh(theta_grid, r_grid, intensity_plot, cmap=cmap,
                          shading='gouraud', vmin=vmin, vmax=vmax)

        # 绘制站点
        station_colors = {'train': 'blue', 'validate': 'green'}
        station_markers = {'train': 's', 'validate': 'o'}

        for name, info in ALL_STATIONS.items():
            geo_az = radar_to_geo(info['azimuth'])
            theta = np.radians(geo_az)
            r = info['distance']
            style = 'train' if name in STATIONS else 'validate'
            ax.scatter(theta, r, c=station_colors[style], marker=station_markers[style],
                      s=250, edgecolor='white', lw=3, zorder=10)
            ax.annotate(name, (theta, r + 0.5), fontsize=11, ha='center',
                       color=station_colors[style], fontweight='bold')

        # 设置极坐标
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.set_rlim(0, 7.5)
        ax.set_rticks([1, 2, 3, 4, 5, 6, 7])
        ax.set_rlabel_position(45)

        # 方位标注
        for ang, lab in [(0, '北'), (90, '东'), (180, '南'), (270, '西')]:
            ax.annotate(lab, (np.radians(ang), 8.2), fontsize=16, ha='center', fontweight='bold')

        # 图例
        legend_elements = [
            plt.matplotlib.lines.Line2D([0], [0], marker='s', color='w', mfc='blue', ms=12, label='省控站点'),
            plt.matplotlib.lines.Line2D([0], [0], marker='o', color='w', mfc='green', ms=12, label='乡镇站点'),
        ]
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.25, 1.0), fontsize=11)

        ax.set_title(f'校正后雷达信号平面图\n{time_str}', fontsize=14, pad=20)

        cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.12)
        cbar.set_label('校正后信号强度', fontsize=12)

        save_path = os.path.join(OUTPUT_DIR, f'corrected_signal_plane_sample_{sample_idx}.png')
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"  ✓ 保存: {save_path}")

        return save_path

    def save_corrected_signals(self):
        """占位方法：校正后信号的保存由 DataFusionPipeline.save_corrected_signals 负责"""
        pass


class RadarDataLoader:
    """雷达数据加载器（JSON格式）"""

    def __init__(self, radar_data_dir: str):
        self.radar_data_dir = radar_data_dir
        self.radar_files = []

        self.unified_distances = np.linspace(0, RADAR_RANGE, DISTANCE_GATES)
        self.unified_angles = np.linspace(ANGLE_MIN, ANGLE_MAX, ANGLE_GATES)

        self.blocked_angles = self._load_blocked_angles()

    def _load_blocked_angles(self) -> List[float]:
        """加载遮挡角度列表"""
        if os.path.exists(BLOCKED_ANGLES_FILE):
            with open(BLOCKED_ANGLES_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data.get('blocked_angles', [])
        return []

    def get_radar_files(self) -> List[str]:
        """获取训练数据目录下的JSON文件（2026年8月训练期数据）"""
        self.radar_files = []

        if not os.path.exists(self.radar_data_dir):
            print(f"[错误] 训练数据目录不存在: {self.radar_data_dir}")
            return self.radar_files

        # 遍历日期文件夹
        for date_folder in sorted(os.listdir(self.radar_data_dir)):
            date_path = os.path.join(self.radar_data_dir, date_folder)
            if not os.path.isdir(date_path):
                continue

            # 查找Raw目录或直接在日期目录下查找JSON文件
            raw_path = os.path.join(date_path, "Raw")
            if not os.path.exists(raw_path):
                raw_path = date_path

            for f in os.listdir(raw_path):
                if f.endswith(".json"):
                    self.radar_files.append(os.path.join(raw_path, f))

        self.radar_files.sort()
        print(f"数据目录: {self.radar_data_dir}")
        print(f"找到 {len(self.radar_files)} 个JSON文件")
        return self.radar_files

    def parse_file_time(self, file_name: str) -> Optional[datetime]:
        """从JSON文件名解析时间（格式：YYYYMMDDHHMMSS_84_PPI.json）"""
        try:
            # 提取文件名中的时间部分
            time_str = file_name[:14]  # YYYYMMDDHHMMSS
            return datetime.strptime(time_str, "%Y%m%d%H%M%S")
        except:
            try:
                time_str = file_name[:12]  # YYYYMMDDHHMM
                return datetime.strptime(time_str, "%Y%m%d%H%M")
            except:
                return None

    def load_json_data(self, file_path: str) -> Optional[Dict]:
        """
        加载单个JSON文件的雷达数据

        JSON格式说明：
        - data是一个列表，每个元素包含一个角度的数据
        - 每个record包含：HAngle（角度）、ValueArray（信号值数组）
        - 矩阵形状：(DISTANCE_GATES, ANGLE_GATES) = (250, 500)
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            if not data or not isinstance(data, list):
                return None

            # 初始化信号矩阵
            matrix = np.full((DISTANCE_GATES, ANGLE_GATES), np.nan, dtype=np.float32)

            # 填充数据
            for record in data:
                angle = record.get('HAngle')
                value_array = record.get('ValueArray', [])

                if angle is None or not value_array:
                    continue

                # 找到对应的角度索引
                angle_idx = np.argmin(np.abs(self.unified_angles - angle))

                # 填入信号值
                n = min(len(value_array), DISTANCE_GATES)
                matrix[:n, angle_idx] = value_array[:n]

            # 解析时间
            file_name = os.path.basename(file_path)
            time = self.parse_file_time(file_name)

            return {
                'time': time,
                'file_name': file_name,
                'signals': matrix,
                'distances': self.unified_distances.copy(),
                'angles': self.unified_angles.copy()
            }

        except Exception as e:
            print(f"加载JSON文件 {file_path} 失败: {e}")
            return None


class SectorSignalExtractor:
    """扇形区域信号提取器 - 五区域角度划分方案"""

    def __init__(self):
        self.unified_angles = np.linspace(ANGLE_MIN, ANGLE_MAX, ANGLE_GATES)

    def extract_sector_signal(self, signal_matrix: np.ndarray,
                              sector_start: float, sector_end: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        提取区域角度范围内的信号

        Args:
            signal_matrix: 信号矩阵 (距离×角度)
            sector_start: 区域起始角度
            sector_end: 区域结束角度

        Returns:
            (区域信号矩阵, 角度索引数组)
        """
        mask = (self.unified_angles >= sector_start) & (self.unified_angles < sector_end)
        sector_indices = np.where(mask)[0]

        if len(sector_indices) == 0:
            return signal_matrix, np.array([])

        return signal_matrix[:, sector_indices], sector_indices


class DataFusionPipeline:
    """数据融合流水线（衢州项目版本）

    主要修改：
    1. 按分钟精确匹配时间
    2. 五区域角度划分方案
    3. 分类型特征构建
    4. 统一使用14华友钴新材料的气象数据
    """

    def __init__(self, apply_correction: bool = True, strict_mode: bool = True):
        self.radar_loader = RadarDataLoader(TRAINING_DATA_DIR)
        self.sector_extractor = SectorSignalExtractor()
        self.visualizer = CorrectedSignalVisualizer()

        self.apply_correction = apply_correction
        self.strict_mode = strict_mode
        self.corrector = None

        if apply_correction:
            try:
                self.corrector = RadarSignalCorrector(strict_mode=strict_mode)
            except RuntimeError as e:
                print(f"\n[严重警报] 校正器初始化失败: {e}")
                if strict_mode:
                    raise
                else:
                    self.apply_correction = False

        self.station_data = {}  # 按站点名称存储，键为分钟级时间
        self.meteorology_data = {}  # 14华友钴新材料的气象数据
        self.processed_data = []

        # 校正后信号存储
        self.corrected_signals_all = []
        self.corrected_timestamps = []

        self.output_dir = OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)

        self.correction_stats = []
        self.visualized_samples = 0

        # 断点续传相关
        self.progress_file = os.path.join(self.output_dir, 'fusion_progress.json')
        self.batch_size_days = 10
        self.temp_output_prefix = 'processed_data_batch_'

        # 时间匹配统计
        self.match_stats = {'exact': 0, 'pm1': 0, 'pm5': 0, 'not_found': 0}

    def _load_progress(self) -> Dict:
        """加载处理进度"""
        if os.path.exists(self.progress_file):
            try:
                with open(self.progress_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                return {'processed_dates': [], 'total_records': 0}
        return {'processed_dates': [], 'total_records': 0}

    def _save_progress(self, processed_dates: List[str], total_records: int):
        """保存处理进度"""
        progress = {
            'processed_dates': processed_dates,
            'total_records': total_records,
            'last_update': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        with open(self.progress_file, 'w', encoding='utf-8') as f:
            json.dump(progress, f, indent=2, ensure_ascii=False)

    def _save_batch_data(self, batch_data: List[Dict], batch_idx: int):
        """保存一批处理结果"""
        if not batch_data:
            return

        batch_file = os.path.join(self.output_dir, f'{self.temp_output_prefix}{batch_idx}.pkl')
        with open(batch_file, 'wb') as f:
            pickle.dump(batch_data, f)
        print(f"  批次 {batch_idx} 已保存: {len(batch_data)} 条记录 -> {batch_file}")

    def _merge_all_batches(self) -> List[Dict]:
        """合并所有批次数据"""
        all_data = []
        batch_files = sorted(glob.glob(os.path.join(self.output_dir, f'{self.temp_output_prefix}*.pkl')))

        for batch_file in batch_files:
            try:
                with open(batch_file, 'rb') as f:
                    batch_data = pickle.load(f)
                    all_data.extend(batch_data)
            except Exception as e:
                print(f"  [警告] 加载批次文件失败: {batch_file}, {e}")

        print(f"\n合并完成: 共 {len(all_data)} 条记录")
        return all_data

    def load_all_station_data(self) -> bool:
        """加载所有训练站点数据和气象数据（分钟级时间索引）"""
        print("\n" + "=" * 60)
        print("加载训练站点监测数据（分钟级时间索引）")
        print("=" * 60)

        load_errors = []

        # 加载训练站点数据
        for station_name, station_info in STATIONS.items():
            # 从训练站点子目录加载
            file_path = os.path.join(TRAINING_STATIONS_DIR, os.path.basename(station_info['data_file']))

            if os.path.exists(file_path):
                try:
                    df = pd.read_excel(file_path)

                    # 查找时间列
                    time_col = None
                    possible_time_cols = ['时间', 'datetime', 'date', '时间戳', 'timestamp']
                    for col in possible_time_cols:
                        if col in df.columns:
                            time_col = col
                            break

                    if time_col is None:
                        for col in df.columns:
                            if '时间' in str(col).lower() or 'time' in str(col).lower():
                                time_col = col
                                break

                    if time_col is None:
                        load_errors.append(station_name)
                        continue

                    df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
                    df = df.dropna(subset=[time_col])

                    # 按分钟建立索引（关键修改：精确到分钟）
                    time_indexed = {}
                    for _, row in df.iterrows():
                        # 精确到分钟，秒置零
                        minute_time = row[time_col].replace(second=0, microsecond=0)
                        time_indexed[minute_time] = row

                    self.station_data[station_name] = time_indexed
                    print(f"  [OK] {station_name}: {len(time_indexed)} 个分钟级时间点")

                except Exception as e:
                    load_errors.append(station_name)
                    print(f"  [警报] {station_name} 加载失败: {e}")
            else:
                load_errors.append(station_name)
                print(f"  [警报] {station_name}: 文件不存在 {file_path}")

        if load_errors and len(load_errors) == len(STATIONS):
            raise RuntimeError("所有站点数据加载失败")

        # 加载气象数据（14华友钴新材料）
        meteo_station_name = METEOROLOGY_SOURCE_STATION
        if meteo_station_name in self.station_data:
            # 气象数据已经在站点数据中加载
            self.meteorology_data = self.station_data[meteo_station_name]
            print(f"  [OK] 气象数据来源: {meteo_station_name}, {len(self.meteorology_data)} 个时间点")
        else:
            print(f"  [信息] 气象数据来源站点 {meteo_station_name} 未在站点数据中找到")

        return len(self.station_data) > 0

    def match_station_data(self, radar_time: datetime, station_name: str) -> Tuple[Optional[pd.Series], str]:
        """
        按分钟精确匹配站点数据

        匹配优先级：
        1. 精确分钟匹配（优先）
        2. ±1分钟内匹配
        3. ±5分钟内匹配（最后选择）
        """
        station_index = self.station_data.get(station_name, {})

        if not station_index:
            return None, 'not_found'

        # 精确到分钟的时间
        exact_time = radar_time.replace(second=0, microsecond=0)

        # 1. 精确分钟匹配（优先）
        if exact_time in station_index:
            return station_index[exact_time], 'exact'

        # 2. ±1分钟内匹配
        for delta in [-1, 1]:
            nearby_time = exact_time + timedelta(minutes=delta)
            if nearby_time in station_index:
                return station_index[nearby_time], 'pm1'

        # 3. ±5分钟内匹配（最后选择）
        for delta in range(-5, 6):
            if delta == 0 or abs(delta) == 1:
                continue
            nearby_time = exact_time + timedelta(minutes=delta)
            if nearby_time in station_index:
                return station_index[nearby_time], 'pm5'

        return None, 'not_found'

    def match_meteorology_data(self, radar_time: datetime) -> Optional[pd.Series]:
        """匹配气象数据（14华友钴新材料）"""
        if not self.meteorology_data:
            return None

        exact_time = radar_time.replace(second=0, microsecond=0)

        # 精确匹配
        if exact_time in self.meteorology_data:
            return self.meteorology_data[exact_time]

        # ±1分钟
        for delta in [-1, 1]:
            nearby_time = exact_time + timedelta(minutes=delta)
            if nearby_time in self.meteorology_data:
                return self.meteorology_data[nearby_time]

        # ±5分钟
        for delta in range(-5, 6):
            if abs(delta) <= 1:
                continue
            nearby_time = exact_time + timedelta(minutes=delta)
            if nearby_time in self.meteorology_data:
                return self.meteorology_data[nearby_time]

        return None

    def process_all_radar_data(self, max_files: Optional[int] = None,
                               visualize_samples: int = 3) -> List[Dict]:
        """
        处理所有雷达数据，与站点数据融合（按分钟精确匹配）
        五区域角度划分方案：A区(-31°~1°)、B区(1°~24°)、C区(24°~51°)、D区(51°~81°)、E区(81°~111°)
        """
        print("\n" + "=" * 60)
        print("处理雷达数据并与站点融合（分钟级时间匹配）")
        print("五区域角度划分：A区(-31°~1°)、B区(1°~24°)、C区(24°~51°)、D区(51°~81°)、E区(81°~111°)")
        if self.apply_correction:
            print("雷达信号校正: 已启用（遮挡去除 + 分区域重叠校正）")
        print("=" * 60)

        # 加载进度
        progress = self._load_progress()
        processed_dates = set(progress.get('processed_dates', []))
        total_records_saved = progress.get('total_records', 0)

        if processed_dates:
            print(f"\n检测到之前的进度: 已处理 {len(processed_dates)} 天, {total_records_saved} 条记录")

        # 获取所有雷达文件
        all_radar_files = self.radar_loader.get_radar_files()
        if max_files:
            all_radar_files = all_radar_files[:max_files]

        if not all_radar_files:
            print("[错误] 未找到任何雷达数据文件")
            return []

        # 按日期分组文件
        files_by_date = defaultdict(list)
        for radar_file in all_radar_files:
            file_name = os.path.basename(radar_file)
            date_str = file_name[:8]  # YYYYMMDD
            files_by_date[date_str].append(radar_file)

        all_dates = sorted(files_by_date.keys())
        pending_dates = [d for d in all_dates if d not in processed_dates]

        print(f"总日期数: {len(all_dates)}, 待处理: {len(pending_dates)}")

        if not pending_dates:
            print("\n所有数据已处理完成，正在合并结果...")
            self.processed_data = self._merge_all_batches()
            return self.processed_data

        sample_count = 0
        batch_idx = len(processed_dates) // self.batch_size_days + 1
        batch_data = []
        batch_dates_processed = []

        # 重置匹配统计
        self.match_stats = {'exact': 0, 'pm1': 0, 'pm5': 0, 'not_found': 0}

        for date_idx, date_str in enumerate(tqdm(pending_dates, desc="处理日期")):
            date_files = files_by_date[date_str]

            for radar_file in date_files:
                try:
                    # 加载JSON数据
                    json_data = self.radar_loader.load_json_data(radar_file)

                    if json_data is None or json_data['time'] is None:
                        continue

                    radar_time = json_data['time']

                    # 保存原始信号
                    original_signal = json_data['signals'].copy()

                    # 应用校正
                    if self.apply_correction and self.corrector:
                        corrected_signal, correction_log = self.corrector.apply_corrections(
                            json_data['signals'],
                            json_data['distances'],
                            apply_occlusion=True,
                            visualize=False
                        )
                        json_data['signals'] = corrected_signal
                    else:
                        correction_log = None

                    sample_count += 1

                    # 为每个训练站点创建数据记录
                    for station_name, station_info in STATIONS.items():
                        # 获取站点区域配置
                        sector_config = TRAINING_STATION_SECTORS.get(station_name, {})
                        sector_start = sector_config.get('sector_start', station_info.get('sector_start', station_info['azimuth'] - 15))
                        sector_end = sector_config.get('sector_end', station_info.get('sector_end', station_info['azimuth'] + 15))
                        region_code = sector_config.get('region_code', station_info.get('region', 'A'))
                        station_type = station_info.get('station_type', 'A')

                        # 按分钟精确匹配站点数据
                        station_row, match_type = self.match_station_data(radar_time, station_name)

                        if station_row is None:
                            self.match_stats['not_found'] += 1
                            continue

                        self.match_stats[match_type] += 1

                        # 匹配气象数据（14华友钴新材料）
                        meteorology_row = self.match_meteorology_data(radar_time)

                        # 获取特征构建器
                        feature_builder, builder_type = get_feature_builder(station_name)

                        # 构建特征向量
                        time_str = str(radar_time)

                        if builder_type == 'B':
                            # B型站点：不需要单独的气象数据
                            station_features, feat_warnings = feature_builder.build_features(
                                station_row, time_str
                            )
                        else:
                            # A型和C型：需要14华友钴新材料的气象数据
                            station_features, feat_warnings = feature_builder.build_features(
                                station_row, meteorology_row, time_str
                            )

                        # 提取区域信号（五区域角度划分）
                        sector_signal, sector_indices = self.sector_extractor.extract_sector_signal(
                            json_data['signals'],
                            sector_start,
                            sector_end
                        )

                        # 构建数据记录
                        data_record = {
                            'time': radar_time,
                            'match_type': match_type,  # 匹配类型：exact/pm1/pm5
                            'station_name': station_name,
                            'station_type': station_type,
                            'region_code': region_code,
                            'radar_signal': json_data['signals'],
                            'original_signal': original_signal,
                            'sector_signal': sector_signal,
                            'sector_indices': sector_indices,
                            'sector_start': sector_start,
                            'sector_end': sector_end,
                            'distances': json_data['distances'],
                            'angles': json_data['angles'],
                            'station_features': station_features,
                            'feature_dim': len(station_features),
                            'station_distance': station_info['distance'],
                            'station_azimuth': station_info['azimuth'],
                            'yaw_angle': YAW_ANGLE,
                            'corrected': self.apply_correction,
                            'feature_warnings': feat_warnings
                        }

                        batch_data.append(data_record)

                except Exception as e:
                    print(f"\n文件处理失败: {radar_file}, {e}")
                    continue

            batch_dates_processed.append(date_str)

            # 每10天保存一次
            if len(batch_dates_processed) >= self.batch_size_days:
                self._save_batch_data(batch_data, batch_idx)
                total_records_saved += len(batch_data)

                all_processed = list(processed_dates) + batch_dates_processed
                self._save_progress(all_processed, total_records_saved)

                print(f"\n  批次 {batch_idx} 完成: {len(batch_dates_processed)} 天, {len(batch_data)} 条记录")
                print(f"  匹配统计: 精确={self.match_stats['exact']}, ±1分={self.match_stats['pm1']}, ±5分={self.match_stats['pm5']}, 未找到={self.match_stats['not_found']}")

                batch_data = []
                batch_dates_processed = []
                batch_idx += 1

                import gc
                gc.collect()

        # 保存最后一批数据
        if batch_data:
            self._save_batch_data(batch_data, batch_idx)
            total_records_saved += len(batch_data)
            all_processed = list(processed_dates) + batch_dates_processed
            self._save_progress(all_processed, total_records_saved)
            print(f"\n  最后批次 {batch_idx} 完成: {len(batch_data)} 条记录")

        # 打印匹配统计
        print(f"\n时间匹配统计:")
        print(f"  精确匹配: {self.match_stats['exact']}")
        print(f"  ±1分钟匹配: {self.match_stats['pm1']}")
        print(f"  ±5分钟匹配: {self.match_stats['pm5']}")
        print(f"  未找到: {self.match_stats['not_found']}")

        # 合并所有批次数据
        print("\n正在合并所有批次数据...")
        self.processed_data = self._merge_all_batches()

        print(f"\n处理完成: 共 {len(self.processed_data)} 条数据记录")

        return self.processed_data

    def _print_correction_summary(self):
        """打印校正效果统计汇总"""
        print("\n" + "=" * 60)
        print("雷达信号校正效果统计")
        print("=" * 60)

        if not self.correction_stats:
            return

        original_means = [s['original_mean'] for s in self.correction_stats]
        corrected_means = [s['corrected_mean'] for s in self.correction_stats]

        print(f"样本数: {len(self.correction_stats)}")
        print(f"原始信号均值: {np.mean(original_means):.2f}")
        print(f"校正后信号均值: {np.mean(corrected_means):.2f}")
        print(f"可视化样本数: {self.visualized_samples}")

    def save_corrected_signals(self):
        """分批保存校正后的完整信号矩阵，避免内存溢出"""
        if not self.corrected_signals_all:
            print("[警告] 无校正后信号数据")
            return

        output_file = os.path.join(OUTPUT_DIR, 'corrected_signals_all.pkl')
        print(f"\n保存校正后信号矩阵到: {output_file}")
        print(f"  信号矩阵数量: {len(self.corrected_signals_all)}")

        # 分批保存，每次保存1000个信号
        batch_size = 1000
        total_batches = (len(self.corrected_signals_all) + batch_size - 1) // batch_size

        # 先保存元数据
        metadata = {
            'timestamps': [str(t) for t in self.corrected_timestamps],
            'timestamps_datetime': self.corrected_timestamps,
            'distances': self.radar_loader.unified_distances.tolist(),
            'angles': self.radar_loader.unified_angles.tolist(),
            'angles_geo': radar_to_geo(self.radar_loader.unified_angles).tolist(),
            'correction_params': {
                'background_noise': self.corrector.background_noise if self.corrector else 0,
                'afterpulse_probability': self.corrector.afterpulse_probability if self.corrector else 0,
                'overlap_r0': self.corrector.overlap_r0 if self.corrector else 0,
                'quantum_efficiency': self.corrector.quantum_efficiency if self.corrector else 0,
                'range_flat_enabled': bool(self.corrector.range_flat_factor is not None)
                if self.corrector else False,
                'range_flat_gamma': RANGE_FLAT_GAMMA if (
                    self.corrector and self.corrector.range_flat_factor is not None) else None,
                'yaw_angle': YAW_ANGLE
            },
            'total_samples': len(self.corrected_signals_all),
            'signal_shape': self.corrected_signals_all[0].shape if self.corrected_signals_all else None,
            'batch_size': batch_size,
            'total_batches': total_batches,
            'process_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        with open(output_file, 'wb') as f:
            pickle.dump({'metadata': metadata}, f)

        # 分批追加信号数据
        for batch_idx in tqdm(range(total_batches), desc="保存信号批次"):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(self.corrected_signals_all))
            batch_signals = self.corrected_signals_all[start_idx:end_idx]

            batch_file = os.path.join(OUTPUT_DIR, f'corrected_signals_batch_{batch_idx}.pkl')
            with open(batch_file, 'wb') as f:
                pickle.dump({
                    'batch_idx': batch_idx,
                    'start_idx': start_idx,
                    'end_idx': end_idx,
                    'signals': batch_signals
                }, f)

        print(f"  保存成功: {len(self.corrected_signals_all)} 个信号矩阵，分 {total_batches} 批")
        print(f"  元数据文件: {output_file}")
        print(f"  批次文件: corrected_signals_batch_*.pkl")

        # 释放内存
        self.corrected_signals_all = []
        self.corrected_timestamps = []
        import gc
        gc.collect()

    def save_processed_data(self, output_file: str = PROCESSED_DATA_FILE):
        """分批保存处理后的数据，避免内存溢出，全量计算归一化参数"""
        print(f"\n保存处理数据到: {output_file}")

        # 如果 processed_data 为空，尝试从批次文件合并
        if not self.processed_data:
            self.processed_data = self._merge_all_batches()

        if not self.processed_data:
            print("  [警告] 无数据可保存")
            return

        total_records = len(self.processed_data)
        print(f"  总记录数: {total_records}")

        # 全量计算归一化参数（分类型计算特征统计）
        print("  计算全量归一化参数...")

        # 信号统计：在线计算均值和方差
        signal_sum = 0.0
        signal_sum_sq = 0.0
        signal_count = 0

        # 特征统计：分类型计算（A型/B型18维，C型16维）
        feature_sum_by_type = {'A': None, 'B': None, 'C': None}
        feature_sum_sq_by_type = {'A': None, 'B': None, 'C': None}
        count_by_type = {'A': 0, 'B': 0, 'C': 0}

        for record in tqdm(self.processed_data, desc="计算统计量"):
            # 信号统计（只计算sector_signal的有效值）
            sector_signal = record['sector_signal']
            valid_mask = ~np.isnan(sector_signal)
            valid_vals = sector_signal[valid_mask]

            if len(valid_vals) > 0:
                signal_sum += np.sum(valid_vals)
                signal_sum_sq += np.sum(valid_vals ** 2)
                signal_count += len(valid_vals)

            # 特征统计（分类型）
            features = record['station_features']
            station_type = record.get('station_type', 'A')

            if feature_sum_by_type[station_type] is None:
                feature_sum_by_type[station_type] = np.zeros_like(features, dtype=np.float64)
                feature_sum_sq_by_type[station_type] = np.zeros_like(features, dtype=np.float64)

            feature_sum_by_type[station_type] += features
            feature_sum_sq_by_type[station_type] += features ** 2
            count_by_type[station_type] += 1

        # 计算最终统计量
        if signal_count > 0:
            signal_mean = signal_sum / signal_count
            signal_variance = (signal_sum_sq / signal_count) - (signal_mean ** 2)
            signal_std = np.sqrt(max(signal_variance, 0))
        else:
            signal_mean = 0.0
            signal_std = 1.0

        # 分类型计算特征归一化参数
        normalization_by_type = {}
        for stype in ['A', 'B', 'C']:
            if count_by_type[stype] > 0 and feature_sum_by_type[stype] is not None:
                mean = feature_sum_by_type[stype] / count_by_type[stype]
                variance = (feature_sum_sq_by_type[stype] / count_by_type[stype]) - (mean ** 2)
                std = np.sqrt(np.maximum(variance, 0))
                normalization_by_type[stype] = {
                    'mean': mean.tolist(),
                    'std': std.tolist(),
                    'count': count_by_type[stype],
                    'feature_dim': len(mean)
                }
                print(f"  {stype}型站点: {count_by_type[stype]} 条, 特征维度: {len(mean)}")

        print(f"  信号均值: {signal_mean:.4f}, 标准差: {signal_std:.4f}")

        # 保存元数据
        metadata = {
            'yaw_angle': YAW_ANGLE,
            'stations': list(STATIONS.keys()),
            'process_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_records': total_records,
            'signal_corrected': self.apply_correction,
            'visualized_samples': self.visualized_samples,
            'normalization': {
                'signal_mean': float(signal_mean),
                'signal_std': float(signal_std),
                'feature_by_type': normalization_by_type  # 分类型的特征归一化参数
            },
            'feature_dims': FEATURE_DIM_BY_TYPE,  # 各类型特征维度
            'correction_summary': {
                'stats': self.correction_stats[:100] if self.correction_stats else [],
                'corrector_params': {
                    'background_noise': self.corrector.background_noise if self.corrector else 0,
                    'afterpulse_probability': self.corrector.afterpulse_probability if self.corrector else 0,
                    'overlap_r0': self.corrector.overlap_r0 if self.corrector else 0,
                    'quantum_efficiency': self.corrector.quantum_efficiency if self.corrector else 0,
                    'range_flat_enabled': bool(self.corrector.range_flat_factor is not None)
                    if self.corrector else False,
                    'range_flat_gamma': RANGE_FLAT_GAMMA if (
                        self.corrector and self.corrector.range_flat_factor is not None) else None
                }
            }
        }

        # 保存元数据文件
        with open(output_file, 'wb') as f:
            pickle.dump({'metadata': metadata}, f)
        print(f"  元数据已保存: {output_file}")

        # 分批保存数据记录
        batch_size = 500  # 每批500条记录
        total_batches = (total_records + batch_size - 1) // batch_size

        for batch_idx in tqdm(range(total_batches), desc="保存数据批次"):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, total_records)
            batch_data = self.processed_data[start_idx:end_idx]

            batch_file = os.path.join(self.output_dir, f'processed_data_batch_{batch_idx}.pkl')
            with open(batch_file, 'wb') as f:
                pickle.dump({
                    'batch_idx': batch_idx,
                    'start_idx': start_idx,
                    'end_idx': end_idx,
                    'data': batch_data
                }, f)

        print(f"  数据已保存: {total_records} 条记录，分 {total_batches} 批")
        print(f"  批次文件: processed_data_batch_*.pkl")

        # 注意：不清理 processed_data_batch_*.pkl，这是最终数据文件
        # 只清理临时处理过程中的批次文件（以 temp_ 开头）

        # 清理临时批次文件（处理过程中的中间文件）
        self._cleanup_temp_files()

        # 释放内存
        self.processed_data = []
        import gc
        gc.collect()

    def _cleanup_temp_files(self):
        """清理临时批次文件和进度文件（不删除最终数据文件）"""
        # 只删除处理过程中的临时批次文件（temp_output_prefix 是 'processed_data_batch_'）
        # 注意：这里不删除，因为最终数据文件也使用相同前缀
        # 临时文件是在处理过程中保存的，最终保存后会覆盖

        # 删除进度文件
        if os.path.exists(self.progress_file):
            try:
                os.remove(self.progress_file)
                print(f"  已清理进度文件: {self.progress_file}")
            except:
                pass

    def run_full_pipeline(self, max_files: Optional[int] = None,
                          visualize_samples: int = 3) -> List[Dict]:
        """运行完整的数据融合流水线"""
        print("\n" + "=" * 60)
        print("数据融合流水线（改进版）")
        print("=" * 60)
        print_config()

        # 1. 加载站点数据
        if not self.load_all_station_data():
            print("错误: 站点数据加载失败")
            return []

        # 2. 处理雷达数据并融合（含校正、可视化、统计分析）
        self.process_all_radar_data(max_files, visualize_samples)

        # 3. 保存校正后完整信号矩阵（单独保存）
        if self.apply_correction:
            self.save_corrected_signals()

        # 4. 保存处理后的融合数据
        self.save_processed_data()

        return self.processed_data


def load_processed_data(file_path: str = PROCESSED_DATA_FILE) -> Dict:
    """
    加载已处理的数据

    Args:
        file_path: 元数据文件路径

    Returns:
        包含 metadata 和 data 的字典
    """
    if not os.path.exists(file_path):
        print(f"警告: 处理数据文件不存在: {file_path}")
        return {'data': [], 'normalization': {}}

    # 加载元数据
    with open(file_path, 'rb') as f:
        result = pickle.load(f)

    # 检查是否有批次文件
    output_dir = os.path.dirname(file_path)
    batch_files = sorted(glob.glob(os.path.join(output_dir, 'processed_data_batch_*.pkl')))

    if batch_files:
        # 从批次文件加载数据
        all_data = []
        for batch_file in tqdm(batch_files, desc="加载数据批次"):
            try:
                with open(batch_file, 'rb') as f:
                    batch = pickle.load(f)
                    all_data.extend(batch['data'])
            except Exception as e:
                print(f"  [警告] 加载批次文件失败: {batch_file}, {e}")

        result['data'] = all_data
        print(f"加载完成: {len(all_data)} 条记录")
    else:
        # 兼容旧格式
        if 'data' not in result:
            result['data'] = []

    return result


def load_corrected_signals(file_path: str = None) -> Dict:
    """
    加载校正后的完整信号矩阵

    Args:
        file_path: 元数据文件路径

    Returns:
        包含 metadata 和 signals 的字典
    """
    if file_path is None:
        file_path = os.path.join(OUTPUT_DIR, 'corrected_signals_all.pkl')

    if not os.path.exists(file_path):
        print(f"警告: 校正后信号文件不存在: {file_path}")
        return {}

    # 加载元数据
    with open(file_path, 'rb') as f:
        result = pickle.load(f)

    # 检查是否有批次文件
    output_dir = os.path.dirname(file_path)
    batch_files = sorted(glob.glob(os.path.join(output_dir, 'corrected_signals_batch_*.pkl')))

    if batch_files:
        # 从批次文件加载信号
        all_signals = []
        for batch_file in tqdm(batch_files, desc="加载信号批次"):
            try:
                with open(batch_file, 'rb') as f:
                    batch = pickle.load(f)
                    all_signals.extend(batch['signals'])
            except Exception as e:
                print(f"  [警告] 加载信号批次文件失败: {batch_file}, {e}")

        result['signals'] = all_signals
        print(f"加载完成: {len(all_signals)} 个信号矩阵")
    else:
        # 兼容旧格式
        if 'signals' not in result:
            result['signals'] = []

    return result


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("FeatureFusion_04 数据融合流水线（衢州项目版本）")
    print("五区域角度划分 + 分钟级时间匹配 + 分类型特征构建")
    print("=" * 60)

    # 雷达信号校正选项
    print("\n雷达信号校正选项:")
    print("  1. 启用校正（推荐，遮挡去除+分区域重叠校正）")
    print("  2. 不校正（仅用于对比验证）")

    correction_choice = input("请选择校正模式（默认1）：").strip()
    apply_correction = correction_choice != '2'

    # 创建流水线
    try:
        pipeline = DataFusionPipeline(apply_correction=apply_correction, strict_mode=False)
    except RuntimeError as e:
        print(f"\n[严重错误] 流水线初始化失败: {e}")
        print("请检查:")
        print("  1. 是否已运行 DataCorrection_03.py 生成校正参数")
        print("  2. 是否已运行 BlockedAngleAnalysis_02.py 生成遮挡角度")
        exit(1)

    # 运行模式选择
    print("\n选择运行模式:")
    print("  1. 测试模式（处理前100个文件）")
    print("  2. 全量模式（处理所有文件）")

    choice = input("请输入模式编号（默认1）：").strip()

    try:
        if choice == '2':
            pipeline.run_full_pipeline(max_files=None)
        else:
            pipeline.run_full_pipeline(max_files=100)
    except Exception as e:
        print(f"\n[错误] 处理过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        exit(1)