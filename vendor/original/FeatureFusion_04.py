#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
雷达与站点特征拼接模块
加载雷达数据、站点监测数据、气象数据，构建融合特征向量
按小时匹配时间，提取扇形区域信号

修改说明：
1. 加载雷达数据后，先去除遮挡区域信号（标记为NaN）
2. 几何重叠校正分南部遮挡、北部遮挡、其它区域使用不同参数
3. 校正后的完整信号矩阵单独保存
4. 绘制校正后的雷达信号平面图
5. 统计分析：比较南、北遮挡区域与其它区域的信号差异
"""
import os
import glob
import pickle
import json
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from scipy import interpolate
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from collections import defaultdict

# 导入全局配置
from config import (
    RADAR_DATA_DIR, ATMOSPHERE_DATA_DIR, OUTPUT_DIR, PROCESSED_DATA_FILE,
    CALIBRATION_PARAMS_FILE, BLOCKED_ANGLES_FILE,
    STATIONS, VALIDATION_STATIONS, METEOROLOGY_STATION,
    YAW_ANGLE, ANGLE_RESOLUTION, RADAR_RANGE, RADAR_RESOLUTION,
    DISTANCE_GATES, ANGLE_GATES, ANGLE_MIN, ANGLE_MAX,
    STATION_FEATURE_DIM, FEATURE_ORDER,
    HARDWARE_PARAMS, print_config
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


class StationFeatureBuilder:
    """站点特征构建器"""

    # 记录气象数据缺失次数
    meteorology_missing_count = 0
    meteorology_missing_logged = False

    def __init__(self, strict_mode: bool = False):
        """
        初始化特征构建器

        Args:
            strict_mode: 严格模式，气象数据缺失时报错
        """
        self.feature_order = FEATURE_ORDER
        self.strict_mode = strict_mode

    def build_features(self, station_row: pd.Series,
                       meteorology_row: Optional[pd.Series] = None,
                       time_str: Optional[str] = None) -> Tuple[np.ndarray, List[str]]:
        """
        构建19维站点特征向量

        Args:
            station_row: 站点监测数据行
            meteorology_row: 气象数据行（可选）
            time_str: 时间字符串（用于警报日志）

        Returns:
            (19维特征向量, 警告信息列表)
        """
        features = {}
        warnings = []

        # 1. 基础污染物特征（6维）
        features['PM2.5'] = self._safe_get(station_row, 'PM2.5', None, warnings, 'PM2.5')
        features['PM10'] = self._safe_get(station_row, 'PM10', None, warnings, 'PM10')
        features['CO'] = self._safe_get(station_row, 'CO', None, warnings, 'CO')
        features['NO2'] = self._safe_get(station_row, 'NO2', None, warnings, 'NO2')
        features['O3'] = self._safe_get(station_row, 'O3', None, warnings, 'O3')
        features['SO2'] = self._safe_get(station_row, 'SO2', None, warnings, 'SO2')

        # 检查污染物数据完整性
        pollutant_missing = [w for w in warnings if w in ['PM2.5', 'PM10', 'CO', 'NO2', 'O3', 'SO2']]
        if pollutant_missing:
            warning_msg = f"[警报] 站点污染物数据缺失: {', '.join(pollutant_missing)}"
            if not StationFeatureBuilder.meteorology_missing_logged:
                print(warning_msg + f" (时间: {time_str})")
                StationFeatureBuilder.meteorology_missing_logged = True

        # 2. 气象特征（4维）
        if meteorology_row is not None:
            features['Temp'] = self._safe_get(meteorology_row, '温度', None, warnings, 'Temp')
            features['RH'] = self._safe_get(meteorology_row, '相对湿度', None, warnings, 'RH')
            features['WS'] = self._safe_get(meteorology_row, '风速', None, warnings, 'WS')
            features['WD'] = self._safe_get(meteorology_row, '风向角度', None, warnings, 'WD')
        else:
            # 气象数据完全缺失
            StationFeatureBuilder.meteorology_missing_count += 1
            if StationFeatureBuilder.meteorology_missing_count <= 5:
                print(f"[警报] 象站点数据缺失 (时间: {time_str})")
                print(f"       将使用默认气象值: Temp=20°C, RH=60%, WS=2m/s, WD=180°")
                if self.strict_mode:
                    raise RuntimeError(f"气象数据缺失，无法构建完整特征向量")
            elif StationFeatureBuilder.meteorology_missing_count == 6:
                print(f"[警报] 气象数据缺失次数已达{StationFeatureBuilder.meteorology_missing_count}次，后续不再重复打印")

            warnings.extend(['Temp', 'RH', 'WS', 'WD'])
            features['Temp'] = 20.0
            features['RH'] = 60.0
            features['WS'] = 2.0
            features['WD'] = 180.0

        # 3. 衍生特征（4维）
        features['VPD'] = self._calculate_vpd(features['Temp'], features['RH'])
        features['High_RH'] = 1.0 if features['RH'] > 80 else 0.0

        pm25_val = features.get('PM2.5')
        if pm25_val is not None and pm25_val > 75:
            features['Polluted'] = 1.0
        else:
            features['Polluted'] = 0.0

        so2_val = features.get('SO2')
        no2_val = features.get('NO2')
        if so2_val is not None and no2_val is not None and no2_val > 0:
            features['SO2_NO2_ratio'] = so2_val / no2_val
        elif so2_val is not None:
            features['SO2_NO2_ratio'] = so2_val / 1.0
        else:
            features['SO2_NO2_ratio'] = 1.0

        # 4. 时间特征（5维）
        time_val = station_row.get('时间', time_str)
        if time_val:
            try:
                if isinstance(time_val, str):
                    dt = datetime.strptime(time_val[:16], '%Y-%m-%d %H:%M')
                else:
                    dt = time_val
                features['Hour'] = float(dt.hour)
                features['Is_Morning_Peak'] = 1.0 if 7 <= dt.hour <= 9 else 0.0
                features['Is_Evening_Peak'] = 1.0 if 17 <= dt.hour <= 19 else 0.0
                features['Season'] = self._get_season(dt.month)
                features['WS_category'] = self._get_ws_category(features['WS'])
            except Exception as e:
                warnings.append('Time')
                features['Hour'] = 12.0
                features['Is_Morning_Peak'] = 0.0
                features['Is_Evening_Peak'] = 0.0
                features['Season'] = 0.0
                features['WS_category'] = 1.0
        else:
            warnings.append('Time')
            features['Hour'] = 12.0
            features['Is_Morning_Peak'] = 0.0
            features['Is_Evening_Peak'] = 0.0
            features['Season'] = 0.0
            features['WS_category'] = 1.0

        # 构建特征向量
        feature_vector = []
        for feat_name in self.feature_order:
            val = features.get(feat_name, 0.0)
            if val is None:
                val = 0.0
            feature_vector.append(val)

        return np.array(feature_vector, dtype=np.float32), warnings

    def _safe_get(self, row: pd.Series, col_name: str, default: Optional[float],
                  warnings: List[str], feat_name: str) -> Optional[float]:
        """安全获取数值，记录缺失情况"""
        try:
            possible_names = [col_name]

            if col_name == 'PM2.5':
                possible_names.extend(['PM25', 'pm25', 'PM2_5', 'PM2.5', 'PM₂.₅'])
            elif col_name == 'PM10':
                possible_names.extend(['PM10', 'pm10', 'PM₁₀'])
            elif col_name == 'CO':
                possible_names.extend(['CO', 'co', 'CO*10'])
            elif col_name == 'NO2':
                possible_names.extend(['NO2', 'no2', 'NO₂'])
            elif col_name == 'O3':
                possible_names.extend(['O3', 'o3', 'O₃', '臭氧'])
            elif col_name == 'SO2':
                possible_names.extend(['SO2', 'so2', 'SO₂'])

            for name in possible_names:
                if name in row.index:
                    val = row.get(name)
                    if not pd.isna(val) and val != '--' and val is not None:
                        result = float(val)
                        if col_name == 'CO' and '*10' in name:
                            result = result / 10.0
                        return result

            warnings.append(feat_name)
            return default
        except:
            warnings.append(feat_name)
            return default

    def _calculate_vpd(self, temp: float, rh: float) -> float:
        """计算饱和水汽压差 (VPD)"""
        es = 6.11 * 10 ** (7.5 * temp / (237.3 + temp))
        ea = es * rh / 100
        vpd = es - ea
        return vpd

    def _get_season(self, month: int) -> float:
        """获取季节编码"""
        if month in [3, 4, 5]:
            return 0.0  # 春季
        elif month in [6, 7, 8]:
            return 1.0  # 夏季
        elif month in [9, 10, 11]:
            return 2.0  # 秋季
        else:
            return 3.0  # 冬季

    def _get_ws_category(self, ws: float) -> float:
        """获取风速类别"""
        if ws < 0.3:
            return 0.0  # 静风
        elif ws < 1.6:
            return 1.0  # 微风
        elif ws < 3.3:
            return 2.0  # 和风
        else:
            return 3.0  # 强风


class RadarSignalCorrector:
    """雷达信号校正器 - 分区域重叠校正"""

    # 区域定义（雷达坐标系）
    # 南部遮挡区域：雷达角度50°~148°（对应地理角度134°~232°）
    SOUTH_BLOCKED_RADAR_MIN = 50.0
    SOUTH_BLOCKED_RADAR_MAX = 148.0

    # 北部遮挡区域：雷达角度228°~270°和-90°~-34.4°（对应地理角度312°~356°）
    NORTH_BLOCKED_RADAR_MIN1 = 228.0
    NORTH_BLOCKED_RADAR_MAX1 = 270.0
    NORTH_BLOCKED_RADAR_MIN2 = -90.0
    NORTH_BLOCKED_RADAR_MAX2 = -34.4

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

        # 解析校正参数（分区域）
        self._parse_calibration_params_strict()

        # 加载遮挡角度信息
        self._load_occlusion_info()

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

    def _parse_calibration_params_strict(self):
        """解析校正参数，分区域加载重叠函数参数"""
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

        # ===== 重叠函数参数（分区域） =====
        self.overlap_r0_default = 600.0

        if 'overlap_function' in self.calibration_params:
            ol_params = self.calibration_params['overlap_function']

            # 北方遮挡区域 r0
            if 'north_blocked' in ol_params:
                self.overlap_r0_north = ol_params['north_blocked'].get('r0', self.overlap_r0_default)
            else:
                missing_params.append('overlap_r0_north')
                self.overlap_r0_north = self.overlap_r0_default

            # 南方遮挡区域 r0
            if 'south_blocked' in ol_params:
                self.overlap_r0_south = ol_params['south_blocked'].get('r0', self.overlap_r0_default)
            else:
                missing_params.append('overlap_r0_south')
                self.overlap_r0_south = self.overlap_r0_default

            # 其它有效区域 r0
            if 'other' in ol_params:
                self.overlap_r0_other = ol_params['other'].get('r0', self.overlap_r0_default)
            else:
                missing_params.append('overlap_r0_other')
                self.overlap_r0_other = self.overlap_r0_default

            print(f"[OK] 分区域重叠参数加载成功:")
            print(f"     北方遮挡区域 r0 = {self.overlap_r0_north:.1f} m")
            print(f"     南方遮挡区域 r0 = {self.overlap_r0_south:.1f} m")
            print(f"     其它有效区域 r0 = {self.overlap_r0_other:.1f} m")
        else:
            missing_params.append('overlap_function')
            self.overlap_r0_north = self.overlap_r0_default
            self.overlap_r0_south = self.overlap_r0_default
            self.overlap_r0_other = self.overlap_r0_default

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

    def _print_correction_status(self):
        """打印校正状态汇总"""
        print("\n雷达信号校正器状态:")
        print(f"  严格模式: {self.strict_mode}")
        print(f"  遮挡角度数: {len(self.blocked_angles_list)}")
        print(f"  背景噪声: {self.background_noise:.4f}")
        print(f"  后脉冲概率: {self.afterpulse_probability:.6f}")
        print(f"  重叠r0(北): {self.overlap_r0_north:.1f} m")
        print(f"  重叠r0(南): {self.overlap_r0_south:.1f} m")
        print(f"  重叠r0(其它): {self.overlap_r0_other:.1f} m")
        print(f"  量子效率: {self.quantum_efficiency:.2f}")
        print(f"  死时间: {self.dead_time*1e9:.1f} ns")

    def get_region_for_radar_angle(self, radar_angle: float) -> str:
        """
        根据雷达角度判断所属区域

        注意：这里使用的是雷达坐标系角度，不是地理角度！

        Args:
            radar_angle: 雷达角度（度），范围-90°~270°

        Returns:
            'north_blocked': 北方遮挡区域
            'south_blocked': 南方遮挡区域
            'other': 其它有效区域
        """
        # 北方遮挡区（雷达角度 228°~270° 和 -90°~-34.4°）
        if RadarSignalCorrector.NORTH_BLOCKED_RADAR_MIN1 <= radar_angle <= RadarSignalCorrector.NORTH_BLOCKED_RADAR_MAX1:
            return 'north_blocked'
        if RadarSignalCorrector.NORTH_BLOCKED_RADAR_MIN2 <= radar_angle <= RadarSignalCorrector.NORTH_BLOCKED_RADAR_MAX2:
            return 'north_blocked'

        # 南方遮挡区（雷达角度 50°~148°）
        if RadarSignalCorrector.SOUTH_BLOCKED_RADAR_MIN <= radar_angle <= RadarSignalCorrector.SOUTH_BLOCKED_RADAR_MAX:
            return 'south_blocked'

        # 其它区域
        return 'other'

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
        6. 几何重叠校正（分区域）
        7. 距离校正 (r²)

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

            # ===== 6. 几何重叠校正 =====
            # 改进方案：统一使用r0_other参数校正所有有效信号
            # 原因：
            # 1. 遮挡角度的缓冲区和遮挡区已被标记为NaN，不参与校正
            # 2. 遮挡角度的有效信号（缓冲区之前）本质上是正常大气信号，应使用正常参数
            # 3. 非遮挡角度的信号也是正常大气信号
            # 因此，对所有有效信号统一使用r0_other参数校正更合理

            r_m = distances * 1000  # 米

            # 统计各区域角度数（仅供参考）
            region_counts = {'north_blocked': 0, 'south_blocked': 0, 'other': 0}
            for j, radar_angle in enumerate(self.unified_angles):
                region = self.get_region_for_radar_angle(radar_angle)
                region_counts[region] += 1

            # 统一使用r0_other进行重叠校正
            overlap_r0 = self.overlap_r0_other
            overlap_factor = 1 - np.exp(-(r_m / overlap_r0) ** 2)
            overlap_factor = np.maximum(overlap_factor, 0.01)

            # 扩展到所有角度
            overlap_factor_matrix = np.tile(overlap_factor[:, np.newaxis], (1, ANGLE_GATES))

            print(f"  重叠校正使用r0={overlap_r0:.1f}m（其它区域参数）")
            print(f"  角度分布: 北方{region_counts['north_blocked']}角, 南方{region_counts['south_blocked']}角, 其它{region_counts['other']}角")

            # 应用重叠校正（跳过NaN）
            valid_mask = ~np.isnan(signal)
            signal = np.where(valid_mask, signal / overlap_factor_matrix, signal)

            correction_log['overlap_r0_used'] = overlap_r0
            correction_log['overlap_r0_north'] = self.overlap_r0_north
            correction_log['overlap_r0_south'] = self.overlap_r0_south
            correction_log['overlap_r0_other'] = self.overlap_r0_other
            correction_log['overlap_factor_mean'] = np.mean(overlap_factor)
            correction_log['after_overlap'] = signal.copy()

            # ===== 7. 距离校正 (r²) =====
            r_squared = distances ** 2
            valid_mask = ~np.isnan(signal)
            signal = np.where(valid_mask, signal * r_squared[:, np.newaxis], signal)

            correction_log['after_range'] = signal.copy()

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

        # 选择三个典型角度：北部遮挡、南部遮挡、其它区域
        north_idx = int((RadarSignalCorrector.NORTH_BLOCKED_RADAR_MIN1 - ANGLE_MIN) / ANGLE_RESOLUTION)
        south_idx = int((RadarSignalCorrector.SOUTH_BLOCKED_RADAR_MIN + 50 - ANGLE_MIN) / ANGLE_RESOLUTION)
        other_idx = int((180 - ANGLE_MIN) / ANGLE_RESOLUTION)  # 中间区域

        # ===== 1. 北部遮挡区域信号 =====
        ax1 = plt.subplot(gs[0, 0])
        valid_orig = original[:, north_idx]
        valid_corr = corrected[:, north_idx]
        orig_non_nan = valid_orig[~np.isnan(valid_orig)]
        corr_non_nan = valid_corr[~np.isnan(valid_corr)]
        ax1.plot(distances[:len(orig_non_nan)], orig_non_nan, 'b-', linewidth=1, alpha=0.7, label='原始')
        ax1.plot(distances[:len(corr_non_nan)], corr_non_nan, 'r-', linewidth=1, alpha=0.7, label='校正后')
        ax1.set_xlabel('距离 (km)')
        ax1.set_ylabel('信号强度')
        ax1.set_title(f'北部遮挡区域\n雷达角度~{RadarSignalCorrector.NORTH_BLOCKED_RADAR_MIN1}°')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # ===== 2. 南部遮挡区域信号 =====
        ax2 = plt.subplot(gs[0, 1])
        valid_orig = original[:, south_idx]
        valid_corr = corrected[:, south_idx]
        orig_non_nan = valid_orig[~np.isnan(valid_orig)]
        corr_non_nan = valid_corr[~np.isnan(valid_corr)]
        ax2.plot(distances[:len(orig_non_nan)], orig_non_nan, 'b-', linewidth=1, alpha=0.7, label='原始')
        ax2.plot(distances[:len(corr_non_nan)], corr_non_nan, 'r-', linewidth=1, alpha=0.7, label='校正后')
        ax2.set_xlabel('距离 (km)')
        ax2.set_ylabel('信号强度')
        ax2.set_title(f'南部遮挡区域\n雷达角度~{RadarSignalCorrector.SOUTH_BLOCKED_RADAR_MIN + 50}°')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # ===== 3. 其它区域信号 =====
        ax3 = plt.subplot(gs[0, 2])
        valid_orig = original[:, other_idx]
        valid_corr = corrected[:, other_idx]
        orig_non_nan = valid_orig[~np.isnan(valid_orig)]
        corr_non_nan = valid_corr[~np.isnan(valid_corr)]
        ax3.plot(distances[:len(orig_non_nan)], orig_non_nan, 'b-', linewidth=1, alpha=0.7, label='原始')
        ax3.plot(distances[:len(corr_non_nan)], corr_non_nan, 'r-', linewidth=1, alpha=0.7, label='校正后')
        ax3.set_xlabel('距离 (km)')
        ax3.set_ylabel('信号强度')
        ax3.set_title(f'其它有效区域\n雷达角度~180°')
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
        6. 几何重叠校正: 统一使用 r0 = {self.overlap_r0_other:.1f} m
           （有效信号使用正常区域参数，缓冲区和遮挡区已标记为无效）
        7. 距离校正: 乘以 r²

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

    def analyze_region_statistics(self, signal_matrix: np.ndarray) -> Dict:
        """
        分析南、北遮挡区域与其它区域的信号统计差异

        Args:
            signal_matrix: 校正后的信号矩阵

        Returns:
            统计结果字典
        """
        print("\n[区域信号统计分析]")

        # 区域定义
        north_blocked_mask = np.zeros(ANGLE_GATES, dtype=bool)
        south_blocked_mask = np.zeros(ANGLE_GATES, dtype=bool)

        for j, radar_angle in enumerate(self.unified_angles):
            # 北部遮挡区域
            if RadarSignalCorrector.NORTH_BLOCKED_RADAR_MIN1 <= radar_angle <= RadarSignalCorrector.NORTH_BLOCKED_RADAR_MAX1:
                north_blocked_mask[j] = True
            if RadarSignalCorrector.NORTH_BLOCKED_RADAR_MIN2 <= radar_angle <= RadarSignalCorrector.NORTH_BLOCKED_RADAR_MAX2:
                north_blocked_mask[j] = True
            # 南部遮挡区域
            if RadarSignalCorrector.SOUTH_BLOCKED_RADAR_MIN <= radar_angle <= RadarSignalCorrector.SOUTH_BLOCKED_RADAR_MAX:
                south_blocked_mask[j] = True

        other_mask = ~(north_blocked_mask | south_blocked_mask)

        # 提取各区域信号（排除NaN和遮挡标记）
        north_signal = signal_matrix[:, north_blocked_mask]
        south_signal = signal_matrix[:, south_blocked_mask]
        other_signal = signal_matrix[:, other_mask]

        # 计算统计量（仅有效信号）
        north_valid = north_signal[~np.isnan(north_signal) & (north_signal > 0)]
        south_valid = south_signal[~np.isnan(south_signal) & (south_signal > 0)]
        other_valid = other_signal[~np.isnan(other_signal) & (other_signal > 0)]

        stats = {
            'north_blocked': {
                'angle_count': int(np.sum(north_blocked_mask)),
                'signal_count': len(north_valid),
                'mean': float(np.mean(north_valid)) if len(north_valid) > 0 else 0,
                'median': float(np.median(north_valid)) if len(north_valid) > 0 else 0,
                'std': float(np.std(north_valid)) if len(north_valid) > 0 else 0,
                'p95': float(np.percentile(north_valid, 95)) if len(north_valid) > 0 else 0
            },
            'south_blocked': {
                'angle_count': int(np.sum(south_blocked_mask)),
                'signal_count': len(south_valid),
                'mean': float(np.mean(south_valid)) if len(south_valid) > 0 else 0,
                'median': float(np.median(south_valid)) if len(south_valid) > 0 else 0,
                'std': float(np.std(south_valid)) if len(south_valid) > 0 else 0,
                'p95': float(np.percentile(south_valid, 95)) if len(south_valid) > 0 else 0
            },
            'other': {
                'angle_count': int(np.sum(other_mask)),
                'signal_count': len(other_valid),
                'mean': float(np.mean(other_valid)) if len(other_valid) > 0 else 0,
                'median': float(np.median(other_valid)) if len(other_valid) > 0 else 0,
                'std': float(np.std(other_valid)) if len(other_valid) > 0 else 0,
                'p95': float(np.percentile(other_valid, 95)) if len(other_valid) > 0 else 0
            }
        }

        # 打印统计结果
        print(f"\n区域信号统计对比:")
        print(f"{'区域':<15} {'角度数':<10} {'有效信号数':<12} {'均值':<12} {'中位数':<12} {'标准差':<12}")
        print("-" * 75)
        for region in ['north_blocked', 'south_blocked', 'other']:
            s = stats[region]
            print(f"{region:<15} {s['angle_count']:<10} {s['signal_count']:<12} {s['mean']:<12.2f} {s['median']:<12.2f} {s['std']:<12.2f}")

        # 判断是否有异常偏高
        other_mean = stats['other']['mean']
        if other_mean > 0:
            north_ratio = stats['north_blocked']['mean'] / other_mean
            south_ratio = stats['south_blocked']['mean'] / other_mean

            print(f"\n异常信号判断（相对于其它区域的比值）:")
            print(f"  北部遮挡区域比值: {north_ratio:.3f}")
            print(f"  南部遮挡区域比值: {south_ratio:.3f}")

            if north_ratio > 1.5:
                print(f"  ⚠️ 北部遮挡区域信号异常偏高！比值={north_ratio:.2f}")
            elif north_ratio < 0.5:
                print(f"  ✓ 北部遮挡区域信号正常偏低")
            else:
                print(f"  ✓ 北部遮挡区域信号正常")

            if south_ratio > 1.5:
                print(f"  ⚠️ 南部遮挡区域信号异常偏高！比值={south_ratio:.2f}")
            elif south_ratio < 0.5:
                print(f"  ✓ 南部遮挡区域信号正常偏低")
            else:
                print(f"  ✓ 南部遮挡区域信号正常")

            stats['north_ratio'] = north_ratio
            stats['south_ratio'] = south_ratio
            stats['north_anomaly'] = north_ratio > 1.5
            stats['south_anomaly'] = south_ratio > 1.5

        return stats


class RadarDataLoader:
    """雷达数据加载器"""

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
        """获取雷达数据文件列表"""
        self.radar_files = glob.glob(os.path.join(self.radar_data_dir, "*.xlsx"))
        self.radar_files.sort()
        print(f"找到 {len(self.radar_files)} 个雷达数据文件")
        return self.radar_files

    def parse_sheet_time(self, sheet_name: str) -> Optional[datetime]:
        """解析sheet名称中的时间"""
        try:
            time_str = sheet_name[:14]
            return datetime.strptime(time_str, "%Y%m%d%H%M%S")
        except:
            try:
                time_str = sheet_name[:12]
                return datetime.strptime(time_str, "%Y%m%d%H%M")
            except:
                return None

    def load_sheet_data(self, file_path: str, sheet_name: str) -> Optional[Dict]:
        """加载单个sheet的雷达数据"""
        try:
            df = pd.read_excel(file_path, sheet_name=sheet_name, header=0)

            if df.empty:
                return None

            # 提取距离列
            distances = df.iloc[:, 0].values.astype(np.float32)

            # 提取角度
            angles_str = df.columns[1:].tolist()
            angles = []
            valid_col_indices = []

            for i, angle_str in enumerate(angles_str):
                try:
                    clean_str = str(angle_str).replace('°', '').replace(' ', '').strip()
                    angle_val = float(clean_str)
                    angles.append(angle_val)
                    valid_col_indices.append(i + 1)
                except:
                    continue

            if len(angles) < 400:
                return None

            angles = np.array(angles)
            signals = df.iloc[:, valid_col_indices].values.astype(np.float32)

            # 只处理前250个距离门
            max_distance_gates = 250
            if len(distances) > max_distance_gates:
                distances = distances[:max_distance_gates]
                signals = signals[:max_distance_gates, :]

            signals = np.round(signals).astype(np.int32)

            # 角度插值
            signals_interp = self._interpolate_angles_only(distances, angles, signals)

            # 解析时间
            time = self.parse_sheet_time(sheet_name)

            return {
                'time': time,
                'sheet_name': sheet_name,
                'raw_distances': distances,
                'raw_angles': angles,
                'raw_signals': signals,
                'signals': signals_interp,
                'distances': distances,
                'angles': self.unified_angles
            }

        except Exception as e:
            print(f"加载sheet {sheet_name} 失败: {e}")
            return None

    def _interpolate_angles_only(self, distances: np.ndarray,
                                   angles: np.ndarray,
                                   signals: np.ndarray) -> np.ndarray:
        """角度插值到统一500网格"""
        try:
            angles = np.asarray(angles)
            signals = np.asarray(signals)

            if len(angles) != signals.shape[1]:
                min_len = min(len(angles), signals.shape[1])
                angles = angles[:min_len]
                signals = signals[:, :min_len]

            if angles[0] > angles[-1]:
                angles = angles[::-1]
                signals = signals[:, ::-1]

            if len(angles) >= 2:
                signals_interp = np.zeros((signals.shape[0], ANGLE_GATES), dtype=np.float32)

                for i in range(signals.shape[0]):
                    f = interpolate.interp1d(
                        angles, signals[i, :],
                        kind='linear',
                        bounds_error=False,
                        fill_value='extrapolate'
                    )
                    signals_interp[i, :] = f(self.unified_angles)
            else:
                signals_interp = np.zeros((len(distances), ANGLE_GATES), dtype=np.float32)

            signals_interp = np.nan_to_num(signals_interp, nan=0.0)
            signals_interp = np.maximum(signals_interp, 0).astype(np.int32)

            return signals_interp

        except Exception as e:
            print(f"[错误] 角度插值失败: {e}")
            return np.zeros((len(distances), ANGLE_GATES), dtype=np.int32)


class SectorSignalExtractor:
    """扇形区域信号提取器"""

    def __init__(self):
        self.unified_angles = np.linspace(ANGLE_MIN, ANGLE_MAX, ANGLE_GATES)

    def extract_sector_signal(self, signal_matrix: np.ndarray,
                              station_azimuth: float,
                              sector_width: float = 15.0) -> np.ndarray:
        """提取站点扇形区域的信号"""
        min_angle = station_azimuth - sector_width
        max_angle = station_azimuth + sector_width

        sector_indices = []
        for i, angle in enumerate(self.unified_angles):
            if min_angle <= angle <= max_angle:
                sector_indices.append(i)

        if not sector_indices:
            return signal_matrix

        return signal_matrix[:, sector_indices]


class DataFusionPipeline:
    """数据融合流水线"""

    def __init__(self, apply_correction: bool = True, strict_mode: bool = True):
        self.feature_builder = StationFeatureBuilder(strict_mode=strict_mode)
        self.radar_loader = RadarDataLoader(RADAR_DATA_DIR)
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

        self.station_data = {}
        self.meteorology_data = None
        self.processed_data = []

        # 校正后信号存储
        self.corrected_signals_all = []  # 所有校正后的信号矩阵
        self.corrected_timestamps = []   # 对应的时间戳
        self.region_statistics_all = []  # 区域统计结果

        self.output_dir = OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)

        self.correction_stats = []
        self.visualized_samples = 0

    def load_all_station_data(self) -> bool:
        """加载所有站点数据"""
        print("\n" + "=" * 60)
        print("加载站点监测数据")
        print("=" * 60)

        load_errors = []

        # 加载省控站点数据
        for station_name, station_info in STATIONS.items():
            file_path = os.path.join(ATMOSPHERE_DATA_DIR, station_info['data_file'])

            if os.path.exists(file_path):
                try:
                    df = pd.read_excel(file_path)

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

                    time_indexed = {}
                    for _, row in df.iterrows():
                        hour_time = row[time_col].replace(minute=0, second=0)
                        time_indexed[hour_time] = row

                    self.station_data[station_name] = time_indexed
                    print(f"  [OK] {station_name}: {len(time_indexed)} 个时间点")

                except Exception as e:
                    load_errors.append(station_name)
                    print(f"  [警报] {station_name} 加载失败: {e}")
            else:
                load_errors.append(station_name)
                print(f"  [警报] {station_name}: 文件不存在")

        if load_errors and len(load_errors) == len(STATIONS):
            raise RuntimeError("所有站点数据加载失败")

        # 加载气象站点数据
        meteo_file = os.path.join(ATMOSPHERE_DATA_DIR, METEOROLOGY_STATION['data_file'])
        if os.path.exists(meteo_file):
            try:
                df = pd.read_excel(meteo_file)

                time_col = None
                possible_time_cols = ['时间', 'datetime', 'date', '监测时间', 'Datetime']
                for col in possible_time_cols:
                    if col in df.columns:
                        time_col = col
                        break

                if time_col:
                    df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
                    df = df.dropna(subset=[time_col])

                    time_indexed = {}
                    for _, row in df.iterrows():
                        hour_time = row[time_col].replace(minute=0, second=0)
                        time_indexed[hour_time] = row

                    self.meteorology_data = time_indexed
                    print(f"  [OK] 气象站点: {len(time_indexed)} 个时间点")
                else:
                    self.meteorology_data = None

            except Exception as e:
                print(f"  [警报] 气象站点加载失败: {e}")
                self.meteorology_data = None
        else:
            self.meteorology_data = None

        StationFeatureBuilder.meteorology_missing_count = 0
        StationFeatureBuilder.meteorology_missing_logged = False

        return len(self.station_data) > 0

    def process_all_radar_data(self, max_files: Optional[int] = None,
                               visualize_samples: int = 3) -> List[Dict]:
        """处理所有雷达数据，与站点数据融合"""
        print("\n" + "=" * 60)
        print("处理雷达数据并与站点融合")
        if self.apply_correction:
            print("雷达信号校正: 已启用（遮挡去除 + 分区域重叠校正）")
        print("=" * 60)

        radar_files = self.radar_loader.get_radar_files()
        if max_files:
            radar_files = radar_files[:max_files]

        self.processed_data = []
        self.corrected_signals_all = []
        self.corrected_timestamps = []
        self.region_statistics_all = []

        sample_count = 0
        max_visualize_guard = 10

        for radar_file in tqdm(radar_files, desc="处理雷达文件"):
            file_name = os.path.basename(radar_file)
            print(f"\n处理文件: {file_name}")

            try:
                excel_file = pd.ExcelFile(radar_file)
                sheet_names = excel_file.sheet_names

                for sheet_name in sheet_names:
                    sheet_data = self.radar_loader.load_sheet_data(radar_file, sheet_name)

                    if sheet_data is None or sheet_data['time'] is None:
                        continue

                    radar_time = sheet_data['time']
                    hour_time = radar_time.replace(minute=0, second=0)

                    # ===== 雷达信号校正 =====
                    original_signal = sheet_data['signals'].copy()

                    if self.apply_correction and self.corrector:
                        do_visualize = sample_count < visualize_samples and self.visualized_samples < max_visualize_guard

                        corrected_signal, correction_log = self.corrector.apply_corrections(
                            sheet_data['signals'],
                            sheet_data['distances'],
                            apply_occlusion=True,
                            visualize=do_visualize,
                            sample_idx=sample_count
                        )

                        if do_visualize:
                            self.visualized_samples += 1

                        # 保存校正后的完整信号矩阵
                        self.corrected_signals_all.append(corrected_signal.copy())
                        self.corrected_timestamps.append(radar_time)

                        # 区域统计分析
                        region_stats = self.visualizer.analyze_region_statistics(corrected_signal)
                        self.region_statistics_all.append({
                            'sample_idx': sample_count,
                            'time': str(radar_time),
                            'stats': region_stats
                        })

                        # 绘制校正后信号平面图（仅前几个样本）
                        if sample_count < visualize_samples:
                            self.visualizer.visualize_corrected_signal_plane(
                                corrected_signal, sample_count, str(radar_time)
                            )

                        if correction_log:
                            self.correction_stats.append({
                                'sample_idx': sample_count,
                                'time': str(radar_time),
                                'original_mean': float(np.nanmean(original_signal)),
                                'corrected_mean': float(np.nanmean(corrected_signal)),
                                'background_used': correction_log.get('background_used', 0)
                            })

                        sheet_data['signals'] = corrected_signal
                    else:
                        correction_log = None

                    sample_count += 1

                    # 为每个站点创建数据记录
                    for station_name, station_info in STATIONS.items():
                        station_row = self.station_data.get(station_name, {}).get(hour_time)
                        meteorology_row = self.meteorology_data.get(hour_time) if self.meteorology_data else None

                        if station_row is None:
                            continue

                        time_str = str(radar_time)
                        station_features, feat_warnings = self.feature_builder.build_features(
                            station_row, meteorology_row, time_str
                        )

                        sector_signal = self.sector_extractor.extract_sector_signal(
                            sheet_data['signals'],
                            station_info['azimuth'],
                            station_info['sector_width']
                        )

                        data_record = {
                            'time': radar_time,
                            'station_name': station_name,
                            'region': station_info['region'],
                            'radar_signal': sheet_data['signals'],
                            'original_signal': original_signal,
                            'sector_signal': sector_signal,
                            'distances': sheet_data['distances'],
                            'angles': sheet_data['angles'],
                            'station_features': station_features,
                            'station_distance': station_info['distance'],
                            'station_azimuth': station_info['azimuth'],
                            'PM25': station_features[0],
                            'PM10': station_features[1],
                            'yaw_angle': YAW_ANGLE,
                            'corrected': self.apply_correction,
                            'feature_warnings': feat_warnings
                        }

                        self.processed_data.append(data_record)

            except Exception as e:
                print(f"文件处理失败: {e}")
                continue

        # 打印校正统计汇总
        if self.apply_correction:
            self._print_correction_summary()
            self._print_region_statistics_summary()

        print(f"\n处理完成: 共 {len(self.processed_data)} 条数据记录")
        print(f"校正后信号矩阵: {len(self.corrected_signals_all)} 个")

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

    def _print_region_statistics_summary(self):
        """打印区域统计汇总"""
        print("\n" + "=" * 60)
        print("南、北遮挡区域信号统计汇总")
        print("=" * 60)

        if not self.region_statistics_all:
            return

        # 汇总各区域的平均统计
        north_means = [r['stats']['north_blocked']['mean'] for r in self.region_statistics_all if r['stats']['north_blocked']['mean'] > 0]
        south_means = [r['stats']['south_blocked']['mean'] for r in self.region_statistics_all if r['stats']['south_blocked']['mean'] > 0]
        other_means = [r['stats']['other']['mean'] for r in self.region_statistics_all if r['stats']['other']['mean'] > 0]

        north_ratios = [r['stats'].get('north_ratio', 1) for r in self.region_statistics_all if 'north_ratio' in r['stats']]
        south_ratios = [r['stats'].get('south_ratio', 1) for r in self.region_statistics_all if 'south_ratio' in r['stats']]

        print(f"分析样本数: {len(self.region_statistics_all)}")

        if north_means:
            print(f"北部遮挡区域平均信号: {np.mean(north_means):.2f}")
        if south_means:
            print(f"南部遮挡区域平均信号: {np.mean(south_means):.2f}")
        if other_means:
            print(f"其它区域平均信号: {np.mean(other_means):.2f}")

        if north_ratios:
            avg_north_ratio = np.mean(north_ratios)
            print(f"\n北部遮挡区域平均比值: {avg_north_ratio:.3f}")
            if avg_north_ratio > 1.5:
                print(f"  ⚠️ 北部遮挡区域信号整体异常偏高！")
            else:
                print(f"  ✓ 北部遮挡区域信号正常")

        if south_ratios:
            avg_south_ratio = np.mean(south_ratios)
            print(f"南部遮挡区域平均比值: {avg_south_ratio:.3f}")
            if avg_south_ratio > 1.5:
                print(f"  ⚠️ 南部遮挡区域信号整体异常偏高！")
            else:
                print(f"  ✓ 南部遮挡区域信号正常")

    def save_corrected_signals(self):
        """单独保存校正后的完整信号矩阵"""
        if not self.corrected_signals_all:
            print("[警告] 无校正后信号数据")
            return

        output_file = os.path.join(OUTPUT_DIR, 'corrected_signals_all.pkl')
        print(f"\n保存校正后信号矩阵到: {output_file}")

        save_data = {
            'signals': self.corrected_signals_all,
            'timestamps': [str(t) for t in self.corrected_timestamps],
            'timestamps_datetime': self.corrected_timestamps,
            'distances': self.radar_loader.unified_distances,
            'angles': self.radar_loader.unified_angles,
            'angles_geo': radar_to_geo(self.radar_loader.unified_angles),
            'region_statistics': self.region_statistics_all,
            'correction_params': {
                'background_noise': self.corrector.background_noise if self.corrector else 0,
                'afterpulse_probability': self.corrector.afterpulse_probability if self.corrector else 0,
                'overlap_r0_north': self.corrector.overlap_r0_north if self.corrector else 0,
                'overlap_r0_south': self.corrector.overlap_r0_south if self.corrector else 0,
                'overlap_r0_other': self.corrector.overlap_r0_other if self.corrector else 0,
                'quantum_efficiency': self.corrector.quantum_efficiency if self.corrector else 0,
                'yaw_angle': YAW_ANGLE
            },
            'metadata': {
                'process_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'total_samples': len(self.corrected_signals_all),
                'signal_shape': self.corrected_signals_all[0].shape if self.corrected_signals_all else None
            }
        }

        with open(output_file, 'wb') as f:
            pickle.dump(save_data, f)

        print(f"  保存成功: {len(self.corrected_signals_all)} 个校正后信号矩阵")

        # 同时保存JSON格式的统计摘要
        stats_file = os.path.join(OUTPUT_DIR, 'corrected_signals_stats.json')

        # 计算各区域平均值
        north_means_list = [s['stats']['north_blocked']['mean'] for s in self.region_statistics_all if s['stats']['north_blocked']['mean'] > 0]
        south_means_list = [s['stats']['south_blocked']['mean'] for s in self.region_statistics_all if s['stats']['south_blocked']['mean'] > 0]
        other_means_list = [s['stats']['other']['mean'] for s in self.region_statistics_all if s['stats']['other']['mean'] > 0]

        stats_summary = {
            'total_samples': len(self.corrected_signals_all),
            'timestamps': [str(t) for t in self.corrected_timestamps],
            'region_statistics_summary': {
                'north_blocked_avg': float(np.mean(north_means_list)) if north_means_list else 0,
                'south_blocked_avg': float(np.mean(south_means_list)) if south_means_list else 0,
                'other_avg': float(np.mean(other_means_list)) if other_means_list else 0,
            },
            'correction_params': save_data['correction_params'],
            'process_time': save_data['metadata']['process_time']
        }

        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats_summary, f, indent=2, ensure_ascii=False)

        print(f"  统计摘要保存: {stats_file}")

    def save_processed_data(self, output_file: str = PROCESSED_DATA_FILE):
        """保存处理后的数据"""
        print(f"\n保存处理数据到: {output_file}")

        if self.processed_data:
            all_signals = [d['sector_signal'] for d in self.processed_data]
            all_features = [d['station_features'] for d in self.processed_data]

            signal_mean = np.mean([np.nanmean(s) for s in all_signals])
            signal_std = np.mean([np.nanstd(s) for s in all_signals])
            feature_mean = np.mean(all_features, axis=0)
            feature_std = np.std(all_features, axis=0)

            save_data = {
                'data': self.processed_data,
                'normalization': {
                    'signal_mean': signal_mean,
                    'signal_std': signal_std,
                    'feature_mean': feature_mean.tolist(),
                    'feature_std': feature_std.tolist()
                },
                'metadata': {
                    'yaw_angle': YAW_ANGLE,
                    'stations': list(STATIONS.keys()),
                    'process_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'total_records': len(self.processed_data),
                    'signal_corrected': self.apply_correction,
                    'visualized_samples': self.visualized_samples
                },
                'correction_summary': {
                    'stats': self.correction_stats[:100],
                    'corrector_params': {
                        'background_noise': self.corrector.background_noise if self.corrector else 0,
                        'afterpulse_probability': self.corrector.afterpulse_probability if self.corrector else 0,
                        'overlap_r0_north': self.corrector.overlap_r0_north if self.corrector else 0,
                        'overlap_r0_south': self.corrector.overlap_r0_south if self.corrector else 0,
                        'overlap_r0_other': self.corrector.overlap_r0_other if self.corrector else 0,
                        'quantum_efficiency': self.corrector.quantum_efficiency if self.corrector else 0
                    }
                }
            }

            with open(output_file, 'wb') as f:
                pickle.dump(save_data, f)

            print(f"  保存成功: {len(self.processed_data)} 条记录")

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
    """加载已处理的数据"""
    if not os.path.exists(file_path):
        print(f"警告: 处理数据文件不存在: {file_path}")
        return {'data': [], 'normalization': {}}

    with open(file_path, 'rb') as f:
        data = pickle.load(f)

    return data


def load_corrected_signals(file_path: str = None) -> Dict:
    """加载校正后的完整信号矩阵"""
    if file_path is None:
        file_path = os.path.join(OUTPUT_DIR, 'corrected_signals_all.pkl')

    if not os.path.exists(file_path):
        print(f"警告: 校正后信号文件不存在: {file_path}")
        return {}

    with open(file_path, 'rb') as f:
        data = pickle.load(f)

    return data


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("FeatureFusion_04 数据融合流水线（改进版）")
    print("=" * 60)

    # 雷达信号校正选项
    print("\n雷达信号校正选项:")
    print("  1. 启用校正（推荐，遮挡去除+分区域重叠校正）")
    print("  2. 不校正（仅用于对比验证）")

    correction_choice = input("请选择校正模式（默认1）：").strip()
    apply_correction = correction_choice != '2'

    # 严格模式选项
    print("\n参数缺失处理模式:")
    print("  1. 严格模式（推荐）- 参数缺失时报错停止")
    print("  2. 宽松模式 - 参数缺失时使用默认值并继续")

    strict_choice = input("请选择处理模式（默认1）：").strip()
    strict_mode = strict_choice != '2'

    # 创建流水线
    try:
        pipeline = DataFusionPipeline(apply_correction=apply_correction, strict_mode=strict_mode)
    except RuntimeError as e:
        print(f"\n[严重错误] 流水线初始化失败: {e}")
        print("请检查:")
        print("  1. 是否已运行 DataCorrection_03.py 生成校正参数")
        print("  2. 是否已运行 BlockedAngleAnalysis_02.py 生成遮挡角度")
        exit(1)

    # 运行模式选择
    print("\n选择运行模式:")
    print("  1. 测试模式（处理1个文件，可视化3个样本）")
    print("  2. 全量模式（处理所有文件，可视化5个样本）")

    choice = input("请输入模式编号（默认1）：").strip()

    try:
        if choice == '2':
            pipeline.run_full_pipeline(max_files=None, visualize_samples=5)
        else:
            pipeline.run_full_pipeline(max_files=1, visualize_samples=3)
    except RuntimeError as e:
        print(f"\n[错误] 处理过程中发生严重错误: {e}")
        exit(1)