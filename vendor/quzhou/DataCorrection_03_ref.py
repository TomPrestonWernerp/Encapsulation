#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
雷达信号综合校正标定系统
处理极坐标雷达数据，进行系统参数标定和信号校正
修改说明：
- 使用config.py中的统一配置参数
- 从气象数据自动筛选清洁空气时间段
- 从BlockedAngleAnalysis_02.py结果读取遮挡角度
- 修正角度范围为-90~270°
"""
import pandas as pd
import numpy as np
import os
import glob
import warnings
import json
import math
import pickle
from datetime import datetime, timedelta
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Any

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import seaborn as sns
from scipy import signal, optimize, interpolate, integrate
from scipy.ndimage import gaussian_filter1d
from scipy.stats import norm, probplot, skew, kurtosis, median_abs_deviation

# 导入全局配置
from config import (
    PROJECT_ROOT, RADAR_DATA_DIR, ATMOSPHERE_DATA_DIR, OUTPUT_DIR,
    CALIBRATION_DATA_EXCEL_DIR,  # 标定数据Excel格式路径
    BLOCKED_ANGLES_FILE, CALIBRATION_PARAMS_FILE,
    YAW_ANGLE, ANGLE_RESOLUTION, ANGLE_GATES, ANGLE_MIN, ANGLE_MAX,
    RADAR_RANGE, RADAR_RESOLUTION, DISTANCE_GATES,
    HARDWARE_PARAMS, MOLECULAR_EXTINCTION_1550NM, MOLECULAR_LIDAR_RATIO,
    STATIONS, VALIDATION_STATIONS, METEOROLOGY_STATION,
    print_config
)

# 导入遮挡角度分析模块
from BlockedAngleAnalysis_02 import load_blocked_angles, load_blocked_ranges

warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300


class ComprehensiveRadarCalibrator:
    """
    雷达信号综合校正标定系统
    处理极坐标雷达数据，进行系统参数标定和信号校正
    """

    def __init__(self, radar_data_dir: str = CALIBRATION_DATA_EXCEL_DIR,
                 atmosphere_data_dir: str = ATMOSPHERE_DATA_DIR):
        """
        初始化雷达标定器

        Args:
            radar_data_dir: 雷达数据目录（默认使用标定数据Excel目录）
            atmosphere_data_dir: 大气环境数据目录
        """
        self.radar_data_dir = radar_data_dir
        self.atmosphere_data_dir = atmosphere_data_dir
        self.output_dir = OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)

        # 系统参数（从config导入）
        self.north_offset = YAW_ANGLE  # 雷达偏航角

        # 数据规格（从config导入）
        self.num_range_bins = DISTANCE_GATES  # 距离门数量 250
        self.num_angle_bins = ANGLE_GATES  # 角度门数量 500
        self.max_range = RADAR_RANGE  # 最大探测距离 7.5 km
        self.min_range = 0.0  # 最小距离 0 km
        self.range_resolution = RADAR_RESOLUTION  # 距离分辨率 0.03 km
        self.angle_resolution = ANGLE_RESOLUTION  # 角度分辨率 0.72°

        # 硬件参数（从config导入）
        self.hardware_params = HARDWARE_PARAMS.copy()

        # 计算衍生参数
        self._calculate_derived_params()

        # 统一网格（使用config中的范围）
        self.unified_distances = np.linspace(self.min_range, self.max_range, self.num_range_bins)
        self.unified_angles = np.linspace(ANGLE_MIN, ANGLE_MAX, self.num_angle_bins)

        # 遮挡角度（从上一步骤结果读取）
        self.blocked_angles_list = []
        self.blocked_ranges = []
        self._load_blocked_angles()

        # 标定参数存储（必须在使用前初始化）
        self.calibration_params = {
            'system_info': {
                'north_offset_deg': self.north_offset,
                'range_resolution_km': self.range_resolution,
                'angle_resolution_deg': self.angle_resolution,
                'data_specification': {
                    'range_bins': self.num_range_bins,
                    'angle_bins': self.num_angle_bins,
                    'range_min_km': self.min_range,
                    'range_max_km': self.max_range,
                    'angle_min_deg': ANGLE_MIN,
                    'angle_max_deg': ANGLE_MAX
                },
                'hardware_parameters': self.hardware_params
            },
            'blocked_angles': {},  # 遮挡角度信息
            'clean_periods': [],  # 清洁空气时间段
            'background_noise': {},  # 背景噪声参数
            'afterpulse': {},  # 后脉冲参数
            'dead_time': {},  # 死时间参数
            'overlap_function': {},  # 几何重叠函数
            'range_correction': {},  # 距离校正参数
            'smoothing_params': {},  # 平滑参数
            'quantum_efficiency': {},  # 量子效率
            'correction_methods': {},  # 校正方法分类
            'radar_constant': {},  # 雷达系统常数
            'validation_results': {}  # 验证结果
        }

        # 清洁空气时间段（从气象数据筛选）
        self.clean_periods = []
        self._identify_clean_air_periods()

        # 处理统计
        self.stats = {
            'total_files': 0,
            'total_time_points': 0,
            'blocked_angles_count': 0,
            'clean_periods_count': 0,
            'processing_time': None,
            'calibration_status': 'not_started'
        }

        # 数据缓存
        self.raw_data_cache = {}
        self.standardized_data = {}
        self.cleaned_data = {}

        print(f"雷达校正标定系统初始化完成")
        print(f"雷达数据目录: {self.radar_data_dir}")
        print(f"气象数据目录: {self.atmosphere_data_dir}")
        print(f"输出目录: {self.output_dir}")
        print(f"\n系统参数:")
        print(f"  偏航角: {self.north_offset}°")
        print(f"  距离范围: {self.min_range} - {self.max_range} km")
        print(f"  角度范围: {ANGLE_MIN}° - {ANGLE_MAX}°")
        print(f"  距离分辨率: {self.range_resolution * 1000} m")
        print(f"  角度分辨率: {self.angle_resolution}°")
        print(f"  遮挡角度数: {len(self.blocked_angles_list)}")
        print(f"  清洁时间段数: {len(self.clean_periods)}")

    def _calculate_derived_params(self):
        """计算衍生硬件参数"""
        hw = self.hardware_params

        # 物理常数
        self.c = 299792458.0  # 光速 (m/s)
        self.h = 6.62607015e-34  # 普朗克常数 (J·s)

        # 波长相关计算
        wavelength_m = hw['wavelength_nm'] * 1e-9
        frequency_hz = self.c / wavelength_m
        photon_energy_j = self.h * frequency_hz  # 单个光子能量

        # 脉冲参数
        pulse_energy_j = hw['pulse_energy_max_uj'] * 1e-6
        avg_power_from_energy = pulse_energy_j * hw['repetition_rate_max_hz']
        avg_power_from_energy_mw = avg_power_from_energy * 1000

        # 每脉冲光子数
        photons_per_pulse = pulse_energy_j / photon_energy_j

        # 望远镜面积
        telescope_area_m2 = np.pi * (hw['telescope_diameter_m'] / 2) ** 2

        # 光束发散角对应的立体角
        beam_divergence_rad = hw['beam_divergence_urad'] * 1e-6
        beam_solid_angle_sr = np.pi * (beam_divergence_rad / 2) ** 2

        # 存储衍生参数
        self.derived_params = {
            'wavelength_m': wavelength_m,
            'frequency_hz': frequency_hz,
            'photon_energy_j': photon_energy_j,
            'pulse_energy_j': pulse_energy_j,
            'avg_power_from_energy_mw': avg_power_from_energy_mw,
            'photons_per_pulse': photons_per_pulse,
            'telescope_area_m2': telescope_area_m2,
            'beam_divergence_rad': beam_divergence_rad,
            'beam_solid_angle_sr': beam_solid_angle_sr,
            'detector_area_m2': hw['detector_area_mm2'] * 1e-6,
            'pulse_width_s': hw['pulse_width_ns'] * 1e-9,
            'range_resolution_m': self.range_resolution * 1000,
            'time_gate_width_s': 2 * self.range_resolution * 1000 / self.c
        }

        # 添加到硬件参数
        self.hardware_params.update({
            'derived': self.derived_params,
            'photon_energy_ev': photon_energy_j / 1.60217662e-19,
            'consistency_check': {
                'avg_power_calculated_mw': avg_power_from_energy_mw,
                'avg_power_specified_mw': hw['average_power_max_mw'],
                'is_consistent': avg_power_from_energy_mw <= hw['average_power_max_mw'] * 1.1
            }
        })

    def _load_blocked_angles(self):
        """从上一步骤结果加载遮挡角度"""
        print("\n加载遮挡角度数据...")

        # 尝试从JSON文件加载
        if os.path.exists(BLOCKED_ANGLES_FILE):
            try:
                self.blocked_angles_list = load_blocked_angles(BLOCKED_ANGLES_FILE)
                self.blocked_ranges = load_blocked_ranges(BLOCKED_ANGLES_FILE)
                print(f"  从文件加载遮挡角度: {len(self.blocked_angles_list)} 个")
                print(f"  遮挡区间数: {len(self.blocked_ranges)} 个")
            except Exception as e:
                print(f"  加载遮挡角度文件失败: {e}")
                print(f"  将在数据处理时自动分析")
                self.blocked_angles_list = []
                self.blocked_ranges = []
        else:
            print(f"  遮挡角度文件不存在: {BLOCKED_ANGLES_FILE}")
            print(f"  请先运行 02_BlockedAngleAnalysis.py 进行遮挡角度分析")
            print(f"  或在数据处理时自动分析")

    def _identify_clean_air_periods(self):
        """
        从气象数据和省控站点数据结合筛选相对清洁空气时间段

        数据来源：
        - 省控站点数据：提供PM2.5、PM10等污染物浓度
        - 气象站点数据：提供温度、湿度、风速等气象参数

        筛选策略：
        1. 绝对清洁标准：PM2.5 < 35 μg/m³（理想情况）
        2. 相对清洁标准：PM2.5低于整体P30分位数
        3. 辅助条件：RH较低、夜间时段加分、风速适当
        4. 若无绝对清洁时段，选择相对最清洁时段
        """
        print("\n筛选相对清洁空气时间段...")

        # 查找数据文件
        data_files = glob.glob(os.path.join(self.atmosphere_data_dir, "*.xlsx"))

        if not data_files:
            print(f"  错误: 未找到数据文件")
            print(f"  数据目录: {self.atmosphere_data_dir}")
            raise ValueError("无法进行标定：缺少数据文件")

        print(f"  找到 {len(data_files)} 个数据文件")

        # 分离省控站点数据和气象站点数据
        station_files = []  # 省控站点文件
        meteorology_file = None  # 气象站点文件

        for f in data_files:
            fname = os.path.basename(f)
            if fname.startswith('~'):
                continue
            if '气象' in fname or '气象站点' in fname:
                meteorology_file = f
            elif '环保' in fname or '广厦' in fname or '吴宁' in fname or '江北' in fname:
                station_files.append(f)

        if not station_files:
            print(f"  错误: 未找到省控站点数据文件")
            raise ValueError("无法进行标定：缺少省控站点数据")

        print(f"  省控站点文件: {len(station_files)} 个")
        if meteorology_file:
            print(f"  气象站点文件: {os.path.basename(meteorology_file)}")

        # 筛选参数
        PM25_ABSOLUTE_CLEAN = 35  # μg/m³
        PM10_THRESHOLD = 100  # μg/m³
        RH_THRESHOLD = 85  # %
        WS_MIN = 0.5  # m/s - 降低风速要求
        WS_MAX = 10  # m/s - 风速上限
        NIGHT_HOURS = list(range(20, 24)) + list(range(0, 7))

        # 1. 从省控站点数据收集PM2.5数据
        print("\n  分析省控站点数据...")
        station_data = {}  # {datetime: {pm25, pm10, ...}}

        for station_file in station_files:
            fname = os.path.basename(station_file)
            print(f"    分析: {fname}")

            try:
                df = pd.read_excel(station_file, header=0)
                print(f"      列名: {list(df.columns)[:10]}...")  # 显示前10列

                # 查找时间列和PM2.5列
                time_col = None
                pm25_col = None
                pm10_col = None

                for col in df.columns:
                    col_str = str(col)
                    # 时间列
                    if time_col is None:
                        if '时间' in col_str or 'Time' in col_str or df.columns.get_loc(col) == 2:  # 第3列通常是时间
                            time_col = col
                    # PM2.5列
                    if pm25_col is None:
                        if 'PM2.5' in col_str or 'PM25' in col_str or 'pm2.5' in col_str.lower():
                            pm25_col = col
                    # PM10列
                    if pm10_col is None:
                        if 'PM10' in col_str or 'pm10' in col_str.lower():
                            pm10_col = col

                if time_col is None:
                    # 尝试第3列（根据数据说明：站点名称、站点编号、时间...）
                    time_col = df.columns[2] if len(df.columns) > 2 else df.columns[0]

                if pm25_col is None:
                    print(f"      未找到PM2.5列，尝试第8列")
                    pm25_col = df.columns[7] if len(df.columns) > 7 else None

                if pm25_col is None:
                    print(f"      警告: 无法确定PM2.5列位置")
                    continue

                print(f"      时间列: '{time_col}', PM2.5列: '{pm25_col}'")

                # 解析数据
                df['datetime'] = pd.to_datetime(df[time_col], errors='coerce')
                df = df.dropna(subset=['datetime'])

                # 处理缺失值标识 '--'
                df[pm25_col] = df[pm25_col].replace('--', np.nan)
                df[pm25_col] = pd.to_numeric(df[pm25_col], errors='coerce')

                if pm10_col:
                    df[pm10_col] = df[pm10_col].replace('--', np.nan)
                    df[pm10_col] = pd.to_numeric(df[pm10_col], errors='coerce')

                # 收集数据
                for idx, row in df.iterrows():
                    dt = row['datetime']
                    pm25_val = row.get(pm25_col, np.nan)
                    pm10_val = row.get(pm10_col, np.nan) if pm10_col else np.nan

                    if pd.notna(pm25_val) and pm25_val > 0:
                        if dt not in station_data:
                            station_data[dt] = {}
                        station_data[dt]['pm25'] = pm25_val
                        station_data[dt]['pm10'] = pm10_val
                        station_data[dt]['hour'] = dt.hour
                        station_data[dt]['station'] = fname.split('--')[0]

                print(f"      收集到 {len([d for d in station_data.values() if 'pm25' in d])} 条PM2.5记录")

            except Exception as e:
                print(f"      分析失败: {e}")
                continue

        if not station_data:
            print(f"  错误: 未从省控站点收集到任何PM2.5数据")
            raise ValueError("无法进行标定：省控站点数据无效")

        # 2. 从气象站点数据收集气象参数
        print("\n  分析气象站点数据...")
        meteorology_data = {}  # {datetime: {temp, rh, ws, ...}}

        if meteorology_file:
            try:
                df = pd.read_excel(meteorology_file, header=0)
                print(f"    列名: {list(df.columns)}")

                # 根据数据说明：时间、降水量、气压、相对湿度、风速、风向角度、温度
                time_col = None
                temp_col = None
                rh_col = None
                ws_col = None

                for col in df.columns:
                    col_str = str(col)
                    col_lower = col_str.lower()

                    if time_col is None:
                        if '时间' in col_str or 'Time' in col_str or df.columns.get_loc(col) == 0:
                            time_col = col
                    if temp_col is None:
                        if '温度' in col_str or 'temp' in col_lower or df.columns.get_loc(col) == 6:
                            temp_col = col
                    if rh_col is None:
                        if '湿度' in col_str or '相对湿度' in col_str or 'rh' in col_lower or df.columns.get_loc(col) == 3:
                            rh_col = col
                    if ws_col is None:
                        if '风速' in col_str or 'ws' in col_lower or df.columns.get_loc(col) == 4:
                            ws_col = col

                if time_col is None:
                    time_col = df.columns[0]
                if temp_col is None:
                    temp_col = df.columns[6] if len(df.columns) > 6 else None
                if rh_col is None:
                    rh_col = df.columns[3] if len(df.columns) > 3 else None
                if ws_col is None:
                    ws_col = df.columns[4] if len(df.columns) > 4 else None

                print(f"    时间列: '{time_col}', 温度列: '{temp_col}', 湿度列: '{rh_col}', 风速列: '{ws_col}'")

                df['datetime'] = pd.to_datetime(df[time_col], errors='coerce')
                df = df.dropna(subset=['datetime'])

                # 处理缺失值
                if rh_col:
                    df[rh_col] = df[rh_col].replace('--', np.nan)
                    df[rh_col] = pd.to_numeric(df[rh_col], errors='coerce')
                if ws_col:
                    df[ws_col] = df[ws_col].replace('--', np.nan)
                    df[ws_col] = pd.to_numeric(df[ws_col], errors='coerce')
                if temp_col:
                    df[temp_col] = df[temp_col].replace('--', np.nan)
                    df[temp_col] = pd.to_numeric(df[temp_col], errors='coerce')

                for idx, row in df.iterrows():
                    dt = row['datetime']
                    meteorology_data[dt] = {
                        'temp': row.get(temp_col, np.nan) if temp_col else np.nan,
                        'rh': row.get(rh_col, np.nan) if rh_col else np.nan,
                        'ws': row.get(ws_col, np.nan) if ws_col else np.nan,
                    }

                print(f"    收集到 {len(meteorology_data)} 条气象记录")

            except Exception as e:
                print(f"    气象数据分析失败: {e}")

        # 3. 合并省控站点数据和气象数据
        print("\n  合并数据进行综合筛选...")
        all_records = []

        for dt, sdata in station_data.items():
            record = {
                'datetime': dt,
                'pm25': sdata.get('pm25', np.nan),
                'pm10': sdata.get('pm10', np.nan),
                'hour': sdata.get('hour', dt.hour),
            }

            # 匹配气象数据（允许1小时误差）
            mdata = meteorology_data.get(dt)
            if mdata is None:
                # 查找最近时间点的气象数据
                for dt_meteo in meteorology_data:
                    if abs((dt - dt_meteo).total_seconds()) <= 3600:
                        mdata = meteorology_data[dt_meteo]
                        break

            if mdata:
                record['temp'] = mdata.get('temp', np.nan)
                record['rh'] = mdata.get('rh', np.nan)
                record['ws'] = mdata.get('ws', np.nan)
            else:
                record['temp'] = np.nan
                record['rh'] = np.nan
                record['ws'] = np.nan

            all_records.append(record)

        print(f"  合并后总记录数: {len(all_records)}")

        # 4. 计算PM2.5统计量
        pm25_values = [r['pm25'] for r in all_records if pd.notna(r['pm25']) and r['pm25'] > 0]
        if not pm25_values:
            print(f"  错误: 无有效PM2.5数据")
            raise ValueError("无法进行标定：PM2.5数据无效")

        pm25_array = np.array(pm25_values)
        pm25_median = np.median(pm25_array)
        pm25_mean = np.mean(pm25_array)
        pm25_p25 = np.percentile(pm25_array, 25)
        pm25_p30 = np.percentile(pm25_array, 30)
        pm25_min = np.min(pm25_array)
        pm25_max = np.max(pm25_array)

        print(f"\n  PM2.5统计:")
        print(f"    有效记录: {len(pm25_values)} 条")
        print(f"    最小值: {pm25_min:.1f} μg/m³")
        print(f"    最大值: {pm25_max:.1f} μg/m³")
        print(f"    均值: {pm25_mean:.1f} μg/m³")
        print(f"    中位数: {pm25_median:.1f} μg/m³")
        print(f"    P25分位数: {pm25_p25:.1f} μg/m³")
        print(f"    P30分位数: {pm25_p30:.1f} μg/m³")

        # 5. 筛选清洁时间段
        clean_candidates = []
        relative_clean_candidates = []

        # 标定期日期范围限制（只筛选雷达数据可用的时间段）
        CALIBRATION_START_DATE = datetime(2025, 5, 9)
        CALIBRATION_END_DATE = datetime(2025, 8, 31, 23, 59, 59)

        print(f"\n  标定期日期范围: {CALIBRATION_START_DATE.strftime('%Y-%m-%d')} ~ {CALIBRATION_END_DATE.strftime('%Y-%m-%d')}")

        for record in all_records:
            # 首先检查日期是否在标定期范围内
            record_dt = record['datetime']
            if record_dt < CALIBRATION_START_DATE or record_dt > CALIBRATION_END_DATE:
                continue  # 跳过标定期之外的数据

            pm25_val = record['pm25']
            pm10_val = record.get('pm10', np.nan)
            rh_val = record.get('rh', np.nan)
            ws_val = record.get('ws', np.nan)
            hour = record['hour']

            if pd.isna(pm25_val) or pm25_val <= 0:
                continue

            score = 0
            is_absolute_clean = False

            # PM2.5评分
            if pm25_val < PM25_ABSOLUTE_CLEAN:
                score += 5
                is_absolute_clean = True
            elif pm25_val < pm25_p30:
                score += 3
            elif pm25_val < pm25_median:
                score += 1

            # PM10加分
            if pd.notna(pm10_val) and pm10_val < PM10_THRESHOLD:
                score += 1

            # 湿度加分
            if pd.notna(rh_val):
                if rh_val < 60:
                    score += 2
                elif rh_val < RH_THRESHOLD:
                    score += 1

            # 风速加分（适当风速有利扩散）
            if pd.notna(ws_val):
                if WS_MIN <= ws_val <= WS_MAX:
                    score += 1
                elif ws_val > WS_MAX:  # 风速过大扣分
                    score -= 1

            # 夜间时段加分
            if hour in NIGHT_HOURS:
                score += 2

            record['score'] = score

            if is_absolute_clean:
                clean_candidates.append(record)
            elif score >= 3:
                relative_clean_candidates.append(record)

        # 选择策略
        if clean_candidates:
            print(f"\n  找到 {len(clean_candidates)} 个绝对清洁时间点 (PM2.5 < {PM25_ABSOLUTE_CLEAN})")
            final_candidates = clean_candidates
        else:
            print(f"\n  未找到绝对清洁时间点，使用相对清洁标准 (PM2.5 < P30={pm25_p30:.1f})")
            print(f"  找到 {len(relative_clean_candidates)} 个相对清洁时间点")
            final_candidates = relative_clean_candidates

        if not final_candidates:
            print(f"  警告: 仍无清洁候选，选择PM2.5最低的30个时间点")
            # 最后备选：选择PM2.5最低的时间点
            sorted_by_pm25 = sorted(all_records, key=lambda x: x['pm25'] if pd.notna(x['pm25']) else 999)
            final_candidates = sorted_by_pm25[:30]

        # 按分数和PM2.5排序
        final_candidates.sort(key=lambda x: (x.get('score', 0), -x['pm25']), reverse=True)

        # 合并相邻时间点为时间段
        merged_periods = self._merge_clean_periods(final_candidates)

        # 选择前N个最佳时间段
        N_PERIODS = 5
        self.clean_periods = merged_periods[:N_PERIODS]

        print(f"\n筛选结果:")
        print(f"  最终候选时间点: {len(final_candidates)} 个")
        print(f"  合成时间段: {len(merged_periods)} 个")
        print(f"  选择时间段: {len(self.clean_periods)} 个")

        for i, period in enumerate(self.clean_periods):
            date_str = period['date']
            hour_start = period.get('hour_start', 0)
            hour_end = period.get('hour_end', 0)
            avg_pm25 = period.get('avg_pm25', 0)
            avg_score = period.get('avg_score', 0)
            count = period.get('count', 0)
            print(f"    时间段 {i+1}: {date_str} {hour_start:02d}:00-{hour_end:02d}:00")
            print(f"      平均PM2.5={avg_pm25:.1f} μg/m³, 得分={avg_score:.1f}, 持续{count}小时")

        # 保存到标定参数
        self.calibration_params['clean_periods'] = self.clean_periods
        self.calibration_params['pm25_statistics'] = {
            'min': float(pm25_min),
            'max': float(pm25_max),
            'median': float(pm25_median),
            'p25': float(pm25_p25),
            'p30': float(pm25_p30),
            'absolute_threshold': float(PM25_ABSOLUTE_CLEAN)
        }

    def _merge_clean_periods(self, candidates: List[Dict]) -> List[Dict]:
        """
        将相邻的清洁时间点合并为时间段

        Args:
            candidates: 候选清洁时间点列表

        Returns:
            合成的时间段列表
        """
        if not candidates:
            return []

        # 按时间排序
        candidates.sort(key=lambda x: x['datetime'])

        merged = []
        current_period = {
            'date': candidates[0]['datetime'].strftime('%Y%m%d'),
            'hour_start': candidates[0]['datetime'].hour,
            'hour_end': candidates[0]['datetime'].hour + 1,
            'datetime_start': candidates[0]['datetime'],
            'datetime_end': candidates[0]['datetime'] + timedelta(hours=1),
            'pm25_list': [candidates[0]['pm25']],
            'score_list': [candidates[0]['score']],
            'count': 1
        }

        for i in range(1, len(candidates)):
            curr_dt = candidates[i]['datetime']
            prev_dt = current_period['datetime_end']

            # 检查是否相邻（时间差<=2小时且同一天或相邻天）
            time_diff = (curr_dt - prev_dt).total_seconds()

            if time_diff <= 2 * 3600:  # 2小时内
                # 扩展时间段
                current_period['hour_end'] = curr_dt.hour + 1
                current_period['datetime_end'] = curr_dt + timedelta(hours=1)
                current_period['pm25_list'].append(candidates[i]['pm25'])
                current_period['score_list'].append(candidates[i]['score'])
                current_period['count'] += 1
            else:
                # 保存当前时间段，开始新时间段
                if current_period['count'] >= 2:  # 至少2个连续时间点
                    current_period['avg_pm25'] = np.mean(current_period['pm25_list'])
                    current_period['avg_score'] = np.mean(current_period['score_list'])
                    merged.append(current_period)

                current_period = {
                    'date': curr_dt.strftime('%Y%m%d'),
                    'hour_start': curr_dt.hour,
                    'hour_end': curr_dt.hour + 1,
                    'datetime_start': curr_dt,
                    'datetime_end': curr_dt + timedelta(hours=1),
                    'pm25_list': [candidates[i]['pm25']],
                    'score_list': [candidates[i]['score']],
                    'count': 1
                }

        # 保存最后一个时间段
        if current_period['count'] >= 2:
            current_period['avg_pm25'] = np.mean(current_period['pm25_list'])
            current_period['avg_score'] = np.mean(current_period['score_list'])
            merged.append(current_period)

        # 按平均分数排序
        merged.sort(key=lambda x: x['avg_score'], reverse=True)

        return merged

    def _convert_to_serializable(self, obj):
        """
        递归地将对象转换为JSON可序列化的格式
        兼容新版numpy（移除了np.bool8）
        """
        if isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: self._convert_to_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._convert_to_serializable(item) for item in obj]
        elif isinstance(obj, datetime):
            return obj.strftime('%Y-%m-%d %H:%M:%S')
        elif hasattr(obj, '__dict__'):
            return self._convert_to_serializable(obj.__dict__)
        else:
            return obj

    def load_and_preprocess_data(self) -> Dict[str, Any]:
        """
        加载清洁空气时间段数据并进行预处理
        支持JSON和Excel两种雷达数据格式
        优先检测Excel格式（标定数据Excel目录）
        """
        print("\n" + "=" * 80)
        print("步骤1: 加载与预处理数据")
        print("=" * 80)

        if not self.clean_periods:
            print("错误: 没有清洁空气时间段，请先筛选")
            return None

        all_data = {}
        file_count = 0
        time_point_count = 0

        # 检测数据格式（JSON或Excel）
        json_files = glob.glob(os.path.join(self.radar_data_dir, "**/*.json"), recursive=True)
        excel_files = glob.glob(os.path.join(self.radar_data_dir, "*.xlsx"))

        # 优先检测Excel格式
        if excel_files:
            print(f"检测到Excel格式雷达数据，共 {len(excel_files)} 个文件")
            return self._load_excel_radar_data_v2(excel_files)
        elif json_files:
            print(f"检测到JSON格式雷达数据，共 {len(json_files)} 个文件")
            return self._load_json_radar_data(json_files)
        else:
            print("错误: 未找到任何雷达数据文件（JSON或Excel）")
            self._diagnose_data_issues()
            return None

    def _load_excel_radar_data_v2(self, excel_files: List[str]) -> Dict[str, Any]:
        """
        加载新版Excel格式的雷达数据
        文件命名：YYYYMMDD.xlsx，每天一个文件
        Sheet命名：YYYYMMDDHHMMSS（14位时间戳）

        Args:
            excel_files: Excel文件列表

        Returns:
            数据字典
        """
        all_data = {}
        time_point_count = 0

        # 构建日期到文件的映射
        date_to_file = {}
        for file_path in excel_files:
            file_name = os.path.basename(file_path)
            date_str = file_name.replace('.xlsx', '')  # YYYYMMDD
            date_to_file[date_str] = file_path

        print(f"建立日期映射: {len(date_to_file)} 个日期")

        # 按清洁时间段筛选数据
        for period in self.clean_periods:
            date_str = period['date']  # YYYYMMDD格式
            hour_start = period['hour_start']
            hour_end = period['hour_end']

            print(f"\n处理清洁时段: {date_str} {hour_start:02d}:00-{hour_end:02d}:00")

            # 查找对应日期的Excel文件
            if date_str not in date_to_file:
                print(f"  警告: 未找到日期 {date_str} 的雷达文件")
                continue

            file_path = date_to_file[date_str]
            print(f"  处理文件: {os.path.basename(file_path)}")

            try:
                excel_file = pd.ExcelFile(file_path)
                sheet_names = excel_file.sheet_names
                print(f"  Sheet数量: {len(sheet_names)}")

                matched_sheets = 0
                for sheet in sheet_names:
                    # Sheet命名格式：YYYYMMDD_HHMMSS（如"20250901_000635"）
                    # 下划线分隔日期和时间部分
                    should_process = True
                    if len(sheet) >= 15:  # YYYYMMDD_HHMMSS = 15位
                        try:
                            # 提取时间信息
                            # 格式：20250901_000635 -> 日期部分=20250901, 时间部分=000635
                            parts = sheet.split('_')
                            if len(parts) >= 2:
                                date_part = parts[0]  # YYYYMMDD
                                time_part = parts[1]  # HHMMSS
                                hour_part = int(time_part[:2])  # 提取小时
                            else:
                                # 兼容无下划线格式
                                date_part = sheet[:8]
                                hour_part = int(sheet[8:10])

                            # 验证日期和小时范围
                            if date_part != date_str:
                                should_process = False
                            elif hour_part < hour_start or hour_part >= hour_end:
                                should_process = False

                        except (ValueError, IndexError):
                            # 解析失败，但仍尝试处理该Sheet
                            pass

                    if not should_process:
                        continue

                    # 解析Sheet数据
                    try:
                        df = excel_file.parse(sheet, header=0)

                        if df.empty or df.shape[1] < 2:
                            continue

                        result = self._parse_radar_sheet(df, sheet)

                        if result:
                            # 生成时间键，处理带下划线的格式
                            sheet_time_key = sheet[:15] if len(sheet) >= 15 else sheet
                            all_data[sheet_time_key] = result
                            time_point_count += 1
                            matched_sheets += 1

                    except Exception as e:
                        continue

                print(f"  匹配时间点: {matched_sheets} 个")

            except Exception as e:
                print(f"  文件处理失败: {e}")
                continue

        if not all_data:
            print("\n错误: 未加载到任何有效数据！")
            self._diagnose_data_issues()
            return None

        self.raw_data_cache = all_data
        self.stats['total_files'] = len([f for f in excel_files if os.path.basename(f).replace('.xlsx', '')
                                          in [p['date'] for p in self.clean_periods]])
        self.stats['total_time_points'] = time_point_count

        print(f"\n数据加载完成:")
        print(f"  处理文件数: {self.stats['total_files']}")
        print(f"  时间点数: {time_point_count}")
        print(f"  数据时间范围: {min(all_data.keys())} 到 {max(all_data.keys())}")

        return all_data

    def _load_json_radar_data(self, json_files: List[str]) -> Dict[str, Any]:
        """
        加载JSON格式的雷达数据

        Args:
            json_files: JSON文件列表

        Returns:
            数据字典
        """
        all_data = {}
        time_point_count = 0

        # 按清洁时间段筛选文件
        for period in self.clean_periods:
            date_str = period['date']
            hour_start = period['hour_start']
            hour_end = period['hour_end']

            print(f"\n处理清洁时段: {date_str} {hour_start:02d}:00-{hour_end:02d}:00")

            # 筛选匹配日期和时间段的JSON文件
            matched_files = []
            for json_file in json_files:
                file_name = os.path.basename(json_file)
                # 文件名格式：20250801000501_84_PPI.json
                if date_str in file_name:
                    # 提取时间信息
                    try:
                        time_str = file_name[:14]  # YYYYMMDDHHMMSS
                        file_hour = int(time_str[8:10])
                        if hour_start <= file_hour < hour_end:
                            matched_files.append(json_file)
                    except (ValueError, IndexError):
                        continue

            if not matched_files:
                print(f"  警告: 未找到日期 {date_str} 时段 {hour_start}-{hour_end} 的雷达数据")
                continue

            print(f"  找到 {len(matched_files)} 个匹配文件")

            # 处理每个JSON文件
            for json_file in matched_files:
                try:
                    result = self._parse_radar_json(json_file)

                    if result:
                        sheet_time_key = result.get('sheet_time_key', os.path.basename(json_file)[:14])
                        all_data[sheet_time_key] = result
                        time_point_count += 1
                        print(f"    成功加载: {os.path.basename(json_file)} "
                              f"(时间戳: {result['timestamp'].strftime('%Y-%m-%d %H:%M:%S')})")

                except Exception as e:
                    print(f"    文件处理失败: {e}")
                    continue

        if not all_data:
            print("\n错误: 未加载到任何有效数据！")
            self._diagnose_data_issues()
            return None

        self.raw_data_cache = all_data
        self.stats['total_files'] = len(json_files)
        self.stats['total_time_points'] = time_point_count

        print(f"\n数据加载完成:")
        print(f"  时间点数: {time_point_count}")
        print(f"  数据时间范围: {min(all_data.keys())} 到 {max(all_data.keys())}")

        return all_data

    def _parse_radar_json(self, json_file: str) -> Optional[Dict]:
        """
        解析JSON格式的雷达数据

        Args:
            json_file: JSON文件路径

        Returns:
            解析后的数据字典
        """
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                json_data = json.load(f)

            # 提取时间戳（从文件名）
            file_name = os.path.basename(json_file)
            time_str = file_name[:14]  # YYYYMMDDHHMMSS
            try:
                timestamp = datetime.strptime(time_str, '%Y%m%d%H%M%S')
            except:
                timestamp = datetime.now()

            # 解析JSON数据结构
            # 根据JSON格式提取距离、角度和信号数据
            if 'data' in json_data:
                # 格式1：data字段包含信号矩阵
                data_array = np.array(json_data['data'])
            elif 'signal' in json_data:
                data_array = np.array(json_data['signal'])
            elif 'matrix' in json_data:
                data_array = np.array(json_data['matrix'])
            else:
                # 格式2：直接是数值数组
                data_array = np.array(json_data)

            # 检查数据形状
            if data_array.ndim == 1:
                # 单列数据，需要转换
                return None
            elif data_array.ndim == 2:
                raw_signals = data_array.astype(float)
            else:
                return None

            # 提取距离和角度信息
            if 'distance' in json_data and 'angle' in json_data:
                raw_distances = np.array(json_data['distance'])
                raw_angles = np.array(json_data['angle'])
            elif 'range' in json_data and 'azimuth' in json_data:
                raw_distances = np.array(json_data['range'])
                raw_angles = np.array(json_data['azimuth'])
            else:
                # 使用默认网格
                n_rows, n_cols = raw_signals.shape
                raw_distances = np.linspace(0, RADAR_RANGE, n_rows)
                raw_angles = np.linspace(ANGLE_MIN, ANGLE_MAX, n_cols)

            # 标准化到统一网格
            standardized_signals = self._standardize_to_unified_grid(
                raw_distances, raw_angles, raw_signals
            )

            return {
                'timestamp': timestamp,
                'sheet_time_key': time_str,
                'raw_distances': raw_distances,
                'raw_angles': raw_angles,
                'raw_signals': raw_signals,
                'standardized_signals': standardized_signals,
                'distances': self.unified_distances.copy(),
                'angles': self.unified_angles.copy()
            }

        except Exception as e:
            print(f"    JSON解析失败: {e}")
            return None

    def _load_excel_radar_data(self, excel_files: List[str]) -> Dict[str, Any]:
        """
        加载Excel格式的雷达数据

        Args:
            excel_files: Excel文件列表

        Returns:
            数据字典
        """
        all_data = {}
        file_count = 0
        time_point_count = 0

        print(f"找到 {len(excel_files)} 个雷达数据文件")

        for period in self.clean_periods:
            date_str = period['date']
            hour_start = period['hour_start']
            hour_end = period['hour_end']

            print(f"\n处理清洁时段: {date_str} {hour_start:02d}:00-{hour_end:02d}:00")

            # 查找匹配的雷达文件
            matched_files = []
            for file_path in excel_files:
                file_name = os.path.basename(file_path)
                if date_str in file_name or date_str[:6] in file_name:
                    matched_files.append(file_path)

            if not matched_files:
                for file_path in excel_files:
                    try:
                        excel_file = pd.ExcelFile(file_path)
                        sheet_names = excel_file.sheet_names
                        for sheet in sheet_names[:5]:
                            if date_str in sheet:
                                matched_files.append(file_path)
                                break
                    except:
                        continue

            if not matched_files:
                print(f"  警告: 未找到日期 {date_str} 的雷达数据")
                continue

            for file_path in matched_files[:1]:
                try:
                    print(f"  处理文件: {os.path.basename(file_path)}")
                    excel_file = pd.ExcelFile(file_path)
                    sheet_names = excel_file.sheet_names

                    for sheet in sheet_names:
                        if len(sheet) >= 10:
                            try:
                                sheet_time = sheet[:12] if len(sheet) >= 12 else sheet[:10]
                                date_part = sheet_time[:8]
                                hour_part = int(sheet_time[8:10])

                                if date_part != date_str:
                                    continue
                                if hour_part < hour_start or hour_part >= hour_end:
                                    continue

                            except (ValueError, IndexError):
                                pass

                        try:
                            df = excel_file.parse(sheet, header=0)

                            if df.empty or df.shape[1] < 2:
                                continue

                            result = self._parse_radar_sheet(df, sheet)

                            if result:
                                sheet_time_key = result.get('sheet_time_key', sheet[:14])
                                all_data[sheet_time_key] = result
                                time_point_count += 1
                                print(f"    成功加载: {sheet} (时间戳: {result['timestamp'].strftime('%Y-%m-%d %H:%M:%S')})")

                        except Exception as e:
                            print(f"    Sheet {sheet} 处理失败: {e}")
                            continue

                    file_count += 1

                except Exception as e:
                    print(f"  文件处理失败: {e}")
                    continue

        if not all_data:
            print("\n错误: 未加载到任何有效数据！")
            self._diagnose_data_issues()
            return None

        self.raw_data_cache = all_data
        self.stats['total_files'] = file_count
        self.stats['total_time_points'] = time_point_count

        print(f"\n数据加载完成:")
        print(f"  处理文件数: {file_count}")
        print(f"  时间点数: {time_point_count}")
        print(f"  数据时间范围: {min(all_data.keys())} 到 {max(all_data.keys())}")

        return all_data

    def _parse_radar_sheet(self, df: pd.DataFrame, sheet_name: str) -> Optional[Dict]:
        """
        解析雷达数据sheet

        Args:
            df: DataFrame
            sheet_name: sheet名称（前14个字符包含年月日时分秒信息）

        Returns:
            解析后的数据字典，或None
        """
        try:
            # 提取距离列（第一列）
            raw_distances = pd.to_numeric(df.iloc[:, 0], errors='coerce').values
            raw_distances = raw_distances[~np.isnan(raw_distances)]

            if len(raw_distances) < 10:
                return None

            # 提取角度标题
            angles_str = df.columns[1:].tolist()

            # 解析角度值
            raw_angles = []
            for i, angle_str in enumerate(angles_str):
                try:
                    if isinstance(angle_str, str):
                        clean_str = str(angle_str).replace('°', '').strip()
                        angle_val = float(clean_str)
                    else:
                        angle_val = float(angle_str)
                    raw_angles.append(angle_val)
                except:
                    # 使用默认角度
                    angle_val = ANGLE_MIN + i * ANGLE_RESOLUTION
                    raw_angles.append(angle_val)

            raw_angles = np.array(raw_angles)

            # 提取信号矩阵
            raw_signals = df.iloc[:, 1:].values.astype(float)

            # 检查维度
            if raw_signals.shape[1] != len(raw_angles):
                min_cols = min(raw_signals.shape[1], len(raw_angles))
                raw_signals = raw_signals[:, :min_cols]
                raw_angles = raw_angles[:min_cols]

            if raw_signals.shape[0] != len(raw_distances):
                min_rows = min(raw_signals.shape[0], len(raw_distances))
                raw_signals = raw_signals[:min_rows]
                raw_distances = raw_distances[:min_rows]

            # 标准化到统一网格
            standardized_signals = self._standardize_to_unified_grid(
                raw_distances, raw_angles, raw_signals
            )

            # 提取时间戳（精确到秒，使用sheet名称前14个字符）
            # 格式：YYYYMMDDHHMMSS
            sheet_time = sheet_name[:14] if len(sheet_name) >= 14 else sheet_name
            try:
                if len(sheet_time) >= 14:
                    timestamp = datetime.strptime(sheet_time[:14], '%Y%m%d%H%M%S')
                elif len(sheet_time) >= 12:
                    timestamp = datetime.strptime(sheet_time[:12], '%Y%m%d%H%M')
                else:
                    timestamp = datetime.now()
            except ValueError:
                try:
                    # 尝试其他格式
                    timestamp = datetime.strptime(sheet_time[:12], '%Y%m%d%H%M')
                except:
                    timestamp = datetime.now()

            return {
                'timestamp': timestamp,
                'sheet_time_key': sheet_time[:14] if len(sheet_time) >= 14 else sheet_time,
                'raw_distances': raw_distances,
                'raw_angles': raw_angles,
                'raw_signals': raw_signals,
                'standardized_signals': standardized_signals,
                'distances': self.unified_distances.copy(),
                'angles': self.unified_angles.copy()
            }

        except Exception as e:
            print(f"    解析失败: {e}")
            return None

    def _standardize_to_unified_grid(self, raw_distances: np.ndarray,
                                      raw_angles: np.ndarray,
                                      raw_signals: np.ndarray) -> np.ndarray:
        """
        将原始数据标准化到统一网格
        简化处理流程，确保维度始终一致
        """
        # ===== 步骤1: 基础维度检查和调整 =====
        n_rows, n_cols = raw_signals.shape

        # 确保角度数组长度与信号列数匹配
        if len(raw_angles) < n_cols:
            # 不足：用默认角度补充
            extra_angles = np.linspace(ANGLE_MIN, ANGLE_MAX, n_cols - len(raw_angles))
            raw_angles = np.concatenate([raw_angles, extra_angles])
        elif len(raw_angles) > n_cols:
            # 过多：截断
            raw_angles = raw_angles[:n_cols]

        # 确保距离数组长度与信号行数匹配
        if len(raw_distances) < n_rows:
            extra_distances = np.linspace(self.min_range, self.max_range, n_rows - len(raw_distances))
            raw_distances = np.concatenate([raw_distances, extra_distances])
        elif len(raw_distances) > n_rows:
            raw_distances = raw_distances[:n_rows]

        # ===== 步骤2: 数据清理（去除NaN行/列） =====
        # 去除全NaN的行
        valid_rows = ~np.all(np.isnan(raw_signals), axis=1)
        raw_signals = raw_signals[valid_rows, :]
        raw_distances = raw_distances[valid_rows]

        # 去除全NaN的列
        valid_cols = ~np.all(np.isnan(raw_signals), axis=0)
        raw_signals = raw_signals[:, valid_cols]
        raw_angles = raw_angles[valid_cols]

        # 更新维度
        n_rows, n_cols = raw_signals.shape

        if n_rows < 5 or n_cols < 5:
            # 数据太少，返回零矩阵
            return np.zeros((len(self.unified_distances), len(self.unified_angles)))

        # ===== 步骤3: 排序（使距离和角度单调递增） =====
        # 按距离排序
        if not np.all(np.diff(raw_distances) > 0):
            sort_idx = np.argsort(raw_distances)
            raw_distances = raw_distances[sort_idx]
            raw_signals = raw_signals[sort_idx, :]

        # 按角度排序
        if not np.all(np.diff(raw_angles) > 0):
            sort_idx = np.argsort(raw_angles)
            raw_angles = raw_angles[sort_idx]
            raw_signals = raw_signals[:, sort_idx]

        # ===== 步骤4: 角度范围调整 =====
        raw_angles = np.clip(raw_angles, ANGLE_MIN, ANGLE_MAX)

        # ===== 步骤5: 插值 =====
        try:
            # 方法A：逐列插值（更稳健）
            standardized_signals = np.zeros((len(self.unified_distances), len(self.unified_angles)))

            # 距离插值：对每个角度列进行距离维度插值
            for j, target_angle in enumerate(self.unified_angles):
                # 找到最近的源角度列
                source_col_idx = np.argmin(np.abs(raw_angles - target_angle))

                if source_col_idx < n_cols:
                    source_col = raw_signals[:, source_col_idx]

                    # 距离维度插值
                    try:
                        interp_func = interpolate.interp1d(
                            raw_distances, source_col,
                            kind='linear', bounds_error=False, fill_value=np.nan
                        )
                        standardized_signals[:, j] = interp_func(self.unified_distances)
                    except:
                        # 最近邻备选
                        for i, d in enumerate(self.unified_distances):
                            d_idx = np.argmin(np.abs(raw_distances - d))
                            if d_idx < n_rows:
                                standardized_signals[i, j] = source_col[d_idx]

        except Exception as e:
            # 插值失败，使用最近邻插值
            print(f"    插值失败: {e}, 使用最近邻插值")
            standardized_signals = np.zeros((len(self.unified_distances), len(self.unified_angles)))
            for i, d in enumerate(self.unified_distances):
                d_idx = np.argmin(np.abs(raw_distances - d))
                if d_idx < n_rows:
                    for j, a in enumerate(self.unified_angles):
                        a_idx = np.argmin(np.abs(raw_angles - a))
                        if a_idx < n_cols:
                            standardized_signals[i, j] = raw_signals[d_idx, a_idx]

        # ===== 步骤6: 处理NaN =====
        standardized_signals = np.nan_to_num(standardized_signals, nan=0.0)

        return standardized_signals

    def _diagnose_data_issues(self):
        """诊断数据加载问题"""
        print("\n" + "=" * 60)
        print("数据加载问题诊断")
        print("=" * 60)

        print(f"\n雷达数据目录: {self.radar_data_dir}")
        print(f"目录存在: {os.path.exists(self.radar_data_dir)}")

        if os.path.exists(self.radar_data_dir):
            files = glob.glob(os.path.join(self.radar_data_dir, "*.xlsx"))
            print(f"Excel文件数: {len(files)}")
            if files:
                print(f"文件示例: {os.path.basename(files[0])}")

        print(f"\n气象数据目录: {self.atmosphere_data_dir}")
        print(f"目录存在: {os.path.exists(self.atmosphere_data_dir)}")

        print(f"\n清洁时间段数: {len(self.clean_periods)}")
        for p in self.clean_periods:
            print(f"  {p['date']} {p['hour_start']:02d}:00-{p['hour_end']:02d}:00")

        print(f"\n遮挡角度数: {len(self.blocked_angles_list)}")
        print(f"遮挡区间数: {len(self.blocked_ranges)}")

    def get_region_for_radar_angle(self, radar_angle: float) -> str:
        """
        根据雷达角度判断所属区域（用于分区域重叠函数标定）
        基于 blocked_angles.json 实际检测结果更新

        Args:
            radar_angle: 雷达角度（度）

        Returns:
            'north_blocked': 北方遮挡区域
            'south_blocked': 南方遮挡区域
            'other': 其它有效区域
        """
        # 北方遮挡区（雷达角度 228°~270°）
        if 228 <= radar_angle <= 270:
            return 'north_blocked'
        # 北方遮挡区跨边界（雷达角度 -90°~-34.4°）
        if -90 <= radar_angle <= -34.4:
            return 'north_blocked'
        # 南方遮挡区（雷达角度 50°~148°，根据检测结果更新）
        # 实际检测：134.7°~148.4°（地理），对应雷达50°~64°附近也有部分遮挡
        if 50 <= radar_angle <= 148:
            return 'south_blocked'
        # 其它区域（有效信号区）
        return 'other'

    def check_station_occlusion(self) -> Dict[str, Any]:
        """
        检查站点与遮挡区域的关系
        使用地理角度区间进行匹配，正确处理跨边界情况

        Returns:
            各站点遮挡情况字典
        """
        print("\n[站点遮挡情况检查]")

        station_occlusion = {}

        # 加载遮挡区间
        occlusion_intervals = self._load_occlusion_intervals()

        if not occlusion_intervals:
            print("  未找到遮挡区间信息")
            return station_occlusion

        # 加载具体遮挡角度列表
        blocked_angles_set = set(self.blocked_angles_list)

        # 合并所有站点
        all_stations = {**STATIONS, **VALIDATION_STATIONS}

        for name, info in all_stations.items():
            radar_az = info['azimuth']
            geo_az = radar_az + YAW_ANGLE  # 转换为地理角度
            geo_az_norm = geo_az % 360     # 归一化到0-360°
            distance = info['distance']

            # 检查是否在任何遮挡区间内（使用地理角度）
            occlusion_status = 'clear'
            occl_start = None
            matched_interval = None

            for interval in occlusion_intervals:
                geo_start = interval.get('geo_start', 0)
                geo_end = interval.get('geo_end', 0)
                interval_occl_start = interval.get('occl_start', 0)
                angle_count = interval.get('angle_count', 1)

                # 判断是否为跨边界区间：仅当 geo_start > geo_end 时才是真正的跨边界
                # geo_start接近360°，geo_end接近0°，表示跨越0°边界
                is_cross_boundary = geo_start > geo_end

                # 使用地理角度匹配（正确处理跨边界）
                in_interval = False

                if is_cross_boundary:
                    # 跨边界区间：geo_start接近360，geo_end接近0
                    # 检查geo_az是否在 geo_start~360 或 0~geo_end 范围内
                    if geo_az_norm >= geo_start or geo_az_norm <= geo_end:
                        in_interval = True
                else:
                    # 正常区间：geo_start < geo_end
                    if geo_start <= geo_az_norm <= geo_end:
                        in_interval = True

                # 如果地理角度匹配且角度数量合理（非全范围误判）
                if in_interval and angle_count < ANGLE_GATES * 0.9:  # 非全范围遮挡
                    # 站点在该遮挡区间内
                    matched_interval = interval
                    occl_start = interval_occl_start

                    if distance >= interval_occl_start:
                        occlusion_status = 'blocked'
                    else:
                        # 站点距离小于遮挡起始距离，近场有效
                        occlusion_status = 'partial_valid'
                    break

            # 备选检查：如果站点角度在blocked_angles列表中（精确匹配）
            if occlusion_status == 'clear':
                # 考虑角度分辨率，允许±1个角度门的误差
                angle_resolution = ANGLE_RESOLUTION
                is_blocked_angle = any(
                    abs(radar_az - blocked_angle) <= angle_resolution * 1.5
                    for blocked_angle in blocked_angles_set
                )

                if is_blocked_angle:
                    # 找到最接近的遮挡区间
                    for interval2 in occlusion_intervals:
                        geo_start2 = interval2.get('geo_start', 0)
                        geo_end2 = interval2.get('geo_end', 0)
                        is_cross2 = geo_start2 > geo_end2

                        if is_cross2:
                            if geo_az_norm >= geo_start2 or geo_az_norm <= geo_end2:
                                matched_interval = interval2
                                occl_start = interval2.get('occl_start', 0)
                                break
                        else:
                            if geo_start2 <= geo_az_norm <= geo_end2:
                                matched_interval = interval2
                                occl_start = interval2.get('occl_start', 0)
                                break

                    if matched_interval:
                        if distance >= matched_interval.get('occl_start', 0):
                            occlusion_status = 'blocked'
                        else:
                            occlusion_status = 'partial_valid'

            station_occlusion[name] = {
                'radar_azimuth': radar_az,
                'geo_azimuth': geo_az,
                'geo_azimuth_normalized': geo_az_norm,
                'distance': distance,
                'occlusion_status': occlusion_status,
                'occl_start': occl_start if occl_start else 'N/A',
                'matched_interval_geo': matched_interval.get('geo_start', 'N/A') if matched_interval else 'N/A'
            }

            # 打印结果
            if occlusion_status == 'blocked':
                print(f"  ⚠️ {name}: 位于遮挡区域")
                print(f"       雷达角度={radar_az:.1f}°, 地理角度={geo_az_norm:.1f}°")
                print(f"       站点距离={distance:.3f}km, 遮挡起始={occl_start:.1f}km")
            elif occlusion_status == 'partial_valid':
                print(f"  ⚡ {name}: 部分有效（近场可用）")
                print(f"       雷达角度={radar_az:.1f}°, 地理角度={geo_az_norm:.1f}°")
                print(f"       站点距离={distance:.3f}km < 遮挡起始={occl_start:.1f}km")
            else:
                print(f"  ✓ {name}: 无遮挡")
                print(f"       雷达角度={radar_az:.1f}°, 地理角度={geo_az_norm:.1f}°")

        return station_occlusion

    def remove_blocked_angles(self) -> Dict[str, Any]:
        """
        剔除遮挡角度数据（考虑遮挡距离）
        改进：使用地理角度区间和blocked_angles列表进行精确匹配
        只剔除超过遮挡距离的信号，保留近场信号用于重叠函数标定
        """
        print("\n" + "=" * 80)
        print("步骤2: 剔除遮挡角度数据（按距离）")
        print("=" * 80)

        if not self.raw_data_cache:
            print("错误: 请先加载数据")
            return None

        # 如果没有预加载的遮挡角度，尝试自动分析
        if not self.blocked_angles_list:
            print("没有预定义遮挡角度，从数据中自动分析...")
            self._auto_detect_blocked_angles()

        # 加载完整的遮挡区间信息（包含距离）
        occlusion_intervals = self._load_occlusion_intervals()

        if not occlusion_intervals:
            print("警告: 未找到遮挡距离信息，使用默认遮挡距离0km（完全剔除）")
            occlusion_intervals = [
                {'geo_start': 352, 'geo_end': 356, 'radar_start': -90.0, 'radar_end': -86.0,
                 'occl_start': 0.3, 'angle_count': 6, 'type': 'near_full'},
                {'geo_start': 134, 'geo_end': 232, 'radar_start': 50.0, 'radar_end': 148.0,
                 'occl_start': 5.0, 'angle_count': 100, 'type': 'partial'},
                {'geo_start': 312, 'geo_end': 352, 'radar_start': 228.0, 'radar_end': 268.0,
                 'occl_start': 5.0, 'angle_count': 56, 'type': 'partial'},
            ]

        # 创建遮挡掩码（按角度和距离）
        blocked_mask = np.zeros((len(self.unified_distances), len(self.unified_angles)), dtype=bool)

        # 统计信息
        blocked_angle_count = 0
        blocked_dist_count = 0

        # 预计算各角度的地理角度
        angles_geo = (self.unified_angles + YAW_ANGLE) % 360

        # 构建角度到遮挡起始距离的映射（精确匹配）
        angle_to_occl_start = {}
        for blocked_angle in self.blocked_angles_list:
            # 查找该遮挡角度对应的遮挡起始距离
            blocked_geo = (blocked_angle + YAW_ANGLE) % 360
            for interval in occlusion_intervals:
                geo_start = interval.get('geo_start', 0)
                geo_end = interval.get('geo_end', 0)
                angle_count = interval.get('angle_count', 1)

                # 跨边界区间判断
                is_cross_boundary = geo_start > geo_end

                if is_cross_boundary:
                    # geo_start接近360，geo_end接近0
                    if blocked_geo >= geo_start or blocked_geo <= geo_end:
                        angle_to_occl_start[blocked_angle] = interval.get('occl_start', 0.0)
                        break
                else:
                    if geo_start <= blocked_geo <= geo_end:
                        angle_to_occl_start[blocked_angle] = interval.get('occl_start', 0.0)
                        break

        print("\n遮挡区间详情（使用地理角度）:")
        printed_intervals = 0
        for interval in occlusion_intervals:
            geo_start = interval.get('geo_start', 0)
            geo_end = interval.get('geo_end', 0)
            radar_start = interval.get('radar_start', 0)
            radar_end = interval.get('radar_end', 0)
            occl_start_km = interval.get('occl_start', 0.0)
            angle_count = interval.get('angle_count', 1)
            occl_type = interval.get('type', 'partial')

            # 判断跨边界
            is_cross_boundary = geo_start > geo_end

            if printed_intervals < 20:  # 只显示前20个区间
                if is_cross_boundary:
                    print(f"  地理角度: {geo_start:.1f}°~360°, 0°~{geo_end:.1f}° (跨边界)")
                else:
                    print(f"  地理角度: {geo_start:.1f}° ~ {geo_end:.1f}°")
                print(f"    遮挡距离起点: {occl_start_km:.2f} km, 角度门数: {angle_count}, 类型: {occl_type}")
                printed_intervals += 1

        if len(occlusion_intervals) > 20:
            print(f"  ... 共 {len(occlusion_intervals)} 个遮挡区间")

        # 创建遮挡掩码：使用blocked_angles_list精确匹配
        angle_resolution = ANGLE_RESOLUTION

        for j, radar_angle in enumerate(self.unified_angles):
            # 检查该角度是否在遮挡列表中（考虑角度分辨率）
            for blocked_angle in self.blocked_angles_list:
                if abs(radar_angle - blocked_angle) <= angle_resolution * 0.5:
                    # 该角度被遮挡
                    occl_start_km = angle_to_occl_start.get(blocked_angle, 0.3)

                    # 找到遮挡距离对应的距离门索引
                    dist_idx_start = int(occl_start_km / self.range_resolution)
                    if dist_idx_start < len(self.unified_distances):
                        # 只标记超过遮挡距离的信号为无效
                        blocked_mask[dist_idx_start:, j] = True
                        blocked_angle_count += 1
                        blocked_dist_count += len(self.unified_distances) - dist_idx_start
                    break

        print(f"\n遮挡统计:")
        print(f"  遮挡角度门数: {blocked_angle_count}")
        print(f"  遮挡距离门总数: {blocked_dist_count}")
        print(f"  遮挡网格比例: {np.sum(blocked_mask) / blocked_mask.size * 100:.1f}%")

        # 应用遮挡剔除：将超过遮挡距离的信号设为NaN
        cleaned_data = {}
        valid_angle_count = 0
        partial_angle_count = 0  # 部分有效（近场有效）的角度数

        for time_key, data in self.raw_data_cache.items():
            standardized_signals = data['standardized_signals'].copy()

            # 应用遮挡掩码
            standardized_signals[blocked_mask] = np.nan

            # 统计每个角度的有效距离门数
            for j in range(standardized_signals.shape[1]):
                valid_dists = np.sum(~np.isnan(standardized_signals[:, j]))
                if valid_dists == 0:
                    pass  # 完全无效
                elif valid_dists < len(self.unified_distances):
                    partial_angle_count += 1  # 部分有效
                else:
                    valid_angle_count += 1  # 完全有效

            cleaned_data[time_key] = {
                'timestamp': data['timestamp'],
                'distances': data['distances'].copy(),
                'angles': data['angles'].copy(),  # 保留所有角度，通过NaN标记无效
                'signals': standardized_signals.copy(),
                'original_shape': data['standardized_signals'].shape,
                'cleaned_shape': standardized_signals.shape,
                'blocked_mask': blocked_mask,
                'occlusion_intervals': occlusion_intervals
            }

        self.cleaned_data = cleaned_data

        # 存储遮挡信息
        self.calibration_params['blocked_angles'] = {
            'occlusion_intervals': occlusion_intervals,
            'blocked_mask_sum': int(np.sum(blocked_mask)),
            'removal_statistics': {
                'total_angles': len(self.unified_angles),
                'total_distances': len(self.unified_distances),
                'blocked_grid_count': int(np.sum(blocked_mask)),
                'blocked_ratio': float(np.sum(blocked_mask) / blocked_mask.size),
                'valid_angle_count': valid_angle_count,
                'partial_angle_count': partial_angle_count
            },
            'application_note': {
                'method': '按距离剔除：保留遮挡角度的近场信号（0~遮挡距离）',
                'purpose': '近场信号可用于几何重叠函数标定'
            }
        }

        self.stats['blocked_angles_count'] = int(np.sum(blocked_mask))

        print(f"\n遮挡角度剔除完成:")
        print(f"  完全有效角度: {valid_angle_count}")
        print(f"  部分有效角度（近场保留）: {partial_angle_count}")
        print(f"  处理时间点数: {len(cleaned_data)}")

        return cleaned_data

    def _load_occlusion_intervals(self) -> List[Dict]:
        """
        加载遮挡区间信息（包含距离范围）
        包含地理角度区间，用于正确判断站点遮挡

        Returns:
            遮挡区间列表，每个包含radar_start, radar_end, geo_start, geo_end,
            occl_start, occl_end, angle_count, type
        """
        if not os.path.exists(BLOCKED_ANGLES_FILE):
            return []

        try:
            with open(BLOCKED_ANGLES_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)

            intervals = data.get('occlusion_intervals_geo', [])

            # 转换为完整区间信息
            result = []
            for interval in intervals:
                result.append({
                    'radar_start': interval.get('radar_start', 0),
                    'radar_end': interval.get('radar_end', 0),
                    'geo_start': interval.get('geo_start', 0),
                    'geo_end': interval.get('geo_end', 0),
                    'occl_start': interval.get('occl_start', 0.0),  # km
                    'occl_end': interval.get('occl_end', 7.5),      # km
                    'occl_start_range': interval.get('occl_start_range', [0, 0]),
                    'angle_count': interval.get('angle_count', 1),
                    'type': interval.get('type', 'partial')
                })

            return result

        except Exception as e:
            print(f"加载遮挡区间失败: {e}")
            return []

    def _auto_detect_blocked_angles(self):
        """从数据中自动检测遮挡角度"""
        if not self.raw_data_cache:
            return

        print("自动检测遮挡角度...")

        # 统计每个角度的信号特征
        angle_stats = defaultdict(lambda: {'signals': [], 'nan_count': 0, 'total_count': 0})

        for time_key, data in self.raw_data_cache.items():
            signals = data['standardized_signals']

            for j, angle in enumerate(self.unified_angles):
                if j < signals.shape[1]:
                    col_signals = signals[:, j]
                    valid_signals = col_signals[~np.isnan(col_signals) & (col_signals > 0)]

                    angle_stats[angle]['signals'].extend(valid_signals.tolist())
                    angle_stats[angle]['total_count'] += len(col_signals)
                    angle_stats[angle]['nan_count'] += np.sum(np.isnan(col_signals) | (col_signals == 0))

        # 分析遮挡
        all_mean_signals = []
        for angle, stats in angle_stats.items():
            if stats['signals']:
                mean_signal = np.mean(stats['signals'])
            else:
                mean_signal = 0
            all_mean_signals.append(mean_signal)

        # 计算阈值
        signal_threshold = np.percentile(all_mean_signals, 15)  # 低信号阈值
        nan_threshold = 0.5  # NaN比例阈值

        blocked_detected = []
        for angle, stats in angle_stats.items():
            mean_signal = np.mean(stats['signals']) if stats['signals'] else 0
            nan_ratio = stats['nan_count'] / stats['total_count'] if stats['total_count'] > 0 else 1

            if mean_signal < signal_threshold or nan_ratio > nan_threshold:
                blocked_detected.append(angle)

        # 合成遮挡区间
        blocked_detected.sort()
        ranges = []
        if blocked_detected:
            start = blocked_detected[0]
            end = blocked_detected[0]
            for angle in blocked_detected[1:]:
                if angle - end <= ANGLE_RESOLUTION * 2:
                    end = angle
                else:
                    ranges.append((start, end))
                    start = angle
                    end = angle
            ranges.append((start, end))

        self.blocked_angles_list = blocked_detected
        self.blocked_ranges = ranges

        print(f"  自动检测遮挡角度: {len(blocked_detected)} 个")
        print(f"  遮挡区间: {len(ranges)} 个")

    def calibrate_background_noise(self, far_range_start: float = 5.0) -> Dict[str, Any]:
        """
        背景噪声标定
        使用远距离数据估计背景噪声
        """
        print("\n" + "=" * 80)
        print("步骤3: 背景噪声标定")
        print("=" * 80)

        if not self.cleaned_data:
            print("错误: 请先进行遮挡角度剔除")
            return None

        # 收集远距离信号
        all_far_signals = []

        for time_key, data in self.cleaned_data.items():
            signals = data['signals']
            distances = data['distances']

            # 远距离掩码
            far_mask = distances >= far_range_start
            if np.sum(far_mask) < 10:
                continue

            far_signals = signals[far_mask, :].flatten()
            far_signals = far_signals[~np.isnan(far_signals) & (far_signals > 0)]

            if len(far_signals) > 0:
                all_far_signals.extend(far_signals.tolist())

        if not all_far_signals:
            print(f"警告: 远距离数据不足，使用最后30个距离门")
            for time_key, data in self.cleaned_data.items():
                signals = data['signals']
                far_signals = signals[-30:, :].flatten()
                far_signals = far_signals[~np.isnan(far_signals) & (far_signals > 0)]
                all_far_signals.extend(far_signals.tolist())

        all_far_signals = np.array(all_far_signals)

        if len(all_far_signals) < 100:
            print("错误: 背景噪声样本不足")
            return None

        # 计算统计量
        noise_stats = {
            'mean': float(np.mean(all_far_signals)),
            'median': float(np.median(all_far_signals)),
            'std': float(np.std(all_far_signals)),
            'mad': float(median_abs_deviation(all_far_signals)),
            'percentiles': {
                '5': float(np.percentile(all_far_signals, 5)),
                '25': float(np.percentile(all_far_signals, 25)),
                '50': float(np.percentile(all_far_signals, 50)),
                '75': float(np.percentile(all_far_signals, 75)),
                '95': float(np.percentile(all_far_signals, 95))
            },
            'recommendation': {
                'value': float(np.median(all_far_signals)),
                'method': 'median',
                'subtraction_method': 'direct_subtraction'
            },
            'sample_count': len(all_far_signals),
            'analysis_range_km': far_range_start
        }

        self.calibration_params['background_noise'] = noise_stats

        print(f"\n背景噪声标定结果:")
        print(f"  样本数: {len(all_far_signals)}")
        print(f"  分析距离: >{far_range_start} km")
        print(f"  平均值: {noise_stats['mean']:.4f}")
        print(f"  中位数(推荐): {noise_stats['median']:.4f}")
        print(f"  标准差: {noise_stats['std']:.4f}")
        print(f"  5-95分位数: [{noise_stats['percentiles']['5']:.4f}, {noise_stats['percentiles']['95']:.4f}]")

        # 可视化
        self._visualize_background_noise(all_far_signals, noise_stats)

        return noise_stats

    def estimate_afterpulse_parameters(self, analysis_distance: float = 1.0) -> Dict[str, Any]:
        """
        估计后脉冲参数
        使用时间序列数据进行标定（改进方法）
        """
        print("\n" + "=" * 80)
        print("步骤4: 后脉冲参数估计")
        print("=" * 80)
        print("注意：后脉冲校正使用时间序列分析方法")

        if not self.cleaned_data:
            print("错误: 请先进行遮挡角度剔除")
            return None

        # 按时间排序数据
        sorted_times = sorted(self.cleaned_data.keys())
        if len(sorted_times) < 10:
            print(f"警告: 时间点数不足({len(sorted_times)})，后脉冲估计可能不准确")

        # 1550nm波长更适合在中距离分析
        if self.hardware_params['wavelength_nm'] == 1550.0:
            analysis_distance = 2.0
            print(f"1550nm波长，调整分析距离到: {analysis_distance} km")

        # 选择分析距离
        distances = self.cleaned_data[sorted_times[0]]['distances']
        dist_idx = np.argmin(np.abs(distances - analysis_distance))
        actual_dist = distances[dist_idx]

        print(f"分析距离: {actual_dist:.2f} km")
        print(f"时间点数: {len(sorted_times)}")

        # 收集时间序列信号
        time_series = []
        timestamps = []

        for time_key in sorted_times:
            data = self.cleaned_data[time_key]
            signals = data['signals']

            # 计算该距离所有角度的平均信号
            dist_signals = signals[dist_idx, :]
            valid_signals = dist_signals[~np.isnan(dist_signals)]

            if len(valid_signals) > 0:
                avg_signal = np.mean(valid_signals)
                time_series.append(avg_signal)
                timestamps.append(data['timestamp'])

        time_series = np.array(time_series)

        if len(time_series) < 5:
            print("错误: 时间序列数据不足")
            return None

        print(f"有效时间序列长度: {len(time_series)}")

        # 方法1: 自相关分析
        autocorr_result = None
        autocorr_lags = min(10, len(time_series) - 1)
        if autocorr_lags > 1:
            autocorr_values = []
            for lag in range(1, autocorr_lags + 1):
                if len(time_series) > lag:
                    corr = np.corrcoef(time_series[:-lag], time_series[lag:])[0, 1]
                    autocorr_values.append(corr)

            autocorr_values = np.array(autocorr_values)

            # 拟合指数衰减模型
            try:
                lags = np.arange(1, len(autocorr_values) + 1)
                valid_mask = ~np.isnan(autocorr_values)

                if np.sum(valid_mask) >= 3:
                    def exp_decay(lag, rho, tau):
                        return rho * np.exp(-lag / tau)

                    rep_rate = self.hardware_params['repetition_rate_max_hz']
                    initial_tau = 1.0 / rep_rate
                    p0 = [max(np.nanmax(autocorr_values[valid_mask]), 0.1), initial_tau]
                    bounds = ([0, 0.001], [1, 0.1])

                    popt, pcov = optimize.curve_fit(
                        exp_decay, lags[valid_mask], autocorr_values[valid_mask],
                        p0=p0, bounds=bounds, maxfev=5000
                    )

                    rho_est, tau_est = popt
                    perr = np.sqrt(np.diag(pcov))

                    # 后脉冲概率估计
                    afterpulse_prob_ac = rho_est * np.exp(-1 / tau_est) if tau_est > 0 else 0

                    autocorr_result = {
                        'method': 'autocorrelation_exponential_fit',
                        'rho_estimate': float(rho_est),
                        'tau_estimate': float(tau_est),
                        'afterpulse_probability': float(afterpulse_prob_ac),
                        'autocorrelation_values': autocorr_values.tolist(),
                        'fitted_values': exp_decay(lags, rho_est, tau_est).tolist()
                    }
            except Exception as e:
                print(f"自相关拟合失败: {e}")

        # 方法2: 脉冲响应分析
        pulse_response_result = None
        try:
            peaks, properties = signal.find_peaks(time_series,
                                                  height=np.percentile(time_series, 75),
                                                  distance=5)

            if len(peaks) >= 3:
                decay_rates = []
                for peak in peaks:
                    if peak < len(time_series) - 3:
                        post_peak = time_series[peak:peak + 4]
                        if len(post_peak) >= 4:
                            try:
                                x = np.arange(len(post_peak))
                                popt, _ = optimize.curve_fit(
                                    lambda x, a, b: a * np.exp(-b * x),
                                    x, post_peak,
                                    p0=[post_peak[0], 0.5]
                                )
                                decay_rates.append(popt[1])
                            except:
                                pass

                if decay_rates:
                    avg_decay_rate = np.mean(decay_rates)
                    pulse_prob = min(0.1, avg_decay_rate * 0.05)

                    pulse_response_result = {
                        'method': 'pulse_response_analysis',
                        'peak_count': len(peaks),
                        'avg_decay_rate': float(avg_decay_rate),
                        'afterpulse_probability': float(pulse_prob)
                    }
        except Exception as e:
            print(f"脉冲响应分析失败: {e}")

        # 方法3: 统计方差分析
        statistical_result = None
        signal_var = np.var(time_series)
        diff_var = np.var(np.diff(time_series))

        if signal_var > 0:
            correlation_ratio = 1 - diff_var / (2 * signal_var)
            correlation_ratio = max(0, min(1, correlation_ratio))
            stat_prob = correlation_ratio * 0.01

            statistical_result = {
                'method': 'statistical_variance_analysis',
                'signal_variance': float(signal_var),
                'diff_variance': float(diff_var),
                'correlation_ratio': float(correlation_ratio),
                'afterpulse_probability': float(stat_prob)
            }

        # 综合估计
        probabilities = []
        methods_used = []

        if autocorr_result and autocorr_result['afterpulse_probability'] > 0:
            probabilities.append(autocorr_result['afterpulse_probability'])
            methods_used.append('autocorrelation')

        if pulse_response_result and pulse_response_result['afterpulse_probability'] > 0:
            probabilities.append(pulse_response_result['afterpulse_probability'])
            methods_used.append('pulse_response')

        if statistical_result:
            probabilities.append(statistical_result['afterpulse_probability'])
            methods_used.append('statistical')

        if probabilities:
            final_probability = np.mean(probabilities)
            # 限制在合理范围 [0.0001, 0.1]，实际经验表明可能达到0.05甚至更高
            final_probability = max(0.0001, min(0.1, final_probability))
            primary_method = methods_used[0] if methods_used else 'default'
        else:
            # 使用硬件参数作为默认值，放宽范围以适应不同条件
            rep_rate = self.hardware_params['repetition_rate_max_hz']
            final_probability = max(0.001, min(0.05, 1.0 / rep_rate * 100))  # 根据实际经验调整
            primary_method = 'hardware_based_default'

        # 构建后脉冲参数
        afterpulse_params = {
            'analysis_distance_km': float(actual_dist),
            'time_series_length': len(time_series),
            'final_afterpulse_probability': float(final_probability),
            'primary_estimation_method': primary_method,
            'methods_used': methods_used,
            'time_series_statistics': {
                'mean': float(np.mean(time_series)),
                'std': float(np.std(time_series)),
                'min': float(np.min(time_series)),
                'max': float(np.max(time_series))
            },
            'estimation_details': {
                'autocorrelation': autocorr_result,
                'pulse_response': pulse_response_result,
                'statistical': statistical_result
            },
            'correction_model': {
                'type': 'exponential_decay',
                'formula': 'S_corrected(t) = S_raw(t) - β * S_raw(t-1)',
                'beta_parameter': float(final_probability)
            },
            'hardware_considerations': {
                'repetition_rate_hz': self.hardware_params['repetition_rate_max_hz'],
                'wavelength_nm': self.hardware_params['wavelength_nm'],
                'typical_afterpulse_range': '0.001-0.05 for 1550nm systems (实测可达0.05)'
            }
        }

        self.calibration_params['afterpulse'] = afterpulse_params

        print(f"\n后脉冲参数估计结果:")
        print(f"  分析距离: {actual_dist:.2f} km")
        print(f"  时间序列长度: {len(time_series)}")
        print(f"  后脉冲概率估计: {final_probability:.6f}")
        print(f"  主要估计方法: {primary_method}")
        print(f"  使用的方法: {', '.join(methods_used) if methods_used else '默认'}")
        print(f"  硬件重复频率: {self.hardware_params['repetition_rate_max_hz']} Hz")
        print(f"  经验范围: 0.001-0.05 (实测可达0.05)")

        # 可视化
        self._visualize_afterpulse_analysis(time_series, afterpulse_params)

        return afterpulse_params

    def calibrate_overlap_function(self, near_field_max: float = 2.0) -> Dict[str, Any]:
        """
        分区域标定几何重叠函数

        改进：按三个区域分别标定
        - 北方遮挡区域（雷达228°~270°, -90°~-34.4°）
        - 南方遮挡区域（雷达50°~148°）
        - 其它有效区域

        Args:
            near_field_max: 近场分析范围上限（km）

        Returns:
            分区域重叠函数参数字典
        """
        print("\n" + "=" * 80)
        print("步骤5: 几何重叠函数标定（分区域）")
        print("=" * 80)

        if not self.cleaned_data:
            print("错误: 请先进行遮挡角度剔除")
            return None

        # 区域定义（基于 blocked_angles.json 实际检测结果）
        regions_def = {
            'north_blocked': {
                'name': '北方遮挡区域',
                'geo_range': '352.6°~355.4°, 356.2°~49.5°',
                'radar_range': '228°~270°, -90°~-34.4°',
                'radar_ranges': [(228, 270), (-90, -34.4)],
                'occl_type': '距离相关遮挡（部分近场有效）',
                'occl_start_range': '0.3km~6.8km（随角度变化）'
            },
            'south_blocked': {
                'name': '南方遮挡区域',
                'geo_range': '134.7°~232.1°',
                'radar_range': '50°~148°',
                'radar_ranges': [(50, 148)],
                'occl_type': '距离相关遮挡（大部分远场遮挡）',
                'occl_start_range': '5.1km~7.1km（随角度变化）'
            },
            'other': {
                'name': '其它有效区域',
                'geo_range': '49.5°~134.7°, 232.1°~352.6°',
                'radar_range': '-34.4°~50°, 148°~228°',
                'radar_ranges': [(-34.4, 50), (148, 228)],
                'occl_type': '非遮挡区域',
                'occl_start_range': '无遮挡'
            }
        }

        print("区域划分（基于实际检测结果）:")
        for region_key, region_info in regions_def.items():
            print(f"  {region_info['name']}:")
            print(f"    地理角度: {region_info['geo_range']}")
            print(f"    遮挡类型: {region_info['occl_type']}")
            print(f"    遮挡起始: {region_info['occl_start_range']}")

        # 分区域收集近场数据
        regions_data = {
            'north_blocked': {'distances': [], 'signals': []},
            'south_blocked': {'distances': [], 'signals': []},
            'other': {'distances': [], 'signals': []}
        }

        for time_key, data in self.cleaned_data.items():
            signals = data['signals']
            distances = data['distances']
            angles = data['angles']

            # 近场掩码
            near_mask = (distances > 0.1) & (distances <= near_field_max)

            for j, radar_angle in enumerate(angles):
                # 判断所属区域
                region = self.get_region_for_radar_angle(radar_angle)

                for i, dist in enumerate(distances):
                    if near_mask[i]:
                        sig = signals[i, j]
                        # 只收集有效信号（未被遮挡剔除）
                        if not np.isnan(sig) and sig > 0:
                            regions_data[region]['distances'].append(dist)
                            regions_data[region]['signals'].append(sig)

        # 统计各区域数据量
        print("\n各区域近场数据量:")
        for region_key, region_data in regions_data.items():
            print(f"  {regions_def[region_key]['name']}: {len(region_data['distances'])} 个数据点")

        # 对每个区域进行重叠函数拟合
        overlap_params = {}
        default_r0 = 603.9  # 默认参数（米）

        for region_key, region_data in regions_data.items():
            region_info = regions_def[region_key]
            print(f"\n标定区域: {region_info['name']}")

            if len(region_data['distances']) >= 10:
                # 按距离分组计算平均信号
                distance_groups = defaultdict(list)
                for dist, sig in zip(region_data['distances'], region_data['signals']):
                    distance_groups[dist].append(sig)

                avg_distances = []
                avg_signals = []
                for dist in sorted(distance_groups.keys()):
                    sigs = distance_groups[dist]
                    if len(sigs) >= 2:
                        avg_distances.append(dist)
                        avg_signals.append(np.mean(sigs))

                if len(avg_distances) >= 5:
                    avg_distances = np.array(avg_distances)
                    avg_signals = np.array(avg_signals)
                    distances_m = avg_distances * 1000

                    # 计算r²归一化信号
                    r2_normalized = avg_signals * distances_m ** 2
                    max_r2 = np.max(r2_normalized)
                    if max_r2 > 0:
                        overlap_measured = r2_normalized / max_r2
                    else:
                        overlap_measured = np.ones_like(r2_normalized)

                    # 拟合重叠函数
                    fit_result = self._fit_overlap_function(distances_m, overlap_measured)
                    overlap_params[region_key] = {
                        'name': region_info['name'],
                        'geo_range': region_info['geo_range'],
                        'radar_range': region_info['radar_range'],
                        'occl_type': region_info['occl_type'],
                        'occl_start_range': region_info['occl_start_range'],
                        'r0': fit_result['r0'],
                        'a': 2.0,
                        'mse': fit_result['mse'],
                        'r_squared': fit_result['r_squared'],
                        'data_points': len(avg_distances),
                        'measured_data': {
                            'distances_m': distances_m.tolist(),
                            'overlap_measured': overlap_measured.tolist()
                        },
                        'key_overlap_values': self._compute_key_overlap_values(fit_result['r0'])
                    }

                    print(f"    参数 r0: {fit_result['r0']:.1f} m")
                    print(f"    拟合R²: {fit_result['r_squared']:.4f}")
                    print(f"    数据点数: {len(avg_distances)}")
                else:
                    # 数据点不足
                    overlap_params[region_key] = {
                        'name': region_info['name'],
                        'geo_range': region_info['geo_range'],
                        'radar_range': region_info['radar_range'],
                        'r0': default_r0,
                        'a': 2.0,
                        'note': '数据点不足，使用默认值',
                        'data_points': len(avg_distances)
                    }
                    print(f"    数据点不足({len(avg_distances)}个)，使用默认r0={default_r0}m")
            else:
                # 数据量严重不足
                overlap_params[region_key] = {
                    'name': region_info['name'],
                    'geo_range': region_info['geo_range'],
                    'radar_range': region_info['radar_range'],
                    'r0': default_r0,
                    'a': 2.0,
                    'note': '数据量严重不足，使用默认值',
                    'data_points': len(region_data['distances'])
                }
                print(f"    数据量严重不足({len(region_data['distances'])}个)，使用默认r0={default_r0}m")

        # 确定推荐参数（优先使用'other'区域）
        if 'other' in overlap_params:
            recommended = overlap_params['other']
            recommended_region = 'other'
            recommended_r0 = recommended.get('r0', default_r0)
        else:
            recommended_region = 'default'
            recommended_r0 = default_r0

        # 构建完整参数结构
        overlap_params['recommended_region'] = recommended_region
        overlap_params['recommended_r0'] = float(recommended_r0)
        overlap_params['application_note'] = {
            'correction_method': 'division',
            'formula': 'S_corrected(r) = S_raw(r) / O(r)',
            'valid_range_m': [50, 3000],
            'recommendation': '实际校正建议使用other区域参数（非遮挡区域标定更准确）',
            'model': 'O(r) = 1 - exp(-(r/r0)^2)'
        }

        self.calibration_params['overlap_function'] = overlap_params

        # 打印汇总结果
        print("\n" + "-" * 60)
        print("几何重叠函数标定汇总:")
        print("-" * 60)
        for region_key in ['north_blocked', 'south_blocked', 'other']:
            if region_key in overlap_params:
                params = overlap_params[region_key]
                r0 = params.get('r0', default_r0)
                note = params.get('note', '')
                print(f"  {params['name']}: r0={r0:.1f}m {note}")

        print(f"\n  推荐参数: r0={recommended_r0:.1f}m (来自{recommended_region}区域)")
        print(f"  推荐理由: 非遮挡区域信号质量更高，标定结果更准确")

        # 可视化
        self._visualize_overlap_function_by_region(overlap_params, regions_def)

        return overlap_params

    def _fit_overlap_function(self, distances_m: np.ndarray, overlap_measured: np.ndarray) -> Dict:
        """
        拟合单个区域的重叠函数

        Args:
            distances_m: 距离数组（米）
            overlap_measured: 测量的重叠函数值

        Returns:
            拟合结果字典
        """
        def overlap_model(r, r0, a=2.0):
            """O(r) = 1 - exp(-(r/r0)^a)"""
            return 1 - np.exp(-(r / r0) ** a)

        # 初始参数估计
        if np.any(overlap_measured >= 0.5):
            idx_05 = np.where(overlap_measured >= 0.5)[0][0]
            r0_initial = distances_m[idx_05] / np.sqrt(np.log(2))
        else:
            r0_initial = 200

        try:
            popt, _ = optimize.curve_fit(
                lambda r, r0: overlap_model(r, r0, a=2.0),
                distances_m, overlap_measured,
                p0=[r0_initial],
                bounds=([50], [1000]),
                maxfev=5000
            )

            r0_fit = popt[0]
            overlap_fitted = overlap_model(distances_m, r0_fit, a=2.0)
            mse = np.mean((overlap_fitted - overlap_measured) ** 2)
            r_squared = 1 - mse / np.var(overlap_measured) if np.var(overlap_measured) > 0 else 0

            return {
                'r0': float(r0_fit),
                'mse': float(mse),
                'r_squared': float(r_squared)
            }

        except Exception as e:
            return {
                'r0': 603.9,
                'mse': 0.1,
                'r_squared': 0.0,
                'error': str(e)
            }

    def _compute_key_overlap_values(self, r0: float) -> Dict:
        """
        计算关键距离的重叠率

        Args:
            r0: 重叠函数参数

        Returns:
            关键距离重叠率字典
        """
        def overlap_model(r, r0, a=2.0):
            return 1 - np.exp(-(r / r0) ** a)

        key_distances = [100, 200, 500, 1000, 2000]
        return {
            'distances_m': key_distances,
            'overlap_values': [float(overlap_model(d, r0)) for d in key_distances]
        }

    def _visualize_overlap_function_by_region(self, overlap_params: Dict, regions_def: Dict):
        """可视化分区域重叠函数标定结果"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # 1. 各区域重叠函数对比图
        ax1 = axes[0]

        colors = {'north_blocked': 'red', 'south_blocked': 'blue', 'other': 'green'}
        markers = {'north_blocked': 'o', 'south_blocked': 's', 'other': '^'}

        def overlap_model(r, r0, a=2.0):
            return 1 - np.exp(-(r / r0) ** a)

        # 绘制拟合曲线
        r_plot = np.linspace(50, 2000, 100)

        for region_key in ['north_blocked', 'south_blocked', 'other']:
            if region_key in overlap_params:
                params = overlap_params[region_key]
                r0 = params.get('r0', 603.9)
                color = colors.get(region_key, 'gray')

                # 绘制拟合曲线
                ax1.plot(r_plot, overlap_model(r_plot, r0), color=color, linewidth=2,
                         label=f"{params['name']} (r0={r0:.1f}m)")

                # 绘制测量数据点
                if 'measured_data' in params:
                    dists = params['measured_data']['distances_m']
                    overlaps = params['measured_data']['overlap_measured']
                    ax1.scatter(dists, overlaps, color=color, marker=markers.get(region_key, 'o'),
                                alpha=0.6, s=30)

        ax1.set_xlabel('距离 (m)', fontsize=12)
        ax1.set_ylabel('重叠函数 O(r)', fontsize=12)
        ax1.set_title('各区域几何重叠函数对比', fontsize=14)
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='lower right')
        ax1.set_xlim(0, 2000)
        ax1.set_ylim(0, 1)

        # 2. 各区域关键距离重叠率柱状图
        ax2 = axes[1]

        key_distances = [100, 200, 500, 1000, 2000]
        x = np.arange(len(key_distances))
        width = 0.25

        for i, region_key in enumerate(['north_blocked', 'south_blocked', 'other']):
            if region_key in overlap_params:
                params = overlap_params[region_key]
                key_vals = params.get('key_overlap_values', self._compute_key_overlap_values(params.get('r0', 603.9)))
                overlaps = key_vals['overlap_values']

                bars = ax2.bar(x + i * width, overlaps, width,
                               color=colors.get(region_key, 'gray'),
                               alpha=0.7,
                               label=params['name'])

                # 添加数值标签
                for bar, val in zip(bars, overlaps):
                    ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                             f'{val:.2f}', ha='center', va='bottom', fontsize=8)

        ax2.set_xlabel('距离 (m)', fontsize=12)
        ax2.set_ylabel('重叠率', fontsize=12)
        ax2.set_title('各区域关键距离重叠率', fontsize=14)
        ax2.set_xticks(x + width)
        ax2.set_xticklabels(key_distances)
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.legend(loc='upper left')
        ax2.set_ylim(0, 1.2)

        # 添加推荐参数信息
        recommended_r0 = overlap_params.get('recommended_r0', 603.9)
        recommended_region = overlap_params.get('recommended_region', 'other')
        info_text = f"""推荐参数:
r0 = {recommended_r0:.1f} m
来源区域: {recommended_region}
模型: O(r) = 1 - exp(-(r/r0)²)

校正方法: S_corrected = S_raw / O(r)"""
        ax2.text(0.02, 0.98, info_text, transform=ax2.transAxes,
                 verticalalignment='top', fontsize=9,
                 bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.8))

        plt.suptitle('几何重叠函数分区域标定报告', fontsize=16, fontweight='bold')
        plt.tight_layout()

        output_path = os.path.join(self.output_dir, 'overlap_function_calibration_by_region.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"分区域重叠函数标定图已保存到: {output_path}")

    def calibrate_radar_constant(self, cal_range: Tuple[float, float] = (1.0, 4.0)) -> Dict[str, Any]:
        """
        雷达系统常数标定
        基于清洁空气分子散射，使用推荐的重叠函数参数
        """
        print("\n" + "=" * 80)
        print("步骤6: 雷达系统常数标定")
        print("=" * 80)

        if not self.cleaned_data:
            print("错误: 请先进行遮挡角度剔除")
            return None

        cal_start, cal_end = cal_range
        print(f"标定距离范围: {cal_start} - {cal_end} km")

        # 获取推荐的重叠函数参数
        overlap_r0 = 603.9  # 默认值
        if 'overlap_function' in self.calibration_params:
            overlap_params = self.calibration_params['overlap_function']
            overlap_r0 = overlap_params.get('recommended_r0', overlap_r0)
            print(f"使用推荐重叠函数参数: r0={overlap_r0:.1f}m")

        # 收集标定区域数据（只使用非遮挡区域）
        cal_data = []

        for time_key, data in self.cleaned_data.items():
            signals = data['signals']
            distances = data['distances']
            angles = data['angles']

            cal_mask = (distances >= cal_start) & (distances <= cal_end)
            if np.sum(cal_mask) < 5:
                continue

            # 减去背景噪声
            if 'background_noise' in self.calibration_params:
                bg = self.calibration_params['background_noise']['recommendation']['value']
                signals_corrected = np.maximum(signals - bg, 0)
            else:
                signals_corrected = signals

            # 重叠校正（使用推荐参数）
            distances_m = distances * 1000
            overlap = 1 - np.exp(-(distances_m / overlap_r0) ** 2)
            overlap = np.maximum(overlap, 0.1)
            signals_corrected = signals_corrected / overlap[:, np.newaxis]

            # 只使用非遮挡区域的角度
            for j, radar_angle in enumerate(angles):
                region = self.get_region_for_radar_angle(radar_angle)
                if region != 'other':
                    continue  # 跳过遮挡区域

                for i, dist in enumerate(distances):
                    if cal_mask[i]:
                        sig = signals_corrected[i, j]
                        if not np.isnan(sig) and sig > 0:
                            cal_data.append({
                                'distance_km': dist,
                                'signal': sig
                            })

        if len(cal_data) < 10:
            print("警告: 非遮挡区域标定数据不足，尝试使用所有有效区域")
            for time_key, data in self.cleaned_data.items():
                signals = data['signals']
                distances = data['distances']

                cal_mask = (distances >= cal_start) & (distances <= cal_end)
                if np.sum(cal_mask) < 5:
                    continue

                if 'background_noise' in self.calibration_params:
                    bg = self.calibration_params['background_noise']['recommendation']['value']
                    signals_corrected = np.maximum(signals - bg, 0)
                else:
                    signals_corrected = signals

                distances_m = distances * 1000
                overlap = 1 - np.exp(-(distances_m / overlap_r0) ** 2)
                overlap = np.maximum(overlap, 0.1)
                signals_corrected = signals_corrected / overlap[:, np.newaxis]

                for i, dist in enumerate(distances):
                    if cal_mask[i]:
                        angle_signals = signals_corrected[i, :]
                        valid_signals = angle_signals[~np.isnan(angle_signals) & (angle_signals > 0)]
                        if len(valid_signals) > 0:
                            cal_data.append({
                                'distance_km': dist,
                                'signal': np.mean(valid_signals)
                            })

        if len(cal_data) < 10:
            print("错误: 标定数据不足")
            return None

        # 按距离分组
        dist_groups = defaultdict(list)
        for item in cal_data:
            dist_groups[item['distance_km']].append(item['signal'])

        avg_distances = []
        avg_signals = []
        for dist in sorted(dist_groups.keys()):
            if len(dist_groups[dist]) >= 2:
                avg_distances.append(dist)
                avg_signals.append(np.mean(dist_groups[dist]))

        avg_distances = np.array(avg_distances)
        avg_signals = np.array(avg_signals)
        distances_m = avg_distances * 1000

        # 计算分子后向散射系数（使用config中的参数）
        molecular_extinction = MOLECULAR_EXTINCTION_1550NM  # m⁻¹
        molecular_lidar_ratio = MOLECULAR_LIDAR_RATIO  # sr
        molecular_backscatter = molecular_extinction / molecular_lidar_ratio  # m⁻¹·sr⁻¹

        # 简化透射率计算（清洁空气）
        transmission_squared = np.exp(-2 * molecular_extinction * distances_m)

        # 计算系统常数
        radar_constants = []

        for i in range(len(avg_distances)):
            P = avg_signals[i]
            r = distances_m[i]
            β_m = molecular_backscatter
            T2 = transmission_squared[i]

            if β_m > 0 and T2 > 0 and P > 0:
                C = P * r ** 2 / (β_m * T2)
                radar_constants.append(C)

        if not radar_constants:
            print("错误: 无法计算系统常数")
            return None

        radar_constants = np.array(radar_constants)
        C_median = np.median(radar_constants)
        C_mean = np.mean(radar_constants)
        C_std = np.std(radar_constants)

        # 理论值计算
        hw = self.hardware_params
        deriv = self.derived_params

        E0 = deriv['pulse_energy_j']
        A = deriv['telescope_area_m2']
        η = hw['detector_quantum_efficiency'] * hw['optical_efficiency']
        λ = deriv['wavelength_m']

        C_theoretical = (E0 * A * η * λ) / (2 * self.h)

        radar_constant_params = {
            'calibration_method': 'clean_air_molecular_scattering',
            'calibration_region': 'other（非遮挡区域）',
            'overlap_function_used': {
                'r0': float(overlap_r0),
                'source': 'recommended'
            },
            'calibration_range_km': {
                'start': cal_start,
                'end': cal_end
            },
            'radar_constant': {
                'median': float(C_median),
                'mean': float(C_mean),
                'std': float(C_std),
                'theoretical': float(C_theoretical),
                'recommended': float(C_median),
                'relative_std': float(C_std / C_mean) if C_mean > 0 else 0
            },
            'molecular_parameters': {
                'extinction_1550nm_m': float(molecular_extinction),
                'lidar_ratio': float(molecular_lidar_ratio),
                'backscatter_m': float(molecular_backscatter)
            },
            'sample_count': len(radar_constants)
        }

        self.calibration_params['radar_constant'] = radar_constant_params

        print(f"\n雷达系统常数标定结果:")
        print(f"  样本数: {len(radar_constants)}")
        print(f"  中位数: {C_median:.4e}")
        print(f"  平均值: {C_mean:.4e} ± {C_std:.4e}")
        print(f"  理论值: {C_theoretical:.4e}")
        print(f"  相对标准差: {C_std / C_mean * 100:.1f}%")
        print(f"  分子消光系数: {molecular_extinction:.2e} m⁻¹")
        print(f"  分子lidar比: {molecular_lidar_ratio:.2f} sr")

        return radar_constant_params

    def save_calibration_params(self):
        """保存标定参数"""
        print("\n" + "=" * 80)
        print("步骤7: 保存标定参数")
        print("=" * 80)

        # 更新清洁时间段信息
        self.calibration_params['clean_periods'] = [
            {
                'date': p['date'],
                'hour_start': p['hour_start'],
                'hour_end': p['hour_end'],
                'avg_pm25': p.get('avg_pm25', np.nan),
                'avg_score': p.get('avg_score', 0)
            }
            for p in self.clean_periods
        ]

        # 添加统计信息
        self.calibration_params['statistics'] = {
            'total_files': self.stats['total_files'],
            'total_time_points': self.stats['total_time_points'],
            'blocked_angles_count': self.stats['blocked_angles_count'],
            'clean_periods_count': len(self.clean_periods),
            'calibration_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        # 保存JSON
        json_file = CALIBRATION_PARAMS_FILE.replace('.pkl', '.json')
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(self._convert_to_serializable(self.calibration_params), f, indent=2, ensure_ascii=False)
        print(f"JSON参数已保存: {json_file}")

        # 保存pickle（用于Python直接加载）
        with open(CALIBRATION_PARAMS_FILE, 'wb') as f:
            pickle.dump(self.calibration_params, f)
        print(f"Pickle参数已保存: {CALIBRATION_PARAMS_FILE}")

        # 生成摘要报告
        self._generate_summary_report()

    def _generate_summary_report(self):
        """生成摘要报告（包含分区域重叠函数信息）"""
        summary_file = os.path.join(self.output_dir, 'calibration_summary.txt')

        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("雷达信号校正标定报告\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")

            f.write("一、系统参数\n")
            f.write(f"  偏航角: {self.north_offset}°\n")
            f.write(f"  距离范围: {self.min_range} - {self.max_range} km\n")
            f.write(f"  角度范围: {ANGLE_MIN}° - {ANGLE_MAX}°\n")
            f.write(f"  距离分辨率: {self.range_resolution * 1000} m\n")
            f.write(f"  角度分辨率: {self.angle_resolution}°\n")
            f.write(f"  波长: {self.hardware_params['wavelength_nm']} nm\n\n")

            f.write("二、数据统计\n")
            f.write(f"  处理文件数: {self.stats['total_files']}\n")
            f.write(f"  时间点数: {self.stats['total_time_points']}\n")
            blocked_info = self.calibration_params.get('blocked_angles', {})
            removal_stats = blocked_info.get('removal_statistics', {})
            f.write(f"  遮挡网格数: {removal_stats.get('blocked_grid_count', 0)}\n")
            f.write(f"  遮挡比例: {removal_stats.get('blocked_ratio', 0)*100:.1f}%\n")
            f.write(f"  完全有效角度: {removal_stats.get('valid_angle_count', 0)}\n")
            f.write(f"  部分有效角度（近场保留）: {removal_stats.get('partial_angle_count', 0)}\n\n")

            f.write("三、清洁空气时间段筛选\n")
            f.write("  筛选标准:\n")
            f.write("    - PM2.5 < 35 μg/m³ (优良空气质量)\n")
            f.write("    - PM10 < 70 μg/m³\n")
            f.write("    - 相对湿度 < 80% (避免高湿影响)\n")
            f.write("    - 风速 > 1 m/s (有一定扩散)\n")
            f.write("    - 夜间时段优先 (20:00-06:00，边界层稳定)\n\n")
            f.write(f"  最终确定的清洁时间段: {len(self.clean_periods)} 个\n")
            f.write("-" * 60 + "\n")
            for i, p in enumerate(self.clean_periods):
                date_str = p['date']
                hour_start = p.get('hour_start', 0)
                hour_end = p.get('hour_end', 0)
                avg_pm25 = p.get('avg_pm25', 0)
                avg_score = p.get('avg_score', 0)
                count = p.get('count', 0)

                f.write(f"  时间段 {i+1}: {date_str} {hour_start:02d}:00 - {hour_end:02d}:00\n")
                f.write(f"    • 平均PM2.5: {avg_pm25:.1f} μg/m³\n")
                f.write(f"    • 综合得分: {avg_score:.1f}\n")
                f.write(f"    • 连续时间点数: {count}\n")
                if 'pm25_list' in p:
                    pm25_min = min(p['pm25_list'])
                    pm25_max = max(p['pm25_list'])
                    f.write(f"    • PM2.5范围: {pm25_min:.1f} - {pm25_max:.1f} μg/m³\n")
                f.write("\n")
            f.write("-" * 60 + "\n\n")

            f.write("四、遮挡角度处理\n")
            occlusion_intervals = blocked_info.get('occlusion_intervals', [])
            f.write(f"  遮挡区间数: {len(occlusion_intervals)}\n")
            f.write("  处理方式: 按距离剔除（保留近场信号用于重叠函数标定）\n")
            f.write("  检测方法: 自适应阈值 + 距离分段检测\n")
            f.write("  信号阈值: 14.8 (P5分位数)\n")
            f.write("  遮挡比例阈值: 70%\n")
            f.write("  近场豁免范围: 0-0.3km (前10个距离门)\n\n")
            f.write("  遮挡区间详情:\n")
            for i, interval in enumerate(occlusion_intervals[:15]):  # 只显示前15个
                radar_start = interval.get('radar_start', 0)
                radar_end = interval.get('radar_end', 0)
                geo_start = interval.get('geo_start', 0)
                geo_end = interval.get('geo_end', 0)
                occl_start = interval.get('occl_start', 0)
                occl_end = interval.get('occl_end', 7.5)
                occl_type = interval.get('type', 'partial')
                f.write(f"    {i+1}. 雷达[{radar_start:.1f}°~{radar_end:.1f}°] ")
                f.write(f"地理[{geo_start:.1f}°~{geo_end:.1f}°] ")
                f.write(f"遮挡距离[{occl_start:.1f}~{occl_end:.1f}km] ")
                f.write(f"类型:{occl_type}\n")
            if len(occlusion_intervals) > 15:
                f.write(f"    ... 共 {len(occlusion_intervals)} 个遮挡区间\n")
            f.write("\n")

            # 站点遮挡情况
            if 'station_occlusion' in self.calibration_params:
                f.write("  站点遮挡情况:\n")
                station_occl = self.calibration_params['station_occlusion']
                for name, info in station_occl.items():
                    status = info.get('occlusion_status', 'unknown')
                    radar_az = info.get('radar_azimuth', 0)
                    geo_az = info.get('geo_azimuth', 0)
                    dist = info.get('distance', 0)
                    occl_start = info.get('occl_start', 'N/A')

                    if status == 'blocked':
                        f.write(f"    ⚠️ {name}: 位于遮挡区域\n")
                        f.write(f"       雷达角度={radar_az:.1f}°, 地理角度={geo_az:.1f}°\n")
                        f.write(f"       站点距离={dist:.3f}km > 遮挡起始={occl_start}km\n")
                    elif status == 'partial_valid':
                        f.write(f"    ⚡ {name}: 部分有效（近场可用）\n")
                        f.write(f"       雷达角度={radar_az:.1f}°, 地理角度={geo_az:.1f}°\n")
                        f.write(f"       站点距离={dist:.3f}km < 遮挡起始={occl_start}km\n")
                    else:
                        f.write(f"    ✓ {name}: 无遮挡\n")
                        f.write(f"       雷达角度={radar_az:.1f}°, 地理角度={geo_az:.1f}°\n")
                        f.write(f"       站点距离={dist:.3f}km\n")
                f.write("\n")

            f.write("五、标定参数\n")
            if 'background_noise' in self.calibration_params:
                bg = self.calibration_params['background_noise']['recommendation']['value']
                bg_std = self.calibration_params['background_noise'].get('std', 0)
                f.write(f"  背景噪声:\n")
                f.write(f"    • 推荐值: {bg:.4f}\n")
                f.write(f"    • 标准差: {bg_std:.4f}\n")
                f.write(f"    • 校正方法: 直接减去\n\n")

            if 'afterpulse' in self.calibration_params:
                ap_params = self.calibration_params['afterpulse']
                ap = ap_params.get('final_afterpulse_probability',
                                   ap_params.get('afterpulse_probability', 0))
                method = ap_params.get('primary_estimation_method', 'unknown')
                f.write(f"  后脉冲参数:\n")
                f.write(f"    • 后脉冲概率: {ap:.6f}\n")
                f.write(f"    • 估计方法: {method}\n")
                f.write(f"    • 校正公式: S_corrected = S_raw - β × S_previous\n\n")

            # 分区域重叠函数
            if 'overlap_function' in self.calibration_params:
                overlap = self.calibration_params['overlap_function']
                f.write(f"  几何重叠函数（分区域标定）:\n")
                f.write(f"    模型: O(r) = 1 - exp(-(r/r0)²)\n\n")

                # 各区域参数
                for region_key in ['north_blocked', 'south_blocked', 'other']:
                    if region_key in overlap and isinstance(overlap[region_key], dict):
                        region_params = overlap[region_key]
                        name = region_params.get('name', region_key)
                        r0 = region_params.get('r0', 603.9)
                        geo_range = region_params.get('geo_range', '')
                        radar_range = region_params.get('radar_range', '')
                        note = region_params.get('note', '')
                        data_points = region_params.get('data_points', 0)

                        f.write(f"    [{name}]\n")
                        f.write(f"      • 地理角度: {geo_range}\n")
                        f.write(f"      • 雷达角度: {radar_range}\n")
                        f.write(f"      • 参数r0: {r0:.1f} m\n")
                        f.write(f"      • 数据点数: {data_points}\n")
                        if note:
                            f.write(f"      • 备注: {note}\n")
                        # 关键距离重叠率
                        if 'key_overlap_values' in region_params:
                            key_vals = region_params['key_overlap_values']
                            dists = key_vals.get('distances_m', [])
                            vals = key_vals.get('overlap_values', [])
                            f.write(f"      • 关键距离重叠率:\n")
                            for d, v in zip(dists, vals):
                                f.write(f"        {d}m: {v:.3f}\n")
                        f.write("\n")

                # 推荐参数
                recommended_r0 = overlap.get('recommended_r0', 603.9)
                recommended_region = overlap.get('recommended_region', 'other')
                f.write(f"    推荐参数:\n")
                f.write(f"      • r0 = {recommended_r0:.1f} m (来自{recommended_region}区域)\n")
                f.write(f"      • 推荐理由: 非遮挡区域信号质量更高\n")
                f.write(f"      • 校正方法: S_corrected = S_raw / O(r)\n\n")

            if 'radar_constant' in self.calibration_params:
                rc = self.calibration_params['radar_constant']['radar_constant']
                cal_region = self.calibration_params['radar_constant'].get('calibration_region', '全局')
                overlap_used = self.calibration_params['radar_constant'].get('overlap_function_used', {})
                f.write(f"  雷达系统常数:\n")
                f.write(f"    • 标定区域: {cal_region}\n")
                f.write(f"    • 使用重叠参数r0: {overlap_used.get('r0', 603.9):.1f}m\n")
                f.write(f"    • 推荐值(中位数): {rc.get('recommended', 0):.4e}\n")
                f.write(f"    • 平均值: {rc.get('mean', 0):.4e}\n")
                f.write(f"    • 标准差: {rc.get('std', 0):.4e}\n")
                f.write(f"    • 理论值: {rc.get('theoretical', 0):.4e}\n")
                f.write(f"    • 相对标准差: {rc.get('relative_std', 0)*100:.1f}%\n\n")

            f.write("六、应用建议\n")
            f.write("  1. 信号校正顺序:\n")
            f.write("     背景噪声 → 后脉冲 → 几何重叠 → 距离校正\n")
            f.write("  2. 重叠函数选择:\n")
            f.write("     非遮挡区域: 使用推荐参数（来自'other'区域）\n")
            f.write("     遮挡区域边界: 可尝试使用对应区域参数\n")
            f.write("  3. 数据质量:\n")
            f.write("     遮挡区域的近场信号已保留用于重叠函数标定\n")
            f.write("     遮挡距离以外的信号已标记为无效\n\n")

            f.write("=" * 80 + "\n")
            f.write("报告结束\n")

        print(f"摘要报告已保存: {summary_file}")

    def _visualize_afterpulse_analysis(self, time_series: np.ndarray, params: Dict[str, Any]):
        """可视化后脉冲分析结果"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # 1. 时间序列图
        ax1 = axes[0, 0]
        time_indices = np.arange(len(time_series))
        ax1.plot(time_indices, time_series, 'b-', linewidth=1.5, alpha=0.7, label='原始信号')
        ax1.set_xlabel('时间点序号')
        ax1.set_ylabel('信号强度')
        ax1.set_title('信号时间序列')
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        # 添加统计信息
        stats_text = f"""统计信息:
平均值: {np.mean(time_series):.4f}
标准差: {np.std(time_series):.4f}
最小值: {np.min(time_series):.4f}
最大值: {np.max(time_series):.4f}
后脉冲概率: {params['final_afterpulse_probability']:.6f}"""
        ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes,
                 verticalalignment='top', fontsize=8,
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        # 2. 自相关图
        ax2 = axes[0, 1]
        if params['estimation_details']['autocorrelation']:
            autocorr = params['estimation_details']['autocorrelation']
            lags = np.arange(1, len(autocorr['autocorrelation_values']) + 1)

            ax2.plot(lags, autocorr['autocorrelation_values'], 'bo-',
                     label='实测自相关', alpha=0.7)

            if 'fitted_values' in autocorr:
                ax2.plot(lags, autocorr['fitted_values'], 'r--',
                         label='指数衰减拟合', linewidth=2)

            ax2.set_xlabel('滞后阶数')
            ax2.set_ylabel('自相关系数')
            ax2.set_title('信号自相关分析')
            ax2.grid(True, alpha=0.3)
            ax2.legend()

            if 'rho_estimate' in autocorr:
                fit_text = f"拟合参数:\nρ = {autocorr['rho_estimate']:.4f}\nτ = {autocorr['tau_estimate']:.2f}"
                ax2.text(0.02, 0.98, fit_text, transform=ax2.transAxes,
                         verticalalignment='top', fontsize=8,
                         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        else:
            ax2.text(0.5, 0.5, '自相关分析不可用',
                     horizontalalignment='center', verticalalignment='center',
                     transform=ax2.transAxes)
            ax2.set_title('自相关分析')

        # 3. 直方图和分布
        ax3 = axes[1, 0]
        ax3.hist(time_series, bins=30, density=True,
                 alpha=0.7, color='green', edgecolor='black')
        ax3.set_xlabel('信号强度')
        ax3.set_ylabel('频率')
        ax3.set_title('信号强度分布')
        ax3.grid(True, alpha=0.3)

        if params['estimation_details']['statistical']:
            stat_info = params['estimation_details']['statistical']
            dist_text = f"方差分析:\n信号方差: {stat_info['signal_variance']:.4f}\n差分方差: {stat_info['diff_variance']:.4f}\n相关比: {stat_info['correlation_ratio']:.3f}"
            ax3.text(0.02, 0.98, dist_text, transform=ax3.transAxes,
                     verticalalignment='top', fontsize=8,
                     bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

        # 4. 校正模型信息
        ax4 = axes[1, 1]
        ax4.axis('off')

        model_info = f"""后脉冲校正模型 (1550nm系统):

类型: {params['correction_model']['type']}
公式: {params['correction_model']['formula']}
参数β: {params['correction_model']['beta_parameter']:.6f}

硬件参数:
• 重复频率: {params['hardware_considerations']['repetition_rate_hz']} Hz
• 波长: {params['hardware_considerations']['wavelength_nm']} nm
• 经验范围: {params['hardware_considerations']['typical_afterpulse_range']}

估计方法: {params['primary_estimation_method']}
使用方法: {', '.join(params['methods_used']) if params['methods_used'] else '默认'}"""

        ax4.text(0.05, 0.95, model_info, transform=ax4.transAxes,
                 verticalalignment='top', fontsize=9,
                 bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.8))

        plt.suptitle('后脉冲参数分析报告 (1550nm系统)', fontsize=14, fontweight='bold')
        plt.tight_layout()

        output_path = os.path.join(self.output_dir, 'afterpulse_analysis.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"后脉冲分析图已保存到: {output_path}")

    def _visualize_background_noise(self, noise_data: np.ndarray, noise_stats: Dict[str, Any]):
        """可视化背景噪声分析结果"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # 1. 噪声分布直方图
        ax1 = axes[0]
        n, bins, patches = ax1.hist(noise_data, bins=50, density=True,
                                    alpha=0.7, color='skyblue', edgecolor='black')

        ax1.axvline(noise_stats['mean'], color='red', linestyle='--', linewidth=2,
                    label=f"平均值: {noise_stats['mean']:.4f}")
        ax1.axvline(noise_stats['median'], color='green', linestyle='--', linewidth=2,
                    label=f"中位数: {noise_stats['median']:.4f}")

        # 添加正态分布拟合
        if noise_stats['std'] > 0:
            x = np.linspace(noise_data.min(), noise_data.max(), 1000)
            pdf_norm = norm.pdf(x, noise_stats['mean'], noise_stats['std'])
            ax1.plot(x, pdf_norm, 'r-', linewidth=2, alpha=0.7, label='正态分布拟合')

        ax1.set_xlabel('背景噪声强度')
        ax1.set_ylabel('概率密度')
        ax1.set_title('背景噪声分布')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. 箱形图
        ax2 = axes[1]
        bp = ax2.boxplot([noise_data], patch_artist=True, widths=0.6)
        bp['boxes'][0].set_facecolor('lightblue')
        bp['medians'][0].set(color='green', linewidth=2)

        stats_text = f"""最小值: {np.min(noise_data):.4f}
中位数: {noise_stats['median']:.4f}
最大值: {np.max(noise_data):.4f}
样本数: {len(noise_data):,}"""
        ax2.text(0.05, 0.95, stats_text, transform=ax2.transAxes,
                 verticalalignment='top', fontsize=9,
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        ax2.set_title('背景噪声箱形图')
        ax2.set_ylabel('噪声强度')
        ax2.set_xticklabels(['背景噪声'])
        ax2.grid(True, alpha=0.3)

        # 3. 推荐值信息
        ax3 = axes[2]
        ax3.axis('off')

        summary_text = f"""背景噪声标定摘要:

推荐校正值: {noise_stats['recommendation']['value']:.4f}
校正方法: {noise_stats['recommendation']['subtraction_method']}

统计量:
• 平均值: {noise_stats['mean']:.4f}
• 中位数: {noise_stats['median']:.4f}
• 标准差: {noise_stats['std']:.4f}
• MAD: {noise_stats['mad']:.4f}

分位数:
• 5%: {noise_stats['percentiles']['5']:.4f}
• 25%: {noise_stats['percentiles']['25']:.4f}
• 75%: {noise_stats['percentiles']['75']:.4f}
• 95%: {noise_stats['percentiles']['95']:.4f}

应用建议:
1. 从原始信号减去 {noise_stats['recommendation']['value']:.4f}
2. 每日检查背景噪声稳定性
3. 环境变化时重新标定"""

        ax3.text(0.05, 0.95, summary_text, transform=ax3.transAxes,
                 verticalalignment='top', fontsize=8,
                 bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.8))

        plt.suptitle('背景噪声分析报告', fontsize=14, fontweight='bold')
        plt.tight_layout()

        output_path = os.path.join(self.output_dir, 'background_noise_analysis.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"背景噪声分析图已保存到: {output_path}")

    def run_complete_calibration(self) -> Dict[str, Any]:
        """
        运行完整的校正标定流程

        改进版本3.1：
        - 按距离剔除遮挡信号（保留近场用于重叠函数标定）
        - 分区域标定几何重叠函数（北方遮挡、南方遮挡、其它区域）
        """
        print("=" * 80)
        print("激光雷达校正参数标定系统")
        print("版本: 3.2 (基于 blocked_angles.json 实际检测结果)")
        print("更新: 距离相关遮挡、站点遮挡检查、分区域重叠函数标定")
        print("=" * 80)

        start_time = datetime.now()

        try:
            # 步骤1: 加载数据
            print("\n[步骤1] 加载与预处理数据")
            loaded_data = self.load_and_preprocess_data()

            if not loaded_data:
                print("数据加载失败，无法继续")
                return None

            # 步骤2: 剔除遮挡角度
            print("\n[步骤2] 剔除遮挡角度")
            self.remove_blocked_angles()

            # 步骤2.5: 检查站点遮挡情况
            print("\n[步骤2.5] 检查站点遮挡情况")
            station_occlusion = self.check_station_occlusion()
            self.calibration_params['station_occlusion'] = station_occlusion

            # 步骤3: 背景噪声标定
            print("\n[步骤3] 背景噪声标定")
            self.calibrate_background_noise()

            # 步骤4: 后脉冲参数估计
            print("\n[步骤4] 后脉冲参数估计")
            self.estimate_afterpulse_parameters()

            # 步骤5: 几何重叠函数标定
            print("\n[步骤5] 几何重叠函数标定")
            self.calibrate_overlap_function()

            # 步骤6: 雷达系统常数标定
            print("\n[步骤6] 雷达系统常数标定")
            self.calibrate_radar_constant()

            # 步骤7: 保存参数
            print("\n[步骤7] 保存标定参数")
            self.save_calibration_params()

            # 完成
            end_time = datetime.now()
            duration = end_time - start_time

            self.stats['processing_time'] = str(duration)
            self.stats['calibration_status'] = 'completed'

            print("\n" + "=" * 80)
            print("校正标定流程完成!")
            print("=" * 80)

            print(f"\n处理统计:")
            print(f"  处理时长: {duration}")
            print(f"  时间点数: {self.stats['total_time_points']}")
            print(f"  遮挡角度数: {self.stats['blocked_angles_count']}")
            print(f"  清洁时间段数: {len(self.clean_periods)}")

            print(f"\n输出文件:")
            print(f"  • {CALIBRATION_PARAMS_FILE}")
            print(f"  • {CALIBRATION_PARAMS_FILE.replace('.pkl', '.json')}")
            print(f"  • {self.output_dir}/calibration_summary.txt")

            return self.calibration_params

        except Exception as e:
            print(f"\n标定过程出错: {e}")
            import traceback
            traceback.print_exc()
            return None


def load_calibration_params(file_path: str = CALIBRATION_PARAMS_FILE) -> Dict[str, Any]:
    """
    加载标定参数

    Args:
        file_path: 参数文件路径

    Returns:
        标定参数字典
    """
    if not os.path.exists(file_path):
        print(f"警告: 标定参数文件不存在: {file_path}")
        return {}

    with open(file_path, 'rb') as f:
        return pickle.load(f)


if __name__ == "__main__":
    print_config()

    # 使用新的标定数据Excel目录进行校正参数标定
    print("\n使用标定数据Excel目录进行校正参数标定")
    print(f"雷达数据: {CALIBRATION_DATA_EXCEL_DIR}")
    print(f"空气质量数据: {ATMOSPHERE_DATA_DIR}")

    calibrator = ComprehensiveRadarCalibrator(
        radar_data_dir=CALIBRATION_DATA_EXCEL_DIR,
        atmosphere_data_dir=ATMOSPHERE_DATA_DIR
    )

    # 运行完整标定流程
    results = calibrator.run_complete_calibration()

    if results:
        print("\n标定成功完成!")
        print("所有参数已准备就绪，可用于后续数据处理和颗粒物浓度反演。")
    else:
        print("\n标定过程中出现错误，请检查输入数据和配置。")