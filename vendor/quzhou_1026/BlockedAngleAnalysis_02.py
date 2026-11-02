#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
雷达遮挡区域识别模块（标定数据JSON版）

数据源：
- 目录：1数据/1雷达数据/1标定数据/
- 时间范围：2026-08-07 ~ 2026-08-16（标定期）
- 文件格式：JSON (*_252_PPI.json)

改进内容：
1. 自适应阈值：基于正常信号分布动态设定
2. 分距离段判定：近场和远场使用不同策略
3. 连续遮挡判定：要求连续多个距离门遮挡
4. 输出遮挡角度+距离，绘制地理坐标图
5. 内存优化：增量统计、分批处理
"""
import os
import json
import numpy as np
from datetime import datetime
from typing import List, Dict, Tuple
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from collections import defaultdict
from tqdm import tqdm
import gc

from config import (
    BLOCKED_ANGLES_FILE, INTERMEDIATE_DIR,
    YAW_ANGLE, ANGLE_GATES, ANGLE_MIN, ANGLE_MAX,
    RADAR_RANGE, DISTANCE_GATES,
    STATIONS, VALIDATION_STATIONS, CALIBRATION_DATA_DIR
)

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

ALL_STATIONS = {**STATIONS, **VALIDATION_STATIONS}

# JSON文件后缀（252表示偏航角）
JSON_SUFFIX = "_252_PPI.json"


def radar_to_geo(radar_angle):
    """雷达角度 → 地理角度"""
    geo = radar_angle + YAW_ANGLE
    return np.mod(geo, 360)


class BlockedAngleAnalyzer:
    """遮挡区域分析器（标定数据JSON版）"""

    def __init__(self, calibration_data_dir=CALIBRATION_DATA_DIR):
        self.calibration_data_dir = calibration_data_dir
        self.output_dir = INTERMEDIATE_DIR

        self.angles_radar = np.linspace(ANGLE_MIN, ANGLE_MAX, ANGLE_GATES)
        self.distances = np.linspace(0, RADAR_RANGE, DISTANCE_GATES)
        self.angles_geo = radar_to_geo(self.angles_radar)

        self.occlusion_map = None
        self.occlusion_intervals = []
        self.signal_stats = {}

    def find_json_files(self):
        """查找标定数据目录下的JSON文件（2026年8月）"""
        json_files = []

        if not os.path.exists(self.calibration_data_dir):
            print(f"[错误] 标定数据目录不存在: {self.calibration_data_dir}")
            return json_files

        # 遍历日期文件夹，筛选2026年8月7日-16日
        for date_folder in sorted(os.listdir(self.calibration_data_dir)):
            date_path = os.path.join(self.calibration_data_dir, date_folder)
            if not os.path.isdir(date_path):
                continue

            # 筛选20260807-20260816
            if not (date_folder.startswith('20260807') or date_folder.startswith('20260808') or
                    date_folder.startswith('20260809') or date_folder.startswith('20260810') or
                    date_folder.startswith('20260811') or date_folder.startswith('20260812') or
                    date_folder.startswith('20260813') or date_folder.startswith('20260814') or
                    date_folder.startswith('20260815') or date_folder.startswith('20260816')):
                continue

            # JSON文件直接在日期目录下（无Raw子目录）
            for f in os.listdir(date_path):
                if f.endswith(JSON_SUFFIX):
                    json_files.append(os.path.join(date_path, f))

        print(f"数据目录: {self.calibration_data_dir}")
        print(f"找到 {len(json_files)} 个JSON文件（2026-08-07 ~ 2026-08-16）")
        return sorted(json_files)

    def load_json_file(self, filepath):
        """
        加载单个JSON文件，返回信号矩阵

        JSON格式说明：
        - data是一个列表，每个元素包含一个角度的数据
        - 每个record包含：HAngle（角度）、ValueArray（信号值数组）
        - 矩阵形状：(DISTANCE_GATES, ANGLE_GATES) = (250, 500)
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)

            if not data or not isinstance(data, list):
                return None

            matrix = np.full((DISTANCE_GATES, ANGLE_GATES), np.nan, dtype=np.float32)

            for record in data:
                angle = record.get('HAngle')
                value_array = record.get('ValueArray', [])

                if angle is None or not value_array:
                    continue

                # 找到对应的角度索引
                angle_idx = np.argmin(np.abs(self.angles_radar - angle))

                # 填入信号值
                n = min(len(value_array), DISTANCE_GATES)
                matrix[:n, angle_idx] = value_array[:n]

            return matrix

        except Exception as e:
            return None

    def analyze_occlusion(self, sample_ratio=1.0):
        """
        分析遮挡区域

        Args:
            sample_ratio: 采样比例，默认1.0（100%）
        """
        print("\n" + "=" * 70)
        print("遮挡区域分析（标定数据JSON - 2026年8月）")
        print("=" * 70)

        # 查找JSON文件
        json_files = self.find_json_files()
        total_files = len(json_files)

        if not json_files:
            print("[错误] 未找到任何JSON文件")
            return

        # 采样
        if sample_ratio < 1.0:
            n = max(1, int(total_files * sample_ratio))
            indices = np.random.choice(total_files, n, replace=False)
            json_files = [json_files[i] for i in sorted(indices)]
            print(f"采样后: {len(json_files)} 个文件 (采样率: {sample_ratio*100:.0f}%)")

        # ===== 第一遍：计算全局信号阈值（增量统计） =====
        print("\n[步骤1] 计算自适应阈值（增量统计）...")

        signal_sum = 0.0
        signal_count = 0
        signal_samples = []
        signal_by_angle = defaultdict(list)
        max_samples = 100000

        for filepath in tqdm(json_files, desc="统计信号"):
            matrix = self.load_json_file(filepath)
            if matrix is None:
                continue

            valid_mask = ~np.isnan(matrix) & (matrix > 0)
            valid_signals = matrix[valid_mask]

            if len(valid_signals) > 0:
                signal_sum += float(np.sum(valid_signals))
                signal_count += len(valid_signals)

                if len(signal_samples) < max_samples:
                    n_need = max_samples - len(signal_samples)
                    n_sample = min(len(valid_signals), n_need)
                    if n_sample > 0:
                        signal_samples.extend(valid_signals[:n_sample].tolist())

                # 按角度收集
                for angle_idx in range(ANGLE_GATES):
                    col_data = matrix[:, angle_idx]
                    valid_col = col_data[~np.isnan(col_data) & (col_data > 0)]
                    if len(valid_col) > 10 and len(signal_by_angle[angle_idx]) < 1000:
                        n_sample = min(len(valid_col), 1000 - len(signal_by_angle[angle_idx]))
                        if n_sample > 0:
                            signal_by_angle[angle_idx].extend(valid_col[:n_sample].tolist())

            del matrix

        # 计算统计量
        if signal_count == 0:
            print("[错误] 未收集到有效信号数据")
            return

        global_mean = signal_sum / signal_count
        signal_samples_arr = np.array(signal_samples, dtype=np.float32)
        global_median = float(np.median(signal_samples_arr))
        global_p10 = float(np.percentile(signal_samples_arr, 10))
        global_p5 = float(np.percentile(signal_samples_arr, 5))

        print(f"  全局信号均值: {global_mean:.1f}")
        print(f"  全局信号中位数: {global_median:.1f}")
        print(f"  全局P10分位: {global_p10:.1f}")
        print(f"  全局P5分位: {global_p5:.1f}")

        threshold_signal = global_median * 0.15  # 信号阈值，提高可减少遮挡区域
        print(f"  遮挡信号阈值: {threshold_signal:.1f}")

        # 计算异常角度阈值
        angle_medians = []
        for angle_idx in range(ANGLE_GATES):
            signals = signal_by_angle.get(angle_idx, [])
            if len(signals) > 10:
                angle_medians.append(float(np.median(signals)))

        angle_threshold = None
        if angle_medians:
            angle_median_mean = float(np.mean(angle_medians))
            angle_threshold = angle_median_mean * 0.25  # 提高角度阈值
            print(f"  异常角度阈值: {angle_threshold:.1f}")

        self.signal_stats = {
            'global_mean': global_mean,
            'global_median': global_median,
            'global_p10': global_p10,
            'global_p5': global_p5,
            'threshold_signal': threshold_signal,
            'angle_medians': angle_medians,
            'angle_threshold': angle_threshold,
        }

        del signal_samples, signal_samples_arr, signal_by_angle
        gc.collect()

        # ===== 第二遍：检测遮挡 =====
        print("\n[步骤2] 检测遮挡区域...")

        occlusion_count = np.zeros((DISTANCE_GATES, ANGLE_GATES), dtype=np.int32)
        valid_count = np.zeros((DISTANCE_GATES, ANGLE_GATES), dtype=np.int32)

        processed = 0
        for filepath in tqdm(json_files, desc="检测遮挡"):
            matrix = self.load_json_file(filepath)
            if matrix is None:
                continue

            for dist_idx in range(DISTANCE_GATES):
                if dist_idx < 10:
                    valid_count[dist_idx, :] += 1
                    continue

                for angle_idx in range(ANGLE_GATES):
                    signal = matrix[dist_idx, angle_idx]

                    if np.isnan(signal) or signal <= 0:
                        occlusion_count[dist_idx, angle_idx] += 1
                    elif signal < threshold_signal:
                        occlusion_count[dist_idx, angle_idx] += 1
                    else:
                        valid_count[dist_idx, angle_idx] += 1

            processed += 1
            if processed % 500 == 0:
                del matrix
                gc.collect()

        print(f"\n共处理 {processed} 个有效文件")

        # 遮挡比例
        total = occlusion_count + valid_count
        occlusion_ratio = occlusion_count / np.maximum(total, 1)

        occlusion_threshold = 0.65  # 遮挡比例阈值，提高可减少遮挡区域
        self.occlusion_map = occlusion_ratio > occlusion_threshold

        # 连续性过滤
        self._apply_continuity_filter()

        occluded_count = np.sum(self.occlusion_map)
        total_count = DISTANCE_GATES * ANGLE_GATES
        print(f"\n  遮挡比例阈值: {occlusion_threshold*100:.0f}%")
        print(f"  近场豁免范围: 0-0.3km")
        print(f"  遮挡网格数: {occluded_count} / {total_count} ({occluded_count/total_count*100:.2f}%)")

        # 识别区间
        self._identify_intervals()

    def _apply_continuity_filter(self):
        """连续性过滤：要求连续4个距离门遮挡才判定"""
        print("\n[连续性过滤]")

        min_continuous = 4  # 连续性要求
        filtered_map = np.zeros_like(self.occlusion_map)

        for angle_idx in range(ANGLE_GATES):
            in_occl = False
            start_idx = 0

            for dist_idx in range(DISTANCE_GATES):
                if self.occlusion_map[dist_idx, angle_idx]:
                    if not in_occl:
                        in_occl = True
                        start_idx = dist_idx
                else:
                    if in_occl:
                        length = dist_idx - start_idx
                        if length >= min_continuous:
                            filtered_map[start_idx:dist_idx, angle_idx] = True
                        in_occl = False

            if in_occl:
                length = DISTANCE_GATES - start_idx
                if length >= min_continuous:
                    filtered_map[start_idx:, angle_idx] = True

        self.occlusion_map = filtered_map
        print(f"  过滤后遮挡网格数: {np.sum(filtered_map)}")

    def _identify_intervals(self):
        """识别遮挡区间"""
        print("\n[识别遮挡区间]")

        NEAR_FIELD_EXEMPT_GATES = 10
        near_field_exempt_dist = self.distances[NEAR_FIELD_EXEMPT_GATES]

        occlusion_by_angle = {}

        for angle_idx in range(ANGLE_GATES):
            occluded_dists = self.distances[self.occlusion_map[:, angle_idx]]

            if len(occluded_dists) > 0:
                ratio = len(occluded_dists) / DISTANCE_GATES

                if ratio > 0.05:
                    geo_angle = self.angles_geo[angle_idx]
                    radar_angle = self.angles_radar[angle_idx]

                    occl_start = float(occluded_dists.min())
                    occl_end = float(occluded_dists.max())

                    if occl_start <= near_field_exempt_dist + 0.03:
                        occl_type = 'near_full'
                    elif occl_start <= 1.0:
                        occl_type = 'partial_near'
                    else:
                        occl_type = 'partial'

                    occlusion_by_angle[angle_idx] = {
                        'geo_angle': float(geo_angle),
                        'radar_angle': float(radar_angle),
                        'occl_start': occl_start,
                        'occl_end': occl_end,
                        'ratio': float(ratio),
                        'type': occl_type
                    }

        print(f"  有效遮挡角度: {len(occlusion_by_angle)}")

        near_full_count = sum(1 for v in occlusion_by_angle.values() if v['type'] == 'near_full')
        partial_near_count = sum(1 for v in occlusion_by_angle.values() if v['type'] == 'partial_near')
        partial_count = sum(1 for v in occlusion_by_angle.values() if v['type'] == 'partial')
        print(f"    近场边界遮挡(near_full): {near_full_count} 个角度")
        print(f"    近中场遮挡(partial_near): {partial_near_count} 个角度")
        print(f"    远场遮挡(partial): {partial_count} 个角度")

        self.occlusion_intervals = self._merge_intervals_by_type(occlusion_by_angle)

        near_full_intervals = [iv for iv in self.occlusion_intervals if iv['type'] == 'near_full']
        partial_near_intervals = [iv for iv in self.occlusion_intervals if iv['type'] == 'partial_near']
        partial_intervals = [iv for iv in self.occlusion_intervals if iv['type'] == 'partial']

        print(f"\n[遮挡区间汇总]")
        print(f"  近场边界遮挡（从~0.3km开始）: {len(near_full_intervals)} 个区间")
        print(f"  近中场遮挡（从0.3-1km开始）: {len(partial_near_intervals)} 个区间")
        print(f"  远场遮挡（从>1km开始）: {len(partial_intervals)} 个区间")

        print(f"\n地理角度范围 | 遮挡距离范围 | 类型")
        print("-" * 55)
        for iv in sorted(self.occlusion_intervals, key=lambda x: x['geo_start']):
            print(f"{iv['geo_start']:5.1f}°-{iv['geo_end']:5.1f}° | "
                  f"{iv['occl_start']:4.1f}-{iv['occl_end']:4.1f}km | {iv['type']}")

    def _merge_intervals_by_type(self, occlusion_by_angle):
        """分类型合并遮挡区间"""
        if not occlusion_by_angle:
            return []

        by_type = defaultdict(list)
        for angle_idx, item in occlusion_by_angle.items():
            by_type[item['type']].append(item)

        merged_all = []

        for occl_type, items in by_type.items():
            geo_angles = [item['geo_angle'] for item in items]
            has_near_0 = any(a < 30 for a in geo_angles)
            has_near_360 = any(a > 330 for a in geo_angles)

            if has_near_0 and has_near_360:
                items_sorted = sorted(items, key=lambda x: x['radar_angle'])
            else:
                items_sorted = sorted(items, key=lambda x: x['geo_angle'])

            merged = []
            group = [items_sorted[0]]

            for item in items_sorted[1:]:
                if has_near_0 and has_near_360:
                    gap = item['radar_angle'] - group[-1]['radar_angle']
                else:
                    gap = item['geo_angle'] - group[-1]['geo_angle']
                    if gap < 0:
                        gap += 360

                dist_similar = abs(item['occl_start'] - group[-1]['occl_start']) < 0.5

                if gap <= 5.0 and dist_similar:
                    group.append(item)
                else:
                    merged.append(self._build_interval(group, has_near_0 and has_near_360, occl_type))
                    group = [item]

            if group:
                merged.append(self._build_interval(group, has_near_0 and has_near_360, occl_type))

            merged_all.extend(merged)

        return merged_all

    def _build_interval(self, group, use_radar_coord, occl_type):
        """构建单个区间"""
        geo_angles = [g['geo_angle'] for g in group]

        if use_radar_coord:
            radar_start = min(g['radar_angle'] for g in group)
            radar_end = max(g['radar_angle'] for g in group)

            near_0 = [a for a in geo_angles if a < 30]
            near_360 = [a for a in geo_angles if a > 330]
            if near_0 and near_360:
                geo_start = min(near_360)
                geo_end = max(near_0)
            else:
                geo_start = min(geo_angles)
                geo_end = max(geo_angles)
        else:
            geo_start = min(g['geo_angle'] for g in group)
            geo_end = max(g['geo_angle'] for g in group)
            radar_start = min(g['radar_angle'] for g in group)
            radar_end = max(g['radar_angle'] for g in group)

        occl_starts = [g['occl_start'] for g in group]
        occl_ends = [g['occl_end'] for g in group]

        occl_start_final = min(occl_starts)
        occl_end_final = max(occl_ends)

        if occl_start_final <= 0.03:
            final_type = 'full'
        elif occl_start_final <= 0.5:
            final_type = 'near_full'
        else:
            final_type = 'partial'

        return {
            'geo_start': float(geo_start),
            'geo_end': float(geo_end),
            'radar_start': float(radar_start),
            'radar_end': float(radar_end),
            'occl_start': float(occl_start_final),
            'occl_end': float(occl_end_final),
            'occl_start_range': [float(min(occl_starts)), float(max(occl_starts))],
            'type': final_type,
            'angle_count': len(group)
        }

    def visualize_geo_map(self):
        """绘制地理坐标遮挡图"""
        print("\n[绘制地理坐标遮挡图]")

        sort_idx = np.argsort(self.angles_geo)
        angles_geo_sorted = self.angles_geo[sort_idx]
        occlusion_geo = self.occlusion_map[:, sort_idx]

        fig, ax = plt.subplots(figsize=(14, 14), subplot_kw={'projection': 'polar'})

        colors_list = [(0.3, 0.3, 0.3), (0.6, 0.6, 0.6), (0.9, 0.9, 0.7), (0.5, 0.8, 0.5)]
        cmap = LinearSegmentedColormap.from_list('occlusion', colors_list)

        theta_plot = np.radians(angles_geo_sorted)
        r_grid, theta_grid = np.meshgrid(self.distances, theta_plot)
        intensity_plot = occlusion_geo.astype(float).T

        im = ax.pcolormesh(theta_grid, r_grid, intensity_plot, cmap=cmap,
                          shading='gouraud', vmin=0, vmax=1)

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

        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.set_rlim(0, 7.5)
        ax.set_rticks([1, 2, 3, 4, 5, 6, 7])
        ax.set_rlabel_position(45)

        for ang, lab in [(0, '北'), (90, '东'), (180, '南'), (270, '西')]:
            ax.annotate(lab, (np.radians(ang), 8.2), fontsize=16, ha='center', fontweight='bold')

        legend_elements = [
            plt.matplotlib.lines.Line2D([0], [0], marker='s', color='w', mfc='blue', ms=12, label='训练站点'),
            plt.matplotlib.lines.Line2D([0], [0], marker='o', color='w', mfc='green', ms=12, label='验证站点'),
            plt.matplotlib.patches.Patch(fc='#80CC80', label='遮挡区域'),
        ]
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.25, 1.0), fontsize=11)

        ax.set_title('遮挡区域分布图（标定数据JSON - 2026年8月）\n正北=0°，顺时针', fontsize=14, pad=20)

        cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.12)
        cbar.set_label('遮挡强度', fontsize=12)

        save_path = os.path.join(self.output_dir, 'blocked_angles_geo_map.png')
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"  ✓ 保存: {save_path}")

    def check_stations(self):
        """检查站点遮挡关系"""
        print("\n[站点与遮挡关系]")

        for name, info in ALL_STATIONS.items():
            geo_az = radar_to_geo(info['azimuth'])

            for iv in self.occlusion_intervals:
                if iv['geo_start'] <= geo_az <= iv['geo_end']:
                    msg = f"位于遮挡区间{iv['geo_start']:.0f}°-{iv['geo_end']:.0f}°"
                    if iv['type'] == 'partial':
                        msg += f"（>{iv['occl_start']:.1f}km遮挡）"
                    print(f"  ⚠️ {name}（地理{geo_az:.1f}°，{info['distance']:.1f}km）: {msg}")
                    break
            else:
                print(f"  ✓ {name}（地理{geo_az:.1f}°，{info['distance']:.1f}km）: 无遮挡")

    def save_results(self):
        """保存结果"""
        result = {
            'metadata': {
                'analysis_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'data_source': self.calibration_data_dir,
                'data_period': '2026-08-07 ~ 2026-08-16（标定期）',
                'data_format': f'JSON (*{JSON_SUFFIX})',
                'yaw_angle': YAW_ANGLE,
                'method': 'adaptive_threshold_with_distance',
                'signal_threshold': float(self.signal_stats.get('threshold_signal', 0)),
                'occlusion_ratio_threshold': 0.65,
                'min_continuous_gates': 4
            },
            'blocked_angles': [float(a) for a in self.angles_radar[np.any(self.occlusion_map, axis=0)]],
            'blocked_ranges': [[float(iv['radar_start']), float(iv['radar_end'])]
                              for iv in self.occlusion_intervals],
            'occlusion_intervals_geo': self.occlusion_intervals,
            'statistics': {
                'occluded_grid_count': int(np.sum(self.occlusion_map)),
                'occluded_ratio': float(np.sum(self.occlusion_map) / (DISTANCE_GATES * ANGLE_GATES))
            },
            'signal_stats': self.signal_stats,
            'stations_geo': {
                name: {
                    'radar_azimuth': info['azimuth'],
                    'geo_azimuth': float(radar_to_geo(info['azimuth'])),
                    'distance': info['distance']
                }
                for name, info in ALL_STATIONS.items()
            }
        }

        with open(BLOCKED_ANGLES_FILE, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        print(f"\n  ✓ 保存: {BLOCKED_ANGLES_FILE}")

    def run_analysis(self, sample_ratio=1.0):
        """运行分析"""
        print("\n" + "=" * 70)
        print("雷达遮挡区域自动识别（标定数据JSON - 2026年8月）")
        print("=" * 70)

        self.analyze_occlusion(sample_ratio)
        self.visualize_geo_map()
        self.save_results()
        self.check_stations()

        print("\n" + "=" * 70)
        print("分析完成!")
        print("=" * 70)


def load_blocked_angles(file_path: str = BLOCKED_ANGLES_FILE) -> List[float]:
    """加载遮挡角度列表"""
    if not os.path.exists(file_path):
        return []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data.get('blocked_angles', [])
    except:
        return []


def load_blocked_ranges(file_path: str = BLOCKED_ANGLES_FILE) -> List[Tuple[float, float]]:
    """加载遮挡角度区间"""
    if not os.path.exists(file_path):
        return []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        ranges = data.get('blocked_ranges', [])
        return [(r[0], r[1]) for r in ranges]
    except:
        return []


if __name__ == "__main__":
    analyzer = BlockedAngleAnalyzer()
    analyzer.run_analysis(sample_ratio=1.0)