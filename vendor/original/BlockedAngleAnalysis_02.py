#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
雷达遮挡区域识别模块（自适应阈值版）

改进内容：
1. 自适应阈值：基于正常信号分布动态设定
2. 分距离段判定：近场和远场使用不同策略
3. 连续遮挡判定：要求连续多个距离门遮挡
4. 输出遮挡角度+距离，绘制地理坐标图
"""
import os
import json
import glob
import numpy as np
import pandas as pd
from datetime import datetime
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from collections import defaultdict

from config import (
    RADAR_DATA_DIR, OUTPUT_DIR, BLOCKED_ANGLES_FILE,
    YAW_ANGLE, ANGLE_RESOLUTION, ANGLE_GATES, ANGLE_MIN, ANGLE_MAX,
    RADAR_RANGE, RADAR_RESOLUTION, DISTANCE_GATES,
    STATIONS, VALIDATION_STATIONS
)

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

ALL_STATIONS = {**STATIONS, **VALIDATION_STATIONS}


def radar_to_geo(radar_angle):
    """雷达角度 → 地理角度"""
    geo = radar_angle + YAW_ANGLE
    return np.mod(geo, 360)


class BlockedAngleAnalyzer:
    """遮挡区域分析器（自适应阈值）"""

    def __init__(self, radar_data_dir=RADAR_DATA_DIR):
        self.radar_data_dir = radar_data_dir
        self.output_dir = OUTPUT_DIR

        self.angles_radar = np.linspace(ANGLE_MIN, ANGLE_MAX, ANGLE_GATES)
        self.distances = np.linspace(0, RADAR_RANGE, DISTANCE_GATES)
        self.angles_geo = radar_to_geo(self.angles_radar)

        self.occlusion_map = None
        self.occlusion_intervals = []
        self.signal_stats = {}

    def load_radar_files(self):
        files = glob.glob(os.path.join(self.radar_data_dir, "*.xlsx"))
        print(f"找到 {len(files)} 个雷达数据文件")
        return sorted(files)

    def analyze_occlusion(self, sample_ratio=0.3):
        """分析遮挡区域"""
        print("\n" + "=" * 70)
        print("遮挡区域分析（自适应阈值）")
        print("=" * 70)

        files = self.load_radar_files()
        if not files:
            return

        # 收集所有信号数据（用于自适应阈值）
        all_signals = []  # 所有有效信号值
        signal_by_angle = defaultdict(list)  # 按角度收集

        # 信号矩阵（用于分析）
        signal_matrix_list = []

        total_sheets = 0

        for file_idx, file_path in enumerate(files):
            print(f"\n处理 [{file_idx+1}/{len(files)}]: {os.path.basename(file_path)}")

            try:
                excel = pd.ExcelFile(file_path)
                sheets = excel.sheet_names

                if sample_ratio < 1.0:
                    n = max(1, int(len(sheets) * sample_ratio))
                    sheets = list(np.random.choice(sheets, n, replace=False))

                for sheet_name in sheets:
                    try:
                        df = excel.parse(sheet_name, header=0)
                        if df.empty:
                            continue

                        matrix = self._parse_sheet(df)
                        if matrix is None:
                            continue

                        signal_matrix_list.append(matrix)

                        # 收集有效信号（用于阈值计算）
                        valid_mask = ~np.isnan(matrix) & (matrix > 0)
                        valid_signals = matrix[valid_mask]
                        all_signals.extend(valid_signals)

                        # 按角度收集
                        for angle_idx in range(ANGLE_GATES):
                            col_data = matrix[:, angle_idx]
                            valid = col_data[~np.isnan(col_data) & (col_data > 0)]
                            if len(valid) > 0:
                                signal_by_angle[angle_idx].extend(valid)

                        total_sheets += 1

                    except:
                        continue

            except:
                continue

        print(f"\n共处理 {total_sheets} 个时刻")

        # 计算自适应阈值
        self._calculate_adaptive_threshold(all_signals, signal_by_angle)

        # 判定遮挡
        self._detect_occlusion(signal_matrix_list)

        # 识别区间
        self._identify_intervals()

    def _parse_sheet(self, df):
        """解析Excel sheet"""
        angle_cols = []
        for col in df.columns[1:]:
            try:
                col_str = str(col).replace('°', '').strip()
                angle = float(col_str)
                if ANGLE_MIN <= angle <= ANGLE_MAX:
                    angle_cols.append((col, angle))
            except:
                continue

        if len(angle_cols) < 100:
            return None

        matrix = np.full((DISTANCE_GATES, ANGLE_GATES), np.nan)

        for col, raw_angle in angle_cols:
            angle_idx = np.argmin(np.abs(self.angles_radar - raw_angle))
            col_data = pd.to_numeric(df[col], errors='coerce').values
            n = min(len(col_data), DISTANCE_GATES)
            matrix[:n, angle_idx] = col_data[:n]

        return matrix

    def _calculate_adaptive_threshold(self, all_signals, signal_by_angle):
        """计算自适应阈值"""
        print("\n[计算自适应阈值]")

        valid_signals = np.array([s for s in all_signals if s > 0])

        if len(valid_signals) == 0:
            self.signal_stats['threshold'] = 100
            return

        # 全局信号统计
        global_mean = np.mean(valid_signals)
        global_median = np.median(valid_signals)
        global_p10 = np.percentile(valid_signals, 10)
        global_p5 = np.percentile(valid_signals, 5)

        print(f"  全局信号均值: {global_mean:.1f}")
        print(f"  全局信号中位数: {global_median:.1f}")
        print(f"  全局P10分位: {global_p10:.1f}")
        print(f"  全局P5分位: {global_p5:.1f}")

        # 按角度统计
        angle_medians = []
        for angle_idx in range(ANGLE_GATES):
            signals = signal_by_angle.get(angle_idx, [])
            if len(signals) > 10:
                angle_medians.append(np.median(signals))

        # 遮挡判定阈值：使用P5分位数或中位数的某个比例
        # 如果信号低于P5，很可能是遮挡
        threshold_signal = max(global_p5, global_median * 0.1)

        self.signal_stats = {
            'global_mean': global_mean,
            'global_median': global_median,
            'global_p5': global_p5,
            'threshold_signal': threshold_signal,
            'angle_medians': angle_medians
        }

        print(f"\n  遮挡信号阈值: {threshold_signal:.1f}（低于此值视为遮挡）")

        # 计算正常角度阈值（用于识别哪些角度是异常角度）
        if angle_medians:
            angle_median_arr = np.array(angle_medians)
            angle_median_mean = np.mean(angle_median_arr)
            angle_threshold = angle_median_mean * 0.2  # 角度信号低于正常均值20%视为异常角度
            self.signal_stats['angle_threshold'] = angle_threshold
            print(f"  异常角度阈值: {angle_threshold:.1f}")

    def _detect_occlusion(self, signal_matrix_list):
        """
        检测遮挡区域

        改进：区分真实遮挡和近场效应
        - 真实遮挡：从某距离开始信号突然下降
        - 近场效应：0-0.3km区域信号低（几何重叠未完成），不应判定为遮挡
        """
        print("\n[检测遮挡区域]")

        if not signal_matrix_list:
            return

        threshold = self.signal_stats.get('threshold_signal', 100)

        # 统计每个网格点的遮挡次数
        occlusion_count = np.zeros((DISTANCE_GATES, ANGLE_GATES))
        valid_count = np.zeros((DISTANCE_GATES, ANGLE_GATES))

        for matrix in signal_matrix_list:
            for dist_idx in range(DISTANCE_GATES):
                for angle_idx in range(ANGLE_GATES):
                    signal = matrix[dist_idx, angle_idx]

                    # 近场（0-0.3km，前10个距离门）不参与遮挡判定
                    # 因为近场信号不稳定（几何重叠未完成、探测器饱和等）
                    if dist_idx < 10:
                        valid_count[dist_idx, angle_idx] += 1
                        continue

                    if np.isnan(signal) or signal <= 0:
                        occlusion_count[dist_idx, angle_idx] += 1
                    elif signal < threshold:
                        occlusion_count[dist_idx, angle_idx] += 1
                    else:
                        valid_count[dist_idx, angle_idx] += 1

        # 遮挡比例
        total = occlusion_count + valid_count
        occlusion_ratio = occlusion_count / np.maximum(total, 1)

        # 遮挡判定：要求遮挡比例>70%
        occlusion_threshold = 0.70
        self.occlusion_map = occlusion_ratio > occlusion_threshold

        # 连续性过滤
        self._apply_continuity_filter()

        # 统计
        occluded_count = np.sum(self.occlusion_map)
        total_count = DISTANCE_GATES * ANGLE_GATES
        print(f"  遮挡比例阈值: {occlusion_threshold*100:.0f}%")
        print(f"  近场豁免范围: 0-0.3km（前10个距离门）")
        print(f"  遮挡网格数: {occluded_count} / {total_count} ({occluded_count/total_count*100:.2f}%)")

    def _apply_continuity_filter(self):
        """连续性过滤：要求连续3个距离门遮挡才判定"""
        print("\n[连续性过滤]")

        min_continuous = 3  # 最少连续遮挡距离门数

        filtered_map = np.zeros_like(self.occlusion_map)

        for angle_idx in range(ANGLE_GATES):
            occluded_dist_indices = []

            # 找连续遮挡段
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
                            occluded_dist_indices.extend(range(start_idx, dist_idx))
                        in_occl = False

            # 处理末尾
            if in_occl:
                length = DISTANCE_GATES - start_idx
                if length >= min_continuous:
                    occluded_dist_indices.extend(range(start_idx, DISTANCE_GATES))

            # 标记过滤后的遮挡
            for dist_idx in occluded_dist_indices:
                filtered_map[dist_idx, angle_idx] = True

        self.occlusion_map = filtered_map

        filtered_count = np.sum(filtered_map)
        print(f"  过滤后遮挡网格数: {filtered_count}")

    def _identify_intervals(self):
        """识别遮挡区间"""
        print("\n[识别遮挡区间]")

        # 近场豁免的距离门数（与检测逻辑一致）
        NEAR_FIELD_EXEMPT_GATES = 10  # 0-0.3km不参与遮挡判定
        near_field_exempt_dist = self.distances[NEAR_FIELD_EXEMPT_GATES]  # ~0.3km

        occlusion_by_angle = {}

        for angle_idx in range(ANGLE_GATES):
            # 获取被标记为遮挡的距离（不包括近场豁免区域）
            occluded_mask = self.occlusion_map[:, angle_idx]
            occluded_dists = self.distances[occluded_mask]

            if len(occluded_dists) > 0:
                ratio = len(occluded_dists) / DISTANCE_GATES

                # 遮挡比例>5%才记录
                if ratio > 0.05:
                    geo_angle = self.angles_geo[angle_idx]
                    radar_angle = self.angles_radar[angle_idx]

                    # 遮挡起始距离：第一个被标记为遮挡的距离门
                    # 注意：由于近场豁免，实际遮挡距离 >= 0.3km
                    occl_start = float(occluded_dists.min())
                    occl_end = float(occluded_dists.max())

                    # 类型判定
                    if occl_start <= near_field_exempt_dist + 0.03:  # 紧接近场豁免边界
                        occl_type = 'near_full'  # 从近场边界开始
                    elif occl_start <= 1.0:
                        occl_type = 'partial_near'  # 近中场遮挡
                    else:
                        occl_type = 'partial'  # 远场遮挡

                    occlusion_by_angle[angle_idx] = {
                        'geo_angle': float(geo_angle),
                        'radar_angle': float(radar_angle),
                        'occl_start': occl_start,
                        'occl_end': occl_end,
                        'ratio': float(ratio),
                        'type': occl_type
                    }

        print(f"  有效遮挡角度: {len(occlusion_by_angle)}")

        # 分类型统计
        near_full_count = sum(1 for v in occlusion_by_angle.values() if v['type'] == 'near_full')
        partial_near_count = sum(1 for v in occlusion_by_angle.values() if v['type'] == 'partial_near')
        partial_count = sum(1 for v in occlusion_by_angle.values() if v['type'] == 'partial')
        print(f"    近场边界遮挡(near_full): {near_full_count} 个角度")
        print(f"    近中场遮挡(partial_near): {partial_near_count} 个角度")
        print(f"    远场遮挡(partial): {partial_count} 个角度")

        # 分类型合并区间
        self.occlusion_intervals = self._merge_intervals_by_type(occlusion_by_angle)

        # 分类统计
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

        # 按类型分组
        by_type = defaultdict(list)
        for angle_idx, item in occlusion_by_angle.items():
            by_type[item['type']].append(item)

        merged_all = []

        # 对每种类型分别合并
        for occl_type, items in by_type.items():
            # 检测跨0°边界
            geo_angles = [item['geo_angle'] for item in items]
            has_near_0 = any(a < 30 for a in geo_angles)
            has_near_360 = any(a > 330 for a in geo_angles)

            # 排序
            if has_near_0 and has_near_360:
                items_sorted = sorted(items, key=lambda x: x['radar_angle'])
            else:
                items_sorted = sorted(items, key=lambda x: x['geo_angle'])

            # 合并
            merged = []
            group = [items_sorted[0]]

            for item in items_sorted[1:]:
                if has_near_0 and has_near_360:
                    gap = item['radar_angle'] - group[-1]['radar_angle']
                else:
                    gap = item['geo_angle'] - group[-1]['geo_angle']
                    if gap < 0:
                        gap += 360

                # 合并条件：角度相近且遮挡距离范围相近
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

    def _merge_intervals(self, occlusion_by_angle, angle_gap=5.0):
        """合并相邻区间（正确处理跨0°边界）"""
        if not occlusion_by_angle:
            return []

        items = list(occlusion_by_angle.values())

        # 检测是否有跨0°边界的遮挡
        geo_angles = [item['geo_angle'] for item in items]
        has_near_0 = any(a < 30 for a in geo_angles)   # 接近0°的角度
        has_near_360 = any(a > 330 for a in geo_angles)  # 接近360°的角度

        # 如果有跨边界遮挡，在雷达坐标系下合并
        if has_near_0 and has_near_360:
            # 按雷达角度排序（雷达角度连续，无周期性问题）
            items_sorted = sorted(items, key=lambda x: x['radar_angle'])
        else:
            # 正常情况按地理角度排序
            items_sorted = sorted(items, key=lambda x: x['geo_angle'])

        merged = []
        group = [items_sorted[0]]

        for item in items_sorted[1:]:
            # 根据排序方式计算gap
            if has_near_0 and has_near_360:
                # 雷达坐标系：直接计算差值
                gap = item['radar_angle'] - group[-1]['radar_angle']
            else:
                # 地理坐标系：考虑周期性
                gap = item['geo_angle'] - group[-1]['geo_angle']
                if gap < 0:
                    gap += 360

            # 角度相近且遮挡距离相近才合并
            dist_similar = abs(item['occl_start'] - group[-1]['occl_start']) < 1.0

            if gap <= angle_gap and dist_similar:
                group.append(item)
            else:
                merged.append(self._build_interval(group, has_near_0 and has_near_360))
                group = [item]

        if group:
            merged.append(self._build_interval(group, has_near_0 and has_near_360))

        return merged

    def _build_interval(self, group, use_radar_coord, occl_type):
        """构建单个区间，正确处理跨0°边界"""
        geo_angles = [g['geo_angle'] for g in group]

        if use_radar_coord:
            # 雷达坐标系合并时
            radar_start = min(g['radar_angle'] for g in group)
            radar_end = max(g['radar_angle'] for g in group)

            # 检查是否跨0°边界
            near_0 = [a for a in geo_angles if a < 30]
            near_360 = [a for a in geo_angles if a > 330]
            if near_0 and near_360:
                # 跨边界：geo_start取接近360的最小值，geo_end取接近0的最大值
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

        # 计算遮挡距离范围
        occl_starts = [g['occl_start'] for g in group]
        occl_ends = [g['occl_end'] for g in group]

        # 遮挡距离：取最大范围（保守估计）
        # 对于合并后的区间，遮挡距离取所有角度的交集范围
        occl_start_final = min(occl_starts)  # 最早开始遮挡的距离
        occl_end_final = max(occl_ends)      # 最晚结束遮挡的距离

        # 根据合并后的实际遮挡距离重新判断类型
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
            'occl_start_range': [float(min(occl_starts)), float(max(occl_starts))],  # 各角度遮挡起始范围
            'type': final_type,
            'angle_count': len(group)  # 合合的角度数量
        }

    def visualize_geo_map(self):
        """绘制地理坐标遮挡图"""
        print("\n[绘制地理坐标遮挡图]")

        sort_idx = np.argsort(self.angles_geo)
        angles_geo_sorted = self.angles_geo[sort_idx]
        occlusion_geo = self.occlusion_map[:, sort_idx]

        fig, ax = plt.subplots(figsize=(14, 14), subplot_kw={'projection': 'polar'})

        # 色图
        colors_list = [(0.3, 0.3, 0.3), (0.6, 0.6, 0.6), (0.9, 0.9, 0.7), (0.5, 0.8, 0.5)]
        cmap = LinearSegmentedColormap.from_list('occlusion', colors_list)

        theta_plot = np.radians(angles_geo_sorted)
        r_grid, theta_grid = np.meshgrid(self.distances, theta_plot)
        intensity_plot = occlusion_geo.astype(float).T

        im = ax.pcolormesh(theta_grid, r_grid, intensity_plot, cmap=cmap,
                          shading='gouraud', vmin=0, vmax=1)

        # 站点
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
            plt.matplotlib.lines.Line2D([0], [0], marker='s', color='w', mfc='blue', ms=12, label='省控站点'),
            plt.matplotlib.lines.Line2D([0], [0], marker='o', color='w', mfc='green', ms=12, label='乡镇站点'),
            plt.matplotlib.patches.Patch(fc='#80CC80', label='遮挡区域'),
        ]
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.25, 1.0), fontsize=11)

        ax.set_title('遮挡区域分布图（自适应阈值）\n正北=0°，顺时针', fontsize=14, pad=20)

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
                'yaw_angle': YAW_ANGLE,
                'method': 'adaptive_threshold_with_distance',
                'signal_threshold': float(self.signal_stats.get('threshold_signal', 0)),
                'occlusion_ratio_threshold': 0.70,
                'min_continuous_gates': 3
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

    def run_analysis(self, sample_ratio=0.3):
        """运行分析"""
        print("\n" + "=" * 70)
        print("雷达遮挡区域自动识别（自适应阈值版）")
        print("=" * 70)

        self.analyze_occlusion(sample_ratio)
        self.visualize_geo_map()
        self.save_results()
        self.check_stations()

        print("\n" + "=" * 70)
        print("分析完成!")
        print("=" * 70)


if __name__ == "__main__":
    analyzer = BlockedAngleAnalyzer()
    analyzer.run_analysis(sample_ratio=0.3)


def load_blocked_angles(file_path: str = BLOCKED_ANGLES_FILE) -> List[float]:
    """
    加载遮挡角度列表

    Args:
        file_path: 遮挡角度文件路径

    Returns:
        遮挡角度列表
    """
    if not os.path.exists(file_path):
        print(f"警告: 遮挡角度文件不存在: {file_path}")
        return []

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data.get('blocked_angles', [])
    except Exception as e:
        print(f"加载遮挡角度失败: {e}")
        return []


def load_blocked_ranges(file_path: str = BLOCKED_ANGLES_FILE) -> List[Tuple[float, float]]:
    """
    加载遮挡角度区间

    Args:
        file_path: 遮挡角度文件路径

    Returns:
        遮挡角度区间列表 [(start, end), ...]
    """
    if not os.path.exists(file_path):
        print(f"警告: 遮挡角度文件不存在: {file_path}")
        return []

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        ranges = data.get('blocked_ranges', [])
        return [(r[0], r[1]) for r in ranges]
    except Exception as e:
        print(f"加载遮挡区间失败: {e}")
        return []