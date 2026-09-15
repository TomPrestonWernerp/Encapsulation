#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
网格化反演模块 - 科学参数确定策略版（v5：三级区域划分 + 过渡区加权融合）

功能：
1. 支持预监督模型和强化学习模型两种输入
2. 神经网络动态输出S、k_pm25、k_pm10三个参数
3. 实现六步法科学参数确定策略

改进要点（v5 - 三级区域划分 + 过渡区加权融合）：
【核心改进】解决射线状现象（过渡区alpha异常高值问题）
- 三级区域划分：
  · 核心区（±5°）：使用站点PM反推边界值，完全锚定保护
  · 过渡区（±5°~±10°）：使用核心区与斜率法加权融合，部分锚定保护
  · 非站点区（±10°以外）：使用斜率法（带异常检测）
- 过渡区权重融合：距离核心区越近，核心区权重越高（0°→1.0, 5°→0.3）
- 斜率法异常检测：估算值超出物理合理范围时使用默认值
- 平滑方法改进：核心区完全锚定，过渡区渐变锚定

改进要点（v4 - 角度范围一致性修复）：
- 网格融合的站点核心角度范围改为±2°（与精调阶段一致）

改进要点（v3 - 信号类型一致性修复）：
- 精调阶段：使用站点核心角度±2°信号

六步法参数确定策略（v5）：
┌─────────────────────────────────────────────────────────────────┐
│ Step 1: 基础参数预测                                             │
│   - 使用A、B扇形信号 + A、B站点特征分别输入网络                    │
│   - 得到两组基础预测参数: (S_A, k_A) 和 (S_B, k_B)               │
├─────────────────────────────────────────────────────────────────┤
│ Step 2: 站点k值微调                                              │
│   - 使用站点核心角度±5°信号（扩大范围）                           │
│   - 与站点PM测量位置精确对应                                       │
│   - 输出: (S_A', k_A') 和 (S_B', k_B')                           │
├─────────────────────────────────────────────────────────────────┤
│ Step 3: 物理权重融合                                              │
│   - 核心区（±5°）：强制使用对应站点的精调k值                       │
│   - 过渡区（±5°~±10°）：核心区与融合参数加权                       │
│   - 非站点区：综合权重融合                                        │
├─────────────────────────────────────────────────────────────────┤
│ Step 4: 角度平滑（v5改进）                                        │
│   - 核心区：完全锚定保护，保持精调值不变                           │
│   - 过渡区：部分锚定保护，渐变权重平滑                             │
│   - 非站点区：高斯平滑                                            │
├─────────────────────────────────────────────────────────────────┤
│ Step 5: 物理约束                                                 │
│   - 核心区：跳过物理约束，保持精调值                               │
│   - 过渡区：只做边界裁剪                                          │
│   - 非站点区：完整物理约束                                        │
├─────────────────────────────────────────────────────────────────┤
│ Step 6: PM网格计算（v5改进）                                     │
│   - 核心区：站点PM反推边界值方法                                   │
│   - 过渡区：核心区alpha与斜率法alpha加权融合                       │
│   - 非站点区：斜率法/分段处理                                     │
└─────────────────────────────────────────────────────────────────┘

区域划分示意：
站点A（151.964°）:
  核心区: [146.964°, 156.964°] (±5°) → PM反推边界值
  过渡区: [141.964°, 146.964°] & [156.964°, 161.964°] → 加权融合
  非站点区: 其他 → 斜率法
"""
import os
import pickle
import json
import numpy as np
import pandas as pd
import torch
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Set
from scipy.ndimage import gaussian_filter
from tqdm import tqdm
import matplotlib.pyplot as plt

# 导入全局配置
from config import (
    OUTPUT_DIR, PROCESSED_DATA_FILE, PRETRAINED_MODEL_FILE, MODEL_A_FILE, MODEL_B_FILE,
    RADAR_RANGE, RADAR_RESOLUTION, DISTANCE_GATES, ANGLE_RESOLUTION, ANGLE_GATES,
    ANGLE_MIN, ANGLE_MAX, YAW_ANGLE,
    S_MIN, S_MAX, K_PM25_MIN, K_PM25_MAX, K_PM10_MIN, K_PM10_MAX,
    REGION_A, REGION_B, STATIONS, STATION_FEATURE_DIM, VALIDATION_STATIONS,
    MOLECULAR_LIDAR_RATIO, device, ATMOSPHERE_DATA_DIR,
    USE_SEGMENTED_INVERSION  # 新增：是否使用分段处理
)

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150


# ==================== Fernald反演引擎 ====================

class FernaldInversionEngine:
    """Fernald反演引擎"""

    def __init__(self):
        self.alpha_mol_km = 3.6e-4
        self.S_mol = MOLECULAR_LIDAR_RATIO
        self.beta_mol = self.alpha_mol_km / self.S_mol

    def preprocess_signal(self, X_r: np.ndarray) -> np.ndarray:
        """信号预处理（与PseudoLabelGenerator_05.py保持一致）"""
        X_clean = np.nan_to_num(X_r, nan=1e-10)
        X_clean = np.maximum(X_clean, 1e-10)

        # 去除极端异常值 - 使用有效信号的中位数（排除填充值）
        valid_values = X_clean[X_clean > 1e-8]  # 排除填充的极小值
        if len(valid_values) > 10:
            median_val = np.median(valid_values)
        else:
            median_val = np.median(X_clean) if len(X_clean) > 0 else 1e-5

        if median_val > 1e-8:
            X_clean = np.clip(X_clean, 1e-10, max(median_val * 15, 1e-5))
        else:
            # 如果中位数也很小，使用宽松的clip上限
            X_clean = np.clip(X_clean, 1e-10, 1e-2)

        return X_clean

    def find_reference_point_global(self, X_r: np.ndarray, distances: np.ndarray) -> int:
        """选择全局参考点（统一搜索区间75%-95%）"""
        n = len(X_r)
        X_clean = self.preprocess_signal(X_r)

        # 统一搜索区间：75%-95%（远端稳定区）
        search_start = int(n * 0.75)
        search_end = int(n * 0.95)

        if search_end - search_start < 10:
            search_start = int(n * 0.70)
            search_end = n - 5

        best_idx = search_start
        best_cv = np.inf

        window = 8
        for idx in range(search_start, search_end):
            win = X_clean[max(0, idx-window):min(n, idx+window+1)]
            valid = win[win > 1e-5]
            if len(valid) < 3:
                continue
            mean_val = np.mean(valid)
            std_val = np.std(valid)
            cv = std_val / mean_val if mean_val > 0 else np.inf
            if cv < best_cv:
                best_cv = cv
                best_idx = idx

        return best_idx

    def find_reference_point(self, X_r: np.ndarray, distances: np.ndarray,
                             station_idx: int) -> int:
        """
        选择参考点 - 带站点约束（统一搜索区间75%-95%）

        Args:
            X_r: 信号剖面
            distances: 距离数组
            station_idx: 站点距离门索引

        Returns:
            参考点距离门索引
        """
        n = len(X_r)
        X_clean = self.preprocess_signal(X_r)

        # 统一搜索区间：75%-95%（远端稳定区）
        search_start = int(n * 0.75)
        search_end = int(n * 0.95)

        # 确保搜索范围有效
        if search_end - search_start < 10:
            search_start = int(n * 0.70)
            search_end = n - 5

        best_idx = search_start
        best_cv = np.inf

        window = 8
        for idx in range(search_start, search_end):
            win = X_clean[max(0, idx-window):min(n, idx+window+1)]
            valid = win[win > 1e-5]
            if len(valid) < 3:
                continue
            mean_val = np.mean(valid)
            std_val = np.std(valid)
            cv = std_val / mean_val if mean_val > 0 else np.inf
            if cv < best_cv:
                best_cv = cv
                best_idx = idx

        return best_idx

    def calculate_boundary_from_pm(self, true_pm25: float, S: float, k_pm25: float) -> Tuple[float, float]:
        """基于PM估算边界值"""
        alpha_aer = true_pm25 * k_pm25 / 1000.0
        alpha_aer = np.clip(alpha_aer, 0.01, 0.35)
        alpha_total = alpha_aer + self.alpha_mol_km
        beta_aer = alpha_aer / S
        beta_total = beta_aer + self.beta_mol
        return alpha_total, beta_total

    def fernald_backward(self, X_r: np.ndarray, distances: np.ndarray,
                         S: float, ref_idx: int, alpha_ref: float, beta_ref: float) -> np.ndarray:
        """Fernald后向积分"""
        n = len(X_r)
        X_clean = self.preprocess_signal(X_r)

        alpha = np.zeros(n)
        beta = np.zeros(n)

        alpha[ref_idx] = alpha_ref
        beta[ref_idx] = beta_ref

        X_ref = max(X_clean[ref_idx], 1e-10)

        # 后向积分
        for i in range(ref_idx - 1, -1, -1):
            X_i = X_clean[i]
            dr_km = distances[ref_idx] - distances[i]

            exp_factor = 2.0 * (S - self.S_mol) * self.beta_mol * dr_km
            exp_factor = np.clip(exp_factor, -30, 30)
            G = (X_i / X_ref) * np.exp(exp_factor)

            denom = 1.0 / beta_ref + 2.0 * S * dr_km
            if denom > 1e-10:
                beta[i] = np.clip(G / denom, self.beta_mol, beta_ref * 2)
            else:
                beta[i] = beta[i+1] if i < ref_idx - 1 else beta_ref

            beta_aer = max(0, beta[i] - self.beta_mol)
            alpha[i] = np.clip(S * beta_aer + self.alpha_mol_km, self.alpha_mol_km, 1.0)

        # 前向积分
        for i in range(ref_idx + 1, n):
            X_i = X_clean[i]
            dr_km = distances[i] - distances[ref_idx]

            exp_factor = 2.0 * (S - self.S_mol) * self.beta_mol * dr_km
            exp_factor = np.clip(exp_factor, -30, 30)
            G = (X_i / X_ref) * np.exp(exp_factor)

            denom = 1.0 / beta_ref + 2.0 * S * dr_km
            if denom > 1e-10:
                beta[i] = np.clip(G / denom, self.beta_mol, beta_ref)
            else:
                beta[i] = beta[i-1]

            beta_aer = max(0, beta[i] - self.beta_mol)
            alpha[i] = np.clip(S * beta_aer + self.alpha_mol_km, self.alpha_mol_km, 1.0)

        alpha = gaussian_filter(alpha, sigma=0.5)
        alpha[ref_idx] = alpha_ref

        return alpha

    def run_inversion(self, signal_column: np.ndarray, distances: np.ndarray,
                      S: float, k_pm25: float, station_dist_km: float,
                      reference_pm25: float) -> Tuple[np.ndarray, Dict]:
        """
        执行Fernald反演

        Args:
            signal_column: 单角度信号列
            distances: 距离数组
            S: 消光-后向散射比
            k_pm25: PM2.5质量消光效率
            station_dist_km: 参考站点距离（用于确定距离门）
            reference_pm25: 参考PM2.5浓度（用于边界估算）
        """
        ref_idx = self.find_reference_point_global(signal_column, distances)

        # 使用参考PM估算边界值
        alpha_ref, beta_ref = self.calculate_boundary_from_pm(reference_pm25, S, k_pm25)

        alpha_profile = self.fernald_backward(signal_column, distances, S, ref_idx, alpha_ref, beta_ref)

        info = {
            'ref_idx': ref_idx,
            'ref_dist': float(distances[ref_idx]),
            'alpha_ref': float(alpha_ref),
        }

        return alpha_profile, info

    def get_station_idx(self, distances: np.ndarray, station_dist_km: float) -> int:
        """获取站点距离门索引"""
        idx = np.argmin(np.abs(distances - station_dist_km))
        return max(5, min(idx, len(distances) - 10))

    # ==================== 非站点角度区域的斜率法边界计算方法 ====================

    def calculate_slope_profile(self, signal: np.ndarray, distances: np.ndarray) -> np.ndarray:
        """
        计算信号斜率剖面 d[ln(X·r²)]/dr（v5：扩大窗口降低局部敏感性）

        Args:
            signal: 预处理后的信号剖面
            distances: 距离数组 (km)

        Returns:
            slope: 斜率剖面数组
        """
        n = len(signal)
        X_clean = self.preprocess_signal(signal)

        # 计算修正信号 X·r²
        r_km = distances
        X_r2 = X_clean * (r_km ** 2)

        # 避免log(0)
        X_r2 = np.maximum(X_r2, 1e-10)

        # 计算对数信号
        log_X_r2 = np.log(X_r2)

        # 计算斜率（v5：扩大窗口从3到11，降低局部敏感性）
        slope = np.zeros(n)
        window = 11  # v5修改：从window=3扩大到11门
        for i in range(window, n - window):
            # 线性拟合局部区域获取斜率
            local_r = r_km[i-window:i+window+1]
            local_log = log_X_r2[i-window:i+window+1]
            if len(local_r) > 2 and np.std(local_log) > 1e-10:
                # 简单差分斜率
                slope[i] = (local_log[-1] - local_log[0]) / (local_r[-1] - local_r[0])
            else:
                slope[i] = 0.0

        return slope

    def detect_signal_discontinuities(self, signal: np.ndarray, distances: np.ndarray,
                                       gradient_threshold: float = 0.5,
                                       slope_threshold: float = 0.3) -> List[int]:
        """
        检测信号突变点

        Args:
            signal: 单角度信号剖面
            distances: 距离数组
            gradient_threshold: 信号梯度突变阈值（相对变化）
            slope_threshold: 斜率突变阈值

        Returns:
            mutation_indices: 突变点距离门索引列表
        """
        n = len(signal)
        X_clean = self.preprocess_signal(signal)

        mutation_indices = []

        # 1. 信号梯度突变检测
        for i in range(5, n - 5):
            if X_clean[i] > 1e-8:
                # 计算相对梯度变化
                local_mean = np.mean(X_clean[max(0, i-5):i])
                if local_mean > 1e-8:
                    relative_change = abs(X_clean[i] - local_mean) / local_mean
                    if relative_change > gradient_threshold:
                        # 验证：前后区域平均值差异
                        before_mean = np.mean(X_clean[max(0, i-10):i])
                        after_mean = np.mean(X_clean[i:min(n, i+10)])
                        if before_mean > 1e-8 and after_mean > 1e-8:
                            if abs(after_mean - before_mean) / before_mean > gradient_threshold:
                                mutation_indices.append(i)

        # 2. 斜率突变检测
        slope = self.calculate_slope_profile(signal, distances)
        slope_std = np.std(slope[5:n-5])
        if slope_std > 1e-10:
            for i in range(10, n - 10):
                # 检测斜率突变：当前斜率绝对值显著大于背景
                if abs(slope[i]) > slope_threshold or abs(slope[i]) > 3 * slope_std:
                    # 避免重复添加
                    if i not in mutation_indices:
                        # 检查是否为真正的突变（前后斜率差异）
                        before_slope_mean = np.mean(np.abs(slope[max(0, i-10):i]))
                        after_slope_mean = np.mean(np.abs(slope[i:min(n, i+10)]))
                        if abs(after_slope_mean - before_slope_mean) > 2 * slope_std:
                            mutation_indices.append(i)

        # 3. 合并相邻突变点（距离<5门视为同一突变区）
        if len(mutation_indices) > 1:
            merged = []
            current_group = [mutation_indices[0]]
            for idx in mutation_indices[1:]:
                if idx - current_group[-1] < 5:
                    current_group.append(idx)
                else:
                    # 取组中心作为突变点
                    merged.append(int(np.mean(current_group)))
                    current_group = [idx]
            merged.append(int(np.mean(current_group)))
            mutation_indices = merged

        return mutation_indices

    def calculate_boundary_from_slope(self, signal: np.ndarray, distances: np.ndarray,
                                       ref_idx: int, S: float,
                                       alpha_reasonable_range: Tuple[float, float] = (0.001, 0.5)) -> Tuple[float, float]:
        """
        使用斜率法估算边界值（改进版v6：放宽异常检测阈值）

        基于公式：slope = d[ln(X·r²)]/dr ≈ -2α（在稳定区假设下）

        Args:
            signal: 信号剖面
            distances: 距离数组
            ref_idx: 参考点索引
            S: 消光-后向散射比
            alpha_reasonable_range: alpha合理范围（v6放宽至0.001-0.5）

        Returns:
            (alpha_ref, beta_ref): 参考点处的边界值
        """
        X_clean = self.preprocess_signal(signal)

        # 在参考点附近计算平均斜率（v5：扩大窗口降低局部敏感性）
        window = 11  # v5修改：从window=5扩大到11门
        start_idx = max(0, ref_idx - window)
        end_idx = min(len(signal), ref_idx + window + 1)

        # 计算修正信号的对数
        r_km = distances[start_idx:end_idx]
        X_local = X_clean[start_idx:end_idx]
        X_r2 = X_local * (r_km ** 2)
        X_r2 = np.maximum(X_r2, 1e-10)
        log_X_r2 = np.log(X_r2)

        # 线性拟合获取斜率
        if len(r_km) > 2 and np.std(log_X_r2) > 1e-10:
            slope = (log_X_r2[-1] - log_X_r2[0]) / (r_km[-1] - r_km[0])
        else:
            slope = 0.0

        # 斜率法估算alpha
        alpha_estimated = -slope / 2.0

        # ===== 异常值检测与修正（v6放宽阈值） =====
        # 在参考点附近计算平均斜率（v5：扩大窗口从5到11，降低局部敏感性）
        window = 11  # v5修改：从window=5扩大到11门
        if alpha_estimated < alpha_reasonable_range[0] or alpha_estimated > alpha_reasonable_range[1]:
            # 异常值：使用中间值作为默认值
            alpha_estimated = 0.05  # 默认值，对应中等污染水平

        # 物理约束（v6放宽至0.001-0.5）
        alpha_estimated = np.clip(alpha_estimated, 0.001, 0.5)

        # 添加分子消光贡献
        alpha_ref = alpha_estimated + self.alpha_mol_km

        # 计算beta
        beta_aer = alpha_estimated / S
        beta_ref = beta_aer + self.beta_mol

        return alpha_ref, beta_ref

    def find_valid_signal_range(self, signal: np.ndarray) -> Tuple[int, int]:
        """
        找到有效信号范围（考虑遮挡）

        Args:
            signal: 信号剖面（可能含NaN）

        Returns:
            (valid_start, valid_end): 有效信号起始和终止索引
        """
        n = len(signal)
        nan_mask = np.isnan(signal)

        # 找到第一个NaN的位置（遮挡起始）
        first_nan = -1
        for i in range(n):
            if nan_mask[i]:
                first_nan = i
                break

        if first_nan < 0:
            # 无遮挡，全范围有效
            return 10, n - 10
        elif first_nan < 20:
            # 遮挡起始太近，有效信号不足
            return 5, min(first_nan - 2, 15)
        else:
            # 有效信号范围
            return 10, min(first_nan - 2, n - 10)

    def run_inversion_slope_method(self, signal: np.ndarray, distances: np.ndarray,
                                    S: float, k_pm25: float) -> Tuple[np.ndarray, Dict]:
        """
        使用斜率法进行Fernald反演（适用于无突变点的非站点角度）

        Args:
            signal: 单角度信号剖面
            distances: 距离数组
            S: 消光-后向散射比
            k_pm25: PM2.5质量消光效率

        Returns:
            (alpha_profile, info): 反演结果和参数信息
        """
        # 确定有效信号范围
        valid_start, valid_end = self.find_valid_signal_range(signal)

        if valid_end - valid_start < 15:
            # 有效信号过短，返回NaN剖面
            n = len(signal)
            return np.full(n, np.nan), {'valid': False, 'reason': '有效信号不足'}

        # 在有效范围内找参考点（统一搜索区间75%-95%）
        n = len(signal)
        X_clean = self.preprocess_signal(signal)

        # 搜索范围限制在有效信号区的75%-95%（统一修改）
        search_start = max(valid_start, int(valid_start + (valid_end - valid_start) * 0.75))
        search_end = min(valid_end, int(valid_start + (valid_end - valid_start) * 0.95))

        if search_end - search_start < 10:
            search_start = valid_start + max(0, (valid_end - valid_start) // 3)
            search_end = valid_end

        # 找稳定性最好的点作为参考点
        best_idx = search_start
        best_cv = np.inf
        window = 9  # v5修改：从window=5扩大到9门，提高参考点稳定性

        for idx in range(search_start, search_end):
            win = X_clean[max(0, idx-window):min(n, idx+window+1)]
            valid = win[win > 1e-5]
            if len(valid) < 3:
                continue
            mean_val = np.mean(valid)
            std_val = np.std(valid)
            cv = std_val / mean_val if mean_val > 0 else np.inf
            if cv < best_cv:
                best_cv = cv
                best_idx = idx

        ref_idx = best_idx

        # 使用斜率法估算边界值
        alpha_ref, beta_ref = self.calculate_boundary_from_slope(signal, distances, ref_idx, S)

        # 执行Fernald积分（仅在有效范围内）
        alpha_profile = np.full(n, np.nan)

        # 有效范围内的积分
        valid_signal = signal[valid_start:valid_end]
        valid_distances = distances[valid_start:valid_end]
        valid_alpha = self.fernald_backward(valid_signal, valid_distances, S,
                                             ref_idx - valid_start, alpha_ref, beta_ref)

        alpha_profile[valid_start:valid_end] = valid_alpha

        info = {
            'valid': True,
            'ref_idx': ref_idx,
            'ref_dist': float(distances[ref_idx]),
            'alpha_ref': float(alpha_ref),
            'valid_range': (valid_start, valid_end),
            'method': 'slope_method'
        }

        return alpha_profile, info

    def run_inversion_segmented(self, signal: np.ndarray, distances: np.ndarray,
                                 S: float, k_pm25: float,
                                 mutation_indices: List[int]) -> Tuple[np.ndarray, Dict]:
        """
        分段Fernald反演（适用于有多个突变点的非站点角度）

        Args:
            signal: 单角度信号剖面
            distances: 距离数组
            S: 消光-后向散射比
            k_pm25: PM2.5质量消光效率
            mutation_indices: 突变点索引列表

        Returns:
            (alpha_profile, info): 反演结果和参数信息
        """
        n = len(signal)

        # 确定有效信号范围
        valid_start, valid_end = self.find_valid_signal_range(signal)

        # 过滤掉有效范围外的突变点
        mutation_indices = [idx for idx in mutation_indices
                           if valid_start < idx < valid_end]

        if len(mutation_indices) == 0:
            # 无突变点，使用斜率法单段处理
            return self.run_inversion_slope_method(signal, distances, S, k_pm25)

        # 分段边界设置（突变点前后各2门作为缓冲区）
        buffer = 2
        segments = []

        # 第一段：从有效起点到第一个突变点前
        first_mutation = mutation_indices[0]
        if first_mutation - buffer > valid_start + 10:
            segments.append((valid_start, first_mutation - buffer))

        # 中间段：各突变点之间
        for i in range(len(mutation_indices) - 1):
            seg_start = mutation_indices[i] + buffer
            seg_end = mutation_indices[i + 1] - buffer
            if seg_end - seg_start > 10:
                segments.append((seg_start, seg_end))

        # 最后一段：从最后一个突变点到有效终点
        last_mutation = mutation_indices[-1]
        if valid_end - buffer > last_mutation + buffer + 10:
            segments.append((last_mutation + buffer, valid_end))

        if len(segments) == 0:
            # 无有效分段，使用斜率法
            return self.run_inversion_slope_method(signal, distances, S, k_pm25)

        # 按距离从远到近处理各段
        segments_sorted = sorted(segments, key=lambda x: x[1], reverse=True)

        alpha_profile = np.full(n, np.nan)
        segment_info = []

        prev_alpha_boundary = None  # 前一段的边界alpha值

        for seg_idx, (seg_start, seg_end) in enumerate(segments_sorted):
            seg_signal = signal[seg_start:seg_end]
            seg_distances = distances[seg_start:seg_end]
            seg_n = len(seg_signal)

            if seg_n < 10:
                continue

            # 参考点选择：段内稳定性最好的点（统一搜索区间75%-95%）
            X_clean = self.preprocess_signal(seg_signal)
            search_start = int(seg_n * 0.75)
            search_end = int(seg_n * 0.95)

            best_idx = search_start
            best_cv = np.inf
            window = 7  # v5修改：从window=3扩大到7门，提高分段内参考点稳定性

            for idx in range(search_start, max(search_start, search_end)):
                win = X_clean[max(0, idx-window):min(seg_n, idx+window+1)]
                valid = win[win > 1e-5]
                if len(valid) < 2:
                    continue
                mean_val = np.mean(valid)
                std_val = np.std(valid)
                cv = std_val / mean_val if mean_val > 0 else np.inf
                if cv < best_cv:
                    best_cv = cv
                    best_idx = idx

            ref_idx_local = best_idx

            # 边界值确定
            if seg_idx == 0:  # 最远段：使用斜率法
                alpha_ref, beta_ref = self.calculate_boundary_from_slope(
                    seg_signal, seg_distances, ref_idx_local, S)
            else:  # 其他段：继承远端段的边界值
                if prev_alpha_boundary is not None:
                    alpha_ref = prev_alpha_boundary
                    beta_aer = (alpha_ref - self.alpha_mol_km) / S
                    beta_ref = beta_aer + self.beta_mol
                else:
                    # fallback到斜率法
                    alpha_ref, beta_ref = self.calculate_boundary_from_slope(
                        seg_signal, seg_distances, ref_idx_local, S)

            # 执行段内Fernald积分
            seg_alpha = self.fernald_backward(seg_signal, seg_distances, S,
                                              ref_idx_local, alpha_ref, beta_ref)

            # 存储段结果
            alpha_profile[seg_start:seg_end] = seg_alpha

            # 记录段边界alpha值（用于下一段）
            # 取段起始位置的alpha作为下一段的边界值
            if seg_idx == 0 and len(seg_alpha) > 0:
                prev_alpha_boundary = seg_alpha[0] if not np.isnan(seg_alpha[0]) else alpha_ref

            segment_info.append({
                'range': (seg_start, seg_end),
                'ref_idx': seg_start + ref_idx_local,
                'alpha_ref': alpha_ref
            })

        # 段间缓冲区线性插值填充（v6改进）
        for mutation_idx in mutation_indices:
            if valid_start < mutation_idx < valid_end:
                # 缓冲区范围：突变点前后各buffer门
                left_end = mutation_idx - buffer
                right_start = mutation_idx + buffer

                # 获取左右端点的有效值
                left_val = alpha_profile[left_end] if left_end >= valid_start else np.nan
                right_val = alpha_profile[right_start] if right_start < valid_end else np.nan

                # 如果两端都有有效值，进行线性插值
                if not np.isnan(left_val) and not np.isnan(right_val):
                    for i in range(left_end + 1, right_start):
                        t = (i - left_end) / (right_start - left_end)
                        alpha_profile[i] = left_val + t * (right_val - left_val)
                elif not np.isnan(left_val):
                    # 只有左端有效，向右延伸
                    for i in range(left_end + 1, right_start):
                        alpha_profile[i] = left_val
                elif not np.isnan(right_val):
                    # 只有右端有效，向左延伸
                    for i in range(left_end + 1, right_start):
                        alpha_profile[i] = right_val

        info = {
            'valid': True,
            'method': 'segmented',
            'n_segments': len(segments_sorted),
            'mutations': mutation_indices,
            'valid_range': (valid_start, valid_end),
            'segments': segment_info
        }

        return alpha_profile, info

    def run_inversion_non_station(self, signal: np.ndarray, distances: np.ndarray,
                                   S: float, k_pm25: float) -> Tuple[np.ndarray, Dict]:
        """
        非站点角度区域的统一反演接口

        根据配置参数USE_SEGMENTED_INVERSION决定处理方式：
        - True: 自动判断是否需要分段处理（有突变点则分段，无则斜率法）
        - False: 强制使用斜率法单段处理（不检测突变点）

        Args:
            signal: 单角度信号剖面
            distances: 距离数组
            S: 消光-后向散射比
            k_pm25: PM2.5质量消光效率

        Returns:
            (alpha_profile, info): 反演结果和参数信息
        """
        if USE_SEGMENTED_INVERSION:
            # 模式1：自动判断是否需要分段处理
            # 检测突变点
            mutation_indices = self.detect_signal_discontinuities(signal, distances)

            if len(mutation_indices) == 0:
                # 无突变点，斜率法单段处理
                return self.run_inversion_slope_method(signal, distances, S, k_pm25)
            else:
                # 有突变点，分段处理
                return self.run_inversion_segmented(signal, distances, S, k_pm25, mutation_indices)
        else:
            # 模式2：强制使用斜率法单段处理（不检测突变点）
            return self.run_inversion_slope_method(signal, distances, S, k_pm25)

    def calculate_alpha_slope_at_station(self, signal_column: np.ndarray,
                                          distances: np.ndarray, S: float,
                                          station_idx: int) -> Tuple[float, Dict]:
        """
        在站点距离门位置使用斜率法估算alpha（用于校正因子计算）

        与站点PM反推法对比，量化斜率法的系统偏差。

        Args:
            signal_column: 单角度信号剖面
            distances: 距离数组 (km)
            S: 消光-后向散射比
            station_idx: 站点距离门索引

        Returns:
            (alpha_slope_aer, info): 斜率法估算的气溶胶消光系数和信息字典
        """
        # 在站点附近找参考点
        ref_idx = self.find_reference_point(signal_column, distances, station_idx)

        # 使用斜率法估算边界值
        alpha_ref, beta_ref = self.calculate_boundary_from_slope(
            signal_column, distances, ref_idx, S
        )

        # 从alpha_ref提取气溶胶部分（去除分子消光）
        alpha_slope_aer = alpha_ref - self.alpha_mol_km
        alpha_slope_aer = max(alpha_slope_aer, 0.0)  # 确保非负

        info = {
            'ref_idx': ref_idx,
            'ref_dist': float(distances[ref_idx]),
            'alpha_total': alpha_ref,
            'alpha_slope_aer': alpha_slope_aer,
        }

        return alpha_slope_aer, info

    def calculate_alpha_slope_for_profile(self, signal_column: np.ndarray,
                                           distances: np.ndarray, S: float) -> Tuple[float, Dict]:
        """
        对完整信号剖面使用斜率法估算alpha（用于非站点区域校正）

        Args:
            signal_column: 单角度信号剖面
            distances: 距离数组 (km)
            S: 消光-后向散射比

        Returns:
            (alpha_slope_aer, info): 斜率法估算的气溶胶消光系数和信息字典
        """
        # 使用全局参考点搜索
        ref_idx = self.find_reference_point_global(signal_column, distances)

        # 使用斜率法估算边界值
        alpha_ref, beta_ref = self.calculate_boundary_from_slope(
            signal_column, distances, ref_idx, S
        )

        # 从alpha_ref提取气溶胶部分（去除分子消光）
        alpha_slope_aer = alpha_ref - self.alpha_mol_km
        alpha_slope_aer = max(alpha_slope_aer, 0.0)

        info = {
            'ref_idx': ref_idx,
            'ref_dist': float(distances[ref_idx]),
            'alpha_total': alpha_ref,
            'alpha_slope_aer': alpha_slope_aer,
        }

        return alpha_slope_aer, info


# ==================== 神经网络定义 ====================

class SignalCNN(torch.nn.Module):
    """雷达信号CNN特征提取器"""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(1, 32, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(32),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2, 2),
            torch.nn.Conv2d(32, 64, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(64),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2, 2),
            torch.nn.Conv2d(64, 128, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(128),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d((5, 10))
        )
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(128 * 5 * 10, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class CombinedActor(torch.nn.Module):
    """Actor网络 - 输出三个参数"""

    def __init__(self, station_dim: int = STATION_FEATURE_DIM):
        super().__init__()

        self.signal_cnn = SignalCNN()

        self.station_fc = torch.nn.Sequential(
            torch.nn.Linear(station_dim, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 128),
            torch.nn.ReLU()
        )

        self.station_S_fc = torch.nn.Sequential(
            torch.nn.Linear(station_dim, 64),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(64, 64),
            torch.nn.ReLU()
        )

        self.fusion = torch.nn.Sequential(
            torch.nn.Linear(256 + 128, 512),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(512, 256),
            torch.nn.ReLU()
        )

        self.fusion_S_aux = torch.nn.Sequential(
            torch.nn.Linear(256, 64),
            torch.nn.ReLU()
        )

        # S输出头
        self.S_head = torch.nn.Sequential(
            torch.nn.Linear(64 + 64, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 1)
        )

        # k值输出头（输出k_pm25和k_pm10）
        self.k_head = torch.nn.Sequential(
            torch.nn.Linear(256, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 32),
            torch.nn.ReLU()
        )
        self.k_output = torch.nn.Linear(32, 2)

    def forward(self, signal, station_features):
        signal_feat = self.signal_cnn(signal)
        station_feat = self.station_fc(station_features)
        station_S_feat = self.station_S_fc(station_features)

        combined = torch.cat([signal_feat, station_feat], dim=1)
        fused = self.fusion(combined)

        fusion_S_aux = self.fusion_S_aux(fused)
        S_input = torch.cat([station_S_feat, fusion_S_aux], dim=1)
        S_mu = torch.tanh(self.S_head(S_input))

        k_out = self.k_head(fused)
        k_mu = torch.tanh(self.k_output(k_out))

        # 输出三个参数：[S, k_pm25, k_pm10]
        mu = torch.cat([S_mu, k_mu], dim=1)

        return mu


# ==================== 网格化反演器 ====================

class GridInverter:
    """网格化反演器（改进版v5：三级区域划分 + 过渡区加权融合）"""

    # 三级区域划分（解决过渡区alpha异常高值问题）
    STATION_CORE_RANGE = 5.0        # 站点核心区：±5°（使用站点PM反推边界值）
    STATION_TRANSITION_RANGE = 10.0  # 过渡区边界：±10°（过渡区±5°~±10°使用加权融合）

    def __init__(self, model_type: str = 'rl'):
        """
        Args:
            model_type: 'pretrain' 或 'rl'
        """
        self.model_type = model_type
        self.model_pretrain = None
        self.model_a = None
        self.model_b = None

        self.fernald = FernaldInversionEngine()

        # 网格参数
        self.distances = np.linspace(0, RADAR_RANGE, DISTANCE_GATES)
        self.angles = np.linspace(ANGLE_MIN, ANGLE_MAX, ANGLE_GATES)

        # 站点特征缓存
        self.station_features_A = None  # 东阳环保大楼特征
        self.station_features_B = None  # 广厦学院特征
        self.station_pm25_A = None      # 东阳环保大楼PM2.5
        self.station_pm25_B = None      # 广厦学院PM2.5
        self.station_pm10_A = None
        self.station_pm10_B = None
        self.station_alpha_A = None     # 东阳环保大楼反演alpha
        self.station_alpha_B = None     # 广厦学院反演alpha

        # 站点精调k值缓存（新增）
        self.k_pm25_A_refined = None
        self.k_pm10_A_refined = None
        self.k_pm25_B_refined = None
        self.k_pm10_B_refined = None
        self.S_A_refined = None
        self.S_B_refined = None

        self.normalization = {}

        # 校正因子缓存（新增：斜率法系统偏差校正）
        self.correction_ratio_A = 1.0
        self.correction_ratio_B = 1.0
        self.correction_ratio_avg = 1.0

        self.output_dir = OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)

        # 站点角度信息（新增）
        self.station_angle_info = None

    def load_models(self) -> bool:
        """加载模型"""
        print("\n" + "=" * 60)
        print("加载模型")
        print("=" * 60)

        if self.model_type == 'pretrain':
            print("模型类型: 预监督模型（统一模型，通过输入不同站点特征区分区域）")
            self.model_pretrain = CombinedActor().to(device)

            if os.path.exists(PRETRAINED_MODEL_FILE):
                self.model_pretrain.load_state_dict(
                    torch.load(PRETRAINED_MODEL_FILE, map_location=device)
                )
                print(f"[OK] 加载预监督模型: {PRETRAINED_MODEL_FILE}")
            else:
                print(f"[错误] 预监督模型不存在")
                return False

            self.model_pretrain.eval()

        elif self.model_type == 'rl':
            print("模型类型: 强化学习模型（区域专用模型）")
            self.model_a = CombinedActor().to(device)
            self.model_b = CombinedActor().to(device)

            loaded = False

            if os.path.exists(MODEL_A_FILE):
                self.model_a.load_state_dict(torch.load(MODEL_A_FILE, map_location=device))
                print(f"[OK] 加载区域A模型: {MODEL_A_FILE}")
                loaded = True
            elif os.path.exists(PRETRAINED_MODEL_FILE):
                self.model_a.load_state_dict(torch.load(PRETRAINED_MODEL_FILE, map_location=device))
                print(f"[备选] 区域A使用预监督模型")
                loaded = True

            if os.path.exists(MODEL_B_FILE):
                self.model_b.load_state_dict(torch.load(MODEL_B_FILE, map_location=device))
                print(f"[OK] 加载区域B模型: {MODEL_B_FILE}")
            elif os.path.exists(PRETRAINED_MODEL_FILE):
                self.model_b.load_state_dict(torch.load(PRETRAINED_MODEL_FILE, map_location=device))
                print(f"[备选] 区域B使用预监督模型")

            if not loaded:
                return False

            self.model_a.eval()
            self.model_b.eval()

        return True

    def load_station_data_for_time(self, time: datetime) -> bool:
        """
        加载特定时刻的站点数据

        Returns:
            是否成功加载站点数据
        """
        if not os.path.exists(PROCESSED_DATA_FILE):
            return False

        with open(PROCESSED_DATA_FILE, 'rb') as f:
            data_dict = pickle.load(f)

        processed_data = data_dict.get('data', [])
        self.normalization = data_dict.get('normalization', {})

        # 查找该时刻两个站点的数据
        for record in processed_data:
            if record.get('time') == time:
                station_name = record.get('station_name')

                if station_name == '东阳环保大楼':
                    self.station_features_A = record.get('station_features')
                    self.station_pm25_A = record.get('PM25')
                    self.station_pm10_A = record.get('PM10')
                    self.sector_signal_A = record.get('sector_signal')

                elif station_name == '广厦学院':
                    self.station_features_B = record.get('station_features')
                    self.station_pm25_B = record.get('PM25')
                    self.station_pm10_B = record.get('PM10')
                    self.sector_signal_B = record.get('sector_signal')

        # 检查是否都加载成功
        success = (self.station_features_A is not None and
                   self.station_features_B is not None)

        if success:
            print(f"[OK] 加载站点特征: 东阳环保大楼PM2.5={self.station_pm25_A}, 广厦学院PM2.5={self.station_pm25_B}")

        return success

    # ==================== 新增：站点角度识别（三级区域划分） ====================

    def identify_station_angles(self) -> Dict:
        """
        识别站点对应的角度索引（三级区域划分v5）

        区域划分：
        - 核心区：站点方位角±STATION_CORE_RANGE（±5°）→ 使用站点PM反推边界值
        - 过渡区：核心区边界到±STATION_TRANSITION_RANGE（±5°~±10°）→ 使用加权融合
        - 非站点区：其他角度 → 使用斜率法（带异常检测）

        Returns:
            {
                'A_station_indices': 站点A核心角度索引集合,
                'B_station_indices': 站点B核心角度索引集合,
                'A_transition_indices': 站点A过渡角度索引集合,
                'B_transition_indices': 站点B过渡角度索引集合,
                'overlap_indices': 重叠区域角度索引集合,
                'center_A_idx': 站点A中心角度索引,
                'center_B_idx': 站点B中心角度索引,
                'all_protected_indices': 所有需要保护的角度索引（核心+过渡）,
                'A_core_range': 站点A核心区角度范围,
                'B_core_range': 站点B核心区角度范围,
                'A_transition_range': 站点A过渡区角度范围,
                'B_transition_range': 站点B过渡区角度范围,
            }
        """
        # 站点方位角
        azimuth_A = STATIONS['东阳环保大楼']['azimuth']  # 151.964°
        azimuth_B = STATIONS['广厦学院']['azimuth']      # 209.597°

        # 核心区角度范围（±5°）
        A_core_min = azimuth_A - self.STATION_CORE_RANGE
        A_core_max = azimuth_A + self.STATION_CORE_RANGE
        B_core_min = azimuth_B - self.STATION_CORE_RANGE
        B_core_max = azimuth_B + self.STATION_CORE_RANGE

        # 过渡区角度范围（±5°~±10°）
        A_trans_inner_min = A_core_min  # 过渡区内边界=核心区外边界
        A_trans_inner_max = A_core_max
        A_trans_outer_min = azimuth_A - self.STATION_TRANSITION_RANGE  # 过渡区外边界
        A_trans_outer_max = azimuth_A + self.STATION_TRANSITION_RANGE

        B_trans_inner_min = B_core_min
        B_trans_inner_max = B_core_max
        B_trans_outer_min = azimuth_B - self.STATION_TRANSITION_RANGE
        B_trans_outer_max = azimuth_B + self.STATION_TRANSITION_RANGE

        # 找角度索引
        A_core_indices = set()
        B_core_indices = set()
        A_transition_indices = set()
        B_transition_indices = set()
        center_A_idx = None
        center_B_idx = None

        min_dist_A = float('inf')
        min_dist_B = float('inf')

        for angle_idx, angle in enumerate(self.angles):
            # 核心区判断
            if A_core_min <= angle <= A_core_max:
                A_core_indices.add(angle_idx)
            elif A_trans_outer_min <= angle < A_core_min or A_core_max < angle <= A_trans_outer_max:
                # 过渡区：在核心区外但在±10°范围内
                A_transition_indices.add(angle_idx)

            if B_core_min <= angle <= B_core_max:
                B_core_indices.add(angle_idx)
            elif B_trans_outer_min <= angle < B_core_min or B_core_max < angle <= B_trans_outer_max:
                B_transition_indices.add(angle_idx)

            # 找最接近站点中心的角度索引
            dist_A = abs(angle - azimuth_A)
            dist_A = min(dist_A, 360 - dist_A)  # 处理角度循环
            if dist_A < min_dist_A:
                min_dist_A = dist_A
                center_A_idx = angle_idx

            dist_B = abs(angle - azimuth_B)
            dist_B = min(dist_B, 360 - dist_B)
            if dist_B < min_dist_B:
                min_dist_B = dist_B
                center_B_idx = angle_idx

        # 重叠区域
        overlap_indices = A_core_indices.intersection(B_core_indices)

        # 所有需要保护的角度（核心区+过渡区）
        all_protected = A_core_indices.union(B_core_indices).union(A_transition_indices).union(B_transition_indices)

        station_angle_info = {
            'A_station_indices': A_core_indices,
            'B_station_indices': B_core_indices,
            'A_transition_indices': A_transition_indices,
            'B_transition_indices': B_transition_indices,
            'overlap_indices': overlap_indices,
            'center_A_idx': center_A_idx,
            'center_B_idx': center_B_idx,
            'all_protected_indices': all_protected,
            'A_core_range': (A_core_min, A_core_max),
            'B_core_range': (B_core_min, B_core_max),
            'A_transition_range': ((A_trans_outer_min, A_core_min), (A_core_max, A_trans_outer_max)),
            'B_transition_range': ((B_trans_outer_min, B_core_min), (B_core_max, B_trans_outer_max)),
            'azimuth_A': azimuth_A,
            'azimuth_B': azimuth_B,
        }

        self.station_angle_info = station_angle_info

        print(f"\n[站点角度识别（三级区域划分v5）]")
        print(f"  站点A(东阳环保大楼): 方位角={azimuth_A}°")
        print(f"    核心区(±5°): [{A_core_min:.1f}, {A_core_max:.1f}]° → {len(A_core_indices)} 个角度门 → PM反推边界值")
        print(f"    过渡区(±5°~±10°): [{A_trans_outer_min:.1f}, {A_core_min:.1f}]° & [{A_core_max:.1f}, {A_trans_outer_max:.1f}]° → {len(A_transition_indices)} 个角度门 → 加权融合")
        print(f"    中心索引: {center_A_idx}")
        print(f"  站点B(广厦学院): 方位角={azimuth_B}°")
        print(f"    核心区(±5°): [{B_core_min:.1f}, {B_core_max:.1f}]° → {len(B_core_indices)} 个角度门 → PM反推边界值")
        print(f"    过渡区(±5°~±10°): [{B_trans_outer_min:.1f}, {B_core_min:.1f}]° & [{B_core_max:.1f}, {B_trans_outer_max:.1f}]° → {len(B_transition_indices)} 个角度门 → 加权融合")
        print(f"    中心索引: {center_B_idx}")
        if overlap_indices:
            print(f"  重叠角度数: {len(overlap_indices)}")
        print(f"  总保护角度数（核心+过渡）: {len(all_protected)}")

        return station_angle_info

    def get_region_for_angle(self, angle: float) -> str:
        """判断角度所属区域"""
        in_a = REGION_A['min'] <= angle <= REGION_A['max']
        in_b = REGION_B['min'] <= angle <= REGION_B['max']

        if in_a and in_b:
            return 'AB'
        elif in_a:
            return 'A'
        elif in_b:
            return 'B'
        return 'other'

    # ==================== 新增辅助函数：物理权重计算 ====================

    def calc_geo_weight(self, angle: float, region_center: float,
                        lambda_distance: float = 30.0) -> float:
        """
        计算几何距离权重（指数衰减模型）

        Args:
            angle: 当前角度
            region_center: 区域中心角度
            lambda_distance: 衰减参数，默认30°

        Returns:
            距离权重 (0~1)
        """
        dist = abs(angle - region_center)
        dist = min(dist, 360 - dist)  # 处理角度循环

        # 指数衰减
        W_geo = np.exp(-dist / lambda_distance)

        return W_geo

    def calc_wind_weight(self, current_angle: float, station_azimuth: float,
                         wind_direction: float, wind_speed: float) -> float:
        """
        计算风向传输权重

        物理意义: 风从站点吹向当前角度 → 站点权重高

        Args:
            current_angle: 当前雷达扫描角度
            station_azimuth: 站点方位角
            wind_direction: 风向（风来向角度）
            wind_speed: 风速

        Returns:
            风向权重 (0.2~1.0)
        """
        if wind_speed <= 0 or wind_direction < 0:
            return 0.5  # 无风时等权重

        # 风去向（污染物传输方向）
        wind_to = (wind_direction + 180) % 360

        # 站点到当前角度的方位
        transport_angle = (current_angle - station_azimuth + 360) % 360

        # 风去向与传输方向的一致性
        angle_diff = abs(wind_to - transport_angle)
        angle_diff = min(angle_diff, 360 - angle_diff)

        # 一致性权重：0°差→1.0, 180°差→0.2
        consistency = 1.0 - angle_diff / 180 * 0.8

        # 风速修正
        wind_factor = min(wind_speed / 3.0, 1.0)  # 3m/s为基准

        W_wind = wind_factor * consistency + (1 - wind_factor) * 0.5

        return W_wind

    def calc_signal_weight(self, signal_column: np.ndarray,
                           sector_signal: np.ndarray) -> float:
        """
        计算信号相似度权重

        Args:
            signal_column: 当前角度信号列 (250,)
            sector_signal: 扇形区域信号 (250, N)

        Returns:
            信号相似度权重 (0.1~1.0)
        """
        # 扇形信号平均（使用nanmean处理NaN）
        sector_mean = np.nanmean(sector_signal, axis=1)
        # 填充全NaN行
        nan_rows = np.isnan(sector_mean)
        if np.any(nan_rows):
            valid_mean = sector_mean[~nan_rows]
            if len(valid_mean) > 0:
                fill_value = np.min(valid_mean[valid_mean > 1e-10])
            else:
                fill_value = 1e-10
            sector_mean[nan_rows] = fill_value

        # 确保信号有效
        if np.std(signal_column) < 1e-10 or np.std(sector_mean) < 1e-10:
            return 0.5

        # 相关系数
        try:
            corr = np.corrcoef(signal_column, sector_mean)[0, 1]
            if np.isnan(corr):
                corr = 0.0
        except:
            corr = 0.0

        # 转换为权重
        W_signal = 0.5 + 0.5 * corr
        W_signal = max(W_signal, 0.1)

        return W_signal

    def calc_region_weight(self, angle: float, region_min: float,
                           region_max: float) -> float:
        """
        计算区域归属权重

        Args:
            angle: 当前角度
            region_min: 区域最小角度
            region_max: 区域最大角度

        Returns:
            区域权重 (0~1)
        """
        if region_min <= angle <= region_max:
            return 1.0  # 区域内强制高权重
        else:
            # 区域外：距离衰减
            dist_to_min = abs(angle - region_min)
            dist_to_max = abs(angle - region_max)
            dist = min(dist_to_min, dist_to_max, 360 - dist_to_min, 360 - dist_to_max)
            return np.exp(-dist / 15.0)  # 更快的衰减

    def calc_composite_weight(self, angle: float, angle_idx: int,
                               signal_column: np.ndarray,
                               station_azimuth: float, station_name: str,
                               wind_direction: float, wind_speed: float) -> float:
        """
        计算综合物理权重

        Args:
            angle: 当前角度
            angle_idx: 角度索引
            signal_column: 当前角度信号
            station_azimuth: 站点方位角
            station_name: 站点名称 ('A' 或 'B')
            wind_direction: 风向
            wind_speed: 风速

        Returns:
            综合权重
        """
        # 确定区域参数
        if station_name == 'A':
            region_center = REGION_A['center']
            region_min = REGION_A['min']
            region_max = REGION_A['max']
            sector_signal = self.sector_signal_A
        else:
            region_center = REGION_B['center']
            region_min = REGION_B['min']
            region_max = REGION_B['max']
            sector_signal = self.sector_signal_B

        # 1. 几何距离权重
        W_geo = self.calc_geo_weight(angle, region_center)

        # 2. 风向权重
        W_wind = self.calc_wind_weight(angle, station_azimuth,
                                         wind_direction, wind_speed)

        # 3. 信号相似度权重
        W_signal = self.calc_signal_weight(signal_column, sector_signal)

        # 4. 区域归属权重
        W_region = self.calc_region_weight(angle, region_min, region_max)

        # 综合权重
        W_total = W_geo * W_wind * W_signal * W_region

        return W_total

    # ==================== 新增辅助函数：站点k值微调 ====================

    def extract_single_angle_signal_for_refine(self, sector_signal: np.ndarray,
                                               station_azimuth: float,
                                               sector_width: float = 15.0) -> Tuple[np.ndarray, int]:
        """
        从扇形信号中提取站点位置单角度索引的信号

        Args:
            sector_signal: 扇形区域信号 (距离门数, 扇形角度门数)
            station_azimuth: 站点方位角（雷达角度，度）
            sector_width: 扇形区域总宽度（±度），默认±15°

        Returns:
            (单角度信号剖面, 单角度索引)

        物理意义：
        - 精调时使用站点位置单角度信号，与站点PM测量位置精确对应
        - 与HybridInference_08.py的改进保持一致
        """
        n_sector_angles = sector_signal.shape[1]  # 扇形角度门数

        # 计算扇形角度范围
        sector_min = station_azimuth - sector_width
        sector_max = station_azimuth + sector_width

        # 生成扇形角度数组
        sector_angles = np.linspace(sector_min, sector_max, n_sector_angles)

        # 找最接近站点方位角的单角度索引
        center_idx = np.argmin(np.abs(sector_angles - station_azimuth))

        # 提取单角度信号
        signal_single = sector_signal[:, center_idx]

        return signal_single, center_idx

    def refine_k_for_station(self, S: float, k_pm25: float, k_pm10: float,
                               sector_signal: np.ndarray,
                               station_dist: float,
                               station_azimuth: float,
                               true_pm25: float, true_pm10: float,
                               threshold: float = 0.1,
                               use_core_signal: bool = True) -> Tuple[float, float, float, Dict]:
        """
        站点k值微调（使用站点位置单角度信号）

        Args:
            S: 网络预测的S值
            k_pm25: 网络预测的k_pm25
            k_pm10: 网络预测的k_pm10
            sector_signal: 扇形区域信号 (250, N)
            station_dist: 站点距离
            station_azimuth: 站点方位角（雷达角度，度）
            true_pm25: 真实PM2.5
            true_pm10: 真实PM10
            threshold: 精调阈值（相对误差超过此值时精调）
            use_core_signal: 是否使用单角度信号（默认True）

        Returns:
            (S, k_pm25_refined, k_pm10_refined, info_dict)

        改进说明：
        - 使用站点位置单角度信号，而非整个扇形±15°平均
        - 与站点PM测量位置精确对应
        - 与HybridInference_08.py的改进保持一致
        """
        # 信号提取（使用站点位置单角度信号）
        if use_core_signal:
            signal_for_refine, center_idx = self.extract_single_angle_signal_for_refine(
                sector_signal, station_azimuth, sector_width=15.0
            )
            # 处理单角度信号中的NaN（该角度可能被遮挡）
            signal_for_refine = np.nan_to_num(signal_for_refine, nan=0.0)
            n_core_angles = 1  # 单角度
        else:
            # Fallback: 使用扇形平均（使用nanmean）
            signal_for_refine = np.nanmean(sector_signal, axis=1)
            # 填充全NaN行
            nan_rows = np.isnan(signal_for_refine)
            if np.any(nan_rows):
                valid_mean = signal_for_refine[~nan_rows]
                if len(valid_mean) > 0:
                    fill_value = np.min(valid_mean[valid_mean > 1e-10])
                else:
                    fill_value = 1e-10
                signal_for_refine[nan_rows] = fill_value
            n_core_angles = sector_signal.shape[1]

        # 执行Fernald反演（使用站点约束参考点，与HybridInference_08.py一致）
        try:
            station_idx = self.fernald.get_station_idx(self.distances, station_dist)
            ref_idx = self.fernald.find_reference_point(
                signal_for_refine, self.distances, station_idx
            )
            alpha_ref, beta_ref = self.fernald.calculate_boundary_from_pm(
                true_pm25, S, k_pm25
            )
            alpha_profile = self.fernald.fernald_backward(
                signal_for_refine, self.distances, S, ref_idx, alpha_ref, beta_ref
            )

            info = {
                'ref_idx': ref_idx,
                'ref_dist': float(self.distances[ref_idx]),
                'alpha_ref': float(alpha_ref),
            }

            # 提取站点距离处的alpha（±5门平均）
            window = 5
            alpha_site = np.mean(alpha_profile[max(0, station_idx-window):
                                               min(len(alpha_profile), station_idx+window+1)])

        except Exception as e:
            # 反演失败，返回原值
            return S, k_pm25, k_pm10, {'refined': False, 'error': str(e), 'n_core_angles': n_core_angles}

        # 计算预测PM
        pm25_pred = alpha_site * 1000.0 / k_pm25
        pm10_pred = alpha_site * 1000.0 / k_pm10

        # PM2.5误差判断与微调
        pm25_error = abs(pm25_pred - true_pm25) / max(true_pm25, 5.0)
        refined_pm25 = False

        if pm25_error > threshold:
            k_pm25_refined = alpha_site * 1000.0 / max(true_pm25, 1.0)
            k_pm25_refined = np.clip(k_pm25_refined,
                                     K_PM25_MIN * 0.5, K_PM25_MAX * 1.5)
            refined_pm25 = True
        else:
            k_pm25_refined = k_pm25

        # PM10误差判断与微调
        pm10_error = abs(pm10_pred - true_pm10) / max(true_pm10, 10.0)
        refined_pm10 = False

        if pm10_error > threshold:
            k_pm10_refined = alpha_site * 1000.0 / max(true_pm10, 1.0)
            k_pm10_refined = np.clip(k_pm10_refined,
                                     K_PM10_MIN * 0.5, K_PM10_MAX * 1.5)
            # 物理约束：k_pm10 ≤ k_pm25 * 0.85
            if k_pm10_refined > k_pm25_refined * 0.85:
                k_pm10_refined = k_pm25_refined * 0.85
            refined_pm10 = True
        else:
            k_pm10_refined = k_pm10

        info_dict = {
            'refined_pm25': refined_pm25,
            'refined_pm10': refined_pm10,
            'pm25_error': pm25_error,
            'pm10_error': pm10_error,
            'alpha_site': alpha_site,
            'alpha_ref': info.get('alpha_ref', 0.0),
            'ref_dist': info.get('ref_dist', 0.0),
            'alpha_profile': alpha_profile,  # 完整Fernald剖面，用于网格PM计算
            'pm25_pred': pm25_pred,
            'pm10_pred': pm10_pred,
            'n_core_angles': n_core_angles,  # 单角度时为1
            'use_core_signal': use_core_signal,  # 是否使用单角度信号
        }

        return S, k_pm25_refined, k_pm10_refined, info_dict

    # ==================== 新增：校正因子计算（斜率法系统偏差校正） ====================

    def calculate_correction_ratios(self, signal_A: np.ndarray, signal_B: np.ndarray,
                                     distances: np.ndarray, S_A: float, S_B: float,
                                     k_pm25_A: float, k_pm25_B: float,
                                     station_dist_A: float, station_dist_B: float,
                                     true_pm25_A: float, true_pm25_B: float) -> Dict:
        """
        计算站点A和B的校正因子（alpha_pm / alpha_slope）

        物理原理：
        - 站点PM反推法得到alpha_pm（真值）
        - 斜率法估算得到alpha_slope（存在系统偏差）
        - 校正因子 = alpha_pm / alpha_slope，用于校正非站点区域

        Args:
            signal_A: 站点A中心角度信号剖面
            signal_B: 站点B中心角度信号剖面
            distances: 距离数组
            S_A, S_B: 两站点的消光-后向散射比
            k_pm25_A, k_pm25_B: 两站点的PM2.5质量消光效率
            station_dist_A, station_dist_B: 两站点的距离 (km)
            true_pm25_A, true_pm25_B: 两站点的真实PM2.5浓度

        Returns:
            {
                'ratio_A': 站点A校正因子,
                'ratio_B': 站点B校正因子,
                'alpha_pm_A': 站点A PM反推alpha,
                'alpha_pm_B': 站点B PM反推alpha,
                'alpha_slope_A': 站点A斜率法alpha,
                'alpha_slope_B': 站点B斜率法alpha,
                'valid_A': 站点A校正因子是否有效,
                'valid_B': 站点B校正因子是否有效,
            }
        """
        # 校正因子合理范围
        RATIO_MIN = 1.0   # 校正因子最小值（斜率法不应高估）
        RATIO_MAX = 8.0   # 校正因子最大值（防止过度校正）
        DEFAULT_RATIO = 2.5  # 默认校正因子（当斜率法失效时使用）

        # ===== 站点A: PM反推法（真值）=====
        alpha_pm_A = true_pm25_A * k_pm25_A / 1000.0
        alpha_pm_A = np.clip(alpha_pm_A, 0.01, 0.35)

        # ===== 站点A: 斜率法估算 =====
        station_idx_A = self.fernald.get_station_idx(distances, station_dist_A)
        try:
            alpha_slope_A, info_slope_A = self.fernald.calculate_alpha_slope_at_station(
                signal_A, distances, S_A, station_idx_A
            )
        except Exception as e:
            alpha_slope_A = 0.0
            info_slope_A = {'error': str(e)}

        # ===== 站点B: PM反推法（真值）=====
        alpha_pm_B = true_pm25_B * k_pm25_B / 1000.0
        alpha_pm_B = np.clip(alpha_pm_B, 0.01, 0.35)

        # ===== 站点B: 斜率法估算 =====
        station_idx_B = self.fernald.get_station_idx(distances, station_dist_B)
        try:
            alpha_slope_B, info_slope_B = self.fernald.calculate_alpha_slope_at_station(
                signal_B, distances, S_B, station_idx_B
            )
        except Exception as e:
            alpha_slope_B = 0.0
            info_slope_B = {'error': str(e)}

        # ===== 计算校正因子 =====
        if alpha_slope_A > 0.005:  # 斜率法结果有效
            ratio_A = alpha_pm_A / alpha_slope_A
            ratio_A = np.clip(ratio_A, RATIO_MIN, RATIO_MAX)
            valid_A = True
        else:
            ratio_A = DEFAULT_RATIO
            valid_A = False

        if alpha_slope_B > 0.005:
            ratio_B = alpha_pm_B / alpha_slope_B
            ratio_B = np.clip(ratio_B, RATIO_MIN, RATIO_MAX)
            valid_B = True
        else:
            ratio_B = DEFAULT_RATIO
            valid_B = False

        return {
            'ratio_A': ratio_A,
            'ratio_B': ratio_B,
            'alpha_pm_A': alpha_pm_A,
            'alpha_pm_B': alpha_pm_B,
            'alpha_slope_A': alpha_slope_A,
            'alpha_slope_B': alpha_slope_B,
            'valid_A': valid_A,
            'valid_B': valid_B,
        }

    # ==================== 改进：角度平滑（三级区域划分v5） ====================

    def smooth_params_by_angle_with_anchor_v5(self, params_raw: np.ndarray,
                                               core_indices: Set[int],
                                               transition_indices: Set[int],
                                               angles: np.ndarray,
                                               azimuth_A: float, azimuth_B: float,
                                               window: int = 5) -> np.ndarray:
        """
        角度维度平滑（三级区域划分v5：核心区完全锚定，过渡区部分锚定）

        Args:
            params_raw: 原始参数数组 (500,)
            core_indices: 核心区角度索引集合（完全锚定保护）
            transition_indices: 过渡区角度索引集合（部分锚定保护）
            angles: 角度数组
            azimuth_A: 站点A方位角
            azimuth_B: 站点B方位角
            window: 平滑窗口（角度门数）

        Returns:
            平滑后的参数
        """
        n = len(params_raw)
        params_smooth = np.zeros(n)

        for i in range(n):
            angle = angles[i]

            if i in core_indices:
                # 核心区：完全锚定保护，保持原值
                params_smooth[i] = params_raw[i]
            elif i in transition_indices:
                # 过渡区：部分锚定保护（渐变权重）
                # 计算到核心区边界的距离
                dist_to_A_core = min(abs(angle - (azimuth_A - 5)), abs(angle - (azimuth_A + 5)))
                dist_to_B_core = min(abs(angle - (azimuth_B - 5)), abs(angle - (azimuth_B + 5)))
                dist_to_core = min(dist_to_A_core, dist_to_B_core)

                # 锚定强度：距离0°→强度1.0（完全锚定），距离5°→强度0.3（轻度锚定）
                anchor_strength = 1.0 - 0.7 * (dist_to_core / 5.0)
                anchor_strength = np.clip(anchor_strength, 0.3, 1.0)

                # 高斯平滑计算
                start = max(0, i - window)
                end = min(n, i + window + 1)
                indices = np.arange(start, end)
                distances_arr = np.abs(indices - i)
                weights = np.exp(-distances_arr**2 / (window/2)**2)

                # 核心区位置权重设为0（不参与平滑）
                for j, idx in enumerate(indices):
                    if idx in core_indices:
                        weights[j] = 0.0

                weight_sum = weights.sum()
                if weight_sum > 0:
                    weights = weights / weight_sum
                    smoothed_value = np.sum(params_raw[start:end] * weights)
                else:
                    smoothed_value = params_raw[i]

                # 应用锚定强度：部分保持原值，部分使用平滑值
                params_smooth[i] = anchor_strength * params_raw[i] + (1 - anchor_strength) * smoothed_value
            else:
                # 非站点区：完全高斯平滑
                start = max(0, i - window)
                end = min(n, i + window + 1)
                indices = np.arange(start, end)
                distances_arr = np.abs(indices - i)
                weights = np.exp(-distances_arr**2 / (window/2)**2)

                # 保护区内位置权重设为0
                all_protected = core_indices.union(transition_indices)
                for j, idx in enumerate(indices):
                    if idx in all_protected:
                        weights[j] = 0.0

                weight_sum = weights.sum()
                if weight_sum > 0:
                    weights = weights / weight_sum
                else:
                    weights = np.ones(len(weights)) / len(weights)

                params_smooth[i] = np.sum(params_raw[start:end] * weights)

        return params_smooth

    def smooth_params_by_angle_with_anchor(self, params_raw: np.ndarray,
                                            protected_indices: Set[int],
                                            window: int = 5) -> np.ndarray:
        """
        角度维度平滑（站点角度锚定保护）- 兼容旧接口

        Args:
            params_raw: 原始参数数组 (500,)
            protected_indices: 需要保护的站点角度索引集合
            window: 平滑窗口（角度门数）

        Returns:
            平滑后的参数（站点角度保持原值）
        """
        n = len(params_raw)
        params_smooth = np.zeros(n)

        for i in range(n):
            if i in protected_indices:
                params_smooth[i] = params_raw[i]
            else:
                start = max(0, i - window)
                end = min(n, i + window + 1)
                indices = np.arange(start, end)
                distances_arr = np.abs(indices - i)
                weights = np.exp(-distances_arr**2 / (window/2)**2)

                for j, idx in enumerate(indices):
                    if idx in protected_indices:
                        weights[j] = 0.0

                weight_sum = weights.sum()
                if weight_sum > 0:
                    weights = weights / weight_sum
                else:
                    weights = np.ones(len(weights)) / len(weights)

                params_smooth[i] = np.sum(params_raw[start:end] * weights)

        return params_smooth

    def constrain_S_by_aerosol(self, S: float, pm25_ratio: float,
                                RH: float) -> float:
        """
        S值气溶胶类型约束

        Args:
            S: 原始S值
            pm25_ratio: PM2.5/PM10比值
            RH: 相对湿度

        Returns:
            约束后的S值
        """
        # 根据PM比值推断S范围
        if pm25_ratio < 0.3:
            S_range = (40, 60)  # 粗颗粒主导（沙尘）
        elif pm25_ratio < 0.5:
            S_range = (35, 55)  # 混合偏粗
        elif pm25_ratio < 0.7:
            S_range = (30, 50)  # 混合型
        elif pm25_ratio < 0.85:
            S_range = (25, 45)  # 混合偏细
        else:
            S_range = (20, 40)  # 细颗粒主导

        # RH修正：高湿时S偏低
        if RH > 80:
            S_range = (S_range[0] - 5, S_range[1] - 5)
        elif RH > 70:
            S_range = (S_range[0] - 3, S_range[1] - 3)

        # 软约束：向期望范围拉近30%
        if S < S_range[0]:
            S = S + 0.3 * (S_range[0] - S)
        elif S > S_range[1]:
            S = S - 0.3 * (S - S_range[1])

        # 硬约束：确保在物理范围内
        S = np.clip(S, S_MIN, S_MAX)

        return S

    def constrain_k_by_humidity(self, k: float, RH: float) -> float:
        """
        k值湿度约束

        Args:
            k: 原始k值
            RH: 相对湿度

        Returns:
            约束后的k值
        """
        if RH > 80:
            humidity_factor = 1.15
        elif RH > 70:
            humidity_factor = 1.08
        elif RH > 60:
            humidity_factor = 1.0
        else:
            humidity_factor = 0.95

        k_adjusted = k * humidity_factor

        return k_adjusted

    def predict_params_for_angle_with_anchor(self, signal_matrix: np.ndarray,
                                               angle_idx: int,
                                               k_pm25_A_ref: float, k_pm10_A_ref: float,
                                               k_pm25_B_ref: float, k_pm10_B_ref: float,
                                               S_A: float, S_B: float) -> Dict:
        """
        对单个角度预测参数（改进版：站点角度强制使用精调k值）

        Args:
            signal_matrix: 雷达信号矩阵 (250×500)
            angle_idx: 角度索引
            k_pm25_A_ref: A站点精调后的k_pm25
            k_pm10_A_ref: A站点精调后的k_pm10
            k_pm25_B_ref: B站点精调后的k_pm25
            k_pm10_B_ref: B站点精调后的k_pm10
            S_A: A站点S值
            S_B: B站点S值

        Returns:
            参数字典
        """
        # 提取当前角度的信号列
        signal_column = signal_matrix[:, angle_idx]
        angle = self.angles[angle_idx]

        # 从站点特征提取气象数据
        RH_A = self.station_features_A[7] if self.station_features_A is not None else 60.0
        WS_A = self.station_features_A[8] if self.station_features_A is not None else 2.0
        WD_A = self.station_features_A[9] if self.station_features_A is not None else 180.0
        RH_B = self.station_features_B[7] if self.station_features_B is not None else 60.0
        WS_B = self.station_features_B[8] if self.station_features_B is not None else 2.0
        WD_B = self.station_features_B[9] if self.station_features_B is not None else 180.0

        # 平均气象数据
        RH_avg = (RH_A + RH_B) / 2
        WS_avg = (WS_A + WS_B) / 2
        WD_avg = (WD_A + WD_B) / 2

        # ==================== Step 3: 物理权重融合（改进） ====================
        # 判断当前角度是否在站点核心区
        is_in_A_core = angle_idx in self.station_angle_info['A_station_indices']
        is_in_B_core = angle_idx in self.station_angle_info['B_station_indices']
        is_overlap = angle_idx in self.station_angle_info['overlap_indices']

        # 根据角度位置决定k值
        if is_in_A_core and not is_in_B_core:
            # 仅在A站点核心区：强制使用A站点精调k值
            k_pm25_fused = k_pm25_A_ref
            k_pm10_fused = k_pm10_A_ref
            S_fused = S_A
            W_A_norm = 1.0
            W_B_norm = 0.0
            forced_station = 'A'

        elif is_in_B_core and not is_in_A_core:
            # 仅在B站点核心区：强制使用B站点精调k值
            k_pm25_fused = k_pm25_B_ref
            k_pm10_fused = k_pm10_B_ref
            S_fused = S_B
            W_A_norm = 0.0
            W_B_norm = 1.0
            forced_station = 'B'

        elif is_overlap:
            # 重叠区：使用两站点精调k值平均
            k_pm25_fused = (k_pm25_A_ref + k_pm25_B_ref) / 2
            k_pm10_fused = (k_pm10_A_ref + k_pm10_B_ref) / 2
            S_fused = (S_A + S_B) / 2
            W_A_norm = 0.5
            W_B_norm = 0.5
            forced_station = 'AB'

        else:
            # 非站点核心区：按原逻辑融合
            W_A = self.calc_composite_weight(angle, angle_idx, signal_column,
                                               STATIONS['东阳环保大楼']['azimuth'], 'A',
                                               WD_avg, WS_avg)
            W_B = self.calc_composite_weight(angle, angle_idx, signal_column,
                                               STATIONS['广厦学院']['azimuth'], 'B',
                                               WD_avg, WS_avg)

            # 归一化权重
            W_total = W_A + W_B
            W_A_norm = W_A / W_total
            W_B_norm = W_B / W_total

            # 加权融合
            S_fused = W_A_norm * S_A + W_B_norm * S_B
            k_pm25_fused = W_A_norm * k_pm25_A_ref + W_B_norm * k_pm25_B_ref
            k_pm10_fused = W_A_norm * k_pm10_A_ref + W_B_norm * k_pm10_B_ref
            forced_station = None

        # 边界约束 — 全管线统一使用精调范围[K_PM25_MIN*0.5, K_PM25_MAX*1.5]
        # 与HybridInference_08.py的最终k值范围保持一致
        if forced_station is None:
            S_fused = np.clip(S_fused, S_MIN, S_MAX)
            k_pm25_fused = np.clip(k_pm25_fused, K_PM25_MIN * 0.5, K_PM25_MAX * 1.5)
            k_pm10_fused = np.clip(k_pm10_fused, K_PM10_MIN * 0.5, K_PM10_MAX * 1.5)

            # 物理约束：k_pm10 ≤ k_pm25 * 0.85（仅非站点角度）
            if k_pm10_fused > k_pm25_fused * 0.85:
                k_pm10_fused = k_pm25_fused * 0.85

        return {
            'S': S_fused,
            'k_pm25': k_pm25_fused,
            'k_pm10': k_pm10_fused,
            'S_A': S_A,
            'S_B': S_B,
            'k_pm25_A': k_pm25_A_ref,
            'k_pm25_B': k_pm25_B_ref,
            'W_A': W_A_norm,
            'W_B': W_B_norm,
            'signal_column': signal_column,
            'RH': RH_avg,
            'WS': WS_avg,
            'WD': WD_avg,
            'forced_station': forced_station,  # 新增：标记是否被强制
        }

    def run_grid_inversion(self, radar_data: Dict, time: datetime) -> Dict:
        """
        对单个时刻执行网格化反演（改进版：站点角度k值锚定）

        Args:
            radar_data: 雷达数据（含signal_matrix）
            time: 时间戳
        """
        signal_matrix = radar_data.get('radar_signal')  # 字段名与FeatureFusion_04一致
        distances = radar_data.get('distances', self.distances)

        if signal_matrix is None:
            return None

        # 加载该时刻的站点数据
        if not self.load_station_data_for_time(time):
            print(f"[警告] 该时刻无站点数据，使用默认值")
            # 使用默认站点特征
            self.station_features_A = np.zeros(STATION_FEATURE_DIM)
            self.station_features_A[0] = 50.0  # PM2.5
            self.station_features_A[1] = 80.0  # PM10
            self.station_features_A[7] = 60.0  # RH
            self.station_features_A[8] = 2.0   # WS
            self.station_features_A[9] = 180.0 # WD
            self.station_features_B = self.station_features_A.copy()
            self.sector_signal_A = np.ones((DISTANCE_GATES, 42)) * 1e-5
            self.sector_signal_B = np.ones((DISTANCE_GATES, 42)) * 1e-5
            self.station_pm25_A = 50.0
            self.station_pm25_B = 50.0
            self.station_pm10_A = 80.0
            self.station_pm10_B = 80.0

        print(f"\n网格化反演: {DISTANCE_GATES}×{ANGLE_GATES} = {DISTANCE_GATES*ANGLE_GATES} 网格点")

        # ==================== 新增：识别站点角度 ====================
        self.identify_station_angles()

        # ==================== Step 1-2: 基础参数预测与k值精调（一次性） ====================
        print("\n[Step 1-2] 基础参数预测与站点k值精调...")

        # 归一化参数
        signal_mean = self.normalization.get('signal_mean', 0)
        signal_std = self.normalization.get('signal_std', 1)
        feature_mean = self.normalization.get('feature_mean', np.zeros(STATION_FEATURE_DIM))
        feature_std = self.normalization.get('feature_std', np.ones(STATION_FEATURE_DIM))

        # 扇形信号归一化（处理NaN值，与PretrainModel_06.py一致）
        sector_signal_A_clean = np.nan_to_num(self.sector_signal_A, nan=0.0)
        sector_signal_B_clean = np.nan_to_num(self.sector_signal_B, nan=0.0)
        sector_norm_A = (sector_signal_A_clean - signal_mean) / max(signal_std, 1e-6)
        sector_norm_B = (sector_signal_B_clean - signal_mean) / max(signal_std, 1e-6)

        # 站点特征归一化
        features_norm_A = (self.station_features_A - feature_mean) / np.maximum(feature_std, 1e-6)
        features_norm_B = (self.station_features_B - feature_mean) / np.maximum(feature_std, 1e-6)

        # 形成张量
        signal_tensor_A = torch.FloatTensor(sector_norm_A).unsqueeze(0).to(device)
        signal_tensor_B = torch.FloatTensor(sector_norm_B).unsqueeze(0).to(device)
        features_tensor_A = torch.FloatTensor(features_norm_A).unsqueeze(0).to(device)
        features_tensor_B = torch.FloatTensor(features_norm_B).unsqueeze(0).to(device)

        # 网络推理（根据模型类型）
        with torch.no_grad():
            if self.model_type == 'pretrain':
                model = self.model_pretrain
                mu_A = model(signal_tensor_A, features_tensor_A)
                mu_B = model(signal_tensor_B, features_tensor_B)
            else:  # RL模型
                mu_A = self.model_a(signal_tensor_A, features_tensor_A)
                mu_B = self.model_b(signal_tensor_B, features_tensor_B)

        # 转换为物理参数
        S_A_raw = mu_A[0, 0].item() * (S_MAX - S_MIN) / 2 + (S_MAX + S_MIN) / 2
        k_pm25_A_raw = mu_A[0, 1].item() * (K_PM25_MAX - K_PM25_MIN) / 2 + (K_PM25_MAX + K_PM25_MIN) / 2
        k_pm10_A_raw = mu_A[0, 2].item() * (K_PM10_MAX - K_PM10_MIN) / 2 + (K_PM10_MAX + K_PM10_MIN) / 2

        S_B_raw = mu_B[0, 0].item() * (S_MAX - S_MIN) / 2 + (S_MAX + S_MIN) / 2
        k_pm25_B_raw = mu_B[0, 1].item() * (K_PM25_MAX - K_PM25_MIN) / 2 + (K_PM25_MAX + K_PM25_MIN) / 2
        k_pm10_B_raw = mu_B[0, 2].item() * (K_PM10_MAX - K_PM10_MIN) / 2 + (K_PM10_MAX + K_PM10_MIN) / 2

        # A组参数微调（使用A扇形信号和A站点真实PM，使用站点位置单角度信号）
        S_A, k_pm25_A_ref, k_pm10_A_ref, info_A = self.refine_k_for_station(
            S_A_raw, k_pm25_A_raw, k_pm10_A_raw,
            self.sector_signal_A,
            STATIONS['东阳环保大楼']['distance'],
            STATIONS['东阳环保大楼']['azimuth'],  # 新增：站点方位角
            self.station_pm25_A, self.station_pm10_A
        )

        # B组参数微调（使用B扇形信号和B站点真实PM，使用站点位置单角度信号）
        S_B, k_pm25_B_ref, k_pm10_B_ref, info_B = self.refine_k_for_station(
            S_B_raw, k_pm25_B_raw, k_pm10_B_raw,
            self.sector_signal_B,
            STATIONS['广厦学院']['distance'],
            STATIONS['广厦学院']['azimuth'],  # 新增：站点方位角
            self.station_pm25_B, self.station_pm10_B
        )

        # 缓存精调后的k值和alpha_site
        self.k_pm25_A_refined = k_pm25_A_ref
        self.k_pm10_A_refined = k_pm10_A_ref
        self.k_pm25_B_refined = k_pm25_B_ref
        self.k_pm10_B_refined = k_pm10_B_ref
        self.S_A_refined = S_A
        self.S_B_refined = S_B
        # 新增：保存精调时的alpha_site（用于误差验证）
        self.alpha_site_A = info_A.get('alpha_site', None)
        self.alpha_site_B = info_B.get('alpha_site', None)
        # 新增：缓存精调时的完整Fernald剖面（用于网格PM计算，物理剖面而非平直alpha）
        self.alpha_profile_A = info_A.get('alpha_profile', None)
        self.alpha_profile_B = info_B.get('alpha_profile', None)

        print(f"\n[精调结果（使用站点位置单角度信号）]")
        print(f"  站点A(东阳环保大楼): S={S_A:.1f} sr, k_pm25={k_pm25_A_ref:.3f} m²/g, k_pm10={k_pm10_A_ref:.3f} m²/g")
        print(f"    精调状态: PM2.5={info_A['refined_pm25']}, PM10={info_A['refined_pm10']}")
        print(f"    使用单角度信号")
        print(f"  站点B(广厦学院): S={S_B:.1f} sr, k_pm25={k_pm25_B_ref:.3f} m²/g, k_pm10={k_pm10_B_ref:.3f} m²/g")
        print(f"    精调状态: PM2.5={info_B['refined_pm25']}, PM10={info_B['refined_pm10']}")
        print(f"    使用单角度信号")

        # ==================== 新增：校正因子计算（斜率法系统偏差校正） ====================
        print("\n[校正因子计算] 对比站点PM反推法与斜率法的alpha估算差异...")

        # 提取站点中心角度信号
        center_A_idx = self.station_angle_info['center_A_idx']
        center_B_idx = self.station_angle_info['center_B_idx']

        # 从扇形信号中提取站点位置单角度信号
        signal_A_center, _ = self.extract_single_angle_signal_for_refine(
            self.sector_signal_A, STATIONS['东阳环保大楼']['azimuth'], sector_width=15.0
        )
        signal_B_center, _ = self.extract_single_angle_signal_for_refine(
            self.sector_signal_B, STATIONS['广厦学院']['azimuth'], sector_width=15.0
        )

        # 计算校正因子
        correction_info = self.calculate_correction_ratios(
            signal_A_center, signal_B_center,
            self.distances, S_A, S_B,
            k_pm25_A_ref, k_pm25_B_ref,
            STATIONS['东阳环保大楼']['distance'],
            STATIONS['广厦学院']['distance'],
            self.station_pm25_A, self.station_pm25_B
        )

        # 缓存校正因子（用于PM网格计算）
        self.correction_ratio_A = correction_info['ratio_A']
        self.correction_ratio_B = correction_info['ratio_B']

        print(f"  站点A(东阳环保大楼):")
        print(f"    alpha_pm (PM反推) = {correction_info['alpha_pm_A']:.4f} km⁻¹")
        print(f"    alpha_slope (斜率法) = {correction_info['alpha_slope_A']:.4f} km⁻¹")
        print(f"    校正因子 ratio_A = {correction_info['ratio_A']:.2f} {'[有效]' if correction_info['valid_A'] else '[使用默认值]'}")
        print(f"  站点B(广厦学院):")
        print(f"    alpha_pm (PM反推) = {correction_info['alpha_pm_B']:.4f} km⁻¹")
        print(f"    alpha_slope (斜率法) = {correction_info['alpha_slope_B']:.4f} km⁻¹")
        print(f"    校正因子 ratio_B = {correction_info['ratio_B']:.2f} {'[有效]' if correction_info['valid_B'] else '[使用默认值]'}")

        # 计算平均校正因子（用于非站点区域）
        avg_correction_ratio = (correction_info['ratio_A'] + correction_info['ratio_B']) / 2
        self.correction_ratio_avg = avg_correction_ratio
        print(f"  平均校正因子: {avg_correction_ratio:.2f}")
        print(f"  说明: 非站点区域的斜率法alpha将乘以此校正因子进行修正")

        # ==================== Step 3: 逐角度融合（使用精调k值） ====================
        # 初始化原始参数数组
        S_raw = np.zeros(ANGLE_GATES)
        k_pm25_raw = np.zeros(ANGLE_GATES)
        k_pm10_raw = np.zeros(ANGLE_GATES)
        W_A_array = np.zeros(ANGLE_GATES)
        W_B_array = np.zeros(ANGLE_GATES)
        RH_array = np.zeros(ANGLE_GATES)
        forced_station_array = [''] * ANGLE_GATES  # 新增：记录每个角度的强制状态

        # 按角度循环预测（使用精调后的k值）
        for angle_idx in tqdm(range(ANGLE_GATES), desc="Step 3: 参数融合"):
            params = self.predict_params_for_angle_with_anchor(
                signal_matrix, angle_idx,
                k_pm25_A_ref, k_pm10_A_ref,
                k_pm25_B_ref, k_pm10_B_ref,
                S_A, S_B
            )

            S_raw[angle_idx] = params['S']
            k_pm25_raw[angle_idx] = params['k_pm25']
            k_pm10_raw[angle_idx] = params['k_pm10']
            W_A_array[angle_idx] = params['W_A']
            W_B_array[angle_idx] = params['W_B']
            RH_array[angle_idx] = params['RH']
            forced_station_array[angle_idx] = params['forced_station']

        # 【关键修复】强制站点核心角度和过渡角度使用合理的参数值
        A_station_indices = self.station_angle_info['A_station_indices']
        B_station_indices = self.station_angle_info['B_station_indices']
        A_transition_indices = self.station_angle_info['A_transition_indices']
        B_transition_indices = self.station_angle_info['B_transition_indices']

        # 核心区强制使用精调值
        for idx in A_station_indices:
            S_raw[idx] = S_A
            k_pm25_raw[idx] = k_pm25_A_ref
            k_pm10_raw[idx] = k_pm10_A_ref
        for idx in B_station_indices:
            S_raw[idx] = S_B
            k_pm25_raw[idx] = k_pm25_B_ref
            k_pm10_raw[idx] = k_pm10_B_ref

        # ==================== Step 4: 角度平滑（三级区域划分v5） ====================
        print("\n[Step 4] 角度平滑（三级区域划分v5：核心区完全锚定，过渡区部分锚定）...")
        protected_indices = self.station_angle_info['all_protected_indices']
        azimuth_A = self.station_angle_info['azimuth_A']
        azimuth_B = self.station_angle_info['azimuth_B']

        # 使用v5平滑方法：核心区完全锚定，过渡区部分锚定
        S_smooth = self.smooth_params_by_angle_with_anchor_v5(
            S_raw, A_station_indices.union(B_station_indices),
            A_transition_indices.union(B_transition_indices),
            self.angles, azimuth_A, azimuth_B, window=5
        )
        k_pm25_smooth = self.smooth_params_by_angle_with_anchor_v5(
            k_pm25_raw, A_station_indices.union(B_station_indices),
            A_transition_indices.union(B_transition_indices),
            self.angles, azimuth_A, azimuth_B, window=5
        )
        k_pm10_smooth = self.smooth_params_by_angle_with_anchor_v5(
            k_pm10_raw, A_station_indices.union(B_station_indices),
            A_transition_indices.union(B_transition_indices),
            self.angles, azimuth_A, azimuth_B, window=5
        )

        # 检查核心区是否保持精调值
        center_A_idx = self.station_angle_info['center_A_idx']
        center_B_idx = self.station_angle_info['center_B_idx']
        print(f"\n[锚定验证（核心区完全锚定）]")
        print(f"  站点A中心角度[{center_A_idx}]: k_pm25_raw={k_pm25_raw[center_A_idx]:.3f}, k_pm25_smooth={k_pm25_smooth[center_A_idx]:.3f}")
        print(f"  站点B中心角度[{center_B_idx}]: k_pm25_raw={k_pm25_raw[center_B_idx]:.3f}, k_pm25_smooth={k_pm25_smooth[center_B_idx]:.3f}")

        # ==================== Step 5: 物理约束 ====================
        print("\n[Step 5] 物理约束...")
        # 计算PM比值（用于S约束）
        pm25_avg = (self.station_pm25_A + self.station_pm25_B) / 2
        pm10_avg = (self.station_pm10_A + self.station_pm10_B) / 2
        pm_ratio = pm25_avg / max(pm10_avg, 10.0)

        # 应用物理约束
        S_final = np.zeros(ANGLE_GATES)
        k_pm25_final = np.zeros(ANGLE_GATES)
        k_pm10_final = np.zeros(ANGLE_GATES)

        for angle_idx in range(ANGLE_GATES):
            # 核心区：跳过所有物理约束，保持精调值
            in_core = angle_idx in A_station_indices or angle_idx in B_station_indices
            # 过渡区：跳过大部分物理约束，只做边界裁剪
            in_transition = angle_idx in A_transition_indices or angle_idx in B_transition_indices

            if in_core:
                # 核心区：完全跳过物理约束，保持精调值
                S_final[angle_idx] = S_smooth[angle_idx]
                k_pm25_final[angle_idx] = k_pm25_smooth[angle_idx]
                k_pm10_final[angle_idx] = k_pm10_smooth[angle_idx]
            elif in_transition:
                # 过渡区：只做边界裁剪，不做其他物理约束
                S_final[angle_idx] = np.clip(S_smooth[angle_idx], S_MIN, S_MAX)
                k_pm25_final[angle_idx] = np.clip(k_pm25_smooth[angle_idx], K_PM25_MIN * 0.5, K_PM25_MAX * 1.5)
                k_pm10_final[angle_idx] = np.clip(k_pm10_smooth[angle_idx], K_PM10_MIN * 0.5, K_PM10_MAX * 1.5)
                # k比值约束
                if k_pm10_final[angle_idx] > k_pm25_final[angle_idx] * 0.85:
                    k_pm10_final[angle_idx] = k_pm25_final[angle_idx] * 0.85
            else:
                # 非站点区：应用所有物理约束
                S_final[angle_idx] = self.constrain_S_by_aerosol(
                    S_smooth[angle_idx], pm_ratio, RH_array[angle_idx]
                )
                k_pm25_final[angle_idx] = self.constrain_k_by_humidity(
                    k_pm25_smooth[angle_idx], RH_array[angle_idx]
                )
                k_pm10_final[angle_idx] = self.constrain_k_by_humidity(
                    k_pm10_smooth[angle_idx], RH_array[angle_idx]
                )

                # k比值约束（仅非站点角度）
                if k_pm10_final[angle_idx] > k_pm25_final[angle_idx] * 0.85:
                    k_pm10_final[angle_idx] = k_pm25_final[angle_idx] * 0.85

                # 最终边界约束
                S_final[angle_idx] = np.clip(S_final[angle_idx], S_MIN, S_MAX)
                k_pm25_final[angle_idx] = np.clip(k_pm25_final[angle_idx], K_PM25_MIN * 0.5, K_PM25_MAX * 1.5)
                k_pm10_final[angle_idx] = np.clip(k_pm10_final[angle_idx], K_PM10_MIN * 0.5, K_PM10_MAX * 1.5)

        # ==================== PM浓度网格计算（三级区域划分v5） ====================
        print("\n[PM网格计算（三级区域划分v5）]...")
        pm25_grid = np.zeros((DISTANCE_GATES, ANGLE_GATES))
        pm10_grid = np.zeros((DISTANCE_GATES, ANGLE_GATES))
        alpha_grid = np.zeros((DISTANCE_GATES, ANGLE_GATES))

        # 站点实际距离
        station_dist_A = STATIONS['东阳环保大楼']['distance']  # 3.055km
        station_dist_B = STATIONS['广厦学院']['distance']      # 2.262km
        station_dist_avg = (station_dist_A + station_dist_B) / 2

        # 站点真实PM
        station_pm25_A_val = self.station_pm25_A
        station_pm25_B_val = self.station_pm25_B
        station_pm25_avg = (station_pm25_A_val + station_pm25_B_val) / 2

        # 站点角度索引
        center_A_idx = self.station_angle_info['center_A_idx']
        center_B_idx = self.station_angle_info['center_B_idx']
        A_station_indices = self.station_angle_info['A_station_indices']
        B_station_indices = self.station_angle_info['B_station_indices']
        A_transition_indices = self.station_angle_info['A_transition_indices']
        B_transition_indices = self.station_angle_info['B_transition_indices']
        azimuth_A = self.station_angle_info['azimuth_A']
        azimuth_B = self.station_angle_info['azimuth_B']

        # 计算站点PM反推的alpha边界值（用于过渡区加权融合）
        alpha_ref_A = station_pm25_A_val * k_pm25_A_ref / 1000.0
        alpha_ref_A = np.clip(alpha_ref_A, 0.01, 0.35)
        alpha_ref_B = station_pm25_B_val * k_pm25_B_ref / 1000.0
        alpha_ref_B = np.clip(alpha_ref_B, 0.01, 0.35)

        for angle_idx in tqdm(range(ANGLE_GATES), desc="PM计算"):
            signal_column = signal_matrix[:, angle_idx]
            S = S_final[angle_idx]
            k_pm25 = k_pm25_final[angle_idx]
            k_pm10 = k_pm10_final[angle_idx]

            # 确定该角度所属区域
            angle = self.angles[angle_idx]
            in_A_core = angle_idx in A_station_indices
            in_B_core = angle_idx in B_station_indices
            in_A_transition = angle_idx in A_transition_indices
            in_B_transition = angle_idx in B_transition_indices
            is_center_A = (angle_idx == center_A_idx)
            is_center_B = (angle_idx == center_B_idx)

            # 计算过渡区权重（距离核心区越近，权重越高）
            if in_A_transition:
                dist_to_core_A = min(abs(angle - (azimuth_A - 5)), abs(angle - (azimuth_A + 5)))
                core_weight = 1.0 - 0.7 * (dist_to_core_A / 5.0)  # 0°→1.0, 5°→0.3
                core_weight = np.clip(core_weight, 0.3, 1.0)
                station_dist_for_angle = station_dist_A
                reference_pm_for_angle = station_pm25_A_val
            elif in_B_transition:
                dist_to_core_B = min(abs(angle - (azimuth_B - 5)), abs(angle - (azimuth_B + 5)))
                core_weight = 1.0 - 0.7 * (dist_to_core_B / 5.0)
                core_weight = np.clip(core_weight, 0.3, 1.0)
                station_dist_for_angle = station_dist_B
                reference_pm_for_angle = station_pm25_B_val
            elif in_A_core and not in_B_core:
                core_weight = 1.0  # 核心区完全使用站点PM反推
                station_dist_for_angle = station_dist_A
                reference_pm_for_angle = station_pm25_A_val
            elif in_B_core and not in_A_core:
                core_weight = 1.0
                station_dist_for_angle = station_dist_B
                reference_pm_for_angle = station_pm25_B_val
            elif in_A_core and in_B_core:
                core_weight = 1.0
                station_dist_for_angle = station_dist_avg
                reference_pm_for_angle = station_pm25_avg
            else:
                core_weight = 0.0  # 非站点区完全使用斜率法
                station_dist_for_angle = station_dist_avg
                reference_pm_for_angle = station_pm25_avg

            # 对于站点中心角度，使用精调时缓存的完整Fernald剖面
            if is_center_A and self.alpha_profile_A is not None:
                alpha_profile = self.alpha_profile_A.copy()
                alpha_grid[:, angle_idx] = alpha_profile
                pm25_grid[:, angle_idx] = alpha_profile * 1000.0 / k_pm25_A_ref
                pm10_grid[:, angle_idx] = alpha_profile * 1000.0 / k_pm10_A_ref
            elif is_center_B and self.alpha_profile_B is not None:
                alpha_profile = self.alpha_profile_B.copy()
                alpha_grid[:, angle_idx] = alpha_profile
                pm25_grid[:, angle_idx] = alpha_profile * 1000.0 / k_pm25_B_ref
                pm10_grid[:, angle_idx] = alpha_profile * 1000.0 / k_pm10_B_ref
            elif in_A_core or in_B_core:
                # 核心区：使用站点PM反推边界值方法
                try:
                    alpha_profile, info = self.fernald.run_inversion(
                        signal_column, distances, S, k_pm25,
                        station_dist_for_angle,
                        max(reference_pm_for_angle, 10.0)
                    )
                    pm25_profile = alpha_profile * 1000.0 / k_pm25
                    pm10_profile = alpha_profile * 1000.0 / k_pm10
                    alpha_grid[:, angle_idx] = alpha_profile
                    pm25_grid[:, angle_idx] = pm25_profile
                    pm10_grid[:, angle_idx] = pm10_profile
                except Exception:
                    alpha_grid[:, angle_idx] = np.nan
                    pm25_grid[:, angle_idx] = np.nan
                    pm10_grid[:, angle_idx] = np.nan
            elif in_A_transition or in_B_transition:
                # 过渡区：加权融合（核心区alpha_ref + 斜率法alpha_ref）
                try:
                    # 1. 使用站点PM反推边界值方法（核心区方法）
                    alpha_profile_core, info_core = self.fernald.run_inversion(
                        signal_column, distances, S, k_pm25,
                        station_dist_for_angle,
                        max(reference_pm_for_angle, 10.0)
                    )

                    # 2. 使用斜率法估算边界值（非站点区方法）
                    alpha_profile_slope, info_slope = self.fernald.run_inversion_non_station(
                        signal_column, distances, S, k_pm25
                    )

                    if info_slope.get('valid', False):
                        # 加权融合alpha剖面
                        alpha_profile_fused = core_weight * np.nan_to_num(alpha_profile_core, nan=0.0) + \
                                             (1 - core_weight) * np.nan_to_num(alpha_profile_slope, nan=0.0)

                        # 物理约束：alpha不能低于分子消光系数
                        alpha_profile_fused = np.maximum(alpha_profile_fused, self.fernald.alpha_mol_km)

                        alpha_grid[:, angle_idx] = alpha_profile_fused
                        pm25_grid[:, angle_idx] = alpha_profile_fused * 1000.0 / k_pm25
                        pm10_grid[:, angle_idx] = alpha_profile_fused * 1000.0 / k_pm10
                    else:
                        # 斜率法失败时，完全使用核心区方法
                        alpha_grid[:, angle_idx] = np.nan_to_num(alpha_profile_core, nan=0.0)
                        pm25_grid[:, angle_idx] = alpha_grid[:, angle_idx] * 1000.0 / k_pm25
                        pm10_grid[:, angle_idx] = alpha_grid[:, angle_idx] * 1000.0 / k_pm10

                except Exception as e:
                    alpha_grid[:, angle_idx] = np.nan
                    pm25_grid[:, angle_idx] = np.nan
                    pm10_grid[:, angle_idx] = np.nan
            else:
                # 非站点区：使用斜率法/分段处理 + 校正因子修正
                try:
                    alpha_profile, info = self.fernald.run_inversion_non_station(
                        signal_column, distances, S, k_pm25
                    )
                    if info.get('valid', False):
                        # ===== 新增：应用校正因子 =====
                        # 计算距离加权校正因子
                        W_A_corr = self.calc_geo_weight(angle, azimuth_A, lambda_distance=50.0)
                        W_B_corr = self.calc_geo_weight(angle, azimuth_B, lambda_distance=50.0)
                        W_total_corr = W_A_corr + W_B_corr
                        if W_total_corr > 0:
                            correction_factor = (W_A_corr * self.correction_ratio_A + W_B_corr * self.correction_ratio_B) / W_total_corr
                        else:
                            correction_factor = self.correction_ratio_avg

                        # 应用校正因子修正alpha剖面
                        alpha_profile_corrected = np.nan_to_num(alpha_profile, nan=0.0) * correction_factor

                        # 物理约束：alpha不能低于分子消光系数
                        alpha_profile_corrected = np.maximum(alpha_profile_corrected, self.fernald.alpha_mol_km)

                        pm25_profile = alpha_profile_corrected * 1000.0 / k_pm25
                        pm10_profile = alpha_profile_corrected * 1000.0 / k_pm10
                        alpha_grid[:, angle_idx] = alpha_profile_corrected
                        pm25_grid[:, angle_idx] = pm25_profile
                        pm10_grid[:, angle_idx] = pm10_profile
                    else:
                        # 斜率法失败，填充为0
                        alpha_grid[:, angle_idx] = 0.0
                        pm25_grid[:, angle_idx] = 0.0
                        pm10_grid[:, angle_idx] = 0.0
                except Exception as e:
                    # 异常时填充为0
                    alpha_grid[:, angle_idx] = 0.0
                    pm25_grid[:, angle_idx] = 0.0
                    pm10_grid[:, angle_idx] = 0.0

        # 统计各区域使用的参数
        n_A_core = len(A_station_indices)
        n_B_core = len(B_station_indices)
        n_A_transition = len(A_transition_indices)
        n_B_transition = len(B_transition_indices)
        n_overlap = len(A_station_indices.intersection(B_station_indices))
        n_other = ANGLE_GATES - n_A_core - n_B_core - n_A_transition - n_B_transition + n_overlap

        n_invalid = np.sum(np.all(np.isnan(alpha_grid), axis=0))

        print(f"\n[网格计算参数统计]")
        print(f"  站点A核心角度: {n_A_core} 门 → 站点PM反推边界值")
        print(f"  站点A过渡角度: {n_A_transition} 门 → 加权融合")
        print(f"  站点B核心角度: {n_B_core} 门 → 站点PM反推边界值")
        print(f"  站点B过渡角度: {n_B_transition} 门 → 加权融合")
        print(f"  重叠角度: {n_overlap} 门 → 参数平均")
        print(f"  非站点角度: {n_other} 门 → 斜率法 + 校正因子修正")
        print(f"  无效角度（信号不足或遮挡过重）: {n_invalid} 门")
        print(f"  校正因子: ratio_A={self.correction_ratio_A:.2f}, ratio_B={self.correction_ratio_B:.2f}, 平均={self.correction_ratio_avg:.2f}")

        print(f"\n参数统计:")
        print(f"  S: 均值={np.nanmean(S_final):.1f} sr, 标准差={np.nanstd(S_final):.1f} sr")
        print(f"  k_pm25: 均值={np.nanmean(k_pm25_final):.2f} m²/g")
        print(f"  k_pm10: 均值={np.nanmean(k_pm10_final):.2f} m²/g")

        # 构建站点角度强制标记数组
        station_forced_mask = np.zeros(ANGLE_GATES, dtype=bool)
        for idx in protected_indices:
            station_forced_mask[idx] = True

        return {
            'time': time,
            'pm25_grid': pm25_grid,
            'pm10_grid': pm10_grid,
            'alpha_grid': alpha_grid,
            'S_grid': S_final,
            'S_raw': S_raw,
            'S_smooth': S_smooth,
            'k_pm25_grid': k_pm25_final,
            'k_pm10_grid': k_pm10_final,
            'W_A_grid': W_A_array,
            'W_B_grid': W_B_array,
            'RH_grid': RH_array,
            'distances': distances,
            'angles': self.angles,

            # 新增：站点精调值（用于评估对比）
            'k_pm25_A_refined': k_pm25_A_ref,
            'k_pm10_A_refined': k_pm10_A_ref,
            'k_pm25_B_refined': k_pm25_B_ref,
            'k_pm10_B_refined': k_pm10_B_ref,
            'S_A_refined': S_A,
            'S_B_refined': S_B,
            # 新增：精调时的alpha_site（用于误差验证，与精调k值一致）
            'alpha_site_A': self.alpha_site_A,
            'alpha_site_B': self.alpha_site_B,
            # 新增：精调时的完整Fernald剖面（用于网格PM计算）
            'alpha_profile_A': self.alpha_profile_A,
            'alpha_profile_B': self.alpha_profile_B,

            # 新增：校正因子信息（用于验证和分析）
            'correction_ratio_A': self.correction_ratio_A,
            'correction_ratio_B': self.correction_ratio_B,
            'correction_ratio_avg': self.correction_ratio_avg,
            'alpha_pm_A': correction_info['alpha_pm_A'],
            'alpha_pm_B': correction_info['alpha_pm_B'],
            'alpha_slope_A': correction_info['alpha_slope_A'],
            'alpha_slope_B': correction_info['alpha_slope_B'],

            # 新增：站点角度索引信息
            'station_angle_info': self.station_angle_info,

            # 新增：站点位置强制标记
            'station_forced_mask': station_forced_mask,
        }

    def run_batch_grid_inversion(self, max_times: int = None,
                                   start_time: str = None, end_time: str = None) -> List[Dict]:
        """
        批量网格化反演

        Args:
            max_times: 最大处理时刻数（测试模式）
            start_time: 开始时间字符串，格式 'YYYY-MM-DD' 或 'YYYY-MM-DD HH:MM'
            end_time: 结束时间字符串，格式 'YYYY-MM-DD' 或 'YYYY-MM-DD HH:MM'
        """
        print("\n" + "=" * 60)
        print("批量网格化反演")
        print("=" * 60)

        if not os.path.exists(PROCESSED_DATA_FILE):
            print(f"[错误] 数据文件不存在: {PROCESSED_DATA_FILE}")
            return []

        with open(PROCESSED_DATA_FILE, 'rb') as f:
            data_dict = pickle.load(f)

        processed_data = data_dict.get('data', [])
        print(f"[OK] 加载 {len(processed_data)} 条数据")

        # 按时间分组（每个时刻取第一个记录的雷达信号）
        time_groups = {}
        for record in processed_data:
            t = record.get('time')
            if t not in time_groups:
                time_groups[t] = record

        times = sorted(time_groups.keys())

        # 时间段筛选
        if start_time or end_time:
            from datetime import datetime as dt_module
            print(f"\n[时间段筛选]")
            print(f"  原始时刻数: {len(times)}")

            # 解析时间字符串（支持多种格式）
            def parse_time_str(time_str, is_end=False):
                """解析时间字符串，支持多种格式"""
                if not time_str:
                    return None
                time_str = time_str.strip()
                try:
                    if len(time_str) <= 10:  # 'YYYY-MM-DD'
                        dt = dt_module.strptime(time_str, '%Y-%m-%d')
                        if is_end:
                            # 如果只给日期，结束时间为该日23:59:59
                            dt = dt_module.strptime(time_str + ' 23:59:59', '%Y-%m-%d %H:%M:%S')
                    elif len(time_str) <= 13:  # 'YYYY-MM-DD HH'
                        dt = dt_module.strptime(time_str, '%Y-%m-%d %H')
                        if is_end:
                            # 如果只给到小时，结束时间为该小时59分59秒
                            dt = dt_module.strptime(time_str[:13] + ':59:59', '%Y-%m-%d %H:%M:%S')
                    else:  # 'YYYY-MM-DD HH:MM' 或 'YYYY-MM-DD HH:MM:SS'
                        dt = dt_module.strptime(time_str[:19], '%Y-%m-%d %H:%M:%S')
                    return dt
                except ValueError:
                    return None

            # 解析开始时间
            if start_time:
                start_dt = parse_time_str(start_time, is_end=False)
                if start_dt:
                    print(f"  开始时间: {start_dt}")
                else:
                    print(f"[警告] 开始时间格式错误，使用默认值")
                    start_dt = None
            else:
                start_dt = None

            # 解析结束时间
            if end_time:
                end_dt = parse_time_str(end_time, is_end=True)
                if end_dt:
                    print(f"  结束时间: {end_dt}")
                else:
                    print(f"[警告] 结束时间格式错误，使用默认值")
                    end_dt = None
            else:
                end_dt = None

            # 筛选时间
            filtered_times = []
            for t in times:
                if start_dt and t < start_dt:
                    continue
                if end_dt and t > end_dt:
                    continue
                filtered_times.append(t)

            times = filtered_times
            print(f"  筛选后时刻数: {len(times)}")

        if max_times:
            times = times[:max_times]

        print(f"\n[OK] {len(times)} 个时刻待处理")

        results = []
        for i, t in enumerate(times):
            record = time_groups[t]
            print(f"\n处理时刻 {i+1}/{len(times)}: {t}")

            result = self.run_grid_inversion(record, t)
            if result:
                results.append(result)

        return results

    def save_grid_results(self, results: List[Dict]):
        """保存网格反演结果"""
        if not results:
            return

        # 保存PKL
        output_file = os.path.join(self.output_dir, f'grid_inversion_{self.model_type}.pkl')
        with open(output_file, 'wb') as f:
            pickle.dump({
                'results': results,
                'model_type': self.model_type,
                'grid_shape': (DISTANCE_GATES, ANGLE_GATES),
            }, f)
        print(f"\n[OK] 网格结果已保存: {output_file}")

        # 保存参数CSV
        params_list = []
        for r in results:
            params_list.append({
                'time': r['time'],
                'S_mean': np.mean(r['S_grid']),
                'S_std': np.std(r['S_grid']),
                'k_pm25_mean': np.mean(r['k_pm25_grid']),
                'k_pm10_mean': np.mean(r['k_pm10_grid']),
                'k_pm25_A_refined': r['k_pm25_A_refined'],
                'k_pm25_B_refined': r['k_pm25_B_refined'],
                'pm25_mean': np.nanmean(r['pm25_grid']),
                'pm25_max': np.nanmax(r['pm25_grid']),
                'pm10_mean': np.nanmean(r['pm10_grid']),
                'pm10_max': np.nanmax(r['pm10_grid']),
            })

        df = pd.DataFrame(params_list)
        params_file = os.path.join(self.output_dir, f'grid_inversion_params_{self.model_type}.csv')
        df.to_csv(params_file, index=False, encoding='utf-8-sig')
        print(f"[OK] 参数汇总已保存: {params_file}")

    def visualize_grid(self, result: Dict, save_path: str = None):
        """可视化网格结果"""
        pm25_grid = np.nan_to_num(result['pm25_grid'], nan=0)
        pm10_grid = np.nan_to_num(result['pm10_grid'], nan=0)
        alpha_grid = np.nan_to_num(result['alpha_grid'], nan=0)
        S_grid = result['S_grid']
        k_pm25_grid = result['k_pm25_grid']
        k_pm10_grid = result['k_pm10_grid']
        distances = result['distances']
        angles = result['angles']
        time = result['time']

        # 站点角度信息
        station_angle_info = result.get('station_angle_info', {})
        center_A_idx = station_angle_info.get('center_A_idx')
        center_B_idx = station_angle_info.get('center_B_idx')

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # PM2.5分布
        ax1 = axes[0, 0]
        im1 = ax1.imshow(pm25_grid, aspect='auto', origin='lower',
                        extent=[angles[0], angles[-1], distances[0], distances[-1]],
                        cmap='YlOrRd', vmin=0, vmax=150)
        ax1.set_xlabel('角度 (°)')
        ax1.set_ylabel('距离 (km)')
        ax1.set_title('PM2.5浓度 (μg/m³)')
        plt.colorbar(im1, ax=ax1)
        for name, info in STATIONS.items():
            ax1.plot(info['azimuth'], info['distance'], 'b^', markersize=8)
            ax1.annotate(name, (info['azimuth'], info['distance']), fontsize=8)

        # PM10分布
        ax2 = axes[0, 1]
        im2 = ax2.imshow(pm10_grid, aspect='auto', origin='lower',
                        extent=[angles[0], angles[-1], distances[0], distances[-1]],
                        cmap='YlOrRd', vmin=0, vmax=200)
        ax2.set_xlabel('角度 (°)')
        ax2.set_ylabel('距离 (km)')
        ax2.set_title('PM10浓度 (μg/m³)')
        plt.colorbar(im2, ax=ax2)

        # alpha分布
        ax3 = axes[0, 2]
        im3 = ax3.imshow(alpha_grid, aspect='auto', origin='lower',
                        extent=[angles[0], angles[-1], distances[0], distances[-1]],
                        cmap='viridis', vmin=0, vmax=0.3)
        ax3.set_xlabel('角度 (°)')
        ax3.set_ylabel('距离 (km)')
        ax3.set_title('消光系数α (km⁻¹)')
        plt.colorbar(im3, ax=ax3)

        # S值变化
        ax4 = axes[1, 0]
        ax4.plot(angles, S_grid, 'b-', lw=1.5)
        ax4.axhline(np.mean(S_grid), color='r', ls='--', label=f'均值={np.mean(S_grid):.1f}')
        ax4.fill_between([REGION_A['min'], REGION_A['max']], S_MIN, S_MAX, alpha=0.2, color='g', label='区域A')
        ax4.fill_between([REGION_B['min'], REGION_B['max']], S_MIN, S_MAX, alpha=0.2, color='b', label='区域B')
        ax4.set_xlabel('角度 (°)')
        ax4.set_ylabel('S (sr)')
        ax4.set_title('S值随角度变化')
        ax4.legend(loc='upper right')
        ax4.grid(True, alpha=0.3)

        # k_pm25变化（标注站点位置）
        ax5 = axes[1, 1]
        ax5.plot(angles, k_pm25_grid, 'g-', lw=1.5, label='k_pm25')
        ax5.plot(angles, k_pm10_grid, 'm-', lw=1.5, label='k_pm10')

        # 标注站点位置
        if center_A_idx is not None:
            ax5.axvline(angles[center_A_idx], color='g', ls=':', lw=2, label='站点A核心')
            ax5.plot(angles[center_A_idx], k_pm25_grid[center_A_idx], 'go', markersize=10)
        if center_B_idx is not None:
            ax5.axvline(angles[center_B_idx], color='b', ls=':', lw=2, label='站点B核心')
            ax5.plot(angles[center_B_idx], k_pm25_grid[center_B_idx], 'bo', markersize=10)

        ax5.set_xlabel('角度 (°)')
        ax5.set_ylabel('k值 (m²/g)')
        ax5.set_title('k值随角度变化（站点锚定标注）')
        ax5.legend(loc='upper right', fontsize=8)
        ax5.grid(True, alpha=0.3)

        # 区域标注
        ax6 = axes[1, 2]
        ax6.fill_between([REGION_A['min'], REGION_A['max']], 0, 1, alpha=0.3, color='g', label='区域A')
        ax6.fill_between([REGION_B['min'], REGION_B['max']], 0, 1, alpha=0.3, color='b', label='区域B')

        # 标注站点核心区
        A_core_range = station_angle_info.get('A_core_range', (0, 0))
        B_core_range = station_angle_info.get('B_core_range', (0, 0))
        ax6.fill_between([A_core_range[0], A_core_range[1]], 0, 1, alpha=0.5, color='g', label='站点A核心')
        ax6.fill_between([B_core_range[0], B_core_range[1]], 0, 1, alpha=0.5, color='b', label='站点B核心')

        ax6.set_xlabel('角度 (°)')
        ax6.set_ylabel('区域标识')
        ax6.set_title('区域划分与站点核心区')
        ax6.legend(loc='upper right', fontsize=8)
        ax6.set_xlim(angles[0], angles[-1])
        ax6.set_ylim(0, 1)

        plt.suptitle(f'网格化反演结果 (时刻: {time}, 模型: {self.model_type})', fontsize=14)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=200, bbox_inches='tight')
            print(f"[OK] 可视化已保存: {save_path}")
        plt.close()

    def print_summary(self, results: List[Dict]):
        """打印统计摘要"""
        print("\n" + "=" * 60)
        print("网格化反演统计摘要")
        print("=" * 60)

        if not results:
            return

        print(f"\n处理时刻数: {len(results)}")

        for r in results[:3]:  # 只显示前3个时刻
            t = r['time']
            print(f"\n时刻 {t}:")
            print(f"  S值: 均值={np.mean(r['S_grid']):.1f} sr, 标准差={np.std(r['S_grid']):.1f} sr")
            print(f"  k_pm25: 均值={np.mean(r['k_pm25_grid']):.2f} m²/g")
            print(f"  k_pm10: 均值={np.mean(r['k_pm10_grid']):.2f} m²/g")

            # 新增：显示站点精调k值
            print(f"  [站点精调k值]")
            print(f"    东阳环保大楼: k_pm25={r['k_pm25_A_refined']:.3f}, k_pm10={r['k_pm10_A_refined']:.3f}")
            print(f"    广厦学院: k_pm25={r['k_pm25_B_refined']:.3f}, k_pm10={r['k_pm10_B_refined']:.3f}")

            print(f"  PM2.5: 网格均值={np.nanmean(r['pm25_grid']):.1f} μg/m³")
            print(f"  PM10:  网格均值={np.nanmean(r['pm10_grid']):.1f} μg/m³")

    def run_full_pipeline(self, max_times: int = None,
                          start_time: str = None, end_time: str = None) -> List[Dict]:
        """
        运行完整流程

        Args:
            max_times: 最大处理时刻数（测试模式）
            start_time: 开始时间字符串
            end_time: 结束时间字符串
        """
        print("\n" + "=" * 60)
        print(f"网格化反演流水线 (模型: {self.model_type})")
        print("=" * 60)
        print("\n改进说明: 站点核心角度强制使用精调k值，确保评估精度")

        if not self.load_models():
            return []

        results = self.run_batch_grid_inversion(max_times, start_time, end_time)
        self.save_grid_results(results)

        if results:
            vis_path = os.path.join(self.output_dir, f'grid_vis_{self.model_type}_sample.png')
            self.visualize_grid(results[0], vis_path)

        self.print_summary(results)

        # 新增：快速站点误差评估
        if results:
            self.quick_station_evaluation(results)
            # 新增：乡镇站点评估（v6）
            self.evaluate_validation_stations(results)

        return results

    def quick_station_evaluation(self, results: List[Dict]):
        """快速站点误差评估（验证方法合理性）"""
        print("\n" + "=" * 60)
        print("快速站点误差验证")
        print("=" * 60)

        # 加载站点监测数据
        station_files = {
            '东阳环保大楼': os.path.join(ATMOSPHERE_DATA_DIR, STATIONS['东阳环保大楼']['data_file']),
            '广厦学院': os.path.join(ATMOSPHERE_DATA_DIR, STATIONS['广厦学院']['data_file'])
        }

        station_obs = {}
        for name, file_path in station_files.items():
            if os.path.exists(file_path):
                df = pd.read_excel(file_path)
                if '时间' in df.columns:
                    df['time'] = pd.to_datetime(df['时间'], format='%Y-%m-%d %H')
                # 支持多种PM2.5列名变体
                pm25_possible = ['PM2.5', 'PM25', 'pm25', 'PM2_5', 'PM₂.₅']
                pm25_col = None
                for col in pm25_possible:
                    if col in df.columns:
                        pm25_col = col
                        break
                if pm25_col is None:
                    # 尝试模糊匹配
                    pm25_col = next((c for c in df.columns if 'PM2' in str(c) or 'PM25' in str(c)), None)
                if pm25_col:
                    df['PM25_obs'] = pd.to_numeric(df[pm25_col], errors='coerce')
                    station_obs[name] = df[['time', 'PM25_obs']]
                else:
                    print(f"[警告] {name}: 未找到PM2.5列，跳过")

        # 统计站点误差
        errors = {'东阳环保大楼': [], '广厦学院': []}
        refined_k_used = {'东阳环保大楼': [], '广厦学院': []}

        for result in results:
            time = result['time']
            k_A = result['k_pm25_A_refined']
            k_B = result['k_pm25_B_refined']
            refined_k_used['东阳环保大楼'].append(k_A)
            refined_k_used['广厦学院'].append(k_B)

            # 使用精调时保存的alpha_site（与精调k值一致）
            alpha_A = result.get('alpha_site_A')
            alpha_B = result.get('alpha_site_B')

            # 如果alpha_site不存在，使用fallback从网格提取（窗口改为5，与精调一致）
            if alpha_A is None or alpha_B is None:
                center_A_idx = result['station_angle_info']['center_A_idx']
                center_B_idx = result['station_angle_info']['center_B_idx']
                station_dist_A = STATIONS['东阳环保大楼']['distance']
                station_dist_B = STATIONS['广厦学院']['distance']
                dist_idx_A = np.argmin(np.abs(result['distances'] - station_dist_A))
                dist_idx_B = np.argmin(np.abs(result['distances'] - station_dist_B))
                window = 5  # 与精调时的窗口一致
                if alpha_A is None:
                    alpha_A = np.nanmean(result['alpha_grid'][max(0, dist_idx_A-window):min(250, dist_idx_A+window+1), center_A_idx])
                if alpha_B is None:
                    alpha_B = np.nanmean(result['alpha_grid'][max(0, dist_idx_B-window):min(250, dist_idx_B+window+1), center_B_idx])

            # 使用精调k值计算PM
            pm25_A = alpha_A * 1000.0 / k_A
            pm25_B = alpha_B * 1000.0 / k_B

            # 匹配真实值
            for name in ['东阳环保大楼', '广厦学院']:
                if name in station_obs:
                    obs_df = station_obs[name]
                    # 按小时匹配
                    hour_str = time.strftime('%Y-%m-%d %H')
                    match = obs_df[obs_df['time'].dt.strftime('%Y-%m-%d %H') == hour_str]
                    if len(match) > 0 and pd.notna(match['PM25_obs'].values[0]):
                        true_pm = match['PM25_obs'].values[0]
                        pred_pm = pm25_A if name == '东阳环保大楼' else pm25_B
                        rel_error = abs(pred_pm - true_pm) / max(true_pm, 5.0)
                        errors[name].append(rel_error)

        # 打印结果
        print(f"\n验证时刻数: {len(results)}")
        print(f"\n[精调k值统计]")
        print(f"  东阳环保大楼: 均值={np.mean(refined_k_used['东阳环保大楼']):.3f}, 范围=[{np.min(refined_k_used['东阳环保大楼']):.3f}, {np.max(refined_k_used['东阳环保大楼']):.3f}]")
        print(f"  广厦学院: 均值={np.mean(refined_k_used['广厦学院']):.3f}, 范围=[{np.min(refined_k_used['广厦学院']):.3f}, {np.max(refined_k_used['广厦学院']):.3f}]")

        print(f"\n[站点PM2.5误差]")
        for name in ['东阳环保大楼', '广厦学院']:
            if errors[name]:
                mre = np.mean(errors[name]) * 100
                print(f"  {name}: MRE={mre:.2f}% (n={len(errors[name])})")
            else:
                print(f"  {name}: 无匹配数据")

        # 与HybridInference对比
        print(f"\n[对比参考] HybridInference_08误差约5%, 本方法目标误差应接近此值")

    def evaluate_validation_stations(self, results: List[Dict]):
        """
        评估乡镇站点（验证站点）的反演精度

        乡镇站点不参与网格化反演，但用于验证模型泛化能力。
        输出小时级反演浓度与监测浓度的相对误差和R²。

        Args:
            results: 网格化反演结果列表
        """
        print("\n" + "=" * 60)
        print("乡镇站点（验证站点）评估")
        print("=" * 60)

        if not results:
            print("[警告] 无反演结果")
            return

        # 加载乡镇站点监测数据
        validation_files = {}
        for name, info in VALIDATION_STATIONS.items():
            # 乡镇站点数据文件路径（与省控站点同目录，已统一为.xlsx格式）
            file_name = info.get('data_file', '')
            if file_name:
                validation_files[name] = os.path.join(ATMOSPHERE_DATA_DIR, file_name)

        # 读取监测数据
        station_obs = {}
        for name, file_path in validation_files.items():
            if not os.path.exists(file_path):
                print(f"[警告] 乡镇站点数据文件不存在: {file_path}")
                continue

            try:
                # 明确使用openpyxl引擎读取.xlsx文件
                df = pd.read_excel(file_path, engine='openpyxl')
                # 乡镇站点时间列可能是"监测时间"
                if '监测时间' in df.columns:
                    df['time'] = pd.to_datetime(df['监测时间'])
                elif '时间' in df.columns:
                    df['time'] = pd.to_datetime(df['时间'])
                else:
                    # 尝试第一列作为时间
                    df['time'] = pd.to_datetime(df.iloc[:, 0])

                # 查找PM2.5和PM10列
                pm25_col = None
                pm10_col = None
                for col in df.columns:
                    col_str = str(col)
                    if 'PM2.5' in col_str or 'PM25' in col_str:
                        pm25_col = col
                    if 'PM10' in col_str:
                        pm10_col = col

                if pm25_col is None:
                    print(f"[警告] {name}: 未找到PM2.5列")
                    continue

                df['PM25_obs'] = pd.to_numeric(df[pm25_col], errors='coerce')
                if pm10_col:
                    df['PM10_obs'] = pd.to_numeric(df[pm10_col], errors='coerce')
                else:
                    df['PM10_obs'] = np.nan

                station_obs[name] = df[['time', 'PM25_obs', 'PM10_obs']].dropna(subset=['PM25_obs'])
                print(f"[OK] 加载 {name}: {len(station_obs[name])} 条有效记录")

            except Exception as e:
                print(f"[错误] 加载 {name} 失败: {e}")

        if not station_obs:
            print("[警告] 无乡镇站点监测数据")
            return

        # 提取乡镇站点位置的反演值
        validation_results = {name: {'pred_pm25': [], 'pred_pm10': [], 'obs_pm25': [], 'obs_pm10': [], 'hour': []}
                             for name in station_obs.keys()}

        for result in results:
            time = result['time']
            hour_str = time.strftime('%Y-%m-%d %H')
            distances = result['distances']
            angles = result['angles']

            for name, info in VALIDATION_STATIONS.items():
                if name not in station_obs:
                    continue

                # 找到乡镇站点在网格中的位置
                station_dist = info['distance']
                station_azimuth = info['azimuth']

                dist_idx = np.argmin(np.abs(distances - station_dist))
                angle_idx = np.argmin(np.abs(angles - station_azimuth))

                # 提取站点位置的反演值（±3个距离门平均）
                window = 3
                dist_start = max(0, dist_idx - window)
                dist_end = min(DISTANCE_GATES, dist_idx + window + 1)

                pm25_val = np.nanmean(result['pm25_grid'][dist_start:dist_end, angle_idx])
                pm10_val = np.nanmean(result['pm10_grid'][dist_start:dist_end, angle_idx])

                if np.isnan(pm25_val):
                    continue

                # 匹配监测数据
                obs_df = station_obs[name]
                match = obs_df[obs_df['time'].dt.strftime('%Y-%m-%d %H') == hour_str]

                if len(match) > 0:
                    obs_pm25 = match['PM25_obs'].values[0]
                    obs_pm10 = match['PM10_obs'].values[0] if 'PM10_obs' in match.columns else np.nan

                    if pd.notna(obs_pm25):
                        validation_results[name]['pred_pm25'].append(pm25_val)
                        validation_results[name]['pred_pm10'].append(pm10_val)
                        validation_results[name]['obs_pm25'].append(obs_pm25)
                        validation_results[name]['obs_pm10'].append(obs_pm10)
                        validation_results[name]['hour'].append(hour_str)

        # 计算各站点评估指标
        print("\n" + "-" * 60)
        print("乡镇站点小时级评估结果")
        print("-" * 60)

        all_results = []

        for name in station_obs.keys():
            data = validation_results[name]
            n = len(data['pred_pm25'])

            if n < 5:
                print(f"\n{name}: 有效匹配数不足 (n={n})")
                continue

            pred_pm25 = np.array(data['pred_pm25'])
            obs_pm25 = np.array(data['obs_pm25'])

            # 计算评估指标
            # 相对误差
            rel_errors = np.abs(pred_pm25 - obs_pm25) / np.maximum(obs_pm25, 1.0)
            mre = np.mean(rel_errors)

            # MAE
            mae = np.mean(np.abs(pred_pm25 - obs_pm25))

            # RMSE
            rmse = np.sqrt(np.mean((pred_pm25 - obs_pm25) ** 2))

            # R²
            if np.std(obs_pm25) > 0 and np.std(pred_pm25) > 0:
                r2 = 1 - np.sum((obs_pm25 - pred_pm25) ** 2) / np.sum((obs_pm25 - np.mean(obs_pm25)) ** 2)
                r2 = max(r2, -1.0)  # R²最小为-1
            else:
                r2 = np.nan

            print(f"\n{name}:")
            print(f"  样本数: {n}")
            print(f"  反演PM2.5均值: {np.mean(pred_pm25):.1f} μg/m³")
            print(f"  监测PM2.5均值: {np.mean(obs_pm25):.1f} μg/m³")
            print(f"  平均相对误差(MRE): {mre*100:.1f}%")
            print(f"  MAE: {mae:.1f} μg/m³")
            print(f"  RMSE: {rmse:.1f} μg/m³")
            print(f"  R²: {r2:.4f}" if not np.isnan(r2) else "  R²: N/A")

            all_results.append({
                'station': name,
                'n': n,
                'pred_mean': np.mean(pred_pm25),
                'obs_mean': np.mean(obs_pm25),
                'MRE': mre,
                'MAE': mae,
                'RMSE': rmse,
                'R2': r2
            })

        # 打印汇总表
        if all_results:
            print("\n" + "=" * 60)
            print("乡镇站点评估汇总表")
            print("=" * 60)
            print(f"{'站点':<12} {'N':<6} {'反演均值':<10} {'监测均值':<10} {'MRE(%)':<10} {'R²':<10}")
            print("-" * 60)
            for r in all_results:
                print(f"{r['station']:<12} {r['n']:<6} {r['pred_mean']:<10.1f} {r['obs_mean']:<10.1f} {r['MRE']*100:<10.1f} {r['R2']:<10.4f}")

        return all_results


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("GridInversion_09 网格化反演模块（改进版：站点角度k值锚定）")
    print("=" * 60)

    print("\n请选择模型类型:")
    print("  1. 预监督模型")
    print("  2. 强化学习模型")

    model_choice = input("请输入选择（默认2）：").strip()
    model_type = 'pretrain' if model_choice == '1' else 'rl'

    print("\n请选择处理模式:")
    print("  1. 测试模式（处理3个时刻）")
    print("  2. 全量模式")
    print("  3. 时间段模式（指定时间范围，精确到小时）")

    mode_choice = input("请输入选择（默认1）：").strip()

    max_times = None
    start_time = None
    end_time = None

    if mode_choice == '1':
        max_times = 3
    elif mode_choice == '3':
        print("\n请输入时间段（格式：YYYY-MM-DD HH）精确到小时：")
        start_time = input("  开始时间（如 2025-11-15 08）：").strip()
        end_time = input("  结束时间（如 2025-11-15 12）：").strip()
        if not start_time:
            print("[警告] 未输入开始时间，将从头开始处理")
        if not end_time:
            print("[警告] 未输入结束时间，将处理到最后")

    inverter = GridInverter(model_type=model_type)
    results = inverter.run_full_pipeline(max_times=max_times,
                                          start_time=start_time, end_time=end_time)

    print("\n" + "=" * 60)
    print("网格化反演完成!")
    print("=" * 60)