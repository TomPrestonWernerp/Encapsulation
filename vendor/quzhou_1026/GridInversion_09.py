#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
网格化反演模块 - 统一站点PM反推法版（v6）

功能：
1. 支持预监督模型和强化学习模型两种输入
2. 神经网络动态输出S、k_pm25、k_pm10三个参数
3. 整个平面统一使用站点PM反推法计算边界值

改进要点（v6 - 统一边界值计算方法）：
【核心改进】整个平面统一使用站点PM反推法，不再使用斜率法
- 参考点选取：在有效信号范围内搜索（考虑遮挡）
- 边界值计算：统一使用站点PM浓度反推，按角度距离加权
- 遮挡处理：
  · Case A: ref_dist > station_dist → 直接使用站点PM反推边界值，后向积分
  · Case B: ref_dist ≤ station_dist → 分段积分（近场前向+中场后向+远场锚定）
- 站点数据缺失：使用上一时刻数值代替
- 删除斜率法及相关校正因子计算

六步法参数确定策略（v6简化版）：
┌─────────────────────────────────────────────────────────────────┐
│ Step 1-2: 基础参数预测与站点k值微调（保持不变）                    │
├─────────────────────────────────────────────────────────────────┤
│ Step 3: 物理权重融合（保持不变）                                  │
├─────────────────────────────────────────────────────────────────┤
│ Step 4: 角度平滑（简化：站点核心角度锚定保护）                     │
├─────────────────────────────────────────────────────────────────┤
│ Step 5: 物理约束（保持不变）                                      │
├─────────────────────────────────────────────────────────────────┤
│ Step 6: PM网格计算（统一使用站点PM反推法）                        │
│   - 所有角度统一调用run_inversion_unified                        │
│   - 考虑遮挡情况下的参考点位置                                    │
│   - 参考点距离≤站点距离时采用分段积分                              │
└─────────────────────────────────────────────────────────────────┘
"""
import os
import glob
import pickle
import json
import gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Set
from scipy.ndimage import gaussian_filter, median_filter, uniform_filter1d
from tqdm import tqdm
import matplotlib.pyplot as plt

# 导入全局配置
from config import (
    OUTPUT_DIR, PROCESSED_DATA_FILE, PRETRAINED_MODEL_FILE,
    RADAR_RANGE, RADAR_RESOLUTION, DISTANCE_GATES, ANGLE_RESOLUTION, ANGLE_GATES,
    ANGLE_MIN, ANGLE_MAX, YAW_ANGLE,
    S_MIN, S_MAX, K_PM25_MIN, K_PM25_MAX, K_PM10_MIN, K_PM10_MAX,
    PM_MIN_PHYSICAL, PM_MAX_PHYSICAL, PM_GROWTH_FACTOR,
    STATIONS, VALIDATION_STATIONS, TRAINING_STATION_SECTORS, SECTOR_ANGLES,
    FEATURE_DIM_BY_TYPE, STATION_FEATURE_DIM,
    MOLECULAR_LIDAR_RATIO, MOLECULAR_EXTINCTION_1550NM, device, ATMOSPHERE_DATA_DIR, VALIDATION_STATIONS_DIR,
    INVERSION_RESULTS_DIR,
    DENSITY_DEBIAS_ENABLE, DENSITY_DEBIAS_FILE,
    DENSITY_DEBIAS_GAMMA, DENSITY_DEBIAS_R_PROTECT_KM, DENSITY_DEBIAS_D0_KM,
    DENSITY_DEBIAS_MAX_GAIN, DENSITY_DEBIAS_MIN_GAIN, DENSITY_DEBIAS_REF_BAND,
    DENSITY_DEBIAS_SMOOTH_GATES, DENSITY_DEBIAS_MIN_VALID_FRAC,
    DENSITY_DEBIAS_ANGLE_SMOOTH_GATES, DENSITY_DEBIAS_ANGLE_MARGIN_DEG,
    REF_SHARE_WINDOW,
    ANGULAR_SMOOTH_WINDOW, ANGULAR_SMOOTH_MARGIN_DEG,
    INPUT_ANGLE_SMOOTH_WINDOW,
    DENSITY_RADIAL_FLATTEN_ENABLE, DENSITY_RADIAL_FLATTEN_GAMMA,
    DENSITY_RADIAL_FLATTEN_MAX_GAIN, DENSITY_RADIAL_FLATTEN_MIN_GAIN,
    DENSITY_RADIAL_FLATTEN_REF_BAND, DENSITY_RADIAL_FLATTEN_SMOOTH_GATES,
)

# ==================== 五区域常量（与训练/推理保持一致）====================
REGION_CODES = ['A', 'B', 'C', 'D', 'E']

# α（消光系数）的绝对上限 (km⁻¹)。与 k 解耦，用于防止 k 异常大时反演上限跟着放大：
# k_pm25 可达 13.5（= K_PM25_MAX × 1.5），此时仅靠 0.5·k 的上限形同虚设，
# 实测 α 曾冲到 1.35、PM2.5 破 100（自洽性检查已排除赋值 bug）。
# 0.60 对应 PM2.5 约 44~230 μg/m³（视 k 而定），覆盖实际观测范围。
ALPHA_ABS_MAX = 0.60

# 区域码 -> 锚定站点名称
STATION_OF_REGION = {cfg['region_code']: name
                     for name, cfg in TRAINING_STATION_SECTORS.items()}
# 站点名称 -> 区域码
REGION_OF_STATION = {name: cfg['region_code']
                     for name, cfg in TRAINING_STATION_SECTORS.items()}
# 区域码 -> (角度起, 角度止)
REGION_RANGES = {code: (cfg['start'], cfg['end'])
                 for code, cfg in SECTOR_ANGLES.items()}

CORE_RANGE = 5.0          # 站点核心区：方位角±5°（完全锚定）
TRANSITION_RANGE = 10.0   # 过渡区：±5°~±10°（与相邻区域加权融合）

# 分片保存阈值：每处理这么多时刻就把结果落盘一次并释放内存。
# 单时刻结果含 3 张 250×500 float64 网格（≈3.5 MB），全量 1687 时刻约 6 GB，
# 若全部累积到最后再整体 pickle 会触发 MemoryError；分片后峰值内存约
# SAVE_CHUNK_SIZE × 单时刻大小（50 × 3.5 MB ≈ 175 MB），与总时刻数无关。
SAVE_CHUNK_SIZE = 50

# 站点特征向量中气象量的索引（A/B型18维与C型16维不同）
# A/B型: PM25,PM10,SO2,NO2,VOCs,PM1_0,TSP,Temp,RH,Pressure,WS,WD,...
# C  型: PM25,PM10,VOCs,PM1_0,TSP,Temp,RH,Pressure,WS,WD,...
FEATURE_IDX_BY_TYPE = {
    'A': {'PM25': 0, 'PM10': 1, 'RH': 8, 'WS': 10, 'WD': 11},
    'B': {'PM25': 0, 'PM10': 1, 'RH': 8, 'WS': 10, 'WD': 11},
    'C': {'PM25': 0, 'PM10': 1, 'RH': 6, 'WS': 8, 'WD': 9},
}

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150


# ==================== Fernald反演引擎 ====================

class FernaldInversionEngine:
    """Fernald反演引擎"""

    def __init__(self):
        self.alpha_mol_km = MOLECULAR_EXTINCTION_1550NM  # 分子消光系数 (km⁻¹)
        self.S_mol = MOLECULAR_LIDAR_RATIO
        self.beta_mol = self.alpha_mol_km / self.S_mol

    def compute_beta_max(self, S: float, k_pm25: float,
                         beta_ref: float = None) -> float:
        """
        计算 β 上限，取以下两者的较小值：

        1) 全局浓度兜底：α_max = PM_MAX_PHYSICAL · k_pm25 / 1000，
           由 α = S·(β − β_mol) + α_mol 反推 β_cap = α_max / S + β_mol；
        2) 锚点相对约束：β_cap = PM_GROWTH_FACTOR · beta_ref，
           即剖面浓度相对锚点（站点实测 PM / 区域加权 PM_ref）最多放大该倍数。

        只保留 (1) 会让上限相对锚点过松（PM_MAX=500 而锚点通常仅十几），
        剖面将脱离锚点自由膨胀；必须同时保留 (2)。
        beta_ref 为 None 时退化为仅用 (1)（兼容旧调用）。
        """
        beta_cap = PM_MAX_PHYSICAL * k_pm25 / (1000.0 * S) + self.beta_mol
        if beta_ref is not None:
            beta_cap = min(beta_cap, PM_GROWTH_FACTOR * beta_ref)
        return beta_cap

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
        """基于PM估算边界值

        α 上下限由浓度物理范围反推（随 k 自适应），取代写死的 clip(0.01, 0.35)：
        原下限 0.01 在低 k 区域会强制抬高浓度（k=0.36 时隐含 PM≥27.8 μg/m³）。
        """
        alpha_aer = true_pm25 * k_pm25 / 1000.0
        alpha_aer = np.clip(alpha_aer,
                            PM_MIN_PHYSICAL * k_pm25 / 1000.0,
                            PM_MAX_PHYSICAL * k_pm25 / 1000.0)
        alpha_total = alpha_aer + self.alpha_mol_km
        beta_aer = alpha_aer / S
        beta_total = beta_aer + self.beta_mol
        return alpha_total, beta_total

    def fernald_backward(self, X_r: np.ndarray, distances: np.ndarray,
                         S: float, ref_idx: int, alpha_ref: float, beta_ref: float,
                         beta_max: float = None) -> np.ndarray:
        """Fernald后向积分

        Args:
            beta_max: β 上限（由 compute_beta_max 反推）。
                      None 时回退为旧行为（后向 beta_ref*2、前向 beta_ref）。
        """
        n = len(X_r)
        X_clean = self.preprocess_signal(X_r)

        alpha = np.zeros(n)
        beta = np.zeros(n)

        alpha[ref_idx] = alpha_ref
        beta[ref_idx] = beta_ref

        X_ref = max(X_clean[ref_idx], 1e-10)

        # α 上限与 β 上限同源，避免两套上限互相打架：
        # 由 α = S·(β − β_mol) + α_mol 反推 α_ceiling = S·(beta_max − β_mol) + α_mol。
        # beta_max 为 None 时回退为旧的写死上限 1.0。
        if beta_max is None:
            alpha_ceiling = 1.0
        else:
            alpha_ceiling = S * max(0.0, beta_max - self.beta_mol) + self.alpha_mol_km

        # 后向积分
        for i in range(ref_idx - 1, -1, -1):
            X_i = X_clean[i]
            dr_km = distances[ref_idx] - distances[i]

            exp_factor = 2.0 * (S - self.S_mol) * self.beta_mol * dr_km
            exp_factor = np.clip(exp_factor, -30, 30)
            G = (X_i / X_ref) * np.exp(exp_factor)

            denom = 1.0 / beta_ref + 2.0 * S * dr_km
            if denom > 1e-10:
                beta[i] = np.clip(G / denom, self.beta_mol,
                                  beta_ref * 2 if beta_max is None else beta_max)
            else:
                beta[i] = beta[i+1] if i < ref_idx - 1 else beta_ref

            beta_aer = max(0, beta[i] - self.beta_mol)
            alpha[i] = np.clip(S * beta_aer + self.alpha_mol_km, self.alpha_mol_km, alpha_ceiling)

        # 前向积分
        for i in range(ref_idx + 1, n):
            X_i = X_clean[i]
            dr_km = distances[i] - distances[ref_idx]

            exp_factor = 2.0 * (S - self.S_mol) * self.beta_mol * dr_km
            exp_factor = np.clip(exp_factor, -30, 30)
            G = (X_i / X_ref) * np.exp(exp_factor)

            denom = 1.0 / beta_ref + 2.0 * S * dr_km
            if denom > 1e-10:
                beta[i] = np.clip(G / denom, self.beta_mol,
                                  beta_ref if beta_max is None else beta_max)
            else:
                beta[i] = beta[i-1]

            beta_aer = max(0, beta[i] - self.beta_mol)
            alpha[i] = np.clip(S * beta_aer + self.alpha_mol_km, self.alpha_mol_km, alpha_ceiling)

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

    # ==================== v6新增：统一边界值计算方法 ====================

    def compute_region_weights(self, angle: float, region_params: Dict) -> Dict[str, float]:
        """
        计算当前角度对各区域站点的归一化权重（角度距离指数衰减）

        与旧实现（A/B两站归一化）保持同一机制：指数衰减只决定相对比例，
        归一化后总和为1，因此区域外（盲区）角度同样得到数值，等价于对最近区域的外推。

        Args:
            angle: 当前角度
            region_params: {region_code: {'azimuth': ...}}

        Returns:
            {region_code: 归一化权重}，总和为1
        """
        lambda_dist = 30.0  # 衰减参数（与旧实现一致）

        raw = {}
        for region, params in region_params.items():
            azimuth = params.get('azimuth')
            if azimuth is None:
                continue
            d = abs(angle - azimuth)
            d = min(d, 360 - d)  # 处理角度循环
            raw[region] = np.exp(-d / lambda_dist)

        total = sum(raw.values())
        if total <= 0:
            n = len(raw)
            return {r: 1.0 / n for r in raw} if n > 0 else {}

        return {r: w / total for r, w in raw.items()}

    def calculate_boundary_from_region_pm(self, angle: float,
                                           region_params: Dict,
                                           S: float,
                                           k_pm25: float = None,
                                           weights: Dict = None) -> Tuple[float, float]:
        """
        基于各区域站点PM浓度计算边界值（考虑角度距离权重）

        Args:
            angle: 当前角度
            region_params: {region_code: {'pm25':..., 'k_pm25':..., 'azimuth':...}}
            S: 消光-后向散射比
            k_pm25: 当前角度的 k_pm25。传入时用它构造 α（而非区域加权的 k_ref），
                    使 α 与后续 PM=α·1000/k 使用同一个 k ——
                    否则会引入 PM = PM_ref·(k_ref/k_final) 的倍率误差，
                    而 k 跨区域可相差 25 倍（0.359~9.0），这是"非站点区整体偏高"的主因。
            weights: 角度权重 {region_code: w}，应为对应 Step 3 参数融合的权重，
                     以保证边界 PM 与参数融合口径一致；为空时回退为纯几何权重。

        Returns:
            (alpha_ref, beta_ref): 边界值
        """
        # 1-3. 权重：优先用调用方传入的（与参数融合同源），否则用几何权重
        if weights is None or len(weights) == 0:
            weights = self.compute_region_weights(angle, region_params)

        # 4. 加权计算参考PM；k 优先取当前角度的 k，保证 α↔PM 自洽
        PM_ref = 0.0
        k_ref = 0.0
        for region, w in weights.items():
            params = region_params[region]
            PM_ref += w * params['pm25']
            k_ref += w * params['k_pm25']
        if k_pm25 is not None:
            k_ref = k_pm25

        # 5. 计算边界值（α 上下限由浓度物理范围反推，随 k 自适应）
        alpha_aer = PM_ref * k_ref / 1000.0
        alpha_aer = np.clip(alpha_aer,
                            PM_MIN_PHYSICAL * k_ref / 1000.0,
                            PM_MAX_PHYSICAL * k_ref / 1000.0)
        alpha_ref = alpha_aer + self.alpha_mol_km

        beta_aer = alpha_aer / S
        beta_ref = beta_aer + self.beta_mol

        return alpha_ref, beta_ref

    def find_reference_point_in_range(self, signal: np.ndarray, distances: np.ndarray,
                                       valid_start: int, valid_end: int) -> int:
        """
        在指定有效范围内搜索参考点

        Args:
            signal: 信号剖面
            distances: 距离数组
            valid_start: 有效信号起始索引
            valid_end: 有效信号终止索引

        Returns:
            参考点索引
        """
        X_clean = self.preprocess_signal(signal)

        n_valid = valid_end - valid_start

        # 在有效范围的75%-95%区间搜索
        search_start = valid_start + int(n_valid * 0.75)
        search_end = valid_start + int(n_valid * 0.95)

        # 若搜索范围不足，放宽到50%-95%
        if search_end - search_start < 10:
            search_start = valid_start + int(n_valid * 0.50)
            search_end = valid_start + int(n_valid * 0.95)

        # 确保搜索范围在有效范围内
        search_start = max(valid_start + 5, search_start)
        search_end = min(valid_end - 5, search_end)

        if search_end <= search_start:
            # 极端情况：返回有效范围中点
            return (valid_start + valid_end) // 2

        # 找稳定性最好的点（变异系数最小）
        best_idx = search_start
        best_cv = np.inf
        window = 8

        for idx in range(search_start, search_end):
            win_start = max(0, idx - window)
            win_end = min(len(signal), idx + window + 1)
            win = X_clean[win_start:win_end]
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

    def fernald_forward(self, signal: np.ndarray, distances: np.ndarray,
                        S: float, start_idx: int, alpha_start: float) -> np.ndarray:
        """
        前向积分（从近向远）

        用于近场段（参考点在近场时），从start_idx向远端积分。

        注意：Fernald公式中的距离差是绝对值，无论积分方向如何，公式符号相同。

        Args:
            signal: 信号剖面
            distances: 距离数组
            S: 消光-后向散射比
            start_idx: 起始点索引（边界条件位置）
            alpha_start: 起始点alpha值

        Returns:
            alpha_profile: alpha剖面数组
        """
        n = len(signal)
        X_clean = self.preprocess_signal(signal)

        alpha = np.zeros(n)
        beta = np.zeros(n)

        alpha[start_idx] = alpha_start
        beta_start_aer = max(0, alpha_start - self.alpha_mol_km)
        beta[start_idx] = beta_start_aer / S + self.beta_mol

        X_start = max(X_clean[start_idx], 1e-10)

        # 本函数不接收 beta_max，α 上限保持旧行为（未与 β 上限统一）
        alpha_ceiling = 1.0

        # 前向积分（从start_idx向远端）
        # 公式与后向积分相同，距离差取绝对值
        for i in range(start_idx + 1, n):
            X_i = X_clean[i]
            dr_km = distances[i] - distances[start_idx]  # 正值

            # 修正：使用与后向积分相同的符号（正号和加号）
            exp_factor = 2.0 * (S - self.S_mol) * self.beta_mol * dr_km
            exp_factor = np.clip(exp_factor, -30, 30)
            G = (X_i / X_start) * np.exp(exp_factor)

            denom = 1.0 / beta[start_idx] + 2.0 * S * dr_km  # 加号
            if denom > 1e-10:
                beta[i] = np.clip(G / denom, self.beta_mol, beta[start_idx] * 2)
            else:
                beta[i] = beta[i - 1] if i > start_idx + 1 else beta[start_idx]

            beta_aer = max(0, beta[i] - self.beta_mol)
            alpha[i] = np.clip(S * beta_aer + self.alpha_mol_km, self.alpha_mol_km, alpha_ceiling)

        # 平滑处理
        alpha = gaussian_filter(alpha, sigma=0.5)
        alpha[start_idx] = alpha_start

        return alpha

    def smooth_segment_junctions(self, alpha_profile: np.ndarray,
                                  junction_indices: List[int]) -> np.ndarray:
        """
        段间平滑连接（线性插值）

        Args:
            alpha_profile: 可能存在段间跳变的alpha剖面
            junction_indices: 段连接点索引列表

        Returns:
            平滑后的alpha剖面
        """
        alpha_smooth = alpha_profile.copy()
        n = len(alpha_smooth)

        for idx in junction_indices:
            if idx < 2 or idx >= n - 2:
                continue

            # 获取连接点前后的有效值
            left_val = alpha_smooth[idx - 1]
            right_val = alpha_smooth[idx]

            if not np.isnan(left_val) and not np.isnan(right_val):
                # 线性插值平滑过渡（前后各2门）
                for i in range(max(0, idx - 2), min(n, idx + 2)):
                    t = (i - (idx - 2)) / 4.0
                    t = np.clip(t, 0, 1)
                    alpha_smooth[i] = left_val * (1 - t) + right_val * t

        return alpha_smooth

    def run_inversion_unified(self, signal: np.ndarray, distances: np.ndarray,
                               S: float, k_pm25: float,
                               region_params: Dict,
                               current_angle: float,
                               weights: Dict = None,
                               ref_idx: int = None) -> Tuple[np.ndarray, Dict]:
        """
        统一反演方法（整个平面使用区域站点PM反推法，处理遮挡情况）

        Args:
            signal: 单角度信号剖面
            distances: 距离数组
            S: 消光-后向散射比
            k_pm25: 当前角度的k_pm25
            region_params: 五区域精调参数字典
                           {region_code: {'pm25':.., 'k_pm25':.., 'station_dist':.., 'azimuth':..}}
            current_angle: 当前角度
            weights: 角度权重 {region_code: w}（Step 3 的复合权重），
                     用于计算边界 PM；为空时回退为几何权重。
            ref_idx: 参考点门索引。外部传入时直接使用（Step 5.5 已对相邻角度做过
                     中值平滑）；为 None 时按「有效范围 75%~95% 内变异系数最小」自行搜索。

        Returns:
            (alpha_profile, info): 反演结果和信息字典
        """
        n = len(signal)

        # Step 1: 确定有效信号范围
        valid_start, valid_end = self.find_valid_signal_range(signal)

        if valid_end - valid_start < 15:
            # 有效信号过短，返回NaN剖面
            return np.full(n, np.nan), {'valid': False, 'reason': '有效信号不足'}

        # Step 2: 参考点。外部传入时直接使用（Step 5.5 的角度共享已做过中值平滑），
        # 否则按「有效范围 75%~95% 内变异系数最小」自行搜索。
        if ref_idx is None:
            ref_idx = self.find_reference_point_in_range(signal, distances, valid_start, valid_end)
        ref_idx = int(np.clip(int(ref_idx), valid_start + 1, valid_end - 1))
        ref_dist = distances[ref_idx]

        # Step 3: 计算各区域归一化权重，得到加权站点距离
        weights = self.compute_region_weights(current_angle, region_params)

        station_dist = 0.0
        for region, w in weights.items():
            station_dist += w * region_params[region]['station_dist']

        # Step 4: 计算站点位置的alpha真值（边界值）
        # 传入当前角度的 k_pm25 与角度权重：保证 α 构造与后续 PM=α·1000/k 使用同一个 k
        alpha_station, beta_station = self.calculate_boundary_from_region_pm(
            current_angle, region_params, S,
            k_pm25=k_pm25, weights=weights
        )

        # β 上限由浓度物理上限反推，并与锚点相对约束取小（替代原先的相对上限 beta_ref*2）
        beta_max = self.compute_beta_max(S, k_pm25, beta_ref=beta_station)

        # Step 5: 判断参考点与站点距离关系
        # 留0.3km余量，避免边界情况抖动
        if ref_dist > station_dist + 0.3:
            # ===== Case A: 参考点距离 > 站点距离（正常情况）=====
            # 锚点重定位（带三层保护）：反解参考点边界，使站点 α 精确等于 alpha_station。
            # 它把 α 的角度突变从 44% 压到 30%（因为 alpha_station 由区域加权 PM 决定，
            # 在角度上是平滑的）；三层保护防止弱信号角度把边界推到非物理值。
            alpha_profile, alpha_ref_used = self._invert_with_station_anchor(
                signal, distances, S, k_pm25, ref_idx,
                alpha_station, beta_station, beta_max, station_dist
            )

            info = {
                'valid': True,
                'case': 'A',
                'ref_idx': ref_idx,
                'ref_dist': float(ref_dist),
                'station_dist': float(station_dist),
                'alpha_ref': float(alpha_ref_used),
                'anchor_at_station': True,
                'method': 'unified_station_pm_anchored',
            }

        else:
            # ===== Case B: 参考点距离 ≤ 站点距离（遮挡情况）=====
            # 简化策略：直接以站点位置为参考点，后向积分覆盖整个有效范围
            #
            # 物理依据：
            # - 参考点在近场意味着远场信号不稳定（遮挡或异常）
            # - 站点位置的alpha由站点PM反推，是可靠的边界值
            # - 从站点位置向近端后向积分，覆盖有效信号范围

            # 计算站点距离门索引
            station_idx = self.get_station_idx(distances, station_dist)

            # 确保station_idx在有效范围内
            station_idx = min(max(station_idx, valid_start + 5), valid_end - 5)

            # 直接以站点位置为参考点，后向积分
            # 站点位置的alpha由站点PM反推（alpha_station）
            try:
                # 对整个有效信号范围执行后向积分
                # 参考点设为station_idx，边界值使用站点PM反推的alpha
                alpha_profile = self.fernald_backward(
                    signal, distances, S,
                    station_idx, alpha_station, beta_station,
                    beta_max=beta_max
                )

                # 将有效范围外的值设为NaN
                alpha_profile[:valid_start] = np.nan
                alpha_profile[valid_end:] = np.nan

            except Exception as e:
                # 积分失败，返回NaN
                alpha_profile = np.full(n, np.nan)

            info = {
                'valid': True,
                'case': 'B',
                'ref_idx': station_idx,  # 使用站点位置作为参考点
                'ref_dist': float(distances[station_idx]),
                'station_dist': float(station_dist),
                'original_ref_idx': ref_idx,  # 原始参考点
                'alpha_ref': float(alpha_station),
                'method': 'unified_station_pm_simplified'
            }

        # α 绝对上限统一收口：fernard_backward 内部的 alpha_ceiling ≈ 2×alpha_ref，
        # 即使 a_cap 把 alpha_ref 限到 0.6，最终剖面仍可达 ~1.2（实测 1.204）。
        # 这里对 Case A / Case B 的最终剖面统一裁剪，保证浓度场的 α 不越界。
        alpha_profile = np.minimum(alpha_profile, ALPHA_ABS_MAX)

        return alpha_profile, info

    def _invert_with_station_anchor(self, signal, distances, S, k_pm25, ref_idx,
                                    alpha_station, beta_station, beta_max,
                                    station_dist, max_iter=4, tol=1e-3):
        """
        【已启用 · 带三层保护】锚点重定位：反解参考点处的边界值，
        使【站点处】的 α 精确等于 alpha_station（区域加权站点 PM 反推值）。

        三层保护（上一版无保护时 α 曾冲到 5.5 km⁻¹、PM2.5 破 1000）：
          1. 放大倍数上限：alpha_ref ≤ min(PM_MAX·k/1000+α_mol, 3×alpha_station)
          2. 阻尼：alpha_ref *= sqrt(ratio)，避免单次迭代冲过头
          3. 发散回退：迭代后 |alpha_site − alpha_station| > 50% ⇒ 回退到原边界

        副作用：站点浓度会从「积分值」变为「alpha_station 对应值」，变化幅度
        即当前训练站点 MRE（0.34%~1.53%），方向是更贴近监测值。

        锚点重定位：反解参考点处的边界值，使【站点处】的 α 精确等于 alpha_station。

        问题背景
        --------
        fernald_backward 的边界赋在【参考点】上：
            alpha[ref_idx] = alpha_ref;  beta[ref_idx] = beta_ref
        站点处的 α 是从参考点向近端积分出来的。因此相邻角度的 ref_idx 只要差
        10~30 门，dr = |r_ref − r_station| 就变 0.3~0.9 km，站点 α 随之漂 20~30%。

        做法
        ----
        Fernald 后向积分对边界值近似线性（α_site ≈ κ·α_ref），按比值缩放即可快速收敛：
            α_ref ← α_ref · (alpha_station / α_site)
        同步更新 β_ref = (α_ref − α_mol)/S + β_mol 与 beta_max（保持 α/β 上限同源）。

        Returns:
            (alpha_profile, alpha_ref_used)
        """
        # 注意：本方法是 FernaldInversionEngine 的内部方法，self 即 engine，
        # 直接取 self.alpha_mol_km / self.beta_mol；写 self.fernald.xxx 会 AttributeError
        # （self.fernald 是 GridInverter 的属性，不是 engine 的）。
        alpha_mol = self.alpha_mol_km
        beta_mol = self.beta_mol

        station_idx = self.get_station_idx(distances, station_dist)
        lo = max(0, station_idx - 5)
        hi = min(len(distances), station_idx + 6)

        a_station = max(float(alpha_station), alpha_mol * 1.01)

        alpha_ref = a_station
        beta_ref = float(beta_station)
        bmax = beta_max

        # 边界上限：既受浓度物理范围约束，也受「不超过站点锚点 3 倍」约束。
        # 后者是上次失控的直接修复 —— 弱信号角度 ratio = a_station/a_site 会巨大，
        # 仅靠 PM_MAX 反推的 a_cap（= 0.5·k_pm25，k 大时可达 6.75）根本拦不住，
        # 实测 α 曾冲到 5.5 km⁻¹、PM2.5 破 1000。
        a_cap_phys = PM_MAX_PHYSICAL * max(float(k_pm25), 1e-6) / 1000.0 + alpha_mol
        a_cap = min(a_cap_phys, 3.0 * a_station, ALPHA_ABS_MAX)

        profile = None
        for _ in range(int(max_iter)):
            profile = self.fernald_backward(
                signal, distances, S, ref_idx, alpha_ref, beta_ref, beta_max=bmax)

            a_site = float(np.mean(profile[lo:hi]))
            if (not np.isfinite(a_site)) or a_site <= 0:
                break

            ratio = a_station / a_site
            if abs(ratio - 1.0) <= float(tol):
                break

            # 阻尼：只走 ratio 的平方根，避免单次迭代冲过头
            alpha_ref = float(np.clip(alpha_ref * np.sqrt(max(ratio, 1e-6)),
                                      alpha_mol, a_cap))
            alpha_aer = max(alpha_ref - alpha_mol, 0.0)
            beta_ref = alpha_aer / max(S, 1e-6) + beta_mol
            bmax = self.compute_beta_max(S, k_pm25, beta_ref=beta_ref)

        # 发散检测：迭代结束站点 α 仍偏离锚点 >50% ⇒ 回退到「站点 PM 直接作边界」
        a_site_final = (float(np.mean(profile[lo:hi]))
                        if profile is not None else np.nan)
        if (not np.isfinite(a_site_final)) or \
                abs(a_site_final - a_station) > 0.5 * a_station:
            profile = self.fernald_backward(
                signal, distances, S, ref_idx, a_station, float(beta_station),
                beta_max=beta_max)
            alpha_ref = a_station

        return profile, alpha_ref


# ==================== 神经网络定义（与PretrainModel_06/HybridInference_08完全一致）====================

class RegionAwareSignalCNN(nn.Module):
    """区域感知的雷达信号CNN特征提取器 - 每个区域独立分支"""

    def __init__(self):
        super().__init__()

        # 共享底层卷积（提取基础特征）
        self.shared_conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )

        # 区域特定卷积分支（5个区域：A/B/C/D/E）
        self.region_conv_A = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((5, 10))
        )

        self.region_conv_B = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((5, 10))
        )

        self.region_conv_C = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((5, 10))
        )

        self.region_conv_D = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((5, 10))
        )

        self.region_conv_E = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((5, 10))
        )

        # 区域分支映射
        self.region_branches = {
            'A': self.region_conv_A,
            'B': self.region_conv_B,
            'C': self.region_conv_C,
            'D': self.region_conv_D,
            'E': self.region_conv_E
        }

        # 共享全连接层
        self.fc = nn.Sequential(
            nn.Linear(128 * 5 * 10, 256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

    def forward(self, signals, region_codes):
        """
        Args:
            signals: list of tensors, 每个样本的雷达信号 (H, W)
            region_codes: list, 区域编码 ['A','B','C','D','E']
        Returns:
            (batch, 256) 特征向量
        """
        batch_size = len(signals)
        output = torch.zeros(batch_size, 256, device=signals[0].device)

        # 按区域分组处理
        for region in ['A', 'B', 'C', 'D', 'E']:
            indices = [i for i in range(batch_size) if region_codes[i] == region]
            if not indices:
                continue

            region_signals = [signals[i] for i in indices]

            region_features = []
            for sig in region_signals:
                sig = sig.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
                x = self.shared_conv(sig)
                x = self.region_branches[region](x)
                x = x.view(1, -1)
                x = self.fc(x)
                region_features.append(x)

            for i, idx in enumerate(indices):
                output[idx] = region_features[i].squeeze(0)

        return output


class StationFeatureExtractor(nn.Module):
    """类型感知的站点特征提取器"""

    def __init__(self):
        super().__init__()

        # A型站点分支（18维输入）
        self.branch_A = nn.Sequential(
            nn.Linear(18, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 128),
            nn.ReLU()
        )

        # B型站点分支（18维输入）
        self.branch_B = nn.Sequential(
            nn.Linear(18, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 128),
            nn.ReLU()
        )

        # C型站点分支（16维输入）
        self.branch_C = nn.Sequential(
            nn.Linear(16, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 128),
            nn.ReLU()
        )

        # S值辅助分支
        self.S_branch = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU()
        )

    def forward(self, features, station_types):
        """
        Args:
            features: list of tensors, 每个样本的站点特征
            station_types: (batch,) 站点类型 ['A','B','C']
        Returns:
            feat: (batch, 128), s_feat: (batch, 64)
        """
        batch_size = len(features)
        output = torch.zeros(batch_size, 128, device=features[0].device)

        for stype in ['A', 'B', 'C']:
            mask = [i for i in range(batch_size) if station_types[i] == stype]
            if mask:
                type_input = torch.stack([features[i] for i in mask])

                if stype == 'A':
                    type_output = self.branch_A(type_input)
                elif stype == 'B':
                    type_output = self.branch_B(type_input)
                else:
                    type_output = self.branch_C(type_input)

                for i, idx in enumerate(mask):
                    output[idx] = type_output[i]

        s_feat = self.S_branch(output)
        return output, s_feat


class CombinedActor(nn.Module):
    """区域感知+类型感知的Actor网络（与PretrainModel_06一致）"""

    def __init__(self):
        super().__init__()

        # 区域感知的雷达信号CNN
        self.signal_cnn = RegionAwareSignalCNN()

        # 类型感知的站点特征提取器
        self.station_extractor = StationFeatureExtractor()

        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(256 + 128, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU()
        )

        # S值输出头
        self.S_head = nn.Sequential(
            nn.Linear(64 + 64, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

        # k值输出头
        self.k_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )

    def forward(self, signal, station_features, region_codes, station_types):
        """
        Args:
            signal: list of tensors (H, W)
            station_features: list of tensors
            region_codes: list ['A','B','C','D','E']
            station_types: list ['A','B','C']
        Returns:
            mu: (batch, 3) [S, k_pm25, k_pm10]
        """
        # 信号特征（区域感知）
        signal_feat = self.signal_cnn(signal, region_codes)

        # 站点特征（类型感知）
        station_feat, s_feat = self.station_extractor(station_features, station_types)

        # 融合
        combined = torch.cat([signal_feat, station_feat], dim=1)
        fused = self.fusion(combined)

        # S值输出
        S_input = torch.cat([s_feat, fused[:, :64]], dim=1)
        S_mu = torch.tanh(self.S_head(S_input))

        # k值输出
        k_mu = torch.tanh(self.k_head(fused))

        mu = torch.cat([S_mu, k_mu], dim=1)
        return mu


# ==================== 网格化反演器 ====================

# ==================== 分片结果仓库 ====================

class GridResultStore:
    """
    逐时刻反演结果的分片仓库（按需加载）。

    单个时刻的结果含 3 张 250×500 float64 网格（≈3.5 MB），全量 1687 个时刻
    一次性驻留内存约 6 GB，整体 pickle 时曾触发 MemoryError。
    因此 GridInverter 改为「每 SAVE_CHUNK_SIZE 个时刻落盘一片并释放」，
    读取侧由本类按需加载：迭代时同一时刻只保留当前分片。
    接口与 list 兼容（len / 迭代 / 下标 / 切片），可直接替换原 results 列表。
    """

    def __init__(self, part_files, model_type: str = 'pretrain', grid_shape=None,
                 part_counts=None, times=None):
        self.part_files = list(part_files)
        self.model_type = model_type
        self.grid_shape = tuple(grid_shape) if grid_shape else None
        self.times = list(times) if times else []
        self._counts = (list(part_counts) if part_counts
                        else [None] * len(self.part_files))

    # ---------- 分片读写 ----------
    def _load_part(self, i: int):
        with open(self.part_files[i], 'rb') as f:
            return pickle.load(f).get('results', [])

    def _ensure_counts(self):
        """分片内时刻数未知时补齐（旧清单缺字段时用）"""
        if any(c is None for c in self._counts):
            for i, path in enumerate(self.part_files):
                if self._counts[i] is None:
                    try:
                        with open(path, 'rb') as f:
                            self._counts[i] = len(pickle.load(f).get('results', []))
                    except Exception:
                        self._counts[i] = 0

    def _locate(self, idx: int):
        """全局索引 -> (分片号, 片内偏移)"""
        n = len(self)
        if idx < 0:
            idx += n
        if not 0 <= idx < n:
            raise IndexError(f'index {idx} out of range')
        acc = 0
        for i, c in enumerate(self._counts):
            if idx < acc + c:
                return i, idx - acc
            acc += c
        raise IndexError(idx)

    # ---------- list 兼容接口 ----------
    def __len__(self):
        self._ensure_counts()
        return int(sum(self._counts))

    def __bool__(self):
        return len(self) > 0

    def __iter__(self):
        """逐时刻迭代；同一时刻只保留当前分片在内存"""
        for path in self.part_files:
            with open(path, 'rb') as f:
                part = pickle.load(f)
            for r in part.get('results', []):
                yield r
            del part

    def __getitem__(self, key):
        if isinstance(key, slice):
            self._ensure_counts()
            start, stop, step = key.indices(len(self))
            if step != 1:
                return [r for i, r in enumerate(self)
                        if start <= i < stop and (i - start) % step == 0]
            # 只加载与切片相交的分片
            out = []
            acc = 0
            for i, c in enumerate(self._counts):
                seg_lo, seg_hi = acc, acc + c
                acc = seg_hi
                if seg_hi <= start or seg_lo >= stop:
                    continue
                part = self._load_part(i)
                for j in range(max(seg_lo, start), min(seg_hi, stop)):
                    out.append(part[j - seg_lo])
                del part
            return out

        i, off = self._locate(key)
        return self._load_part(i)[off]

    def __repr__(self):
        return (f'GridResultStore(n_times={len(self)}, '
                f'n_parts={len(self.part_files)}, model={self.model_type})')


class GridInverter:
    """网格化反演器（五区域版：分区域精调 + 过渡区加权融合，与HybridInference_08一致）"""

    # 三级区域划分（核心区完全锚定，过渡区加权融合）
    STATION_CORE_RANGE = CORE_RANGE              # 站点核心区：±5°
    STATION_TRANSITION_RANGE = TRANSITION_RANGE  # 过渡区边界：±10°

    def __init__(self, model_type: str = 'pretrain'):
        """
        Args:
            model_type: 仅支持 'pretrain'（预监督模型），与HybridInference_08保持一致
        """
        self.model_type = model_type
        self.model = None

        self.fernald = FernaldInversionEngine()

        # 网格参数
        self.distances = np.linspace(0, RADAR_RANGE, DISTANCE_GATES)
        self.angles = np.linspace(ANGLE_MIN, ANGLE_MAX, ANGLE_GATES)

        # 数据缓存
        self.processed_data = []
        self.normalization = {}
        self.time_index = {}       # {time: {station_name: record}}
        self.sorted_times = []     # 排序后的时刻列表

        # 区域精调结果缓存（按区域码 A~E）
        self.region_params = {}    # {region: {S, k_pm25, k_pm10, alpha_site, alpha_profile, ...}}
        self.region_angle_info = None

        # 上一时刻站点记录缓存（用于站点数据缺失时沿用）
        self.prev_records = {}

        self.output_dir = OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)

        # 浓度场径向去偏因子（未启用/文件缺失时为 None）
        # 训练站点距离（逐帧拉平的站点保护带中心）
        self.site_distances = sorted(
            float(cfg['distance']) for cfg in STATIONS.values()
            if cfg.get('type') == 'train'
        )

        self._load_density_debias()

    def _load_density_debias(self):
        """
        加载浓度场径向去偏因子 G(r)。

        背景：信号层拉平会同时改变 X_site/X_ref，污染 α/k 的标定（A/B 实验已验证
        PM2.5 MAPE 35% vs 不拉平 25%），故改为在【浓度网格】出口乘一个只随距离变化
        的因子。因子由 CalibrateDensityDebias_17.py 用【清洁时段】标定，并在 5 个
        训练站点的距离处强制 G≡1（保护带内浓度逐位不变）。

        只作用于 pm25_grid / pm10_grid，alpha_grid 保持不变 —— 因此输出中
        PM ≠ α×1000/k 属预期（已去偏），JSON 里用 DensityDebiased 字段标记。
        """
        self.density_debias_g25 = None
        self.density_debias_g10 = None
        self.density_debias_meta = {}

        if not DENSITY_DEBIAS_ENABLE:
            print("  浓度径向去偏: 未启用 (DENSITY_DEBIAS_ENABLE=False)")
            return
        if not os.path.exists(DENSITY_DEBIAS_FILE):
            print(f"  [提示] 未找到静态兜底因子: {DENSITY_DEBIAS_FILE}")
            print("         逐帧拉平本身不依赖它，只有某帧有效度不足时才会用到兜底")
            return

        try:
            with open(DENSITY_DEBIAS_FILE, 'r', encoding='utf-8') as fh:
                prof = json.load(fh)
            r_file = np.asarray(prof['r_km'], dtype=np.float64)
            g25 = np.asarray(prof['G_pm25'], dtype=np.float64)
            g10 = np.asarray(prof['G_pm10'], dtype=np.float64)
        except Exception as e:
            print(f"  [警报] 浓度径向去偏因子加载失败: {e}；本次按未启用处理")
            return

        if not (len(r_file) == len(g25) == len(g10)) or len(r_file) < 2:
            print("  [警报] 浓度径向去偏因子格式异常（长度不一致或过短）；本次按未启用处理")
            return

        # 对齐到本模块的距离网格（通常两者都是 250 门 0~7.5 km）
        self.density_debias_g25 = np.interp(self.distances, r_file, g25)
        self.density_debias_g10 = np.interp(self.distances, r_file, g10)
        self.density_debias_meta = prof.get('meta', {}) or {}

        print("[OK] 浓度径向拉平：逐帧模式")
        print(f"     γ={DENSITY_DEBIAS_GAMMA}，站点保护半径={DENSITY_DEBIAS_R_PROTECT_KM} km，"
              f"过渡={DENSITY_DEBIAS_D0_KM} km，平滑=中值{DENSITY_DEBIAS_SMOOTH_GATES}门")
        print(f"     静态兜底因子: G_pm25 [{g25.min():.4f}, {g25.max():.4f}]，"
              f"G_pm10 [{g10.min():.4f}, {g10.max():.4f}]")
        md = self.density_debias_meta.get('max_dev_at_sites')
        if md is not None:
            print(f"     兜底因子在训练站点处 max|G−1| = {float(md):.2e}（应为 0）")

    # ---------- 逐帧浓度径向拉平（二维：距离 × 角度）----------

    def _station_protect_weight_2d(self, distances, angles):
        """
        训练站点保护权重，形状 (n_dist, n_angle)。

        只在【站点扇区 × 站点距离段】的矩形内为 0（G≡1），其余角度/距离全部为 1。
        这样既保住 5 个训练站点的浓度，又不会因为「全角度统一保护带」在图上形成
        同心圆环 —— 环带恰恰来自 1D 因子在站点距离处被强制拉回 1。
        """
        d = np.asarray(distances, dtype=float)
        a = np.asarray(angles, dtype=float)
        w = np.ones((len(d), len(a)), dtype=float)

        for name, cfg in STATIONS.items():
            if cfg.get('type') != 'train':
                continue
            rs = float(cfg['distance'])

            # 距离方向：|r − r_s| ≤ r_protect 时为 0
            td = np.clip((np.abs(d - rs) - DENSITY_DEBIAS_R_PROTECT_KM)
                         / max(DENSITY_DEBIAS_D0_KM, 1e-6), 0.0, 1.0)
            wd = td * td * (3.0 - 2.0 * td)

            # 角度方向：站点扇区内（含边界过渡）为 0
            sec = TRAINING_STATION_SECTORS.get(name, {})
            a0 = float(sec.get('sector_start', cfg.get('azimuth', 0.0) - 15.0))
            a1 = float(sec.get('sector_end', cfg.get('azimuth', 0.0) + 15.0))
            da = np.maximum(0.0, np.maximum(a0 - a, a - a1))
            ta = np.clip(da / max(DENSITY_DEBIAS_ANGLE_MARGIN_DEG, 1e-6), 0.0, 1.0)
            wa = ta * ta * (3.0 - 2.0 * ta)

            # 距离近【且】角度在扇区内 → 保护；任一不满足 → 该处完全拉平
            w = np.minimum(w, np.maximum(wd[:, None], wa[None, :]))

        return w

    def _build_flat_factor_2d(self, grid, distances):
        """
        由【本帧】的浓度网格构造二维拉平因子，形状 (n_dist, n_angle)。

        与 1D 版本的关键差别：因子随角度变化，因此保护只作用于站点扇区，
        其余角度在整个径向上完全拉平，不会形成全角度一致的同心环。

        步骤：角度方向轻度 uniform 平均（NaN 感知）→ 逐角度按参考段归一化
              → ln 域逐列填补 NaN → 沿距离轴中值平滑 → 与二维保护权重混合。
        """
        n_d, n_a = grid.shape
        finite = np.isfinite(grid) & (grid > 0)

        # 角度方向轻度平滑（先求和再按有效计数归一，避免 NaN 污染）
        k = int(DENSITY_DEBIAS_ANGLE_SMOOTH_GATES)
        if k > 1:
            s = uniform_filter1d(np.where(finite, grid, 0.0), size=k, axis=1, mode='nearest')
            cnt = uniform_filter1d(finite.astype(float), size=k, axis=1, mode='nearest')
            with np.errstate(invalid='ignore', divide='ignore'):
                prof = np.where(cnt > 1e-6, s / cnt, np.nan)
        else:
            prof = np.where(finite, grid, np.nan)

        # 逐角度归一化到参考段
        m = ((distances >= DENSITY_DEBIAS_REF_BAND[0])
             & (distances <= DENSITY_DEBIAS_REF_BAND[1]))
        with np.errstate(invalid='ignore'):
            ref = np.nanmean(prof[m, :], axis=0)              # (n_a,)
        ref = np.where(np.isfinite(ref) & (ref > 0), ref, np.nan)
        with np.errstate(invalid='ignore', divide='ignore'):
            c_norm = prof / ref[None, :]

        # ln 域 + 逐列填补 NaN + 沿距离轴中值平滑（不加高斯，避免过冲）
        y = np.log(np.maximum(c_norm, 1e-6))
        for j in range(n_a):
            col = y[:, j]
            fin = np.isfinite(col)
            if int(fin.sum()) < 20:
                y[:, j] = 0.0                                  # 该角度无有效数据 → G≡1
            elif not np.all(fin):
                y[:, j] = np.interp(np.arange(n_d), np.flatnonzero(fin), col[fin])

        ks = int(DENSITY_DEBIAS_SMOOTH_GATES)
        if ks > 1:
            y = median_filter(y, size=(ks, 1), mode='nearest')

        g = np.power(np.exp(y), -float(DENSITY_DEBIAS_GAMMA))
        g = np.clip(g, DENSITY_DEBIAS_MIN_GAIN, DENSITY_DEBIAS_MAX_GAIN)

        w = self._station_protect_weight_2d(distances, self.angles)
        return 1.0 + w * (g - 1.0)

    def _apply_frame_density_debias(self, pm25_grid, pm10_grid, distances):
        """
        逐帧浓度径向拉平（二维因子：距离 × 角度）。

        Returns:
            (pm25_new, pm10_new, mode)
            mode ∈ {'frame2d', 'static', None}
              frame2d = 用本帧的角度×距离剖面拉平（正常路径）
              static  = 无法构造逐帧因子，回退到已标定的 1D 静态因子
              None    = 未启用
        """
        if not DENSITY_DEBIAS_ENABLE:
            return pm25_grid, pm10_grid, None

        G25 = self._build_flat_factor_2d(pm25_grid, distances)
        G10 = self._build_flat_factor_2d(pm10_grid, distances)

        if G25 is not None:
            pm25_grid = pm25_grid * G25
        if G10 is not None:
            pm10_grid = pm10_grid * G10

        if G25 is not None or G10 is not None:
            return pm25_grid, pm10_grid, 'frame2d'

        # 兜底：静态 1D 因子（仅当已标定且长度匹配）
        if (self.density_debias_g25 is not None
                and len(self.density_debias_g25) == pm25_grid.shape[0]):
            pm25_grid = pm25_grid * self.density_debias_g25[:, np.newaxis]
            pm10_grid = pm10_grid * self.density_debias_g10[:, np.newaxis]
            return pm25_grid, pm10_grid, 'static'

        return pm25_grid, pm10_grid, None

    def load_models(self) -> bool:
        """加载预监督模型（区域感知+类型感知网络）"""
        print("\n" + "=" * 60)
        print("加载模型")
        print("=" * 60)

        print("模型类型: 预监督模型（区域感知+类型感知）")
        self.model = CombinedActor().to(device)

        if os.path.exists(PRETRAINED_MODEL_FILE):
            self.model.load_state_dict(
                torch.load(PRETRAINED_MODEL_FILE, map_location=device)
            )
            print(f"[OK] 加载预监督模型: {PRETRAINED_MODEL_FILE}")
        else:
            print(f"[错误] 预监督模型不存在: {PRETRAINED_MODEL_FILE}")
            return False

        self.model.eval()
        print("[OK] 模型已设置为评估模式")

        return True

    def load_processed_data(self) -> bool:
        """加载处理数据（支持分批次加载，与HybridInference_08一致）"""
        print("\n" + "=" * 60)
        print("加载处理数据")
        print("=" * 60)

        output_dir = os.path.dirname(PROCESSED_DATA_FILE)
        batch_files = sorted(glob.glob(os.path.join(output_dir, 'processed_data_batch_*.pkl')))

        if batch_files:
            print(f"发现 {len(batch_files)} 个批次文件，开始加载...")
            all_data = []
            metadata = {}

            for batch_file in tqdm(batch_files, desc="加载批次数据"):
                try:
                    with open(batch_file, 'rb') as f:
                        batch = pickle.load(f)
                        if isinstance(batch, dict):
                            all_data.extend(batch.get('data', []))
                        elif isinstance(batch, list):
                            all_data.extend(batch)
                except Exception as e:
                    print(f"  [警告] 加载批次文件失败: {batch_file}, {e}")

            # 元数据（归一化参数）从主文件读取
            if os.path.exists(PROCESSED_DATA_FILE):
                try:
                    with open(PROCESSED_DATA_FILE, 'rb') as f:
                        meta_only = pickle.load(f)
                        metadata = meta_only.get('metadata', {})
                except Exception:
                    pass

            self.processed_data = all_data
            self.normalization = metadata.get('normalization', {})
            print(f"[OK] 加载处理数据: {len(all_data)} 条 (从 {len(batch_files)} 个批次文件)")

        else:
            if not os.path.exists(PROCESSED_DATA_FILE):
                print(f"[错误] 数据文件不存在: {PROCESSED_DATA_FILE}")
                return False

            with open(PROCESSED_DATA_FILE, 'rb') as f:
                data_dict = pickle.load(f)

            self.processed_data = data_dict.get('data', [])
            self.normalization = data_dict.get('normalization', {})
            print(f"[OK] 加载 {len(self.processed_data)} 条数据")

        if not self.processed_data:
            print("[错误] 处理数据为空")
            return False

        # 归一化参数缺省
        if not self.normalization:
            print("[警告] 无归一化参数，将使用默认值")
            self.normalization = {
                'signal_mean': 0.0,
                'signal_std': 1.0,
                'feature_mean_by_type': {t: np.zeros(FEATURE_DIM_BY_TYPE[t]) for t in 'ABC'},
                'feature_std_by_type': {t: np.ones(FEATURE_DIM_BY_TYPE[t]) for t in 'ABC'},
            }

        return True

    def build_time_index(self) -> None:
        """
        构建 time -> {station_name: record} 索引

        FeatureFusion_04 为每个雷达时刻的5个训练站点各生成1条记录，
        故每个时刻应含5条站点记录（部分时刻可能因匹配失败而缺失）。
        """
        self.time_index = {}
        for record in self.processed_data:
            t = record.get('time')
            name = record.get('station_name')
            if t is None or name is None:
                continue
            self.time_index.setdefault(t, {})[name] = record

        self.sorted_times = sorted(self.time_index.keys())

        n_multi = sum(1 for d in self.time_index.values() if len(d) > 1)
        print(f"\n[OK] 时间索引: {len(self.sorted_times)} 个时刻（其中 {n_multi} 个含多条站点记录）")

        # 站点记录覆盖统计
        station_counts = {}
        for day_records in self.time_index.values():
            for name in day_records:
                station_counts[name] = station_counts.get(name, 0) + 1

        print("  各训练站点记录数:")
        for name in STATIONS:
            region = REGION_OF_STATION.get(name, '?')
            print(f"    [{region}区] {name}: {station_counts.get(name, 0)} 条")

    def get_records_for_time(self, time, prev_time=None) -> Dict[str, Dict]:
        """
        获取指定时刻各训练站点的记录（基于 time_index，不再重读pkl）

        站点数据缺失时沿用上一时刻记录（保持原v6行为）。

        Args:
            time: 当前时刻
            prev_time: 上一时刻（用于缺失补值）

        Returns:
            {station_name: record}
        """
        records = dict(self.time_index.get(time, {}))

        # 站点数据缺失处理：沿用上一时刻记录
        if len(records) < len(STATIONS) and prev_time is not None:
            prev_records = self.time_index.get(prev_time, {})
            for name in STATIONS:
                if name not in records and name in prev_records:
                    records[name] = prev_records[name]
                    print(f"[警告] {time} 无站点[{name}]数据，沿用上一时刻 {prev_time}")

        return records

    # ==================== 区域角度识别（五区域三级划分） ====================

    def identify_region_angles(self) -> Dict:
        """
        识别各区域对应的角度索引（五区域三级划分）

        区域划分：
        - 核心区：站点方位角±CORE_RANGE（±5°）→ 完全锚定该区域精调参数
        - 过渡区：核心区边界到±TRANSITION_RANGE（±5°~±10°）→ 与相邻区域加权融合
        - 其余角度（含盲区）→ 全区域权重归一化融合（保持旧行为，不跳过）

        Returns:
            {
                'core_indices': {region: set(angle_idx)},
                'transition_indices': {region: set(angle_idx)},
                'center_idx': {region: angle_idx},
                'all_core_indices': 全部核心区角度索引集合,
                'all_transition_indices': 全部过渡区角度索引集合,
                'all_protected_indices': 核心+过渡,
                'core_ranges': {region: (core_min, core_max)},
                'transition_ranges': {region: ((outer_min, core_min), (core_max, outer_max))},
                'azimuths': {region: azimuth},
            }
        """
        core_indices = {r: set() for r in REGION_CODES}
        transition_indices = {r: set() for r in REGION_CODES}
        center_idx = {r: None for r in REGION_CODES}
        core_ranges = {}
        transition_ranges = {}
        azimuths = {}
        min_dist = {r: float('inf') for r in REGION_CODES}

        for region in REGION_CODES:
            station_name = STATION_OF_REGION.get(region)
            if station_name is None or station_name not in STATIONS:
                continue

            azimuth = STATIONS[station_name]['azimuth']
            azimuths[region] = azimuth

            core_min = azimuth - self.STATION_CORE_RANGE
            core_max = azimuth + self.STATION_CORE_RANGE
            trans_outer_min = azimuth - self.STATION_TRANSITION_RANGE
            trans_outer_max = azimuth + self.STATION_TRANSITION_RANGE

            core_ranges[region] = (core_min, core_max)
            transition_ranges[region] = ((trans_outer_min, core_min),
                                         (core_max, trans_outer_max))

            for angle_idx, angle in enumerate(self.angles):
                if core_min <= angle <= core_max:
                    core_indices[region].add(angle_idx)
                elif trans_outer_min <= angle < core_min or core_max < angle <= trans_outer_max:
                    transition_indices[region].add(angle_idx)

                # 找最接近站点中心的角度索引
                d = abs(angle - azimuth)
                d = min(d, 360 - d)  # 处理角度循环
                if d < min_dist[region]:
                    min_dist[region] = d
                    center_idx[region] = angle_idx

        # 并集
        all_core = set()
        for s in core_indices.values():
            all_core |= s
        all_transition = set()
        for s in transition_indices.values():
            all_transition |= s

        info = {
            'core_indices': core_indices,
            'transition_indices': transition_indices,
            'center_idx': center_idx,
            'all_core_indices': all_core,
            'all_transition_indices': all_transition,
            'all_protected_indices': all_core | all_transition,
            'core_ranges': core_ranges,
            'transition_ranges': transition_ranges,
            'azimuths': azimuths,
        }

        self.region_angle_info = info

        print(f"\n[区域角度识别（五区域三级划分）]")
        for region in REGION_CODES:
            if region not in azimuths:
                continue
            station_name = STATION_OF_REGION[region]
            core_min, core_max = core_ranges[region]
            print(f"  {region}区({station_name}): 方位角={azimuths[region]:.1f}°")
            print(f"    核心区(±{self.STATION_CORE_RANGE:.0f}°): "
                  f"[{core_min:.1f}, {core_max:.1f}]° → {len(core_indices[region])} 个角度门 → 完全锚定")
            print(f"    过渡区(±{self.STATION_CORE_RANGE:.0f}°~±{self.STATION_TRANSITION_RANGE:.0f}°): "
                  f"{len(transition_indices[region])} 个角度门 → 加权融合")
            print(f"    中心索引: {center_idx[region]}")

        print(f"  总核心角度数: {len(all_core)}")
        print(f"  总过渡角度数: {len(all_transition)}")
        print(f"  总保护角度数（核心+过渡）: {len(info['all_protected_indices'])}")

        return info

    def get_region_for_angle(self, angle: float) -> Optional[str]:
        """判断角度所属区域（按五区域角度范围，盲区返回None）"""
        for region, (start, end) in REGION_RANGES.items():
            if start <= angle <= end:
                return region
        return None  # 盲区：无区域覆盖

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

    def calc_composite_weight(self, angle: float, region: str,
                               signal_column: np.ndarray,
                               station_azimuth: float,
                               sector_signal: np.ndarray,
                               wind_direction: float, wind_speed: float) -> float:
        """
        计算综合物理权重（五区域版）

        Args:
            angle: 当前角度
            region: 区域码 'A'~'E'
            signal_column: 当前角度信号
            station_azimuth: 该区域站点方位角（作为区域中心）
            sector_signal: 该区域站点的扇形信号
            wind_direction: 风向
            wind_speed: 风速

        Returns:
            综合权重
        """
        # 区域参数（中心取站点方位角，范围取五区域划分方案）
        region_center = station_azimuth
        region_min, region_max = REGION_RANGES.get(
            region, (station_azimuth - 15.0, station_azimuth + 15.0)
        )

        # 1. 几何距离权重
        W_geo = self.calc_geo_weight(angle, region_center)

        # 2. 风向权重
        W_wind = self.calc_wind_weight(angle, station_azimuth,
                                        wind_direction, wind_speed)

        # 3. 信号相似度权重（扇形信号缺失时取中性值）
        if sector_signal is None:
            W_signal = 0.5
        else:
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
            # β 上限由浓度物理上限反推，避免 α_site 被相对上限抬高后把 k 顶上边界
            beta_max = self.fernald.compute_beta_max(S, k_pm25, beta_ref=beta_ref)
            alpha_profile = self.fernald.fernald_backward(
                signal_for_refine, self.distances, S, ref_idx, alpha_ref, beta_ref,
                beta_max=beta_max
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

    # ==================== 改进：角度平滑（三级区域划分v5） ====================

    def smooth_params_by_angle_with_anchor_v5(self, params_raw: np.ndarray,
                                               core_indices: Set[int],
                                               transition_indices: Set[int],
                                               angles: np.ndarray,
                                               azimuths: Dict[str, float],
                                               window: int = 5) -> np.ndarray:
        """
        角度维度平滑（五区域三级划分：核心区完全锚定，过渡区部分锚定）

        Args:
            params_raw: 原始参数数组 (ANGLE_GATES,)
            core_indices: 核心区角度索引集合（完全锚定保护，五区域并集）
            transition_indices: 过渡区角度索引集合（部分锚定保护，五区域并集）
            angles: 角度数组
            azimuths: {region_code: 站点方位角}
            window: 平滑窗口（角度门数）

        Returns:
            平滑后的参数
        """
        n = len(params_raw)
        params_smooth = np.zeros(n)

        # 各区域核心区边界（用于计算过渡区的锚定强度）
        core_bounds = []
        for azimuth in azimuths.values():
            core_bounds.append(azimuth - self.STATION_CORE_RANGE)
            core_bounds.append(azimuth + self.STATION_CORE_RANGE)

        all_protected = core_indices.union(transition_indices)

        for i in range(n):
            angle = angles[i]

            if i in core_indices:
                # 核心区：完全锚定保护，保持原值
                params_smooth[i] = params_raw[i]
                continue

            # 平滑时排除的索引集（与原实现一致：
            # 过渡区仅排除核心区，其余角度排除全部保护区）
            excluded = core_indices if i in transition_indices else all_protected

            start = max(0, i - window)
            end = min(n, i + window + 1)
            indices = np.arange(start, end)
            distances_arr = np.abs(indices - i)
            weights = np.exp(-distances_arr**2 / (window/2)**2)

            for j, idx in enumerate(indices):
                if idx in excluded:
                    weights[j] = 0.0

            weight_sum = weights.sum()
            if weight_sum > 0:
                weights = weights / weight_sum
                smoothed_value = np.sum(params_raw[start:end] * weights)
            else:
                smoothed_value = params_raw[i]

            if i in transition_indices:
                # 过渡区：按到最近核心区边界的距离做部分锚定
                if core_bounds:
                    dist_to_core = min(abs(angle - b) for b in core_bounds)
                else:
                    dist_to_core = self.STATION_CORE_RANGE

                # 锚定强度：距离0°→1.0（完全锚定），距离5°→0.3（轻度锚定）
                anchor_strength = np.clip(1.0 - 0.7 * (dist_to_core / 5.0), 0.3, 1.0)

                params_smooth[i] = (anchor_strength * params_raw[i]
                                    + (1 - anchor_strength) * smoothed_value)
            else:
                # 非站点区（含盲区）：完全高斯平滑
                params_smooth[i] = smoothed_value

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
                                               angle_idx: int) -> Dict:
        """
        对单个角度融合参数（五区域版：核心区完全锚定，其余区域加权融合）

        依赖已缓存的 self.region_params 与 self.region_angle_info。

        Args:
            signal_matrix: 雷达信号矩阵 (250×500)
            angle_idx: 角度索引

        Returns:
            参数字典
        """
        signal_column = signal_matrix[:, angle_idx]
        angle = self.angles[angle_idx]

        info = self.region_angle_info
        core_indices = info['core_indices']

        # ==================== Step 3: 物理权重融合 ====================
        # 1) 核心区：完全锚定该区域精调参数
        forced_region = None
        for region in REGION_CODES:
            if region in self.region_params and angle_idx in core_indices[region]:
                forced_region = region
                break

        if forced_region is not None:
            p = self.region_params[forced_region]
            weights = {r: (1.0 if r == forced_region else 0.0)
                       for r in self.region_params}
            return {
                'S': p['S'],
                'k_pm25': p['k_pm25'],
                'k_pm10': p['k_pm10'],
                'weights': weights,
                'signal_column': signal_column,
                'RH': p.get('RH', 60.0),
                'WS': p.get('WS', 2.0),
                'WD': p.get('WD', 180.0),
                'forced_region': forced_region,
            }

        # 2) 非核心区（含过渡区与盲区）：全区域复合权重归一化融合
        #    复合权重 = 几何距离 × 风向 × 信号相似度 × 区域归属
        raw_weights = {}
        RH_sum = WS_sum = WD_sum = 0.0
        n_met = 0

        for region, p in self.region_params.items():
            w = self.calc_composite_weight(
                angle, region, signal_column,
                p['azimuth'], p.get('sector_signal'),
                p.get('WD', 180.0), p.get('WS', 2.0)
            )
            raw_weights[region] = max(float(w), 0.0)

            RH_sum += p.get('RH', 60.0)
            WS_sum += p.get('WS', 2.0)
            WD_sum += p.get('WD', 180.0)
            n_met += 1

        total = sum(raw_weights.values())
        if total > 0:
            weights = {r: w / total for r, w in raw_weights.items()}
        else:
            # 复合权重全为0（极罕见）：退化为纯角度距离归一化
            weights = self.fernald.compute_region_weights(angle, self.region_params)

        n_met = max(n_met, 1)
        RH_avg = RH_sum / n_met
        WS_avg = WS_sum / n_met
        WD_avg = WD_sum / n_met

        S_fused = 0.0
        k_pm25_fused = 0.0
        k_pm10_fused = 0.0
        for region, w in weights.items():
            p = self.region_params[region]
            S_fused += w * p['S']
            k_pm25_fused += w * p['k_pm25']
            k_pm10_fused += w * p['k_pm10']

        # 边界约束 — 统一使用精调范围[K*0.5, K*1.5]，与HybridInference_08.py一致
        S_fused = np.clip(S_fused, S_MIN, S_MAX)
        k_pm25_fused = np.clip(k_pm25_fused, K_PM25_MIN * 0.5, K_PM25_MAX * 1.5)
        k_pm10_fused = np.clip(k_pm10_fused, K_PM10_MIN * 0.5, K_PM10_MAX * 1.5)

        # 物理约束：k_pm10 ≤ k_pm25 * 0.85（仅非核心区角度）
        if k_pm10_fused > k_pm25_fused * 0.85:
            k_pm10_fused = k_pm25_fused * 0.85

        return {
            'S': S_fused,
            'k_pm25': k_pm25_fused,
            'k_pm10': k_pm10_fused,
            'weights': weights,
            'signal_column': signal_column,
            'RH': RH_avg,
            'WS': WS_avg,
            'WD': WD_avg,
            'forced_region': None,
        }

    def refine_all_regions(self, records: Dict[str, Dict]) -> None:
        """
        Step 1-2: 对5个训练站点分别进行网络预测与k值精调

        与 HybridInference_08.inference_single 的精调逻辑完全一致：
          网络预测S/k → 站点位置单角度信号 → Fernald反演 → 由真实PM反推k值

        Args:
            records: {station_name: record}
        """
        print("\n[Step 1-2] 五区域基础参数预测与k值精调...")

        signal_mean = self.normalization.get('signal_mean', 0)
        signal_std = self.normalization.get('signal_std', 1)
        feature_mean_by_type = self.normalization.get('feature_mean_by_type', {})
        feature_std_by_type = self.normalization.get('feature_std_by_type', {})

        self.region_params = {}

        for region in REGION_CODES:
            station_name = STATION_OF_REGION.get(region)
            if station_name is None or station_name not in records:
                print(f"  [警告] {region}区({station_name})该时刻无数据，跳过")
                continue

            record = records[station_name]
            station_type = record.get('station_type',
                                      STATIONS[station_name].get('station_type', 'A'))
            sector_signal = record.get('sector_signal')
            station_features = record.get('station_features')
            station_dist = record.get('station_distance', STATIONS[station_name]['distance'])
            station_azimuth = record.get('station_azimuth', STATIONS[station_name]['azimuth'])

            if sector_signal is None or station_features is None:
                print(f"  [警告] {region}区({station_name})记录不完整，跳过")
                continue

            idx_map = FEATURE_IDX_BY_TYPE.get(station_type, FEATURE_IDX_BY_TYPE['A'])

            # 真实PM来自 station_features（与 PseudoLabelGenerator_05.py 一致）
            true_pm25 = float(station_features[idx_map['PM25']])
            true_pm10 = float(station_features[idx_map['PM10']])
            if np.isnan(true_pm25):
                true_pm25 = 50.0
            if np.isnan(true_pm10):
                true_pm10 = 80.0

            rh_val = float(station_features[idx_map['RH']])
            ws_val = float(station_features[idx_map['WS']])
            wd_val = float(station_features[idx_map['WD']])
            RH = 60.0 if np.isnan(rh_val) else rh_val
            WS = 2.0 if np.isnan(ws_val) else ws_val
            WD = 180.0 if np.isnan(wd_val) else wd_val

            # 信号归一化（与PretrainModel_06/HybridInference_08一致）
            sector_clean = np.nan_to_num(sector_signal, nan=0.0)
            sector_norm = (sector_clean - signal_mean) / max(signal_std, 1e-6)

            # 站点特征归一化（按类型）
            f_mean = feature_mean_by_type.get(station_type)
            f_std = feature_std_by_type.get(station_type)
            if f_mean is None or f_std is None:
                f_mean = np.zeros(len(station_features))
                f_std = np.ones(len(station_features))
            features_norm = (station_features - f_mean) / np.maximum(f_std, 1e-6)

            signal_tensor = torch.FloatTensor(sector_norm).to(device)
            features_tensor = torch.FloatTensor(features_norm).to(device)

            # 网络推理（区域感知+类型感知）
            with torch.no_grad():
                mu = self.model(
                    [signal_tensor], [features_tensor],
                    [region], [station_type]
                )

            S_raw = mu[0, 0].item() * (S_MAX - S_MIN) / 2 + (S_MAX + S_MIN) / 2
            k_pm25_raw = mu[0, 1].item() * (K_PM25_MAX - K_PM25_MIN) / 2 + (K_PM25_MAX + K_PM25_MIN) / 2
            k_pm10_raw = mu[0, 2].item() * (K_PM10_MAX - K_PM10_MIN) / 2 + (K_PM10_MAX + K_PM10_MIN) / 2

            S_raw = float(np.clip(S_raw, S_MIN, S_MAX))
            k_pm25_raw = float(np.clip(k_pm25_raw, K_PM25_MIN, K_PM25_MAX))
            k_pm10_raw = float(np.clip(k_pm10_raw, K_PM10_MIN, K_PM10_MAX))

            # k值精调（逻辑与HybridInference_08完全一致）
            S_ref, k_pm25_ref, k_pm10_ref, info = self.refine_k_for_station(
                S_raw, k_pm25_raw, k_pm10_raw,
                sector_signal, station_dist, station_azimuth,
                true_pm25, true_pm10
            )

            self.region_params[region] = {
                'station_name': station_name,
                'station_type': station_type,
                'azimuth': station_azimuth,
                'station_dist': station_dist,
                'S': S_ref,
                'k_pm25': k_pm25_ref,
                'k_pm10': k_pm10_ref,
                'S_raw': S_raw,
                'k_pm25_raw': k_pm25_raw,
                'k_pm10_raw': k_pm10_raw,
                'pm25': true_pm25,
                'pm10': true_pm10,
                'alpha_site': info.get('alpha_site'),
                'alpha_profile': info.get('alpha_profile'),
                'refined_pm25': info.get('refined_pm25', False),
                'refined_pm10': info.get('refined_pm10', False),
                'sector_signal': sector_signal,
                'RH': RH, 'WS': WS, 'WD': WD,
            }

            print(f"  [{region}区] {station_name} ({station_type}型): "
                  f"S={S_ref:.1f} sr, k_pm25={k_pm25_ref:.3f}, k_pm10={k_pm10_ref:.3f} m²/g")
            print(f"        真实PM2.5={true_pm25:.1f}, PM10={true_pm10:.1f} | "
                  f"精调: PM2.5={info.get('refined_pm25')}, PM10={info.get('refined_pm10')}")

        print(f"  精调完成: {len(self.region_params)} 个区域")

    def run_grid_inversion(self, records: Dict[str, Dict], time: datetime) -> Dict:
        """
        对单个时刻执行网格化反演（五区域版：分区域精调 + 全角度加权融合）

        Args:
            records: 该时刻各训练站点记录 {station_name: record}
            time: 时间戳
        """
        if not records:
            return None

        # 雷达信号矩阵与距离数组（同一时刻各站点记录共享同一雷达文件）
        radar_record = next(iter(records.values()))
        signal_matrix = radar_record.get('radar_signal')  # 字段名与FeatureFusion_04一致
        distances = radar_record.get('distances', self.distances)

        if signal_matrix is None:
            return None

        print(f"\n网格化反演: {DISTANCE_GATES}×{ANGLE_GATES} = {DISTANCE_GATES*ANGLE_GATES} 网格点")

        # 识别五区域角度
        self.identify_region_angles()

        # Step 1-2: 五区域精调
        self.refine_all_regions(records)

        if not self.region_params:
            print("[警告] 该时刻无任何区域精调成功，跳过")
            return None

        # ==================== Step 3: 逐角度融合（使用各区域精调值） ====================
        print("\n[Step 3] 逐角度参数融合...")
        S_raw = np.zeros(ANGLE_GATES)
        k_pm25_raw = np.zeros(ANGLE_GATES)
        k_pm10_raw = np.zeros(ANGLE_GATES)
        RH_array = np.zeros(ANGLE_GATES)
        W_region_grid = np.zeros((len(REGION_CODES), ANGLE_GATES))
        forced_region_array = [''] * ANGLE_GATES

        region_index = {r: i for i, r in enumerate(REGION_CODES)}

        for angle_idx in tqdm(range(ANGLE_GATES), desc="Step 3: 参数融合"):
            params = self.predict_params_for_angle_with_anchor(signal_matrix, angle_idx)

            S_raw[angle_idx] = params['S']
            k_pm25_raw[angle_idx] = params['k_pm25']
            k_pm10_raw[angle_idx] = params['k_pm10']
            RH_array[angle_idx] = params['RH']
            forced_region_array[angle_idx] = params['forced_region'] or ''

            for region, w in params['weights'].items():
                if region in region_index:
                    W_region_grid[region_index[region], angle_idx] = w

        # 各区域核心角度强制锚定精调值
        info = self.region_angle_info
        core_indices = info['core_indices']
        for region in REGION_CODES:
            if region not in self.region_params:
                continue
            p = self.region_params[region]
            for idx in core_indices[region]:
                S_raw[idx] = p['S']
                k_pm25_raw[idx] = p['k_pm25']
                k_pm10_raw[idx] = p['k_pm10']

        # ==================== Step 4: 角度平滑（五区域三级划分） ====================
        print("\n[Step 4] 角度平滑（核心区完全锚定，过渡区部分锚定）...")
        all_core = info['all_core_indices']
        all_transition = info['all_transition_indices']
        azimuths = info['azimuths']

        # 核心区完全锚定，过渡区部分锚定
        S_smooth = self.smooth_params_by_angle_with_anchor_v5(
            S_raw, all_core, all_transition, self.angles, azimuths, window=5
        )
        k_pm25_smooth = self.smooth_params_by_angle_with_anchor_v5(
            k_pm25_raw, all_core, all_transition, self.angles, azimuths, window=5
        )
        k_pm10_smooth = self.smooth_params_by_angle_with_anchor_v5(
            k_pm10_raw, all_core, all_transition, self.angles, azimuths, window=5
        )

        # 检查核心区是否保持精调值
        print(f"\n[锚定验证（核心区完全锚定）]")
        for region in REGION_CODES:
            if region not in self.region_params:
                continue
            cidx = info['center_idx'][region]
            if cidx is None:
                continue
            print(f"  {region}区中心角度[{cidx}]: "
                  f"k_pm25_raw={k_pm25_raw[cidx]:.3f}, k_pm25_smooth={k_pm25_smooth[cidx]:.3f}")

        # ==================== Step 5: 物理约束 ====================
        print("\n[Step 5] 物理约束...")
        # 计算PM比值（用于S约束，取各区域站点平均）
        pm25_avg = np.mean([p['pm25'] for p in self.region_params.values()])
        pm10_avg = np.mean([p['pm10'] for p in self.region_params.values()])
        pm_ratio = pm25_avg / max(pm10_avg, 10.0)

        # 应用物理约束
        S_final = np.zeros(ANGLE_GATES)
        k_pm25_final = np.zeros(ANGLE_GATES)
        k_pm10_final = np.zeros(ANGLE_GATES)

        for angle_idx in range(ANGLE_GATES):
            # 核心区：跳过所有物理约束，保持精调值
            in_core = angle_idx in all_core
            # 过渡区：跳过大部分物理约束，只做边界裁剪
            in_transition = angle_idx in all_transition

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

        # ==================== Step 5.4: 输入信号角度平滑 ====================
        # 逐角度独立反演是锯齿的根源：相邻角度的输入信号本身就有差异。沿角度轴做
        # NaN 感知的滑动平均，让相邻角度共享一致的输入，锯齿从源头消失。
        # Step 5.5 的参考点搜索与 Step 6 的反演必须使用同一份平滑后的信号。
        if int(INPUT_ANGLE_SMOOTH_WINDOW) > 1:
            _W_in = int(INPUT_ANGLE_SMOOTH_WINDOW)
            print(f"\n[Step 5.4] 输入信号角度平滑（窗口 {_W_in} 门 ≈ "
                  f"{_W_in * ANGLE_RESOLUTION:.1f}°，角度环绕）")
            _sig = np.asarray(signal_matrix, dtype=float)
            _valid = np.isfinite(_sig)
            _s = uniform_filter1d(np.where(_valid, _sig, 0.0), size=_W_in,
                                  axis=1, mode='wrap')
            _c = uniform_filter1d(_valid.astype(float), size=_W_in,
                                  axis=1, mode='wrap')
            with np.errstate(invalid='ignore', divide='ignore'):
                # 只在【原始有效】的角度上取平滑值；原本无效（NaN，遮挡/无回波）的角度
                # 必须保持 NaN —— 平滑只能让有效信号变平滑，绝不能把盲区填出信号。
                signal_smooth = np.where(_valid & (_c > 1e-6), _s / _c, np.nan)
            print(f"  有效占比: 平滑前 {np.mean(_valid):.1%} → "
                  f"平滑后 {np.mean(np.isfinite(signal_smooth)):.1%}")
        else:
            signal_smooth = signal_matrix

        # ==================== Step 5.5: 参考点角度共享 ====================
        # 逐角度独立选参考点会让相邻角度的 dr 跳变 → α 出现角度锯齿。
        # DiagnoseAngularSpikes_18 实测：PM/α 层 44% 的相邻角度对相对差 >30%，
        # 而 S/k 层仅 0.15~0.25%，说明锯齿来自反演层（参考点跳动），不是参数融合。
        # 这里先算全部角度的 ref_idx，再做角度中值平滑（角度循环 360°），
        # 统一喂给 run_inversion_unified。
        print("\n[Step 5.5] 参考点角度共享...")
        ref_all = np.full(ANGLE_GATES, -1, dtype=int)
        for j in range(ANGLE_GATES):
            try:
                vs, ve = self.fernald.find_valid_signal_range(signal_smooth[:, j])
                if ve - vs >= 15:
                    ref_all[j] = self.fernald.find_reference_point_in_range(
                        signal_smooth[:, j], distances, vs, ve)
            except Exception:
                continue

        ref_shared = ref_all.copy()
        n_win = int(REF_SHARE_WINDOW)
        if n_win > 0 and np.any(ref_all >= 0):
            idx = np.arange(ANGLE_GATES)
            for j in range(ANGLE_GATES):
                if ref_all[j] < 0:
                    continue
                neigh = ref_all[np.take(idx, np.arange(j - n_win, j + n_win + 1),
                                        mode='wrap')]
                vals = neigh[neigh >= 0]
                if vals.size:
                    ref_shared[j] = int(np.median(vals))
        n_valid_ref = int(np.sum(ref_all >= 0))
        n_changed = int(np.sum((ref_all >= 0) & (ref_all != ref_shared)))
        print(f"  参考点共享: ±{n_win} 门（≈±{n_win * ANGLE_RESOLUTION:.1f}°），"
              f"{n_changed}/{n_valid_ref} 个角度的 ref_idx 被平滑")

        # ==================== Step 6: PM浓度网格计算 ====================
        print("\n[Step 6] PM网格计算（五区域站点PM反推法）...")
        pm25_grid = np.zeros((DISTANCE_GATES, ANGLE_GATES))
        pm10_grid = np.zeros((DISTANCE_GATES, ANGLE_GATES))
        alpha_grid = np.zeros((DISTANCE_GATES, ANGLE_GATES))

        # 所有角度统一调用run_inversion_unified（含盲区，保持旧行为）
        case_A_count = 0  # 参考点距离 > 站点距离
        case_B_count = 0  # 参考点距离 ≤ 站点距离（遮挡情况）

        for angle_idx in tqdm(range(ANGLE_GATES), desc="PM计算"):
            # 使用 Step 5.4 角度平滑后的输入，与 Step 5.5 的参考点搜索口径一致
            signal_column = signal_smooth[:, angle_idx]
            S = S_final[angle_idx]
            k_pm25 = k_pm25_final[angle_idx]
            k_pm10 = k_pm10_final[angle_idx]
            angle = self.angles[angle_idx]

            # P1-1: 复用 Step 3 的复合权重，使边界 PM 与参数融合口径一致。
            # 返回空 dict 时 calculate_boundary_from_region_pm 会回退为几何权重。
            w_angle = {r: float(W_region_grid[i, angle_idx])
                       for i, r in enumerate(REGION_CODES)
                       if r in self.region_params and W_region_grid[i, angle_idx] > 0}

            # 区域中心角度：复用精调阶段缓存的完整Fernald剖面
            center_region = None
            for region in REGION_CODES:
                if region in self.region_params and angle_idx == info['center_idx'][region]:
                    center_region = region
                    break

            if center_region is not None and self.region_params[center_region]['alpha_profile'] is not None:
                p = self.region_params[center_region]
                alpha_profile = p['alpha_profile'].copy()
                # 该剖面构造时的 β/α 上限用的是【网络原始 k_raw】，而此处按【精调 k】换算浓度，
                # 两者不等时浓度会突破 PM_MAX（实测出现过 628~1090 的尖峰）。
                # 故按实际参与换算的 k_pm25 反推 α 上限后统一裁剪；
                # 用同一个 α 换算 PM2.5/PM10（本步内部自洽）：
                # 后续的【浓度径向去偏】会再乘 G(r)，届时 PM ≠ α×1000/k 属预期。
                # （PM10 上限相应为 PM_MAX_PHYSICAL/0.85 ≈ 588，与 k_pm10 ≤ 0.85·k_pm25 一致）。
                a_ceiling = min(PM_MAX_PHYSICAL * p['k_pm25'] / 1000.0
                                + self.fernald.alpha_mol_km,
                                ALPHA_ABS_MAX)
                alpha_profile = np.minimum(alpha_profile, a_ceiling)
                alpha_grid[:, angle_idx] = alpha_profile
                pm25_grid[:, angle_idx] = alpha_profile * 1000.0 / p['k_pm25']
                pm10_grid[:, angle_idx] = alpha_profile * 1000.0 / p['k_pm10']
                continue

            try:
                _ref = int(ref_shared[angle_idx])
                alpha_profile, inv_info = self.fernald.run_inversion_unified(
                    signal_column, distances, S, k_pm25,
                    self.region_params, angle, weights=w_angle,
                    ref_idx=(_ref if _ref >= 0 else None),
                )

                if inv_info.get('valid', False):
                    alpha_grid[:, angle_idx] = alpha_profile
                    pm25_grid[:, angle_idx] = alpha_profile * 1000.0 / k_pm25
                    pm10_grid[:, angle_idx] = alpha_profile * 1000.0 / k_pm10

                    if inv_info.get('case') == 'A':
                        case_A_count += 1
                    else:
                        case_B_count += 1
                else:
                    alpha_grid[:, angle_idx] = np.nan
                    pm25_grid[:, angle_idx] = np.nan
                    pm10_grid[:, angle_idx] = np.nan

            except Exception:
                alpha_grid[:, angle_idx] = np.nan
                pm25_grid[:, angle_idx] = np.nan
                pm10_grid[:, angle_idx] = np.nan

        # ==================== Step 6.5: 浓度场角度平滑 ====================
        # 逐角度独立反演会让 α 在相邻角度间锯齿化（实测 30.5% 的角度对相对差 >30%，
        # 而 k/S 层仅 0.2%）。沿角度轴做中值平滑：剔除单角尖峰、保留扇形边界；
        # 只平滑 alpha，再用它重算 PM，保证 PM = α×1000/k 仍严格成立。
        # 训练站点扇区内逐位保持原值，不改变站点浓度。
        if int(ANGULAR_SMOOTH_WINDOW) > 1:
            print(f"\n[Step 6.5] 浓度场角度平滑"
                  f"（中值 {int(ANGULAR_SMOOTH_WINDOW)} 门，站点扇区保护）")
            _W = int(ANGULAR_SMOOTH_WINDOW)

            # NaN（无效角度）先按邻近角度前/后向填充再平滑，避免 NaN 参与中值排序
            # 后污染邻近有效角度；平滑完成后把原 NaN 位置恢复。
            _nan_mask = ~np.isfinite(alpha_grid)
            _filled = alpha_grid.copy()
            for _j in range(1, ANGLE_GATES):
                _m = ~np.isfinite(_filled[:, _j])
                if np.any(_m):
                    _filled[_m, _j] = _filled[_m, _j - 1]
            for _j in range(ANGLE_GATES - 2, -1, -1):
                _m = ~np.isfinite(_filled[:, _j])
                if np.any(_m):
                    _filled[_m, _j] = _filled[_m, _j + 1]
            _filled = np.where(np.isfinite(_filled), _filled, 0.0)

            alpha_sm = median_filter(_filled, size=(1, _W), mode='nearest')
            alpha_sm[_nan_mask] = np.nan

            # 站点扇区保护权重：扇区内为 1（保持原值），区外为 0（完全平滑）
            w_ang = np.zeros(ANGLE_GATES, dtype=float)
            for _name, _cfg in STATIONS.items():
                if _cfg.get('type') != 'train':
                    continue
                _sec = TRAINING_STATION_SECTORS.get(_name, {})
                _a0 = float(_sec.get('sector_start',
                                     _cfg.get('azimuth', 0.0) - 15.0))
                _a1 = float(_sec.get('sector_end',
                                     _cfg.get('azimuth', 0.0) + 15.0))
                _da = np.maximum(0.0, np.maximum(_a0 - self.angles,
                                                 self.angles - _a1))
                _ta = np.clip(_da / max(ANGULAR_SMOOTH_MARGIN_DEG, 1e-6), 0.0, 1.0)
                w_ang = np.maximum(w_ang, 1.0 - (_ta * _ta * (3.0 - 2.0 * _ta)))

            alpha_new = (w_ang[np.newaxis, :] * alpha_grid
                         + (1.0 - w_ang[np.newaxis, :]) * alpha_sm)
            pm25_new = alpha_new * 1000.0 / k_pm25_final[np.newaxis, :]
            pm10_new = alpha_new * 1000.0 / k_pm10_final[np.newaxis, :]

            # 保护区（w=1）逐位恢复原值：中心角度分支的 PM 用 p['k_pm25'] 计算，
            # 若统一按 k_final 重算会把它们改掉。
            keep = w_ang[np.newaxis, :] >= 1.0 - 1e-12
            alpha_grid = np.where(keep, alpha_grid, alpha_new)
            pm25_grid = np.where(keep, pm25_grid, pm25_new)
            pm10_grid = np.where(keep, pm10_grid, pm10_new)

            _n_keep = int(np.sum(keep[0]))
            print(f"  平滑角度数: {ANGLE_GATES - _n_keep}/{ANGLE_GATES}，"
                  f"保护区保持原值: {_n_keep} 个")

        # ==================== Step 6.6: 浓度场径向拉平（逐帧）====================
        # 【强行全域拉平 · 逐帧】用【当前帧】的跨角度平均径向剖面构造一维因子 G(r)。
        # 每帧独立计算，不用全时段平均剖面标定 —— 所以清洁时刻也会被拉平，
        # 不存在「全时段标定导致清洁时段过校正」的问题。
        # 避开前两版失败的两个陷阱：
        #   1. 一维因子（与角度无关）→ 无扇形圆环；
        #   2. 软锚定而非硬保护带：G 除以经过 5 个训练站点距离的插值曲线 A(r)，
        #      站点处 G≡1 且 G 连续 → 无同心台阶。
        # 代价：真实径向结构被压平；alpha_grid 改为由拉平后浓度反算（不再是物理消光系数）。
        if DENSITY_RADIAL_FLATTEN_ENABLE:
            print(f"\n[Step 6.6] 浓度场径向拉平"
                  f"（γ={DENSITY_RADIAL_FLATTEN_GAMMA}，软锚定于训练站点）")
            with np.errstate(invalid='ignore'):
                _prof = np.nanmean(np.where(pm25_grid > 0, pm25_grid, np.nan), axis=1)

            _m = ((distances >= DENSITY_RADIAL_FLATTEN_REF_BAND[0])
                  & (distances <= DENSITY_RADIAL_FLATTEN_REF_BAND[1])
                  & np.isfinite(_prof) & (_prof > 0))

            if np.any(_m):
                _ref = float(np.mean(_prof[_m]))
                _cn = _prof / _ref

                _y = np.log(np.maximum(_cn, 1e-6))
                _fin = np.isfinite(_y)
                if int(_fin.sum()) >= 10:
                    if not np.all(_fin):
                        _y = np.interp(np.arange(len(_y)),
                                       np.flatnonzero(_fin), _y[_fin])
                    _ks = int(DENSITY_RADIAL_FLATTEN_SMOOTH_GATES)
                    if _ks > 1:
                        _y = median_filter(_y, size=_ks, mode='nearest')

                    _g = np.power(np.exp(_y), -float(DENSITY_RADIAL_FLATTEN_GAMMA))
                    _g = np.clip(_g, DENSITY_RADIAL_FLATTEN_MIN_GAIN,
                                 DENSITY_RADIAL_FLATTEN_MAX_GAIN)

                    # 软锚定：只在【站点附近】把 G 拉回 1，远离站点时锚定曲线回到 1.0，
                    # 让 G 退化为完全拉平。
                    # 为什么不能直接 np.interp 外推：五个站点都在 3.504~5.347 km，
                    # 区间外会常数外推为端点值（≈0.80，因为站群浓度高于参考段），
                    # 于是远场 _G = _g / 0.80 被凭空削弱 25%（实测远场仍高 23%）。
                    _site = sorted(float(c['distance'])
                                   for c in STATIONS.values()
                                   if c.get('type') == 'train')
                    _sidx = [int(np.argmin(np.abs(distances - _d))) for _d in _site]
                    _sg = [_g[_i] for _i in _sidx]
                    _g_site = np.interp(distances, _site, _sg)

                    _margin = 0.5                    # 站群区间外的锚定过渡宽度 (km)
                    _w_anc = np.ones_like(distances, dtype=float)
                    _t = np.clip((_site[0] - distances) / _margin, 0.0, 1.0)
                    _w_anc = np.minimum(_w_anc, 1.0 - (_t * _t * (3.0 - 2.0 * _t)))
                    _t = np.clip((distances - _site[-1]) / _margin, 0.0, 1.0)
                    _w_anc = np.minimum(_w_anc, 1.0 - (_t * _t * (3.0 - 2.0 * _t)))

                    _A = 1.0 + _w_anc * (_g_site - 1.0)
                    _A = np.where(np.isfinite(_A) & (_A > 1e-6), _A, 1.0)

                    _G = _g / _A
                    _G = np.where(np.isfinite(_G), _G, 1.0)

                    pm25_grid = pm25_grid * _G[:, np.newaxis]
                    pm10_grid = pm10_grid * _G[:, np.newaxis]
                    # α 由拉平后的浓度反算，保持 PM = α×1000/k 自洽
                    alpha_grid = pm25_grid * k_pm25_final[np.newaxis, :] / 1000.0

                    print(f"  因子范围: [{_G.min():.3f}, {_G.max():.3f}]")
                    print(f"  站点处 G: "
                          f"{', '.join(f'{_d:.2f}km→{_G[_i]:.4f}' for _d, _i in zip(_site, _sidx))}")

        # ===== 自洽性检查：pm*_grid 应逐点等于 alpha_grid × 1000 / k =====
        # 注意：中心角度分支用的是 region_params 里的 p['k_pm25']，与
        # k_pm25_final[angle_idx] 不一定相等，故中心角度排除在外（那 5 个角度
        # 的 PM 与 α×1000/k_final 不一致属于预期设计，不是 bug）。
        center_indices = {int(v) for v in (info.get('center_idx') or {}).values()
                          if v is not None}
        keep_cols = np.ones(ANGLE_GATES, dtype=bool)
        for ci_ in center_indices:
            if 0 <= ci_ < ANGLE_GATES:
                keep_cols[ci_] = False
        col_map = np.flatnonzero(keep_cols)

        print(f"\n[自洽性检查] PM 网格 vs α×1000/k"
              f"（已排除 {len(center_indices)} 个区域中心角度）")
        for tag, grid, kfin in (('PM2.5', pm25_grid, k_pm25_final),
                                ('PM10', pm10_grid, k_pm10_final)):
            kk = np.broadcast_to(kfin[np.newaxis, :], grid.shape)
            with np.errstate(invalid='ignore', divide='ignore'):
                rel = (np.abs(grid - alpha_grid * 1000.0 / kk)
                       / np.maximum(np.abs(grid), 1e-9))
            rel = np.where(np.isfinite(rel), rel, np.nan)[:, keep_cols]
            if np.all(np.isnan(rel)):
                print(f"  {tag}: 无有效点")
                continue
            rmax = float(np.nanmax(rel))
            di, cj = np.unravel_index(int(np.nanargmax(rel)), rel.shape)
            ai = int(col_map[cj])
            flag = 'OK' if rmax < 1e-4 else '⚠ 不一致'
            print(f"  {tag}: 最大相对偏差 = {rmax:.3e}  ({flag})")
            if rmax >= 1e-4:
                print(f"        最差点: 距离门 {di}（{distances[di]:.3f} km）, "
                      f"角度 {self.angles[ai]:.1f}°（col {ai}）")
                print(f"        α={alpha_grid[di, ai]:.4f}, k_final={kfin[ai]:.3f}, "
                      f"PM={grid[di, ai]:.3f}, α×1000/k={alpha_grid[di, ai] * 1000.0 / kfin[ai]:.3f}")

        # 统计结果
        n_invalid = np.sum(np.all(np.isnan(alpha_grid), axis=0))

        print(f"\n[网格计算统计]")
        print(f"  Case A（参考点>站点距离）: {case_A_count} 门 → 直接站点PM反推")
        print(f"  Case B（参考点≤站点距离）: {case_B_count} 门 → 以站点位置为参考点")
        print(f"  无效角度（信号不足或遮挡过重）: {n_invalid} 门")

        print(f"\n参数统计:")
        print(f"  S: 均值={np.nanmean(S_final):.1f} sr, 标准差={np.nanstd(S_final):.1f} sr, "
              f"范围=[{np.nanmin(S_final):.1f}, {np.nanmax(S_final):.1f}]")
        _k_hi = K_PM25_MAX * 1.5
        print(f"  k_pm25: 均值={np.nanmean(k_pm25_final):.2f} m²/g, "
              f"最大={np.nanmax(k_pm25_final):.2f}, "
              f"P99={np.nanpercentile(k_pm25_final, 99):.2f}, "
              f"触上限(≥{_k_hi:.1f})={np.mean(k_pm25_final >= _k_hi - 1e-6):.1%}")
        print(f"  k_pm10: 均值={np.nanmean(k_pm10_final):.2f} m²/g, "
              f"最大={np.nanmax(k_pm10_final):.2f}, "
              f"P99={np.nanpercentile(k_pm10_final, 99):.2f}")
        # 分层诊断：定位 k_pm25 异常是由网络预测 / 角度平滑 / 物理约束哪一步引入的
        print(f"  [诊断] k_pm25 分层最大值: raw={np.nanmax(k_pm25_raw):.2f} → "
              f"smooth={np.nanmax(k_pm25_smooth):.2f} → final={np.nanmax(k_pm25_final):.2f}")

        # 构建区域保护标记数组（核心+过渡）
        station_forced_mask = np.zeros(ANGLE_GATES, dtype=bool)
        for idx in info['all_protected_indices']:
            station_forced_mask[idx] = True

        # ===== 浓度场径向拉平（逐帧）=====
        # 用【该帧自己的】径向剖面构造因子：静态因子在「近场本就正常」的帧上会
        # 过校正成近高远低，逐帧因子会自动给出 G≈1。只作用于浓度网格，
        # alpha_grid 保持不变，因此 PM ≠ α×1000/k 属预期
        # （JSON 用 DensityDebiased / DensityDebiasMode 标记）。
        # 训练站点保护带内 G≡1，站点浓度逐位不变。
        pm25_grid, pm10_grid, debias_mode = self._apply_frame_density_debias(
            pm25_grid, pm10_grid, distances)
        density_debiased = debias_mode is not None
        if density_debiased:
            # α 由拉平后的浓度反算，保持 PM = α×1000/k 自洽
            alpha_grid = pm25_grid * k_pm25_final[np.newaxis, :] / 1000.0

        return {
            'time': time,
            'pm25_grid': pm25_grid,
            'pm10_grid': pm10_grid,
            'alpha_grid': alpha_grid,
            'density_debiased': density_debiased,
            'density_debias_mode': debias_mode,
            'S_grid': S_final,
            'S_raw': S_raw,
            'S_smooth': S_smooth,
            'k_pm25_grid': k_pm25_final,
            'k_pm10_grid': k_pm10_final,
            'W_region_grid': W_region_grid,
            'RH_grid': RH_array,
            'distances': distances,
            'angles': self.angles,

            # 五区域精调结果（用于评估对比）
            'region_params': self.region_params,
            'region_angle_info': info,

            # 各区域站点精调参数（扁平化，便于CSV导出）
            **{f'k_pm25_{r}_refined': p['k_pm25'] for r, p in self.region_params.items()},
            **{f'k_pm10_{r}_refined': p['k_pm10'] for r, p in self.region_params.items()},
            **{f'S_{r}_refined': p['S'] for r, p in self.region_params.items()},

            # 统计信息
            'case_A_count': case_A_count,
            'case_B_count': case_B_count,

            # 区域位置强制标记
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

        if not self.sorted_times:
            print("[错误] 时间索引为空（请先加载数据并构建索引）")
            return []

        times = list(self.sorted_times)
        print(f"[OK] 使用已构建的时间索引: {len(times)} 个时刻")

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

        # ==================== 分片落盘（避免全部时刻常驻内存）====================
        self._prepare_parts_dir()

        buffer: List[Dict] = []      # 当前未落盘的时刻
        part_files: List[str] = []
        part_counts: List[int] = []
        times_saved: List[str] = []

        # 完整时刻列表（用于定位上一时刻，供站点数据缺失补值）
        all_times = list(self.sorted_times)
        time_pos = {t: i for i, t in enumerate(all_times)}

        for i, t in enumerate(times):
            pos = time_pos.get(t)
            prev_time = all_times[pos - 1] if pos is not None and pos > 0 else None

            records = self.get_records_for_time(t, prev_time)

            print(f"\n处理时刻 {i+1}/{len(times)}: {t}")
            print(f"  站点记录数: {len(records)}/{len(STATIONS)}")

            result = self.run_grid_inversion(records, t)
            if result:
                buffer.append(result)
                times_saved.append(t.strftime('%Y-%m-%d %H:%M:%S')
                                   if hasattr(t, 'strftime') else str(t))

                # 达到阈值即落盘并释放，峰值内存 ≈ SAVE_CHUNK_SIZE × 单时刻大小
                if len(buffer) >= SAVE_CHUNK_SIZE:
                    part_files.append(self._save_part(buffer, len(part_files)))
                    part_counts.append(len(buffer))
                    print(f"  [分片] part_{len(part_files)-1:04d}.pkl 已落盘 "
                          f"（{len(buffer)} 个时刻），内存已释放")
                    buffer = []

            # 内存优化：定期回收
            if (i + 1) % 20 == 0:
                gc.collect()

        # 收尾：剩余不足一整片的也落盘
        if buffer:
            part_files.append(self._save_part(buffer, len(part_files)))
            part_counts.append(len(buffer))
            print(f"  [分片] part_{len(part_files)-1:04d}.pkl 已落盘（{len(buffer)} 个时刻）")
            buffer = []

        self._write_manifest(part_files, part_counts, times_saved)

        return GridResultStore(part_files, self.model_type,
                               (DISTANCE_GATES, ANGLE_GATES),
                               part_counts, times_saved)

    # ==================== 分片结果持久化 ====================

    def _parts_dir(self) -> str:
        """分片文件目录"""
        return os.path.join(self.output_dir, f'grid_inversion_{self.model_type}_parts')

    def _manifest_file(self) -> str:
        """分片清单文件路径"""
        return os.path.join(self.output_dir,
                            f'grid_inversion_{self.model_type}_manifest.json')

    def _prepare_parts_dir(self):
        """清空上一次运行遗留的分片与清单，避免新旧数据混用"""
        parts_dir = self._parts_dir()
        os.makedirs(parts_dir, exist_ok=True)

        removed = 0
        for name in os.listdir(parts_dir):
            if name.startswith('part_') and name.endswith('.pkl'):
                try:
                    os.remove(os.path.join(parts_dir, name))
                    removed += 1
                except OSError:
                    pass
        manifest = self._manifest_file()
        if os.path.exists(manifest):
            try:
                os.remove(manifest)
            except OSError:
                pass
        if removed:
            print(f"[清理] 已删除上次运行遗留的 {removed} 个分片文件")

    def _save_part(self, buffer: List[Dict], part_idx: int) -> str:
        """把一个分片写入磁盘并返回路径（调用方随后应释放 buffer）"""
        path = os.path.join(self._parts_dir(), f'part_{part_idx:04d}.pkl')
        with open(path, 'wb') as f:
            pickle.dump({'part_idx': part_idx,
                         'n_results': len(buffer),
                         'results': buffer}, f)
        return path

    def _write_manifest(self, part_files: List[str], part_counts: List[int],
                        times_saved: List[str]):
        """写入分片清单，供 Visualization_10.py 按需加载"""
        manifest = {
            'model_type': self.model_type,
            'grid_shape': [DISTANCE_GATES, ANGLE_GATES],
            'chunk_size': SAVE_CHUNK_SIZE,
            'n_times': int(sum(part_counts)),
            'part_counts': [int(c) for c in part_counts],
            'part_files': part_files,
            'times': times_saved,
            'written_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        }
        with open(self._manifest_file(), 'w', encoding='utf-8') as f:
            json.dump(manifest, f, ensure_ascii=False)
        print(f"\n[OK] 分片清单已保存: {self._manifest_file()}")
        print(f"     共 {manifest['n_times']} 个时刻，{len(part_files)} 个分片，"
              f"单片上限 {SAVE_CHUNK_SIZE} 个时刻")

    def save_grid_results(self, results: List[Dict]):
        """保存参数汇总表与逐时刻 JSON（逐时刻网格已由分片机制实时落盘）"""
        if not results:
            return

        # 注意：逐时刻网格已在 run_batch_grid_inversion 中按分片实时落盘，
        # 此处不再整体另存一份 pkl。那次整体 pickle 需要把所有时刻一次性
        # 读回内存再序列化，正是之前 MemoryError 的直接原因。
        print(f"\n[OK] 逐时刻网格结果已分片保存: {self._parts_dir()}")
        print(f"     分片清单: {self._manifest_file()}")

        # 保存参数CSV
        params_list = []
        for r in results:
            row = {
                'time': r['time'],
                'S_mean': np.mean(r['S_grid']),
                'S_std': np.std(r['S_grid']),
                'k_pm25_mean': np.mean(r['k_pm25_grid']),
                'k_pm10_mean': np.mean(r['k_pm10_grid']),
                'region_count': len(r.get('region_params', {})),
                'pm25_mean': np.nanmean(r['pm25_grid']),
                'pm25_max': np.nanmax(r['pm25_grid']),
                'pm10_mean': np.nanmean(r['pm10_grid']),
                'pm10_max': np.nanmax(r['pm10_grid']),
            }

            # 各区域站点精调值（五列）
            region_params = r.get('region_params', {})
            for region in REGION_CODES:
                if region in region_params:
                    row[f'k_pm25_{region}_refined'] = region_params[region]['k_pm25']
                    row[f'k_pm10_{region}_refined'] = region_params[region]['k_pm10']
                    row[f'S_{region}_refined'] = region_params[region]['S']
                else:
                    row[f'k_pm25_{region}_refined'] = np.nan
                    row[f'k_pm10_{region}_refined'] = np.nan
                    row[f'S_{region}_refined'] = np.nan

            params_list.append(row)

        df = pd.DataFrame(params_list)
        params_file = os.path.join(self.output_dir, f'grid_inversion_params_{self.model_type}.csv')
        df.to_csv(params_file, index=False, encoding='utf-8-sig')
        print(f"[OK] 参数汇总已保存: {params_file}")

        # 保存JSON格式反演结果（与雷达原始数据格式一致）
        self.save_results_to_json(results)

    def save_results_to_json(self, results: List[Dict]):
        """
        将反演结果保存为JSON格式（与雷达原始数据格式一致）

        JSON格式说明：
        - 每个时刻生成一个JSON文件
        - 文件内容为列表，每个元素对应一个角度
        - 包含消光系数(AlphaArray)、PM2.5(PM25Array)、PM10(PM10Array)

        输出目录结构：
        4结果/反演结果/
        ├── 202511/
        │   ├── 20251101000544_inversion.json
        │   └── ...
        └── 202512/
            └── ...
        """
        if not results:
            return

        print(f"\n[JSON保存] 开始保存反演结果JSON文件...")

        # 距离数组（与雷达原始数据一致）
        distances = np.linspace(0, RADAR_RANGE, DISTANCE_GATES)

        saved_count = 0
        for result in tqdm(results, desc="保存JSON"):
            time = result['time']
            alpha_grid = result['alpha_grid']      # (250, 500)
            pm25_grid = result['pm25_grid']        # (250, 500)
            pm10_grid = result['pm10_grid']        # (250, 500)
            angles = result['angles']              # (500,)

            # 构建JSON数据列表（与雷达原始数据格式一致）
            json_data = []
            for angle_idx in range(ANGLE_GATES):
                # 时间戳字符串
                date_str = time.strftime('%Y-%m-%d %H:%M:%S')

                # 角度值（保留2位小数）
                angle_val = round(angles[angle_idx], 2)

                # 距离数组（转换为list，保留4位小数）
                distance_list = [round(d, 4) for d in distances]

                # 该角度的数据列（转换为list，处理NaN为null）
                alpha_col = alpha_grid[:, angle_idx]
                pm25_col = pm25_grid[:, angle_idx]
                pm10_col = pm10_grid[:, angle_idx]

                # 将NaN转换为None（JSON中的null），保留4位小数
                alpha_list = [round(v, 4) if not np.isnan(v) else None for v in alpha_col]
                pm25_list = [round(v, 4) if not np.isnan(v) else None for v in pm25_col]
                pm10_list = [round(v, 4) if not np.isnan(v) else None for v in pm10_col]

                # 构建记录（与雷达原始数据格式一致）
                record = {
                    'Date': date_str,
                    'HAngle': angle_val,
                    'DistanceArray': distance_list,
                    'AlphaArray': alpha_list,
                    'PM25Array': pm25_list,
                    'PM10Array': pm10_list,
                    # 浓度是否已做径向去偏。为 True 时 PM ≠ Alpha×1000/k 属预期，
                    # 下游如需物理量请以 PM*Array 为准。
                    'DensityDebiased': bool(result.get('density_debiased', False)),
                    'DensityDebiasMode': result.get('density_debias_mode'),
                }
                json_data.append(record)

            # 生成文件名（与雷达原始文件名格式一致）
            # 格式：YYYYMMDDHHMMSS_inversion.json
            time_str = time.strftime('%Y%m%d%H%M%S')
            json_filename = f'{time_str}_inversion.json'

            # 按日期创建子目录（格式：YYYYMMDD）
            day_dir = time.strftime('%Y%m%d')
            output_dir = os.path.join(INVERSION_RESULTS_DIR, day_dir)
            os.makedirs(output_dir, exist_ok=True)

            # 保存JSON文件
            json_path = os.path.join(output_dir, json_filename)
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, ensure_ascii=False, indent=2)

            saved_count += 1

        print(f"[OK] JSON文件已保存: {saved_count} 个")
        print(f"[OK] 保存目录: {INVERSION_RESULTS_DIR}")

        # 打印示例文件路径
        if results:
            sample_time = results[0]['time']
            sample_path = os.path.join(
                INVERSION_RESULTS_DIR,
                sample_time.strftime('%Y%m%d'),
                f'{sample_time.strftime("%Y%m%d%H%M%S")}_inversion.json'
            )
            print(f"[示例] 第一个文件: {sample_path}")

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

        # 区域角度信息
        region_angle_info = result.get('region_angle_info', {}) or {}
        center_idx_map = region_angle_info.get('center_idx', {})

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
        # 五区域配色
        region_colors = ['green', 'blue', 'cyan', 'magenta', 'orange']

        for i, (region, (rmin, rmax)) in enumerate(REGION_RANGES.items()):
            ax4.fill_between([rmin, rmax], S_MIN, S_MAX, alpha=0.2,
                             color=region_colors[i % len(region_colors)],
                             label=f'{region}区')
        ax4.set_xlabel('角度 (°)')
        ax4.set_ylabel('S (sr)')
        ax4.set_title('S值随角度变化')
        ax4.legend(loc='upper right')
        ax4.grid(True, alpha=0.3)

        # k_pm25变化（标注站点位置）
        ax5 = axes[1, 1]
        ax5.plot(angles, k_pm25_grid, 'g-', lw=1.5, label='k_pm25')
        ax5.plot(angles, k_pm10_grid, 'm-', lw=1.5, label='k_pm10')

        # 标注各区域站点中心角度
        for i, region in enumerate(REGION_CODES):
            cidx = center_idx_map.get(region)
            if cidx is None:
                continue
            color = region_colors[i % len(region_colors)]
            ax5.axvline(angles[cidx], color=color, ls=':', lw=2, label=f'{region}区核心')
            ax5.plot(angles[cidx], k_pm25_grid[cidx], 'o', color=color, markersize=10)

        ax5.set_xlabel('角度 (°)')
        ax5.set_ylabel('k值 (m²/g)')
        ax5.set_title('k值随角度变化（站点锚定标注）')
        ax5.legend(loc='upper right', fontsize=8)
        ax5.grid(True, alpha=0.3)

        # 区域标注
        ax6 = axes[1, 2]
        core_ranges = region_angle_info.get('core_ranges', {})
        for i, (region, (rmin, rmax)) in enumerate(REGION_RANGES.items()):
            color = region_colors[i % len(region_colors)]
            ax6.fill_between([rmin, rmax], 0, 1, alpha=0.3, color=color, label=f'{region}区')
            core_range = core_ranges.get(region)
            if core_range:
                ax6.fill_between([core_range[0], core_range[1]], 0, 1, alpha=0.6, color=color)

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

            # 显示各区域站点精调值
            region_params = r.get('region_params', {})
            print(f"  [五区域站点精调值]")
            for region in REGION_CODES:
                p = region_params.get(region)
                if p is None:
                    print(f"    {region}区: 无有效精调")
                    continue
                print(f"    {region}区({p['station_name']}): "
                      f"S={p['S']:.1f} sr, k_pm25={p['k_pm25']:.3f}, k_pm10={p['k_pm10']:.3f} m²/g | "
                      f"真实PM2.5={p['pm25']:.1f}")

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
        print("\n说明: 五区域分别精调（与HybridInference_08一致），核心区锚定、过渡区加权融合")

        # 1. 加载模型
        if not self.load_models():
            return []

        # 2. 加载数据并构建时间索引（支持分批次加载）
        if not self.load_processed_data():
            return []

        self.build_time_index()

        # 3. 批量网格化反演
        results = self.run_batch_grid_inversion(max_times, start_time, end_time)
        self.save_grid_results(results)

        if results:
            vis_path = os.path.join(self.output_dir, f'grid_vis_{self.model_type}_sample.png')
            self.visualize_grid(results[0], vis_path)

        self.print_summary(results)

        # 4. 误差评估
        if results:
            # 训练站点（五区域）精调后反算误差
            self.quick_station_evaluation(results)
            # 验证站点泛化精度（微站监测数据）
            self.evaluate_validation_stations(results)

        return results

    @staticmethod
    def _calc_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """计算R²（不做下限截断；样本不足或观测方差为0时返回nan）"""
        if len(y_true) < 2 or np.std(y_true) == 0:
            return np.nan
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1.0 - ss_res / ss_tot

    def quick_station_evaluation(self, results: List[Dict]):
        """
        五区域站点误差评估（精调自洽性检查）

        反演值由精调后的 alpha_site 与 k 反算得到，而 k 正是由同一个真实 PM 反推的，
        因此该表属于"自洽性检查"而非独立精度验证：
          - k 未被边界约束截断时，反算值严格等于真实值（MRE≈0、R²≈1）
          - MRE/R² 变差即说明 k 触发了约束（clip 到 [0.5*MIN, 1.5*MAX]）

        独立泛化精度请见 evaluate_validation_stations()。
        """
        print("\n" + "=" * 60)
        print("五区域站点反演误差验证（精调自洽性检查）")
        print("=" * 60)

        if not results:
            return

        # 收集各区域的反演/真实值（真实PM取自精调时记录的 station_features）
        region_data = {r: {'pm25_pred': [], 'pm25_true': [],
                           'pm10_pred': [], 'pm10_true': [],
                           'k_pm25': [], 'k_pm10': [], 'S': [], 'refined': []}
                       for r in REGION_CODES}

        for result in results:
            for region, p in result.get('region_params', {}).items():
                alpha_site = p.get('alpha_site')
                if alpha_site is None:
                    continue

                region_data[region]['pm25_pred'].append(alpha_site * 1000.0 / p['k_pm25'])
                region_data[region]['pm25_true'].append(p['pm25'])
                region_data[region]['pm10_pred'].append(alpha_site * 1000.0 / p['k_pm10'])
                region_data[region]['pm10_true'].append(p['pm10'])
                region_data[region]['k_pm25'].append(p['k_pm25'])
                region_data[region]['k_pm10'].append(p['k_pm10'])
                region_data[region]['S'].append(p['S'])
                region_data[region]['refined'].append(p.get('refined_pm25', False))

        print(f"\n验证时刻数: {len(results)}")

        # 逐区域汇总指标
        summary = []

        for region in REGION_CODES:
            d = region_data[region]
            n = len(d['pm25_pred'])
            if n == 0:
                continue

            pred25 = np.array(d['pm25_pred'])
            true25 = np.array(d['pm25_true'])
            pred10 = np.array(d['pm10_pred'])
            true10 = np.array(d['pm10_true'])

            summary.append({
                'region': region,
                'station': STATION_OF_REGION.get(region, ''),
                'n': n,
                # PM2.5
                'pm25_pred_mean': float(np.mean(pred25)),
                'pm25_obs_mean': float(np.mean(true25)),
                'pm25_mre': float(np.mean(np.abs(pred25 - true25) / np.maximum(true25, 10.0)) * 100),
                'pm25_mae': float(np.mean(np.abs(pred25 - true25))),
                'pm25_rmse': float(np.sqrt(np.mean((pred25 - true25) ** 2))),
                'pm25_r2': self._calc_r2(true25, pred25),
                # PM10
                'pm10_pred_mean': float(np.mean(pred10)),
                'pm10_obs_mean': float(np.mean(true10)),
                'pm10_mre': float(np.mean(np.abs(pred10 - true10) / np.maximum(true10, 20.0)) * 100),
                'pm10_mae': float(np.mean(np.abs(pred10 - true10))),
                'pm10_rmse': float(np.sqrt(np.mean((pred10 - true10) ** 2))),
                'pm10_r2': self._calc_r2(true10, pred10),
                # 精调参数
                'S_mean': float(np.mean(d['S'])),
                'k_pm25_mean': float(np.mean(d['k_pm25'])),
                'k_pm10_mean': float(np.mean(d['k_pm10'])),
                'refined_pct': float(np.mean(d['refined']) * 100),
            })

        if not summary:
            print("[警告] 无有效区域数据")
            return

        def _fmt(v, nd=4):
            return f"{v:.{nd}f}" if not np.isnan(v) else "N/A"

        # 表1：PM2.5 误差指标
        print(f"\n[PM2.5 误差指标]")
        print(f"{'区域':^5} {'站点':^20} {'N':^5} {'反演均值':^10} {'监测均值':^10} "
              f"{'MRE(%)':^9} {'MAE':^9} {'RMSE':^9} {'R²':^10}")
        print("-" * 96)
        for s in summary:
            print(f"{s['region']:^5} {s['station']:^20} {s['n']:^5} "
                  f"{s['pm25_pred_mean']:^10.2f} {s['pm25_obs_mean']:^10.2f} "
                  f"{s['pm25_mre']:^9.2f} {s['pm25_mae']:^9.3f} {s['pm25_rmse']:^9.3f} "
                  f"{_fmt(s['pm25_r2']):^10}")

        # 表2：PM10 误差指标
        print(f"\n[PM10 误差指标]")
        print(f"{'区域':^5} {'站点':^20} {'N':^5} {'反演均值':^10} {'监测均值':^10} "
              f"{'MRE(%)':^9} {'MAE':^9} {'RMSE':^9} {'R²':^10}")
        print("-" * 96)
        for s in summary:
            print(f"{s['region']:^5} {s['station']:^20} {s['n']:^5} "
                  f"{s['pm10_pred_mean']:^10.2f} {s['pm10_obs_mean']:^10.2f} "
                  f"{s['pm10_mre']:^9.2f} {s['pm10_mae']:^9.3f} {s['pm10_rmse']:^9.3f} "
                  f"{_fmt(s['pm10_r2']):^10}")

        # 表3：各区域精调参数
        print(f"\n[各区域精调参数]")
        print(f"{'区域':^5} {'站点':^20} {'S均值(sr)':^12} {'k_pm25均值':^12} "
              f"{'k_pm10均值':^12} {'精调比例(%)':^12}")
        print("-" * 82)
        for s in summary:
            print(f"{s['region']:^5} {s['station']:^20} {s['S_mean']:^12.1f} "
                  f"{s['k_pm25_mean']:^12.3f} {s['k_pm10_mean']:^12.3f} "
                  f"{s['refined_pct']:^12.1f}")

        print(f"\n[说明] 反演值由精调 alpha_site 与 k 反算（k 由同一真实PM反推），属自洽性检查：")
        print(f"       k 未被约束截断时 MRE≈0、R²≈1；指标变差说明 k 触发了边界约束")
        print(f"       （当前 k 约束范围 [0.5*MIN, 1.5*MAX]）。")
        print(f"       独立泛化精度请见下方「验证站点评估」。")

        # 保存评估结果
        eval_file = os.path.join(self.output_dir,
                                 f'train_station_eval_{self.model_type}.csv')
        pd.DataFrame(summary).to_csv(eval_file, index=False, encoding='utf-8-sig')
        print(f"\n[OK] 训练站点评估结果已保存: {eval_file}")

    def load_validation_station_obs(self) -> Dict[str, pd.DataFrame]:
        """
        加载【1数据/2微站数据/验证站点】下各验证站点的监测数据

        Returns:
            {station_name: DataFrame['time', 'PM25_obs', 'PM10_obs']}
            其中 time 已精确到分钟（与FeatureFusion_04一致）
        """
        station_obs = {}

        for name, info in VALIDATION_STATIONS.items():
            file_name = info.get('data_file', '')
            if not file_name:
                print(f"  [警告] {name}: 未配置 data_file，跳过")
                continue

            # 优先使用配置中的相对路径（验证站点/xxx.xlsx）
            file_path = os.path.join(ATMOSPHERE_DATA_DIR, file_name)
            if not os.path.exists(file_path):
                # 兼容：退化为直接拼验证站点子目录
                file_path = os.path.join(VALIDATION_STATIONS_DIR,
                                         os.path.basename(file_name))

            if not os.path.exists(file_path):
                print(f"  [警告] {name}: 数据文件不存在 {file_path}")
                continue

            try:
                df = pd.read_excel(file_path, engine='openpyxl')

                # 时间列（支持多种列名）
                time_col = None
                for col in ['时间', '监测时间', 'datetime', 'date', '时间戳', 'timestamp']:
                    if col in df.columns:
                        time_col = col
                        break
                if time_col is None:
                    for col in df.columns:
                        col_str = str(col)
                        if '时间' in col_str or 'time' in col_str.lower():
                            time_col = col
                            break

                if time_col is None:
                    print(f"  [警告] {name}: 未找到时间列，跳过")
                    continue

                df['time'] = pd.to_datetime(df[time_col], errors='coerce')
                df = df.dropna(subset=['time'])
                # 精确到分钟（与FeatureFusion_04保持一致）
                df['time'] = df['time'].dt.floor('min')

                # PM2.5 / PM10 列（支持多种列名变体）
                def _find_col(candidates):
                    for c in candidates:
                        if c in df.columns:
                            return c
                    for c in df.columns:
                        c_str = str(c)
                        for cand in candidates:
                            if cand.lower() in c_str.lower():
                                return c
                    return None

                pm25_col = _find_col(['PM25', 'PM2.5', 'PM2_5'])
                pm10_col = _find_col(['PM10'])

                if pm25_col is None:
                    print(f"  [警告] {name}: 未找到PM2.5列，跳过")
                    continue

                df['PM25_obs'] = pd.to_numeric(df[pm25_col], errors='coerce')
                if pm10_col is not None:
                    df['PM10_obs'] = pd.to_numeric(df[pm10_col], errors='coerce')
                else:
                    df['PM10_obs'] = np.nan

                valid = df.dropna(subset=['PM25_obs'])
                if len(valid) == 0:
                    print(f"  [警告] {name}: 无有效PM2.5记录，跳过")
                    continue

                station_obs[name] = (valid[['time', 'PM25_obs', 'PM10_obs']]
                                     .sort_values('time')
                                     .reset_index(drop=True))
                print(f"  [OK] {name}: {len(station_obs[name])} 条有效记录")

            except Exception as e:
                print(f"  [错误] 加载 {name} 失败: {e}")

        return station_obs

    @staticmethod
    def _match_obs_by_time(obs_df: pd.DataFrame, radar_time,
                           tolerance_min: float = 5.0):
        """
        按雷达时间匹配微站监测记录

        匹配规则（与项目时间匹配规则一致）：
          精确匹配(0分钟) → 一级容差(±1分钟) → 二级容差(±5分钟)，
        本函数直接取容差窗口内时间最近的记录，超出容差返回(None, None)。

        Args:
            obs_df: 监测数据（time 已精确到分钟，按时间升序）
            radar_time: 雷达时刻
            tolerance_min: 最大时间容差（分钟）

        Returns:
            (PM25, PM10)，无匹配时返回 (None, None)
        """
        if obs_df is None or len(obs_df) == 0:
            return None, None

        try:
            target = pd.Timestamp(radar_time).floor('min')
            diffs = np.abs((obs_df['time'] - target).dt.total_seconds().values) / 60.0

            idx = int(np.argmin(diffs))
            if diffs[idx] > tolerance_min:
                return None, None

            pm25 = obs_df['PM25_obs'].values[idx]
            pm10 = obs_df['PM10_obs'].values[idx]
            return pm25, pm10

        except Exception:
            return None, None

    def evaluate_validation_stations(self, results: List[Dict]) -> List[Dict]:
        """
        利用【1数据/2微站数据/验证站点】的监测数据评估反演精度

        验证站点不参与网格化反演与精调，用于验证模型泛化能力。
        在反演网格中提取验证站点位置（站点方位角、距离±3门平均）的浓度，
        与微站监测值按分钟级时间匹配后计算误差指标。

        评估指标（MRE / MAE / RMSE / R²）与原实现保持一致。

        Args:
            results: 网格化反演结果列表

        Returns:
            各验证站点的评估指标列表
        """
        print("\n" + "=" * 60)
        print("验证站点评估（微站监测数据）")
        print("=" * 60)

        if not results:
            print("[警告] 无反演结果")
            return []

        # 1. 加载验证站点监测数据
        print("\n[加载验证站点监测数据]")
        station_obs = self.load_validation_station_obs()

        if not station_obs:
            print("[警告] 无可用验证站点监测数据")
            return []

        print(f"[OK] 成功加载 {len(station_obs)} 个验证站点")
        print(f"[OK] 反演时刻数: {len(results)}")

        # 2. 提取验证站点位置的反演浓度并与监测值匹配
        validation_results = {
            name: {'pred_pm25': [], 'pred_pm10': [], 'obs_pm25': [], 'obs_pm10': []}
            for name in station_obs.keys()
        }

        # 网格值提取窗口（±3个距离门平均，与原实现口径一致）
        window = 3
        matched_count = 0

        for result in results:
            radar_time = result['time']
            pm25_grid = result['pm25_grid']
            pm10_grid = result['pm10_grid']
            distances = result['distances']
            angles = result['angles']

            for name, info in VALIDATION_STATIONS.items():
                if name not in station_obs:
                    continue

                # 验证站点在网格中的位置（站点方位角 + 站点距离）
                angle_idx = int(np.argmin(np.abs(angles - info['azimuth'])))
                dist_idx = int(np.argmin(np.abs(distances - info['distance'])))

                dist_start = max(0, dist_idx - window)
                dist_end = min(DISTANCE_GATES, dist_idx + window + 1)

                pm25_val = np.nanmean(pm25_grid[dist_start:dist_end, angle_idx])
                pm10_val = np.nanmean(pm10_grid[dist_start:dist_end, angle_idx])

                if np.isnan(pm25_val):
                    continue

                # 分钟级时间匹配（精确→±1分钟→±5分钟）
                obs_pm25, obs_pm10 = self._match_obs_by_time(station_obs[name], radar_time)
                if obs_pm25 is None or pd.isna(obs_pm25):
                    continue

                validation_results[name]['pred_pm25'].append(float(pm25_val))
                validation_results[name]['pred_pm10'].append(float(pm10_val))
                validation_results[name]['obs_pm25'].append(float(obs_pm25))
                validation_results[name]['obs_pm10'].append(
                    float(obs_pm10) if not pd.isna(obs_pm10) else np.nan
                )
                matched_count += 1

        print(f"\n[匹配统计] 反演-监测匹配成功 {matched_count} 对")

        # 3. 计算各站点评估指标（MRE / MAE / RMSE / R²，与原实现保持一致）
        print("\n" + "-" * 60)
        print("验证站点评估结果")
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

            # R²（不做下限截断，保留真实值）
            r2 = self._calc_r2(obs_pm25, pred_pm25)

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

        # 4. 打印汇总表
        if all_results:
            print("\n" + "=" * 60)
            print("验证站点评估汇总表")
            print("=" * 60)
            print(f"{'站点':<22} {'N':<6} {'反演均值':<10} {'监测均值':<10} "
                  f"{'MRE(%)':<10} {'MAE':<8} {'R²':<10}")
            print("-" * 84)
            for r in all_results:
                r2_str = f"{r['R2']:.4f}" if not np.isnan(r['R2']) else "N/A"
                print(f"{r['station']:<22} {r['n']:<6} {r['pred_mean']:<10.1f} "
                      f"{r['obs_mean']:<10.1f} {r['MRE']*100:<10.1f} {r['MAE']:<8.1f} {r2_str:<10}")

            # 整体统计
            total_n = sum(r['n'] for r in all_results)
            total_pred = np.mean([r['pred_mean'] for r in all_results])
            total_obs = np.mean([r['obs_mean'] for r in all_results])
            mean_mre = np.mean([r['MRE'] for r in all_results]) * 100
            print("-" * 84)
            print(f"{'站点平均':<22} {total_n:<6} {total_pred:<10.1f} "
                  f"{total_obs:<10.1f} {mean_mre:<10.1f}")

            # 保存评估结果
            eval_file = os.path.join(self.output_dir,
                                     f'validation_station_eval_{self.model_type}.csv')
            pd.DataFrame(all_results).to_csv(eval_file, index=False, encoding='utf-8-sig')
            print(f"\n[OK] 验证站点评估结果已保存: {eval_file}")

        return all_results


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("GridInversion_09 网格化反演模块（五区域分区域精调版）")
    print("=" * 60)

    print("\n模型类型: 预监督模型（区域感知+类型感知，与HybridInference_08一致）")
    model_type = 'pretrain'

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
        start_time = input("  开始时间（如 2026-08-27 08）：").strip()
        end_time = input("  结束时间（如 2026-08-27 12）：").strip()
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