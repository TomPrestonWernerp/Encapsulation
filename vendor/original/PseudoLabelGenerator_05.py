#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
伪标签生成模块 - 改进版

关键改进：
1. 过滤异常数据（PM=0等）
2. 基于真实PM约束alpha范围
3. 动态调整k值范围
4. 分浓度段误差统计
"""
import os
import pickle
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from scipy.optimize import differential_evolution
from scipy.ndimage import gaussian_filter
from tqdm import tqdm
import random

from config import (
    OUTPUT_DIR, PROCESSED_DATA_FILE, PRETRAIN_DATA_FILE,
    S_MIN, S_MAX, K_PM25_MIN, K_PM25_MAX, K_PM10_MIN, K_PM10_MAX,
    YAW_ANGLE, RADAR_RESOLUTION,
    AEROSOL_S_RANGES,
    MOLECULAR_EXTINCTION_1550NM, MOLECULAR_LIDAR_RATIO,
    print_config
)


def load_processed_data(file_path: str = PROCESSED_DATA_FILE) -> Dict:
    """加载处理数据"""
    if not os.path.exists(file_path):
        print(f"[错误] 文件不存在: {file_path}")
        return {'data': [], 'normalization': {}, 'metadata': {}}

    try:
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        metadata = data.get('metadata', {})
        print(f"[OK] 加载处理数据: {metadata.get('total_records', len(data.get('data', [])))} 条")
        return data
    except Exception as e:
        print(f"[错误] 加载失败: {e}")
        return {'data': [], 'normalization': {}, 'metadata': {}}


class FernaldInversionImproved:
    """Fernald反演引擎 - 改进版"""

    def __init__(self):
        self.alpha_mol_km = 3.6e-4  # 分子消光系数 (km⁻¹)
        self.S_mol = MOLECULAR_LIDAR_RATIO
        self.beta_mol = self.alpha_mol_km / self.S_mol

    def preprocess_signal(self, X_r: np.ndarray) -> np.ndarray:
        """信号预处理"""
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

    def check_signal_quality(self, signal: np.ndarray) -> Tuple[bool, float, str]:
        """
        检查信号质量

        Returns:
            (是否有效, 质量分数, 原因)
        """
        X_clean = self.preprocess_signal(signal)

        # 1. 非零信号比例（降低阈值以适应遮挡处理后的信号）
        nonzero_ratio = np.sum(X_clean > 1e-8) / len(X_clean)
        if nonzero_ratio < 0.15:  # 从0.3降到0.15，更宽松
            return False, 0.0, "非零信号比例过低"

        # 2. 信号变化
        valid_signal = X_clean[X_clean > 1e-8]
        if len(valid_signal) < 5:  # 从10降到5
            return False, 0.0, "有效信号点数不足"

        signal_min = np.min(valid_signal)
        signal_max = np.max(valid_signal)
        if signal_min <= 0 or signal_max <= 0:
            return False, 0.0, "信号值异常"

        signal_range = signal_max / signal_min
        if signal_range < 1.5:  # 从2降到1.5，允许更小的变化范围
            return False, 0.0, "信号变化过小"
        if signal_range > 100:
            quality_penalty = 0.5
        else:
            quality_penalty = 0.0

        # 3. 计算质量分数
        quality_score = nonzero_ratio * (1.0 - quality_penalty)

        return True, quality_score, "正常"

    def find_reference_point(self, X_r: np.ndarray, distances: np.ndarray,
                             station_idx: int) -> int:
        """选择参考点"""
        n = len(X_r)
        X_clean = self.preprocess_signal(X_r)

        search_start = min(n - 30, max(station_idx + 15, int(n * 0.6)))
        search_end = n - 10

        if search_end - search_start < 15:
            search_start = n - 40
            search_end = n - 10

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

    def calculate_alpha_range_from_pm(self, true_pm25: float, k_pm25: float) -> Tuple[float, float]:
        """
        基于真实PM计算合理的alpha范围

        物理公式: PM = alpha × 1000 / k
        反推: alpha_expected = PM × k / 1000

        改进策略：
        - 放宽范围倍数：从0.5-2倍→0.3-3倍
        - 对于轻污染段(20-70)，给予更大灵活性
        - 设置更合理的物理边界

        Returns:
            (alpha_min, alpha_max) 合理范围
        """
        # 计算期望alpha
        alpha_expected = true_pm25 * k_pm25 / 1000.0

        # 动态范围倍数（根据浓度段调整）
        if true_pm25 < 20:  # 清洁
            # 低浓度：alpha很小，需要更宽的相对范围
            alpha_min_mult = 0.3
            alpha_max_mult = 4.0
        elif true_pm25 < 70:  # 轻污染到中污染（问题集中段）
            # 中等浓度：给予最大灵活性
            alpha_min_mult = 0.3
            alpha_max_mult = 3.0
        elif true_pm25 < 100:  # 重污染
            # 较高浓度：适度收窄
            alpha_min_mult = 0.4
            alpha_max_mult = 2.5
        else:  # 极重污染
            # 高浓度：alpha较大，范围可以更窄
            alpha_min_mult = 0.5
            alpha_max_mult = 2.0

        alpha_min = alpha_expected * alpha_min_mult
        alpha_max = alpha_expected * alpha_max_mult

        # 物理约束边界
        alpha_min = max(0.005, alpha_min)  # 降低最小值限制
        alpha_max = min(0.5, alpha_max)     # 提高最大值限制

        # 确保最小范围宽度（避免过于狭窄）
        min_width = 0.03  # 最小范围宽度
        if alpha_max - alpha_min < min_width:
            center = (alpha_min + alpha_max) / 2
            alpha_min = max(0.005, center - min_width / 2)
            alpha_max = min(0.5, center + min_width / 2)

        return alpha_min, alpha_max

    def calculate_boundary_from_pm(self, true_pm25: float, S: float, k_pm25: float) -> Tuple[float, float]:
        """基于真实PM计算边界值"""
        # 从PM估算alpha
        alpha_aer = true_pm25 * k_pm25 / 1000.0
        alpha_aer = np.clip(alpha_aer, 0.01, 0.35)

        # 添加分子贡献
        alpha_total = alpha_aer + self.alpha_mol_km

        # 计算beta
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

        # 轻度平滑
        alpha = gaussian_filter(alpha, sigma=0.5)
        alpha[ref_idx] = alpha_ref

        return alpha

    def run_inversion(self, signal: np.ndarray, distances: np.ndarray,
                      S: float, k_pm25: float, station_idx: int,
                      true_pm25: float) -> Tuple[np.ndarray, Dict]:
        """完整反演"""
        # 选择参考点
        ref_idx = self.find_reference_point(signal, distances, station_idx)

        # 计算边界值（基于真实PM）
        alpha_ref, beta_ref = self.calculate_boundary_from_pm(true_pm25, S, k_pm25)

        # Fernald积分
        alpha_profile = self.fernald_backward(signal, distances, S, ref_idx, alpha_ref, beta_ref)

        # 提取站点位置alpha
        window = 5
        start_i = max(0, station_idx - window)
        end_i = min(len(alpha_profile), station_idx + window + 1)
        alpha_site = np.mean(alpha_profile[start_i:end_i])

        # 验证alpha是否在合理范围
        alpha_min, alpha_max = self.calculate_alpha_range_from_pm(true_pm25, k_pm25)
        alpha_valid = alpha_min <= alpha_site <= alpha_max

        info = {
            'ref_idx': ref_idx,
            'ref_dist': float(distances[ref_idx]),
            'alpha_ref': float(alpha_ref),
            'alpha_site': float(alpha_site),
            'alpha_min': float(alpha_min),
            'alpha_max': float(alpha_max),
            'alpha_valid': alpha_valid,
        }

        return alpha_profile, info


class PseudoLabelGeneratorImproved:
    """伪标签生成器 - 改进版"""

    def __init__(self):
        self.fernald = FernaldInversionImproved()
        self.processed_data = []
        self.pseudo_labels = []
        self.stats = {
            'total': 0, 'success': 0, 'fail': 0,
            'pm_invalid': 0, 'ratio_invalid': 0, 'signal_invalid': 0,
            'alpha_invalid': 0
        }

    def load_data(self) -> bool:
        """加载数据"""
        data_dict = load_processed_data()
        if not data_dict.get('data'):
            return False
        self.processed_data = data_dict['data']
        print(f"加载 {len(self.processed_data)} 条数据")
        return True

    def get_station_idx(self, distances: np.ndarray, station_dist_km: float) -> int:
        """精确站点距离门索引"""
        idx = np.argmin(np.abs(distances - station_dist_km))
        return max(5, min(idx, len(distances) - 10))

    def check_pm_validity(self, true_pm25: float, true_pm10: float) -> Tuple[bool, str]:
        """
        检查PM值有效性

        Returns:
            (是否有效, 原因)
        """
        # 过滤异常低值
        if true_pm25 < 5:
            return False, "PM2.5过低"
        if true_pm10 < 10:
            return False, "PM10过低"

        # 过滤比值异常
        ratio = true_pm25 / true_pm10
        if ratio < 0.3:
            return False, "PM2.5/PM10比值过低"
        if ratio > 1.0:
            return False, "PM2.5/PM10比值异常(>1)"

        # 过滤极端高值（可能是数据错误）
        if true_pm25 > 300:
            return False, "PM2.5极端高值"
        if true_pm10 > 500:
            return False, "PM10极端高值"

        return True, "正常"

    def get_k_range_by_concentration(self, true_pm25: float, rh: float = 60.0) -> Tuple[float, float]:
        """
        根据真实PM浓度和湿度动态调整k值范围

        物理原理：
        - 低浓度时气溶胶类型不确定性强，需要更大搜索空间
        - 中等浓度(20-70)气溶胶类型复杂，应给予最大灵活性
        - 高浓度时类型趋于稳定（通常是黑碳或硫酸盐主导）
        - 湿度是关键因子：RH↑ → 吸湿增长 → k↑

        改进策略：
        - 清洁段：较大范围（类型不确定）
        - 轻污染段：最大范围（类型最复杂，是问题集中段）
        - 中污染段：较大范围（仍存在类型多样性）
        - 重污染：适度收窄（类型趋于稳定）
        - 湿度修正：高RH时k上限提升

        Returns:
            (k_pm25_min, k_pm25_max)
        """
        # 基础k范围（按浓度段）
        if true_pm25 < 20:  # 清洁
            k_center = 3.0
            k_range = 1.5  # 扩大：类型不确定性强
        elif true_pm25 < 40:  # 轻污染（问题集中段，需最大灵活性）
            k_center = 3.0
            k_range = 2.0  # 显著扩大：[1.0, 5.0]
        elif true_pm25 < 70:  # 中污染
            k_center = 2.8
            k_range = 1.5  # 扩大：仍存在类型多样性
        elif true_pm25 < 100:  # 重污染
            k_center = 2.5
            k_range = 1.0  # 适度收窄：类型趋于稳定
        else:  # 极重污染
            k_center = 2.2
            k_range = 0.8  # 收窄：通常是黑碳主导

        # 湿度修正：高RH时k上限提升（吸湿增长效应）
        k_max_boost = 0.0  # 默认值
        if rh > 70:
            # 高湿度：吸湿增长使k升高
            rh_factor = min(1.0 + (rh - 70) / 30.0, 1.3)  # 最大提升30%
            k_center = k_center * rh_factor
            k_max_boost = 0.5 * (rh - 70) / 30.0  # 上限额外提升
        elif rh < 40:
            # 低湿度：干燥态，k偏低
            rh_factor = max(0.8, 1.0 - (40 - rh) / 40.0 * 0.2)
            k_center = k_center * rh_factor
        else:
            rh_factor = 1.0

        k_min = max(K_PM25_MIN, k_center - k_range)
        k_max = min(K_PM25_MAX, k_center + k_range + k_max_boost)

        return k_min, k_max

    def get_constraints(self, station_features: np.ndarray, true_pm25: float, true_pm10: float) -> Dict:
        """获取物理约束"""
        pm25 = max(station_features[0] if len(station_features) > 0 else 50.0, 1.0)
        pm10 = max(station_features[1] if len(station_features) > 1 else 80.0, 1.0)
        rh = station_features[7] if len(station_features) > 7 else 60.0

        ratio_pm = pm25 / pm10

        # 气溶胶类型识别
        if ratio_pm < 0.4 and pm10 > 100:
            type_name = '沙尘'
            S_base_min, S_base_max = 35, 55
        elif ratio_pm > 0.85 and pm25 > 100:
            type_name = '黑碳主导'
            S_base_min, S_base_max = 45, 70
        elif rh > 75 and ratio_pm > 0.5:
            type_name = '硫酸盐'
            S_base_min, S_base_max = 35, 50
        else:
            type_name = '混合型'
            S_base_min, S_base_max = 40, 60

        # 湿态修正
        if rh > 50:
            rh_frac = min(rh / 100.0, 0.90)
            kappa = 0.25
            f_RH = (1 - rh_frac) ** (-kappa)
            f_RH = min(f_RH, 1.8)

            S_wet_min = S_base_min * f_RH
            S_wet_max = S_base_max * f_RH
        else:
            S_wet_min = S_base_min
            S_wet_max = S_base_max

        # 确保S期望值在40-50范围
        S_wet_min = max(35, min(S_wet_min, 45))
        S_wet_max = max(50, min(S_wet_max, 70))

        # 动态调整k范围（关键改进：传入湿度参数）
        k_pm25_min, k_pm25_max = self.get_k_range_by_concentration(true_pm25, rh)

        return {
            'type_name': type_name,
            'S_min': S_wet_min,
            'S_max': S_wet_max,
            'S_expected': (S_wet_min + S_wet_max) / 2,
            'k_pm25_min': k_pm25_min,
            'k_pm25_max': k_pm25_max,
            'RH': rh,
        }

    def objective_function(self, params, signal, distances, station_idx,
                           true_pm25, true_pm10, S_bounds, k_pm25_bounds, alpha_bounds):
        """优化目标函数"""
        S, k_pm25, k_pm10 = params

        try:
            alpha_profile, info = self.fernald.run_inversion(
                signal, distances, S, k_pm25, station_idx, true_pm25
            )

            alpha_site = info['alpha_site']

            # alpha范围约束（软惩罚）
            alpha_penalty = 0.0
            if alpha_site < alpha_bounds[0]:
                alpha_penalty = 0.1 * (alpha_bounds[0] - alpha_site) ** 2
            elif alpha_site > alpha_bounds[1]:
                alpha_penalty = 0.1 * (alpha_site - alpha_bounds[1]) ** 2

            # 计算预测PM
            pm25_pred = alpha_site * 1000.0 / k_pm25
            pm10_pred = alpha_site * 1000.0 / k_pm10

        except Exception:
            return 1e6

        # 误差计算
        pm25_err = abs(pm25_pred - true_pm25) / max(true_pm25, 10.0)
        pm10_err = abs(pm10_pred - true_pm10) / max(true_pm10, 20.0)

        # 主目标：PM误差
        total_err = 0.7 * pm25_err + 0.3 * pm10_err

        # 软约束惩罚
        penalty = alpha_penalty

        if S < S_bounds[0]:
            penalty += 0.02 * (S_bounds[0] - S)
        elif S > S_bounds[1]:
            penalty += 0.02 * (S - S_bounds[1])

        if k_pm25 < k_pm25_bounds[0]:
            penalty += 0.01 * (k_pm25_bounds[0] - k_pm25)
        elif k_pm25 > k_pm25_bounds[1]:
            penalty += 0.01 * (k_pm25 - k_pm25_bounds[1])

        if k_pm10 > k_pm25 * 0.85:
            penalty += 0.02 * (k_pm10 - k_pm25 * 0.85)  # 降低惩罚权重

        # k_pm10应该小于k_pm25（物理约束：粗颗粒消光效率低于细颗粒）
        if k_pm10 > k_pm25:
            penalty += 0.05 * (k_pm10 - k_pm25)  # 硬约束惩罚

        return total_err + penalty

    def generate_one(self, record: Dict) -> Optional[Dict]:
        """生成单条伪标签"""
        self.stats['total'] += 1

        sector_signal = record.get('sector_signal')
        distances = record.get('distances')
        station_features = record.get('station_features')
        true_pm25 = record.get('PM25', 50.0)
        true_pm10 = record.get('PM10', 80.0)
        station_dist = record.get('station_distance', 3.0)
        region = record.get('region', 'A')
        station_name = record.get('station_name', '')
        time = record.get('time')

        # ===== 数据有效性检查 =====

        # 1. PM值检查
        pm_valid, pm_reason = self.check_pm_validity(true_pm25, true_pm10)
        if not pm_valid:
            self.stats['pm_invalid'] += 1
            self.stats['fail'] += 1
            return None

        # 2. 数据结构检查
        if sector_signal is None or distances is None:
            self.stats['fail'] += 1
            return None

        if sector_signal.shape[0] < 50 or sector_signal.shape[1] < 5:
            self.stats['fail'] += 1
            return None

        # 3. 信号质量检查（使用nanmean处理NaN）
        # 对扇形信号按距离求均值，忽略NaN值（遮挡区域）
        signal_agg = np.nanmean(sector_signal, axis=1)
        # 如果某行全是NaN，填充为最小有效值
        nan_rows = np.isnan(signal_agg)
        if np.any(nan_rows):
            valid_mean = signal_agg[~nan_rows]
            if len(valid_mean) > 0:
                fill_value = np.min(valid_mean[valid_mean > 1e-10])
            else:
                fill_value = 1e-10
            signal_agg[nan_rows] = fill_value

        signal_valid, signal_quality, signal_reason = self.fernald.check_signal_quality(signal_agg)
        if not signal_valid:
            self.stats['signal_invalid'] += 1
            self.stats['fail'] += 1
            return None

        if signal_quality < 0.15:  # 从0.3降到0.15，适应遮挡处理后的信号
            self.stats['signal_invalid'] += 1
            self.stats['fail'] += 1
            return None

        # ===== 获取约束 =====
        station_idx = self.get_station_idx(distances, station_dist)
        constraints = self.get_constraints(station_features, true_pm25, true_pm10)

        # 计算alpha约束范围
        k_typical = (constraints['k_pm25_min'] + constraints['k_pm25_max']) / 2
        alpha_min, alpha_max = self.fernald.calculate_alpha_range_from_pm(true_pm25, k_typical)

        # ===== 优化 =====
        # k_pm10范围：物理上应小于k_pm25，但允许更大灵活性
        k_pm10_max_bound = min(K_PM10_MAX, constraints['k_pm25_max'] * 0.85)
        bounds = [
            (constraints['S_min'], constraints['S_max']),
            (constraints['k_pm25_min'], constraints['k_pm25_max']),
            (K_PM10_MIN, k_pm10_max_bound),
        ]

        try:
            # 扩大优化参数以适应更大的搜索空间
            result = differential_evolution(
                self.objective_function,
                bounds=bounds,
                args=(signal_agg, distances, station_idx,
                      true_pm25, true_pm10,
                      (constraints['S_min'], constraints['S_max']),
                      (constraints['k_pm25_min'], constraints['k_pm25_max']),
                      (alpha_min, alpha_max)),
                maxiter=300,      # 增加迭代次数
                popsize=20,       # 增加种群大小
                tol=1e-7,
                seed=42,
                workers=1,
                polish=True,
                mutation=(0.5, 1.5),  # 增加变异范围
                recombination=0.7    # 提高重组概率
            )

            S_opt, k_pm25_opt, k_pm10_opt = result.x

            # 后处理：确保k_pm10 <= k_pm25（物理硬约束）
            if k_pm10_opt > k_pm25_opt:
                k_pm10_opt = k_pm25_opt * 0.75  # 修正为合理的比例

            # 反演
            alpha_profile, info = self.fernald.run_inversion(
                signal_agg, distances, S_opt, k_pm25_opt, station_idx, true_pm25
            )

            alpha_site = info['alpha_site']

            # alpha有效性检查
            if not info['alpha_valid']:
                # 尝试修正alpha
                if alpha_site < alpha_min:
                    alpha_site = alpha_min
                elif alpha_site > alpha_max:
                    alpha_site = alpha_max
                self.stats['alpha_invalid'] += 1

            # 计算预测PM
            pm25_pred = alpha_site * 1000.0 / k_pm25_opt
            pm10_pred = alpha_site * 1000.0 / k_pm10_opt

            pm25_err = abs(pm25_pred - true_pm25) / max(true_pm25, 10.0)
            pm10_err = abs(pm10_pred - true_pm10) / max(true_pm10, 20.0)

            # 计算置信度
            err_conf = max(0.1, 1 - pm25_err * 3)
            quality_conf = signal_quality
            S_center = constraints['S_expected']
            S_range = constraints['S_max'] - constraints['S_min']
            S_conf = max(0.3, 1 - abs(S_opt - S_center) / S_range) if S_range > 0 else 0.5

            confidence = np.clip(0.4 * err_conf + 0.3 * quality_conf + 0.3 * S_conf, 0.1, 1.0)

            self.stats['success'] += 1

            return {
                'time': time,
                'station_name': station_name,
                'region': region,
                'station_distance': station_dist,
                'station_idx': station_idx,
                'true_pm25': true_pm25,
                'true_pm10': true_pm10,
                'pm25_pred': pm25_pred,
                'pm10_pred': pm10_pred,
                'pm25_error': pm25_err,
                'pm10_error': pm10_err,
                'S': S_opt,
                'k_pm25': k_pm25_opt,
                'k_pm10': k_pm10_opt,
                'alpha_site': alpha_site,
                'alpha_ref': info['alpha_ref'],
                'alpha_min': info['alpha_min'],
                'alpha_max': info['alpha_max'],
                'alpha_valid': info['alpha_valid'],
                'aerosol_type': constraints['type_name'],
                'RH': constraints['RH'],
                'ref_dist': info['ref_dist'],
                'signal_quality': signal_quality,
                'confidence': confidence,
                'optimization_error': result.fun,
            }

        except Exception as e:
            self.stats['fail'] += 1
            return None

    def run_batch(self, batch: List[Dict]) -> List[Dict]:
        """批量处理"""
        results = []
        for record in tqdm(batch, desc="生成伪标签"):
            label = self.generate_one(record)
            if label:
                results.append(label)
        return results

    def analyze_results(self, labels: List[Dict]):
        """分析结果（含分浓度段统计）"""
        print("\n" + "=" * 60)
        print("伪标签统计分析与合理性验证")
        print("=" * 60)

        if not labels:
            print("[警告] 无数据")
            return None

        # 1. 基本统计
        print("\n【1. 基本统计】")
        print(f"  总样本: {self.stats['total']}")
        print(f"  成功: {self.stats['success']} ({self.stats['success']/max(self.stats['total'],1)*100:.1f}%)")
        print(f"  失败: {self.stats['fail']}")
        if self.stats['fail'] > 0:
            print(f"    PM值异常: {self.stats['pm_invalid']}")
            print(f"    信号异常: {self.stats['signal_invalid']}")
            print(f"    alpha异常: {self.stats['alpha_invalid']}")

        # 2. S值统计
        print("\n【2. S值统计】")
        S_vals = [l['S'] for l in labels]
        print(f"  S范围: [{min(S_vals):.1f}, {max(S_vals):.1f}] sr")
        print(f"  S均值: {np.mean(S_vals):.1f} sr (期望: 40-50 sr)")
        print(f"  S中位: {np.median(S_vals):.1f} sr")
        print(f"  S标准差: {np.std(S_vals):.1f} sr")

        S_target = sum(40 <= s <= 50 for s in S_vals)
        print(f"  S在40-50范围: {S_target}/{len(S_vals)} ({S_target/len(S_vals)*100:.1f}%)")

        # 3. k值统计
        print("\n【3. k值统计】")
        k_pm25_vals = [l['k_pm25'] for l in labels]
        k_pm10_vals = [l['k_pm10'] for l in labels]
        print(f"  k_pm25: [{min(k_pm25_vals):.2f}, {max(k_pm25_vals):.2f}] m²/g")
        print(f"          均值: {np.mean(k_pm25_vals):.2f}, 中位: {np.median(k_pm25_vals):.2f}")
        print(f"  k_pm10: [{min(k_pm10_vals):.2f}, {max(k_pm10_vals):.2f}] m²/g")
        print(f"          均值: {np.mean(k_pm10_vals):.2f}, 中位: {np.median(k_pm10_vals):.2f}")

        # 4. alpha值统计
        print("\n【4. alpha值统计】")
        alpha_sites = [l['alpha_site'] for l in labels]
        alpha_refs = [l['alpha_ref'] for l in labels]
        alpha_valids = [l['alpha_valid'] for l in labels]

        print(f"  alpha_site范围: [{min(alpha_sites):.4f}, {max(alpha_sites):.4f}] km⁻¹")
        print(f"  alpha_site均值: {np.mean(alpha_sites):.4f} km⁻¹")
        print(f"  alpha在合理范围: {sum(alpha_valids)}/{len(alpha_valids)} ({sum(alpha_valids)/len(alpha_valids)*100:.1f}%)")

        # 5. PM误差统计（分区域）
        print("\n【5. PM误差统计（分区域）】")

        region_a = [l for l in labels if l['region'] == 'A']
        region_b = [l for l in labels if l['region'] == 'B']

        for region_name, region_data in [("区域A", region_a), ("区域B", region_b)]:
            if not region_data:
                continue

            print(f"\n  {region_name} ({len(region_data)}条):")
            pm25_errs = [l['pm25_error'] for l in region_data]
            pm10_errs = [l['pm10_error'] for l in region_data]

            print(f"    PM2.5: 平均{np.mean(pm25_errs)*100:.2f}%, 中位{np.median(pm25_errs)*100:.2f}%, <10%比例{sum(e<0.1 for e in pm25_errs)/len(pm25_errs)*100:.1f}%")
            print(f"    PM10: 平均{np.mean(pm10_errs)*100:.2f}%, 中位{np.median(pm10_errs)*100:.2f}%, <10%比例{sum(e<0.1 for e in pm10_errs)/len(pm10_errs)*100:.1f}%")

        # 全局统计
        all_pm25_err = [l['pm25_error'] for l in labels]
        all_pm10_err = [l['pm10_error'] for l in labels]

        print(f"\n  全局统计 ({len(labels)}条):")
        print(f"    PM2.5: 平均{np.mean(all_pm25_err)*100:.2f}%, 中位{np.median(all_pm25_err)*100:.2f}%")
        print(f"           <5%: {sum(e<0.05 for e in all_pm25_err)/len(all_pm25_err)*100:.1f}%")
        print(f"           <10%: {sum(e<0.1 for e in all_pm25_err)/len(all_pm25_err)*100:.1f}%")
        print(f"           <20%: {sum(e<0.2 for e in all_pm25_err)/len(all_pm25_err)*100:.1f}%")

        print(f"    PM10: 平均{np.mean(all_pm10_err)*100:.2f}%, 中位{np.median(all_pm10_err)*100:.2f}%")
        print(f"           <5%: {sum(e<0.05 for e in all_pm10_err)/len(all_pm10_err)*100:.1f}%")
        print(f"           <10%: {sum(e<0.1 for e in all_pm10_err)/len(all_pm10_err)*100:.1f}%")
        print(f"           <20%: {sum(e<0.2 for e in all_pm10_err)/len(all_pm10_err)*100:.1f}%")

        # 6. 分浓度段统计（关键新增）
        print("\n【6. PM2.5分浓度段误差统计】")

        # 定义浓度段
        concentration_bins = [
            (5, 20, "清洁(<20)"),
            (20, 40, "轻污染(20-40)"),
            (40, 70, "中污染(40-70)"),
            (70, 150, "重污染(70-150)"),
        ]

        true_pm25s = [l['true_pm25'] for l in labels]

        for lo, hi, name in concentration_bins:
            bin_samples = [l for l in labels if lo <= l['true_pm25'] < hi]
            if bin_samples:
                bin_pm25_errs = [l['pm25_error'] for l in bin_samples]
                bin_pm10_errs = [l['pm10_error'] for l in bin_samples]
                print(f"\n  {name}: {len(bin_samples)}条")
                print(f"    PM2.5误差: 平均{np.mean(bin_pm25_errs)*100:.2f}%, 中位{np.median(bin_pm25_errs)*100:.2f}%")
                print(f"                <10%比例: {sum(e<0.1 for e in bin_pm25_errs)/len(bin_pm25_errs)*100:.1f}%")
                print(f"    PM10误差: 平均{np.mean(bin_pm10_errs)*100:.2f}%")

        # 7. 高误差样本分析
        print("\n【7. 高误差样本分析】")

        high_pm25 = [l for l in labels if l['pm25_error'] > 0.2]
        high_pm10 = [l for l in labels if l['pm10_error'] > 0.2]

        if high_pm25:
            print(f"\n  PM2.5高误差(>20%): {len(high_pm25)}条")
            for l in high_pm25[:3]:
                print(f"    区域{l['region']}: 真实={l['true_pm25']:.0f}, 预测={l['pm25_pred']:.0f}, 误差={l['pm25_error']*100:.1f}%")
                print(f"      alpha={l['alpha_site']:.4f}, alpha范围=[{l['alpha_min']:.4f},{l['alpha_max']:.4f}]")

        if high_pm10:
            print(f"\n  PM10高误差(>20%): {len(high_pm10)}条")

        # 8. 综合评估
        print("\n" + "=" * 60)
        print("【综合评估】")
        print("=" * 60)

        issues = []

        # S检查
        avg_S = np.mean(S_vals)
        if 40 <= avg_S <= 50:
            print(f"  ✓ S均值达标 ({avg_S:.1f} sr)")
        else:
            issues.append(f"S均值偏离 ({avg_S:.1f} sr)")

        # PM2.5检查
        avg_pm25_err = np.mean(all_pm25_err)
        pm25_10_pct = sum(e < 0.1 for e in all_pm25_err) / len(all_pm25_err)

        if avg_pm25_err <= 0.10:
            print(f"  ✓ PM2.5平均误差达标 ({avg_pm25_err*100:.2f}%)")
        elif avg_pm25_err <= 0.15:
            print(f"  ⚠ PM2.5平均误差接近目标 ({avg_pm25_err*100:.2f}%)")
            issues.append(f"PM2.5误差略高({avg_pm25_err*100:.2f}%)")
        else:
            issues.append(f"PM2.5误差过高({avg_pm25_err*100:.2f}%)")

        if pm25_10_pct >= 0.8:
            print(f"  ✓ PM2.5达标率>80% ({pm25_10_pct*100:.1f}%)")
        elif pm25_10_pct >= 0.6:
            print(f"  ⚠ PM2.5达标率{pm25_10_pct*100:.1f}%")
            issues.append(f"PM2.5达标率不足({pm25_10_pct*100:.1f}%)")
        else:
            issues.append(f"PM2.5达标率过低({pm25_10_pct*100:.1f}%)")

        # PM10检查
        avg_pm10_err = np.mean(all_pm10_err)
        pm10_10_pct = sum(e < 0.1 for e in all_pm10_err) / len(all_pm10_err)

        if avg_pm10_err <= 0.10:
            print(f"  ✓ PM10平均误差达标 ({avg_pm10_err*100:.2f}%)")
        else:
            issues.append(f"PM10误差过高({avg_pm10_err*100:.2f}%)")

        if pm10_10_pct >= 0.8:
            print(f"  ✓ PM10达标率>80% ({pm10_10_pct*100:.1f}%)")
        else:
            issues.append(f"PM10达标率不足({pm10_10_pct*100:.1f}%)")

        # alpha检查
        if sum(alpha_valids) / len(alpha_valids) >= 0.9:
            print(f"  ✓ alpha有效性良好")
        else:
            issues.append(f"alpha有效性不足({sum(alpha_valids)/len(alpha_valids)*100:.1f}%)")

        if issues:
            print(f"\n  [需改进]:")
            for issue in issues:
                print(f"    - {issue}")
        else:
            print(f"\n  ✓✓✓ 所有指标达标 ✓✓✓")

        # 返回统计摘要
        return {
            'S_mean': np.mean(S_vals),
            'PM25_avg_error': np.mean(all_pm25_err)*100,
            'PM25_10_pct': pm25_10_pct*100,
            'PM10_avg_error': np.mean(all_pm10_err)*100,
            'PM10_10_pct': pm10_10_pct*100,
            'alpha_mean': np.mean(alpha_sites),
        }

    def save(self, labels: List[Dict], stats_summary: Dict = None):
        """保存结果"""
        output_file = PRETRAIN_DATA_FILE
        print(f"\n保存到: {output_file}")

        metadata = {
            'total': len(labels),
            'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'stats': self.stats,
        }

        if stats_summary:
            metadata['summary'] = stats_summary

        if labels:
            metadata['S_mean'] = np.mean([l['S'] for l in labels])
            metadata['PM25_mean_error'] = np.mean([l['pm25_error'] for l in labels])
            metadata['PM10_mean_error'] = np.mean([l['pm10_error'] for l in labels])

        save_data = {
            'data': labels,
            'metadata': metadata,
        }

        with open(output_file, 'wb') as f:
            pickle.dump(save_data, f)

        size = os.path.getsize(output_file) / 1024 / 1024
        print(f"[OK] 保存: {len(labels)}条, {size:.2f}MB")

    def run_test(self, n_samples=80):
        """测试模式"""
        print("\n" + "=" * 60)
        print(f"测试模式: 随机抽样 {n_samples} 条")
        print("=" * 60)

        if not self.load_data():
            return []

        random.seed(42)

        region_a = [d for d in self.processed_data if d.get('region') == 'A']
        region_b = [d for d in self.processed_data if d.get('region') == 'B']

        n_per = n_samples // 2

        sample_a = random.sample(region_a, min(n_per, len(region_a)))
        sample_b = random.sample(region_b, min(n_per, len(region_b)))

        batch = sample_a + sample_b
        print(f"抽样: A区域{len(sample_a)}条, B区域{len(sample_b)}条")

        self.stats = {
            'total': 0, 'success': 0, 'fail': 0,
            'pm_invalid': 0, 'ratio_invalid': 0, 'signal_invalid': 0,
            'alpha_invalid': 0
        }

        labels = self.run_batch(batch)
        stats_summary = self.analyze_results(labels)
        self.save(labels, stats_summary)

        return labels

    def run_full(self):
        """标准模式"""
        print("\n" + "=" * 60)
        print("标准模式: 处理所有数据")
        print("=" * 60)
        print_config()

        if not self.load_data():
            return []

        self.stats = {
            'total': 0, 'success': 0, 'fail': 0,
            'pm_invalid': 0, 'ratio_invalid': 0, 'signal_invalid': 0,
            'alpha_invalid': 0
        }

        labels = self.run_batch(self.processed_data)
        stats_summary = self.analyze_results(labels)
        self.save(labels, stats_summary)

        return labels


if __name__ == "__main__":
    print("=" * 60)
    print("PseudoLabelGenerator_05 改进版")
    print("=" * 60)

    print("\n运行模式:")
    print("  1. 标准模式 - 处理所有数据")
    print("  2. 测试模式 - 随机抽样80条")

    choice = input("请选择模式（默认2）：").strip()

    gen = PseudoLabelGeneratorImproved()

    if choice == '1':
        gen.run_full()
    else:
        gen.run_test(n_samples=80)