#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
伪标签生成模块 - 分批处理版

关键改进：
1. 过滤异常数据（PM=0等）
2. 基于真实PM约束alpha范围
3. 动态调整k值范围
4. 分浓度段误差统计
5. 分批处理：减少计算消耗和内存压力
6. 断点续传：重新运行时从未处理的数据继续
7. 分批保存：每批处理完自动保存结果
"""
import os
import glob
import pickle
import json
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from scipy.optimize import differential_evolution
from scipy.ndimage import gaussian_filter
from tqdm import tqdm
import random
import gc

from config import (
    OUTPUT_DIR, PROCESSED_DATA_FILE, PRETRAIN_DATA_FILE,
    S_MIN, S_MAX, K_PM25_MIN, K_PM25_MAX, K_PM10_MIN, K_PM10_MAX,
    YAW_ANGLE, RADAR_RESOLUTION,
    AEROSOL_S_RANGES,
    MOLECULAR_EXTINCTION_1550NM, MOLECULAR_LIDAR_RATIO,
    PM_MIN_PHYSICAL, PM_MAX_PHYSICAL, PM_GROWTH_FACTOR,
    print_config
)


def load_processed_data(file_path: str = PROCESSED_DATA_FILE) -> Dict:
    """加载处理数据"""
    output_dir = os.path.dirname(file_path)

    # 先检查是否有批次文件（优先从批次文件加载）
    batch_files = sorted(glob.glob(os.path.join(output_dir, 'processed_data_batch_*.pkl')))

    if batch_files:
        # 从批次文件加载数据
        all_data = []
        metadata = {}

        for batch_file in tqdm(batch_files, desc="加载批次数据"):
            try:
                with open(batch_file, 'rb') as f:
                    batch = pickle.load(f)
                    # 兼容两种格式
                    if isinstance(batch, dict):
                        all_data.extend(batch.get('data', []))
                    elif isinstance(batch, list):
                        all_data.extend(batch)
            except Exception as e:
                print(f"  [警告] 加载批次文件失败: {batch_file}, {e}")

        # 尝试加载元数据
        if os.path.exists(file_path):
            try:
                with open(file_path, 'rb') as f:
                    meta_only = pickle.load(f)
                    metadata = meta_only.get('metadata', {})
            except:
                pass

        print(f"[OK] 加载处理数据: {len(all_data)} 条 (从 {len(batch_files)} 个批次文件)")
        return {'data': all_data, 'normalization': metadata.get('normalization', {}), 'metadata': metadata}

    # 没有批次文件，尝试从单文件加载
    if not os.path.exists(file_path):
        print(f"[错误] 文件不存在: {file_path}")
        return {'data': [], 'normalization': {}, 'metadata': {}}

    try:
        with open(file_path, 'rb') as f:
            data = pickle.load(f)

        # 检查是否有数据字段
        if isinstance(data, dict):
            if data.get('data'):
                # 标准格式：{'data': [...], 'metadata': {...}}
                print(f"[OK] 加载处理数据: {len(data['data'])} 条")
                return data
            elif data.get('metadata'):
                # 只有元数据，没有数据
                print(f"[警告] 文件只包含元数据，没有数据字段")
                print(f"       可能需要重新运行 FeatureFusion_04.py 生成数据")
                return {'data': [], 'normalization': data.get('metadata', {}).get('normalization', {}), 'metadata': data.get('metadata', {})}
            else:
                print(f"[警告] 文件格式无法识别")
                return {'data': [], 'normalization': {}, 'metadata': {}}
        elif isinstance(data, list):
            # 旧格式：直接是列表
            print(f"[OK] 加载处理数据: {len(data)} 条 (列表格式)")
            return {'data': data, 'normalization': {}, 'metadata': {}}
        else:
            print(f"[警告] 文件格式无法识别: {type(data)}")
            return {'data': [], 'normalization': {}, 'metadata': {}}

    except Exception as e:
        print(f"[错误] 加载失败: {e}")
        return {'data': [], 'normalization': {}, 'metadata': {}}


class FernaldInversionImproved:
    """Fernald反演引擎 - 改进版"""

    def __init__(self):
        self.alpha_mol_km = MOLECULAR_EXTINCTION_1550NM  # 分子消光系数 (km⁻¹)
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

    def compute_beta_max(self, S: float, k_pm25: float,
                         beta_ref: float = None) -> float:
        """
        计算 β 上限，取以下两者的较小值：

        1) 全局浓度兜底：α_max = PM_MAX_PHYSICAL · k_pm25 / 1000，
           由 α = S·(β − β_mol) + α_mol 反推 β_cap = α_max / S + β_mol；
        2) 锚点相对约束：β_cap = PM_GROWTH_FACTOR · beta_ref（相对站点实测 PM 的放大倍数）。

        beta_ref 为 None 时退化为仅用 (1)（兼容旧调用）。
        """
        beta_cap = PM_MAX_PHYSICAL * k_pm25 / (1000.0 * S) + self.beta_mol
        if beta_ref is not None:
            beta_cap = min(beta_cap, PM_GROWTH_FACTOR * beta_ref)
        return beta_cap

    def calculate_boundary_from_pm(self, true_pm25: float, S: float, k_pm25: float) -> Tuple[float, float]:
        """基于真实PM计算边界值

        α 上下限由浓度物理范围反推（随 k 自适应），取代写死的 clip(0.01, 0.35)：
        原下限 0.01 在低 k 区域会强制抬高浓度（k=0.36 时隐含 PM≥27.8 μg/m³）。
        """
        # 从PM估算alpha
        alpha_aer = true_pm25 * k_pm25 / 1000.0
        alpha_aer = np.clip(alpha_aer,
                            PM_MIN_PHYSICAL * k_pm25 / 1000.0,
                            PM_MAX_PHYSICAL * k_pm25 / 1000.0)

        # 添加分子贡献
        alpha_total = alpha_aer + self.alpha_mol_km

        # 计算beta
        beta_aer = alpha_aer / S
        beta_total = beta_aer + self.beta_mol

        return alpha_total, beta_total

    def fernald_backward(self, X_r: np.ndarray, distances: np.ndarray,
                         S: float, ref_idx: int, alpha_ref: float, beta_ref: float,
                         beta_max: float = None) -> np.ndarray:
        """Fernald后向积分

        Args:
            beta_max: β 上限（由 compute_beta_max 反推）；None 时回退为旧行为。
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

        # Fernald积分（β 上限由浓度物理上限反推，替代相对上限 beta_ref*2）
        beta_max = self.compute_beta_max(S, k_pm25, beta_ref=beta_ref)
        alpha_profile = self.fernald_backward(signal, distances, S, ref_idx, alpha_ref, beta_ref,
                                              beta_max=beta_max)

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
    """伪标签生成器 - 分批处理版"""

    def __init__(self, batch_size: int = 200):
        """
        Args:
            batch_size: 每批处理的样本数量（建议200-500，计算量大）
        """
        self.fernald = FernaldInversionImproved()
        self.processed_data = []
        self.pseudo_labels = []
        self.batch_size = batch_size

        # 分批处理相关
        self.output_dir = OUTPUT_DIR
        self.progress_file = os.path.join(self.output_dir, 'pseudo_label_progress.json')
        self.temp_output_prefix = 'pseudo_label_batch_'

        self.stats = {
            'total': 0, 'success': 0, 'fail': 0,
            'pm_invalid': 0, 'ratio_invalid': 0, 'signal_invalid': 0,
            'alpha_invalid': 0
        }

    def _load_progress(self) -> Dict:
        """加载处理进度"""
        if os.path.exists(self.progress_file):
            try:
                with open(self.progress_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                return {'processed_indices': [], 'total_records': 0, 'stats': {}}
        return {'processed_indices': [], 'total_records': 0, 'stats': {}}

    def _save_progress(self, processed_indices: List[int], total_records: int):
        """保存处理进度"""
        progress = {
            'processed_indices': processed_indices,
            'total_records': total_records,
            'stats': self.stats,
            'last_update': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        with open(self.progress_file, 'w', encoding='utf-8') as f:
            json.dump(progress, f, indent=2, ensure_ascii=False)

    def _save_batch_data(self, batch_labels: List[Dict], batch_idx: int):
        """保存一批伪标签结果"""
        if not batch_labels:
            return

        batch_file = os.path.join(self.output_dir, f'{self.temp_output_prefix}{batch_idx}.pkl')
        with open(batch_file, 'wb') as f:
            pickle.dump(batch_labels, f)

        size_mb = os.path.getsize(batch_file) / 1024 / 1024
        print(f"  批次 {batch_idx} 已保存: {len(batch_labels)} 条伪标签 -> {batch_file} ({size_mb:.2f}MB)")

    def _merge_all_batches(self) -> List[Dict]:
        """合并所有批次数据"""
        all_labels = []
        batch_files = sorted(glob.glob(os.path.join(self.output_dir, f'{self.temp_output_prefix}*.pkl')))

        for batch_file in tqdm(batch_files, desc="合并批次数据"):
            try:
                with open(batch_file, 'rb') as f:
                    batch_labels = pickle.load(f)
                    all_labels.extend(batch_labels)
            except Exception as e:
                print(f"  [警告] 加载批次文件失败: {batch_file}, {e}")

        print(f"\n合并完成: 共 {len(all_labels)} 条伪标签")
        return all_labels

    def _cleanup_temp_files(self):
        """清理临时批次文件和进度文件"""
        # 删除批次文件
        batch_files = glob.glob(os.path.join(self.output_dir, f'{self.temp_output_prefix}*.pkl'))
        for batch_file in batch_files:
            try:
                os.remove(batch_file)
            except:
                pass
        if batch_files:
            print(f"  已清理 {len(batch_files)} 个临时批次文件")

        # 删除进度文件
        if os.path.exists(self.progress_file):
            try:
                os.remove(self.progress_file)
                print(f"  已清理进度文件")
            except:
                pass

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
        检查PM值有效性（适度宽松模式）

        Returns:
            (是否有效, 原因)
        """
        # 检查是否有有效数据（非0、非None、非NaN）
        if true_pm25 is None or np.isnan(true_pm25) or true_pm25 <= 0:
            return False, "PM2.5无有效数据"
        if true_pm10 is None or np.isnan(true_pm10) or true_pm10 <= 0:
            return False, "PM10无有效数据"

        # 过滤极端高值（可能是数据错误）
        if true_pm25 > 300:
            return False, "PM2.5极端高值"
        if true_pm10 > 500:
            return False, "PM10极端高值"

        # 过滤比值异常
        if true_pm25 / true_pm10 > 1.0:
            return False, "PM2.5/PM10比值异常(>1)"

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
        # 【放宽】拉平校正后 α_site 上移约 1.8 倍，k 需求同步上移，故扩大区间。
        # 注意本函数是 k_pm25 的真正瓶颈（k_max = k_center + k_range + boost）。
        if true_pm25 < 20:  # 清洁
            k_center = 4.0
            k_range = 2.5  # → [1.5, 6.5]
        elif true_pm25 < 40:  # 轻污染（问题集中段，需最大灵活性）
            k_center = 4.25
            k_range = 2.75  # → [1.5, 7.0]
        elif true_pm25 < 70:  # 中污染
            k_center = 3.75
            k_range = 2.25  # → [1.5, 6.0]
        elif true_pm25 < 100:  # 重污染
            k_center = 3.25
            k_range = 1.75  # → [1.5, 5.0]
        else:  # 极重污染
            k_center = 2.75
            k_range = 1.25  # → [1.5, 4.0]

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

        # RH索引：A型/B型(18维)在索引8，C型(16维)在索引6
        if len(station_features) == 16:  # C型
            rh = station_features[6] if len(station_features) > 6 else 60.0
        else:  # A型/B型 (18维)
            rh = station_features[8] if len(station_features) > 8 else 60.0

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


        # 【放宽】原上限 70 在拉平校正后被顶死（实测 S 范围 [48.7, 70.0]）。
        # S 是优化器少数能压低 α_site 的杠杆之一，放宽到 90 解除这个瓶颈；
        # 90 落在 CLAUDE.md 的「黑碳主导 70~100」区间内，物理上可接受。
        S_wet_min = max(40, S_wet_min)  # 仅保底下限40
        S_wet_max = min(90, S_wet_max)  # 原 70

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
                           true_pm25, true_pm10, S_bounds, k_pm25_bounds, alpha_bounds,
                           k_pm10_bounds):
        """
        优化目标函数。优化变量只有 (S, k_pm25)。

        k_pm10 不参与搜索：α_site 来自 run_inversion(signal, ..., S, k_pm25, ...)，
        **完全不依赖 k_pm10**；而 pm10_pred = α_site×1000/k_pm10。
        因此让 PM10 匹配的解析解就是

            k_pm10* = α_site × 1000 / true_pm10

        在 bounds 内该解同时把 pm10_err 与 ratio_err 压到最小，无需搜索。
        这样做的好处：优化维度 3→2（收敛更快更稳），并消除「k_pm10 触界
        导致残差」这一独立误差来源。
        """
        S, k_pm25 = params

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

            # k_pm10 解析求解（与 generate_one 保持同一口径）
            k_pm10 = float(np.clip(alpha_site * 1000.0 / max(true_pm10, 1e-6),
                                   k_pm10_bounds[0], k_pm10_bounds[1]))

            # 计算预测PM
            pm25_pred = alpha_site * 1000.0 / k_pm25
            pm10_pred = alpha_site * 1000.0 / k_pm10

        except Exception:
            return 1e6

        # 误差计算（低浓度样本采用更宽松的分母下限）
        if true_pm25 < 15:
            pm25_err = abs(pm25_pred - true_pm25) / max(true_pm25, 15.0)  # 低浓度提高分母下限
        else:
            pm25_err = abs(pm25_pred - true_pm25) / max(true_pm25, 10.0)

        if true_pm10 < 30:
            pm10_err = abs(pm10_pred - true_pm10) / max(true_pm10, 30.0)  # 低浓度提高分母下限
        else:
            pm10_err = abs(pm10_pred - true_pm10) / max(true_pm10, 20.0)

        # PM比例约束：确保PM2.5/PM10比例合理
        ratio_pred = pm25_pred / max(pm10_pred, 1.0)
        ratio_true = true_pm25 / max(true_pm10, 1.0)
        ratio_err = abs(ratio_pred - ratio_true) / max(ratio_true, 0.1)

        # 主目标：PM误差 + 比例约束（调整权重：增加PM10权重，降低比例约束）
        total_err = 0.55 * pm25_err + 0.35 * pm10_err + 0.1 * ratio_err

        # 软约束惩罚
        penalty = alpha_penalty

        # alpha偏差惩罚：约束反演结果接近物理理论值（强化惩罚）
        alpha_expected = true_pm25 * k_pm25 / 1000.0  # 理论alpha
        if alpha_site > 1e-6 and alpha_expected > 1e-6:
            alpha_deviation = abs(alpha_site - alpha_expected) / alpha_expected
            if alpha_deviation > 0.15:  # 降低阈值到15%
                penalty += 0.5 * alpha_deviation  # 增加权重到0.5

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

        # 从station_features提取PM值（索引0: PM25, 索引1: PM10）
        if station_features is not None and len(station_features) >= 2:
            true_pm25 = float(station_features[0]) if not np.isnan(station_features[0]) else 50.0
            true_pm10 = float(station_features[1]) if not np.isnan(station_features[1]) else 80.0
        else:
            true_pm25 = record.get('PM25', 50.0)
            true_pm10 = record.get('PM10', 80.0)

        station_dist = record.get('station_distance', 3.0)
        region = record.get('region_code', record.get('region', 'A'))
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
        # 优化变量只有 (S, k_pm25)；k_pm10 由 α_site 解析求得，不参与搜索。
        # k_pm10范围：与k_pm25关联，保持物理协调
        k_pm10_min_bound = max(K_PM10_MIN, constraints['k_pm25_min'] * 0.25)  # 放宽下限
        k_pm10_max_bound = min(K_PM10_MAX, constraints['k_pm25_max'] * 0.85)
        bounds = [
            (constraints['S_min'], constraints['S_max']),
            (constraints['k_pm25_min'], constraints['k_pm25_max']),
        ]

        try:
            result = differential_evolution(
                self.objective_function,
                bounds=bounds,
                args=(signal_agg, distances, station_idx,
                      true_pm25, true_pm10,
                      (constraints['S_min'], constraints['S_max']),
                      (constraints['k_pm25_min'], constraints['k_pm25_max']),
                      (alpha_min, alpha_max),
                      (k_pm10_min_bound, k_pm10_max_bound)),
                maxiter=300,      # 增加迭代次数
                popsize=20,       # 增加种群大小
                tol=1e-7,
                seed=42,
                workers=1,
                polish=True,
                mutation=(0.5, 1.5),  # 增加变异范围
                recombination=0.7    # 提高重组概率
            )

            S_opt, k_pm25_opt = result.x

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

            # ===== k_pm25 固定点精修 =====
            # α_site 依赖 k_pm25（经 alpha_ref = PM·k_pm25/1000 + α_mol 与 beta_ref），
            # 所以无法一步解出使「预测PM = 真实PM」的 k。但这个耦合可以迭代解除：
            # 近似解 预测PM ≈ X_ratio/(1/PM + 2·dr·k/1000)，其关于迭代的弹性为
            #     1/(1 + 2·dr·PM·k/1000) < 1
            # 故固定点迭代 k ← α_site(k)×1000/PM2.5 收敛，收敛后 α_site×1000/k = PM2.5。
            # 这与改动 1（k_pm10 解析）同源：都是在补「优化器搜不到最优」的缺口。
            k_pm25_before = k_pm25_opt
            err_before = abs(alpha_site * 1000.0 / k_pm25_opt - true_pm25) / max(true_pm25, 1e-6)

            n_iter = 0
            for _ in range(5):
                k_new = float(np.clip(alpha_site * 1000.0 / max(true_pm25, 1e-6),
                                      constraints['k_pm25_min'], constraints['k_pm25_max']))
                if abs(k_new - k_pm25_opt) <= 1e-3 * max(abs(k_pm25_opt), 1e-6):
                    k_pm25_opt = k_new          # 已收敛（含撞 bounds 后稳定）
                    break
                k_pm25_opt = k_new
                _, info_fix = self.fernald.run_inversion(
                    signal_agg, distances, S_opt, k_pm25_opt, station_idx, true_pm25
                )
                alpha_site = info_fix['alpha_site']
                if alpha_site < alpha_min:
                    alpha_site = alpha_min
                elif alpha_site > alpha_max:
                    alpha_site = alpha_max
                n_iter += 1

            # 用最终 k 重算一次。info 里的 alpha_ref / alpha_min / alpha_max /
            # alpha_valid 都随 k_pm25 变化，而循环里的 info_fix 只对当时那一轮有效，
            # 直接沿用会让返回的诊断字段与最终的 alpha_site 对不上。
            def _reinvert(kk):
                _, inf = self.fernald.run_inversion(
                    signal_agg, distances, S_opt, kk, station_idx, true_pm25)
                a = inf['alpha_site']
                if a < alpha_min:
                    a = alpha_min
                elif a > alpha_max:
                    a = alpha_max
                return a, inf

            alpha_site, info = _reinvert(k_pm25_opt)

            # 保险：若精修后 PM2.5 误差反而变大（近似模型失效/迭代发散），回退到优化解
            err_after = abs(alpha_site * 1000.0 / k_pm25_opt - true_pm25) / max(true_pm25, 1e-6)
            if (not np.isfinite(err_after)) or err_after > err_before:
                k_pm25_opt = k_pm25_before
                alpha_site, info = _reinvert(k_pm25_opt)
                n_iter = -1                     # -1 = 已回退

            # k_pm10 解析求解（必须在 alpha_site 定稿之后）
            k_pm10_opt = float(np.clip(alpha_site * 1000.0 / max(true_pm10, 1e-6),
                                       k_pm10_min_bound, k_pm10_max_bound))
            # 后处理：确保k_pm10 <= k_pm25（物理硬约束）
            if k_pm10_opt > k_pm25_opt:
                k_pm10_opt = k_pm25_opt * 0.75  # 修正为合理的比例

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
                'k_pm25_iters': n_iter,      # k_pm25 固定点精修迭代次数（-1 = 已回退）
                'k_pm10': k_pm10_opt,
                # 本样本【实际生效】的搜索边界。config 里的 S_MAX / K_PM25_MAX 只是
                # 全局兜底值，真正的约束来自 get_constraints 的气溶胶类型 + 湿态修正，
                # 以及 get_k_range_by_concentration 的浓度分段 —— 例如清洁段 RH>70 时
                # k_pm25 上限只有 8.2，远低于 config 的 9.0。
                # 下游判断「是否被边界卡住」必须用这几个值，否则会严重低估触界率。
                'S_lo': constraints['S_min'], 'S_hi': constraints['S_max'],
                'k25_lo': constraints['k_pm25_min'], 'k25_hi': constraints['k_pm25_max'],
                'k10_lo': k_pm10_min_bound, 'k10_hi': k_pm10_max_bound,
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

        # 5. 分区域S值、k值、alpha统计
        print("\n【5. 分区域参数统计】")

        regions = ['A', 'B', 'C', 'D', 'E']
        region_names = {
            'A': '区域A (14华友钴新材料)',
            'B': '区域B (12建橙新材)',
            'C': '区域C (03康鹏化学)',
            'D': '区域D (20城市森林公园)',
            'E': '区域E (16智造新城管委会)'
        }

        for region_code in regions:
            region_labels = [l for l in labels if l.get('region_code', l.get('region')) == region_code]
            if not region_labels:
                continue

            print(f"\n  {region_names.get(region_code, region_code)} ({len(region_labels)}条):")

            # S值统计
            s_vals = [l['S'] for l in region_labels]
            print(f"    S值: 范围[{min(s_vals):.1f}, {max(s_vals):.1f}], 均值{np.mean(s_vals):.1f}, 中位{np.median(s_vals):.1f} sr")

            # k值统计
            k25_vals = [l['k_pm25'] for l in region_labels]
            k10_vals = [l['k_pm10'] for l in region_labels]
            print(f"    k_pm25: 范围[{min(k25_vals):.2f}, {max(k25_vals):.2f}], 均值{np.mean(k25_vals):.2f}, 中位{np.median(k25_vals):.2f} m²/g")
            print(f"    k_pm10: 范围[{min(k10_vals):.2f}, {max(k10_vals):.2f}], 均值{np.mean(k10_vals):.2f}, 中位{np.median(k10_vals):.2f} m²/g")

            # alpha统计
            alpha_vals = [l['alpha_site'] for l in region_labels]
            alpha_valid_count = sum(l['alpha_valid'] for l in region_labels)
            print(f"    alpha: 范围[{min(alpha_vals):.4f}, {max(alpha_vals):.4f}], 均值{np.mean(alpha_vals):.4f} km⁻¹, 有效{alpha_valid_count}/{len(region_labels)}")

        # 6. PM误差统计（分区域）
        print("\n【6. PM误差统计（分区域）】")

        for region_code in regions:
            region_data = [l for l in labels if l.get('region_code', l.get('region')) == region_code]
            if not region_data:
                continue

            print(f"\n  {region_names.get(region_code, region_code)} ({len(region_data)}条):")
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

        # 7. 分浓度段统计
        print("\n【7. PM2.5分浓度段误差统计】")

        # 定义浓度段（与抽样时一致）
        concentration_bins = [
            (0, 15, "低浓度(<15)"),
            (15, 25, "中低浓度(15-25)"),
            (25, 40, "中浓度(25-40)"),
            (40, 500, "高浓度(>40)")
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

        # 8. 高误差样本分析
        print("\n【8. 高误差样本分析】")

        high_pm25 = [l for l in labels if l['pm25_error'] > 0.2]
        high_pm10 = [l for l in labels if l['pm10_error'] > 0.2]

        if high_pm25:
            print(f"\n  PM2.5高误差(>20%): {len(high_pm25)}条")
            for l in high_pm25[:3]:
                region = l.get('region_code', l.get('region', '未知'))
                print(f"    区域{region}: 真实={l['true_pm25']:.0f}, 预测={l['pm25_pred']:.0f}, 误差={l['pm25_error']*100:.1f}%")
                print(f"      alpha={l['alpha_site']:.4f}, alpha范围=[{l['alpha_min']:.4f},{l['alpha_max']:.4f}]")

        if high_pm10:
            print(f"\n  PM10高误差(>20%): {len(high_pm10)}条")

        # 9. 综合评估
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
        """测试模式 - 按区域和PM2.5浓度范围分层抽样"""
        print("\n" + "=" * 60)
        print(f"测试模式: 按区域+浓度分层抽样 {n_samples} 条")
        print("=" * 60)

        if not self.load_data():
            return []

        random.seed(42)

        # 检查数据结构
        if self.processed_data:
            sample_record = self.processed_data[0]
            print(f"数据样例字段: {list(sample_record.keys())[:10]}")
            print(f"region_code字段值: {sample_record.get('region_code', '不存在')}")

        # 五区域划分
        regions = ['A', 'B', 'C', 'D', 'E']

        # PM2.5浓度范围划分（根据实际数据分布调整）
        concentration_bins = [
            (0, 15, '低浓度(<15)'),
            (15, 25, '中低浓度(15-25)'),
            (25, 40, '中浓度(25-40)'),
            (40, 500, '高浓度(>40)')
        ]

        # 按区域和浓度范围双重分层
        region_data = {}
        for r in regions:
            region_data[r] = {}
            for lo, hi, name in concentration_bins:
                region_data[r][name] = [
                    d for d in self.processed_data
                    if d.get('region_code') == r
                    and 'station_features' in d
                    and len(d['station_features']) > 0
                    and lo <= d['station_features'][0] < hi
                ]

        # 统计各分层数据量
        print("\n各区域+浓度数据量:")
        print(f"{'区域':<6}", end='')
        for _, _, name in concentration_bins:
            print(f"{name:<15}", end='')
        print("合计")
        print("-" * 70)

        total_by_conc = {name: 0 for _, _, name in concentration_bins}
        for r in regions:
            print(f"区域{r:<4}", end='')
            total_r = 0
            for _, _, name in concentration_bins:
                count = len(region_data[r][name])
                total_r += count
                total_by_conc[name] += count
                print(f"{count:<15}", end='')
            print(f"{total_r}")
        print("-" * 70)
        print(f"{'合计':<6}", end='')
        for _, _, name in concentration_bins:
            print(f"{total_by_conc[name]:<15}", end='')
        print(f"{sum(total_by_conc.values())}")

        # 分层抽样：每个区域抽取 n_per_region 条，区域内按浓度比例分配
        n_per_region = n_samples // 5
        batch = []

        for r in regions:
            # 计算该区域各浓度段的数据量
            conc_counts = {name: len(region_data[r][name]) for _, _, name in concentration_bins}
            total_r = sum(conc_counts.values())

            if total_r == 0:
                continue

            # 按比例分配样本数
            samples_this_region = []
            remaining = n_per_region

            for i, (_, _, name) in enumerate(concentration_bins):
                if conc_counts[name] == 0:
                    continue

                # 最后一个浓度段分配剩余所有样本
                if i == len(concentration_bins) - 1:
                    n_this = remaining
                else:
                    # 按比例计算，但至少分配1条
                    n_this = max(1, int(n_per_region * conc_counts[name] / total_r))
                    n_this = min(n_this, remaining, conc_counts[name])

                if n_this > 0 and region_data[r][name]:
                    sample = random.sample(region_data[r][name], min(n_this, len(region_data[r][name])))
                    samples_this_region.extend(sample)
                    remaining -= len(sample)

            batch.extend(samples_this_region)

        # 如果样本不足，从剩余数据补充
        if len(batch) < n_samples:
            used_keys = {id(d) for d in batch}
            remaining_data = [d for d in self.processed_data if id(d) not in used_keys]
            if remaining_data:
                extra = random.sample(remaining_data, min(n_samples - len(batch), len(remaining_data)))
                batch.extend(extra)

        print(f"\n抽样结果: 共{len(batch)}条")

        # 统计抽样结果
        print("\n抽样分布:")
        print(f"{'区域':<6}", end='')
        for _, _, name in concentration_bins:
            print(f"{name:<15}", end='')
        print("合计")
        print("-" * 70)

        for r in regions:
            print(f"区域{r:<4}", end='')
            total_r = 0
            for lo, hi, name in concentration_bins:
                count = sum(1 for d in batch
                           if d.get('region_code') == r
                           and 'station_features' in d
                           and len(d['station_features']) > 0
                           and lo <= d['station_features'][0] < hi)
                total_r += count
                print(f"{count:<15}", end='')
            print(f"{total_r}")

        if not batch:
            print("[错误] 无法获取测试样本")
            return []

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
        """标准模式 - 分批处理"""
        print("\n" + "=" * 60)
        print("标准模式: 分批处理所有数据")
        print(f"每批处理: {self.batch_size} 条")
        print("=" * 60)
        print_config()

        if not self.load_data():
            return []

        total_data = len(self.processed_data)
        print(f"\n总数据量: {total_data} 条")

        # 加载进度
        progress = self._load_progress()
        processed_indices = set(progress.get('processed_indices', []))
        saved_stats = progress.get('stats', {})

        # 恢复统计信息
        if saved_stats:
            self.stats = saved_stats
            print(f"恢复统计: 成功={self.stats['success']}, 失败={self.stats['fail']}")

        # 计算待处理数据
        pending_indices = [i for i in range(total_data) if i not in processed_indices]
        print(f"已处理: {len(processed_indices)} 条")
        print(f"待处理: {len(pending_indices)} 条")

        if not pending_indices:
            print("\n所有数据已处理完成，正在合并结果...")
            self.pseudo_labels = self._merge_all_batches()
            stats_summary = self.analyze_results(self.pseudo_labels)
            self.save(self.pseudo_labels, stats_summary)
            self._cleanup_temp_files()
            return self.pseudo_labels

        # 分批处理
        batch_idx = len(processed_indices) // self.batch_size + 1
        batch_labels = []
        batch_indices_processed = []
        total_labels = progress.get('total_records', 0)

        # 按批次处理
        for i in tqdm(range(0, len(pending_indices), self.batch_size), desc="处理批次"):
            batch_pending = pending_indices[i:i + self.batch_size]

            # 获取当前批次数据
            batch_data = [self.processed_data[idx] for idx in batch_pending]

            # 处理当前批次
            current_labels = self.run_batch(batch_data)
            batch_labels.extend(current_labels)
            batch_indices_processed.extend(batch_pending)

            # 每处理完一批保存一次
            if len(batch_labels) >= self.batch_size or i + self.batch_size >= len(pending_indices):
                self._save_batch_data(batch_labels, batch_idx)
                total_labels += len(batch_labels)

                # 更新进度
                all_processed = list(processed_indices) + batch_indices_processed
                self._save_progress(all_processed, total_labels)

                print(f"\n  批次 {batch_idx} 完成: 处理 {len(batch_pending)} 条, 生成 {len(batch_labels)} 条伪标签")
                print(f"  统计: 成功={self.stats['success']}, 失败={self.stats['fail']}, "
                      f"PM无效={self.stats['pm_invalid']}, 信号无效={self.stats['signal_invalid']}")

                # 重置批次
                batch_labels = []
                batch_idx += 1

                # 强制垃圾回收
                gc.collect()

        # 合并所有批次
        print("\n正在合并所有批次数据...")
        self.pseudo_labels = self._merge_all_batches()

        # 分析结果
        stats_summary = self.analyze_results(self.pseudo_labels)

        # 保存最终结果
        self.save(self.pseudo_labels, stats_summary)

        # 清理临时文件
        self._cleanup_temp_files()

        return self.pseudo_labels


if __name__ == "__main__":
    print("=" * 60)
    print("PseudoLabelGenerator_05 分批处理版")
    print("=" * 60)

    print("\n运行模式:")
    print("  1. 标准模式 - 分批处理所有数据（支持断点续传）")
    print("  2. 测试模式 - 随机抽样80条")

    choice = input("请选择模式（默认2）：").strip()

    if choice == '1':
        # 可选择批次大小
        batch_input = input("请输入批次大小（默认200，按Enter使用默认值）：").strip()
        batch_size = int(batch_input) if batch_input.isdigit() else 200
        gen = PseudoLabelGeneratorImproved(batch_size=batch_size)
        gen.run_full()
    else:
        gen = PseudoLabelGeneratorImproved()
        gen.run_test(n_samples=80)