#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
预监督训练模块 - 物理引导损失函数

损失函数设计（按监督预训练损失函数.md）：
  - PhysicsGuidedLoss：参数匹配 + S×k比例约束  
  - w_S=2.0, w_k25=1.0, w_k10=1.0, w_ratio=0.5

评估方法（方案3）：
  - 实时Fernald反演计算alpha_site
  - 与PseudoLabelGenerator_05.py保持一致

数据来源：
- 伪标签数据：pretrain_data.pkl (PseudoLabelGenerator_05.py输出)
- 信号/特征数据：processed_data.pkl (FeatureFusion_04.py输出)
"""
import os
import glob
import json
import pickle
import gc
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, IterableDataset
from typing import Dict, List, Tuple, Optional, Iterator, Generator
from tqdm import tqdm
from datetime import datetime
from scipy.ndimage import gaussian_filter

# 导入全局配置
from config import (
    OUTPUT_DIR, PRETRAIN_DATA_FILE, PROCESSED_DATA_FILE, PRETRAINED_MODEL_FILE,
    PRETRAIN_EPOCHS, PRETRAIN_BATCH_SIZE, PRETRAIN_LR,
    S_MIN, S_MAX, K_PM25_MIN, K_PM25_MAX, K_PM10_MIN, K_PM10_MAX,
    STATION_FEATURE_DIM, MOLECULAR_LIDAR_RATIO, MOLECULAR_EXTINCTION_1550NM,
    PM_MIN_PHYSICAL, PM_MAX_PHYSICAL, PM_GROWTH_FACTOR,
    device, print_config
)


def load_processed_data(file_path: str = PROCESSED_DATA_FILE) -> Dict:
    """加载处理数据（优先从批次文件加载）"""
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
                print(f"[OK] 加载处理数据: {len(data['data'])} 条")
                return data
            elif data.get('metadata'):
                print(f"[警告] 文件只包含元数据，没有数据字段")
                return {'data': [], 'normalization': data.get('metadata', {}).get('normalization', {}), 'metadata': data.get('metadata', {})}
            else:
                print(f"[警告] 文件格式无法识别")
                return {'data': [], 'normalization': {}, 'metadata': {}}
        elif isinstance(data, list):
            print(f"[OK] 加载处理数据: {len(data)} 条 (列表格式)")
            return {'data': data, 'normalization': {}, 'metadata': {}}
        else:
            print(f"[警告] 文件格式无法识别: {type(data)}")
            return {'data': [], 'normalization': {}, 'metadata': {}}

    except Exception as e:
        print(f"[错误] 加载失败: {e}")
        return {'data': [], 'normalization': {}, 'metadata': {}}


# ==================== Fernald反演引擎（与PseudoLabelGenerator_05.py保持一致）====================

class FernaldInversionEngine:
    """Fernald反演引擎 - 与PseudoLabelGenerator_05.py保持一致"""

    def __init__(self):
        self.alpha_mol_km = MOLECULAR_EXTINCTION_1550NM  # 分子消光系数 (km⁻¹)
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

        α 上下限由浓度物理范围反推（随 k 自适应），取代写死的 clip(0.01, 0.35)。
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
        ref_idx = self.find_reference_point(signal, distances, station_idx)
        alpha_ref, beta_ref = self.calculate_boundary_from_pm(true_pm25, S, k_pm25)
        beta_max = self.compute_beta_max(S, k_pm25, beta_ref=beta_ref)
        alpha_profile = self.fernald_backward(signal, distances, S, ref_idx, alpha_ref, beta_ref,
                                              beta_max=beta_max)

        window = 5
        start_i = max(0, station_idx - window)
        end_i = min(len(alpha_profile), station_idx + window + 1)
        alpha_site = np.mean(alpha_profile[start_i:end_i])

        info = {
            'ref_idx': ref_idx,
            'alpha_site': float(alpha_site),
        }

        return alpha_profile, info

    def get_station_idx(self, distances: np.ndarray, station_dist_km: float) -> int:
        """站点距离门索引"""
        idx = np.argmin(np.abs(distances - station_dist_km))
        return max(5, min(idx, len(distances) - 10))


# ==================== 数据加载函数 ====================

def load_pkl_data(file_path: str) -> Dict:
    """通用pkl数据加载函数"""
    if not os.path.exists(file_path):
        print(f"[错误] 文件不存在: {file_path}")
        return {'data': [], 'normalization': {}, 'metadata': {}}

    try:
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        return data
    except Exception as e:
        print(f"[错误] 加载失败: {e}")
        return {'data': [], 'normalization': {}, 'metadata': {}}


def load_and_merge_data() -> Dict:
    """加载伪标签数据和processed_data，通过time+station_name进行匹配"""
    pseudo_data = load_pkl_data(PRETRAIN_DATA_FILE)
    if not pseudo_data.get('data'):
        print("[错误] 伪标签数据为空")
        return {'data': [], 'normalization': {}, 'metadata': {}}

    pseudo_labels = pseudo_data['data']
    print(f"[OK] 加载伪标签数据: {len(pseudo_labels)} 条")

    # 使用支持批次文件的加载函数
    processed_data = load_processed_data(PROCESSED_DATA_FILE)
    if not processed_data.get('data'):
        print("[错误] processed_data为空")
        return {'data': [], 'normalization': {}, 'metadata': {}}

    processed_records = processed_data['data']
    print(f"[OK] 加载processed_data: {len(processed_records)} 条")

    # 构建索引
    processed_index = {}
    for record in processed_records:
        time_key = record.get('time')
        station_key = record.get('station_name')
        if time_key is not None and station_key is not None:
            if hasattr(time_key, 'strftime'):
                time_str = time_key.strftime('%Y-%m-%d %H:%M:%S')
            else:
                time_str = str(time_key)
            key = (time_str, station_key)
            processed_index[key] = record

    print(f"[OK] 构建索引: {len(processed_index)} 个唯一键")

    # 匹配并合并数据
    merged_data = []
    match_success = 0

    for label in pseudo_labels:
        time_key = label.get('time')
        station_key = label.get('station_name')

        if time_key is None or station_key is None:
            continue

        if hasattr(time_key, 'strftime'):
            time_str = time_key.strftime('%Y-%m-%d %H:%M:%S')
        else:
            time_str = str(time_key)

        key = (time_str, station_key)

        if key in processed_index:
            processed_record = processed_index[key]

            merged_record = {
                'time': label['time'],
                'station_name': label['station_name'],
                'region': label.get('region', processed_record.get('region_code', 'A')),
                'station_type': processed_record.get('station_type', 'A'),
                'S': label['S'],
                'k_pm25': label['k_pm25'],
                'k_pm10': label['k_pm10'],
                'confidence': label['confidence'],
                'true_pm25': label['true_pm25'],
                'true_pm10': label['true_pm10'],
                'sector_signal': processed_record['sector_signal'],
                'station_features': processed_record['station_features'],
                'distances': processed_record['distances'],
                'station_distance': processed_record['station_distance'],
            }
            merged_data.append(merged_record)
            match_success += 1

    print(f"[OK] 匹配成功: {match_success} 条")

    # 合并normalization
    normalization = processed_data.get('normalization', {})

    # 信号归一化参数
    if 'signal_mean' not in normalization:
        signals = [d['sector_signal'] for d in merged_data]
        normalization['signal_mean'] = np.mean([np.nanmean(s) for s in signals])
        normalization['signal_std'] = np.mean([np.nanstd(s) for s in signals])
        print(f"[OK] 信号归一化参数: mean={normalization['signal_mean']:.2f}, std={normalization['signal_std']:.2f}")

    # 站点特征归一化参数（按类型分别计算）
    if 'feature_mean_by_type' not in normalization:
        features_by_type = {'A': [], 'B': [], 'C': []}
        for d in merged_data:
            stype = d.get('station_type', 'A')
            features_by_type[stype].append(d['station_features'])

        normalization['feature_mean_by_type'] = {}
        normalization['feature_std_by_type'] = {}
        for stype in ['A', 'B', 'C']:
            if features_by_type[stype]:
                # 转换为numpy数组再计算
                feats_array = np.array(features_by_type[stype])
                normalization['feature_mean_by_type'][stype] = np.mean(feats_array, axis=0)
                normalization['feature_std_by_type'][stype] = np.std(feats_array, axis=0)
                print(f"[OK] {stype}型特征归一化: {len(features_by_type[stype])}条, shape={normalization['feature_mean_by_type'][stype].shape}")
            else:
                # 使用默认值
                dim = 18 if stype in ['A', 'B'] else 16
                normalization['feature_mean_by_type'][stype] = np.zeros(dim)
                normalization['feature_std_by_type'][stype] = np.ones(dim)
                print(f"[OK] {stype}型特征归一化: 无数据，使用默认值")
                dim = 18 if stype in ['A', 'B'] else 16
                normalization['feature_mean_by_type'][stype] = np.zeros(dim)
                normalization['feature_std_by_type'][stype] = np.ones(dim)

    metadata = {
        'match_success': match_success,
        'merge_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }

    return {
        'data': merged_data,
        'normalization': normalization,
        'metadata': metadata
    }


# ==================== 神经网络定义 ====================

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
            signals: list of tensors, 每个样本的雷达信号 (H, W)，形状可能不同
            region_codes: list, 区域编码 ['A','B','C','D','E']
        Returns:
            (batch, 256) 特征向量
        """
        batch_size = len(signals)
        output = torch.zeros(batch_size, 256, device=signals[0].device)

        # 按区域分组处理
        for region in ['A', 'B', 'C', 'D', 'E']:
            # 找到该区域的所有样本索引
            indices = [i for i in range(batch_size) if region_codes[i] == region]
            if not indices:
                continue

            # 提取该区域的信号
            region_signals = [signals[i] for i in indices]

            # 逐个处理信号（因为形状可能不同）
            region_features = []
            for sig in region_signals:
                # 添加 batch 和 channel 维度
                sig = sig.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
                # 共享卷积
                x = self.shared_conv(sig)  # (1, 32, H/2, W/2)
                # 区域特定卷积
                x = self.region_branches[region](x)  # (1, 128, 5, 10)
                x = x.view(1, -1)  # (1, 6400)
                x = self.fc(x)  # (1, 256)
                region_features.append(x)

            # 合并该区域的特征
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
            features: list of tensors, 每个样本的站点特征（维度可能不同）
            station_types: (batch,) 站点类型 ['A','B','C']
        Returns:
            feat: (batch, 128) 特征向量
            s_feat: (batch, 64) S值辅助特征
        """
        batch_size = len(features)
        output = torch.zeros(batch_size, 128, device=features[0].device)

        # 按类型分组处理
        for stype in ['A', 'B', 'C']:
            mask = [i for i in range(batch_size) if station_types[i] == stype]
            if mask:
                if stype in ['A', 'B']:
                    type_input = torch.stack([features[i] for i in mask])
                else:  # C型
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
    """区域感知+类型感知的Actor网络"""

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
            signal: (batch, H, W) 雷达信号
            station_features: list of tensors, 站点特征
            region_codes: (batch,) 区域编码 ['A','B','C','D','E']
            station_types: (batch,) 站点类型 ['A','B','C']
        Returns:
            mu: (batch, 3) 动作向量 [S, k_pm25, k_pm10]
        """
        # 信号特征（区域感知）
        signal_feat = self.signal_cnn(signal, region_codes)  # (batch, 256)

        # 站点特征（类型感知）
        station_feat, s_feat = self.station_extractor(station_features, station_types)
        # station_feat: (batch, 128), s_feat: (batch, 64)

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


# ==================== 数据集 ====================

class PretrainDataset(Dataset):
    """区域感知+类型感知的预训练数据集"""

    def __init__(self, data: List[Dict], signal_mean: float, signal_std: float,
                 feature_mean_by_type: Dict, feature_std_by_type: Dict):
        self.data = data
        self.signal_mean = signal_mean
        self.signal_std = max(signal_std, 1e-6)
        self.feature_mean_by_type = feature_mean_by_type
        self.feature_std_by_type = feature_std_by_type

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        record = self.data[idx]

        # 信号处理
        signal = record['sector_signal']
        signal_clean = np.nan_to_num(signal, nan=0.0)
        signal_norm = (signal_clean - self.signal_mean) / self.signal_std
        signal_tensor = torch.FloatTensor(signal_norm)

        # 站点特征处理（按类型归一化）
        station_type = record.get('station_type', 'A')
        features = record['station_features']
        feature_mean = self.feature_mean_by_type[station_type]
        feature_std = self.feature_std_by_type[station_type]
        features_norm = (features - feature_mean) / np.maximum(feature_std, 1e-6)
        features_tensor = torch.FloatTensor(features_norm)

        # 区域编码
        region_code = record.get('region', 'A')

        # 目标参数
        S = record['S']
        k_pm25 = record['k_pm25']
        k_pm10 = record['k_pm10']
        target = torch.FloatTensor([
            (S - (S_MAX + S_MIN) / 2) / ((S_MAX - S_MIN) / 2),
            (k_pm25 - (K_PM25_MAX + K_PM25_MIN) / 2) / ((K_PM25_MAX + K_PM25_MIN) / 2),
            (k_pm10 - (K_PM10_MAX + K_PM10_MIN) / 2) / ((K_PM10_MAX + K_PM10_MIN) / 2)
        ])

        confidence = torch.FloatTensor([record['confidence']])

        return signal_tensor, features_tensor, region_code, station_type, target, confidence


class StreamingPretrainDataset(IterableDataset):
    """
    流式数据集 - 内存优化版本
    按批次加载数据，不一次性全部加载到内存
    """

    def __init__(self, data_indices: List[int], original_data: List[Dict],
                 signal_mean: float, signal_std: float,
                 feature_mean_by_type: Dict, feature_std_by_type: Dict,
                 batch_size: int = 64):
        self.data_indices = data_indices
        self.original_data = original_data
        self.signal_mean = signal_mean
        self.signal_std = max(signal_std, 1e-6)
        self.feature_mean_by_type = feature_mean_by_type
        self.feature_std_by_type = feature_std_by_type
        self.batch_size = batch_size

    def _process_record(self, record: Dict) -> Tuple:
        """处理单条记录"""
        # 信号处理
        signal = record['sector_signal']
        signal_clean = np.nan_to_num(signal, nan=0.0)
        signal_norm = (signal_clean - self.signal_mean) / self.signal_std
        signal_tensor = torch.FloatTensor(signal_norm)

        # 站点特征处理
        station_type = record.get('station_type', 'A')
        features = record['station_features']
        feature_mean = self.feature_mean_by_type[station_type]
        feature_std = self.feature_std_by_type[station_type]
        features_norm = (features - feature_mean) / np.maximum(feature_std, 1e-6)
        features_tensor = torch.FloatTensor(features_norm)

        region_code = record.get('region', 'A')

        S = record['S']
        k_pm25 = record['k_pm25']
        k_pm10 = record['k_pm10']
        target = torch.FloatTensor([
            (S - (S_MAX + S_MIN) / 2) / ((S_MAX - S_MIN) / 2),
            (k_pm25 - (K_PM25_MAX + K_PM25_MIN) / 2) / ((K_PM25_MAX + K_PM25_MIN) / 2),
            (k_pm10 - (K_PM10_MAX + K_PM10_MIN) / 2) / ((K_PM10_MAX + K_PM10_MIN) / 2)
        ])

        confidence = torch.FloatTensor([record['confidence']])

        return signal_tensor, features_tensor, region_code, station_type, target, confidence

    def __iter__(self) -> Iterator:
        """迭代器 - 按需生成样本"""
        # 打乱索引
        indices = self.data_indices.copy()
        np.random.shuffle(indices)

        for idx in indices:
            record = self.original_data[idx]
            yield self._process_record(record)

    def __len__(self):
        return len(self.data_indices)


# ==================== 物理引导损失函数（按监督预训练损失函数.md设计）====================

class PhysicsGuidedLoss(nn.Module):
    """
    物理引导损失函数：参数匹配 + 参数比例约束

    损失组成：
    1. 参数MSE损失：网络预测参数与伪标签参数的匹配误差
    2. 参数比例约束：S×k乘积比例匹配（物理协调关系）

    关键：让网络理解S和k必须物理协调，而非独立匹配参数值
    物理原理：浓度 = alpha(S)/k，所以S偏高时alpha偏低，需要k也偏低才能匹配浓度
    """

    def __init__(self, w_S=5.0, w_k25=1.0, w_k10=1.0, w_ratio=0.5):
        super().__init__()
        self.w_S = w_S  # S参数匹配权重（提高以强化S学习）
        self.w_k25 = w_k25
        self.w_k10 = w_k10
        self.w_ratio = w_ratio  # S×k比例约束权重

    def forward(self, pred, target, confidence_weights):
        """
        Args:
            pred: (batch_size, 3) 网络预测的动作向量 [S_raw, k25_raw, k10_raw]
            target: (batch_size, 3) 伪标签动作向量
            confidence_weights: (batch_size,) 每个样本的置信度权重

        Returns:
            total_loss: 总损失 = 参数匹配损失 + 参数比例约束损失
            param_loss: 参数匹配损失
            ratio_loss: 参数比例约束损失
        """
        # ========== 1. 参数匹配损失（MSE）==========
        mse_S = (pred[:, 0] - target[:, 0]) ** 2
        mse_k25 = (pred[:, 1] - target[:, 1]) ** 2
        mse_k10 = (pred[:, 2] - target[:, 2]) ** 2

        confidence = confidence_weights.squeeze()

        weighted_mse_S = confidence * mse_S * self.w_S
        weighted_mse_k25 = confidence * mse_k25 * self.w_k25
        weighted_mse_k10 = confidence * mse_k10 * self.w_k10

        total_weight = self.w_S + self.w_k25 + self.w_k10
        param_loss = torch.mean(weighted_mse_S + weighted_mse_k25 + weighted_mse_k10) / total_weight

        # ========== 2. 参数比例约束（S×k乘积比例）==========
        # 转换为物理参数
        S_pred_phys = pred[:, 0] * (S_MAX - S_MIN) / 2 + (S_MAX + S_MIN) / 2
        k25_pred_phys = pred[:, 1] * (K_PM25_MAX - K_PM25_MIN) / 2 + (K_PM25_MAX + K_PM25_MIN) / 2

        S_target_phys = target[:, 0] * (S_MAX - S_MIN) / 2 + (S_MAX + S_MIN) / 2
        k25_target_phys = target[:, 1] * (K_PM25_MAX - K_PM25_MIN) / 2 + (K_PM25_MAX + K_PM25_MIN) / 2

        # 计算 S×k 乘积
        product_pred = S_pred_phys * k25_pred_phys
        product_target = S_target_phys * k25_target_phys

        # 防止除零
        product_target_safe = torch.clamp(product_target, min=10.0)

        # 相对误差平方
        ratio_error = ((product_pred - product_target) / product_target_safe) ** 2
        weighted_ratio_loss = confidence * ratio_error * self.w_ratio
        ratio_loss = torch.mean(weighted_ratio_loss)

        # 总损失
        total_loss = param_loss + ratio_loss

        return total_loss, param_loss, ratio_loss


# ==================== 预训练器 ====================

class PretrainModel:
    """预训练模型管理器"""

    def __init__(self):
        self.actor = CombinedActor().to(device)
        self.fernald = FernaldInversionEngine()

        self.data = []
        self.normalization = {}

        self.output_dir = OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)

    def load_data(self) -> bool:
        """加载并合并数据"""
        data_dict = load_and_merge_data()

        if not data_dict.get('data'):
            print("错误: 合并数据为空")
            return False

        self.data = data_dict['data']
        self.normalization = data_dict.get('normalization', {})

        if 'signal_mean' not in self.normalization:
            signals = [d['sector_signal'] for d in self.data]
            self.normalization['signal_mean'] = np.mean([np.nanmean(s) for s in signals])
            self.normalization['signal_std'] = np.mean([np.nanstd(s) for s in signals])
            print(f"[OK] 信号归一化参数: mean={self.normalization['signal_mean']:.2f}, std={self.normalization['signal_std']:.2f}")

        # 站点特征归一化参数（按类型）
        if 'feature_mean_by_type' not in self.normalization:
            features_by_type = {'A': [], 'B': [], 'C': []}
            for d in self.data:
                stype = d.get('station_type', 'A')
                features_by_type[stype].append(d['station_features'])

            self.normalization['feature_mean_by_type'] = {}
            self.normalization['feature_std_by_type'] = {}
            for stype in ['A', 'B', 'C']:
                if features_by_type[stype]:
                    feats_array = np.array(features_by_type[stype])
                    self.normalization['feature_mean_by_type'][stype] = np.mean(feats_array, axis=0)
                    self.normalization['feature_std_by_type'][stype] = np.std(feats_array, axis=0)
                else:
                    dim = 18 if stype in ['A', 'B'] else 16
                    self.normalization['feature_mean_by_type'][stype] = np.zeros(dim)
                    self.normalization['feature_std_by_type'][stype] = np.ones(dim)

        print(f"最终可用预训练数据: {len(self.data)} 条")
        return True

    def create_dataloader(self, confidence_threshold: float = 0.5) -> DataLoader:
        """创建数据加载器（使用流式数据集，内存优化）"""
        # 只存储索引，不复制数据
        filtered_indices = [i for i, d in enumerate(self.data) if d['confidence'] >= confidence_threshold]
        print(f"过滤后 {len(filtered_indices)} 条数据（置信度≥{confidence_threshold}）")

        # 使用流式数据集
        dataset = StreamingPretrainDataset(
            data_indices=filtered_indices,
            original_data=self.data,
            signal_mean=self.normalization['signal_mean'],
            signal_std=self.normalization['signal_std'],
            feature_mean_by_type=self.normalization['feature_mean_by_type'],
            feature_std_by_type=self.normalization['feature_std_by_type'],
            batch_size=PRETRAIN_BATCH_SIZE
        )

        dataloader = DataLoader(
            dataset,
            batch_size=PRETRAIN_BATCH_SIZE,
            shuffle=False,  # IterableDataset内部已打乱
            num_workers=0,
            collate_fn=self._collate_fn
        )

        return dataloader, len(filtered_indices)

        return dataloader

    def _collate_fn(self, batch):
        """自定义批次处理函数，处理不同形状的信号和不同维度的特征"""
        signals = [item[0] for item in batch]  # 保持列表形式，形状可能不同
        features = [item[1] for item in batch]  # 保持列表形式，维度可能不同
        region_codes = [item[2] for item in batch]  # 区域编码列表
        station_types = [item[3] for item in batch]  # 站点类型列表
        targets = torch.stack([item[4] for item in batch])
        confidences = torch.stack([item[5] for item in batch])

        return signals, features, region_codes, station_types, targets, confidences

    def train(self, epochs: int = 500) -> Dict:
        """执行预训练（改进策略：内存优化 + 分区域统计）"""
        print("\n" + "=" * 60)
        print("预监督训练（物理引导损失）")
        print("=" * 60)
        print("改进策略：")
        print("  - 提高S权重：w_S=5.0")
        print("  - 置信度加权：权重=confidence值本身")
        print("  - 置信度阈值：0.30（保留约75%+样本）")
        print("  - 增加训练轮次：epochs=500")
        print("  - 学习率：5e-5")
        print("  - 早停耐心值：50")
        print("  - 分区域统计指标")
        print("  - 内存优化：流式数据加载 + 及时清理")

        # 使用更低的置信度阈值，保留更多样本
        dataloader, n_samples = self.create_dataloader(confidence_threshold=0.30)
        n_batches = (n_samples + PRETRAIN_BATCH_SIZE - 1) // PRETRAIN_BATCH_SIZE

        optimizer = optim.AdamW(self.actor.parameters(), lr=5e-5, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

        # 物理引导损失函数（提高S权重）
        criterion = PhysicsGuidedLoss(w_S=5.0, w_k25=1.0, w_k10=1.0, w_ratio=0.5)

        train_stats = {
            'epochs': epochs,
            'loss_history': [],
            'param_loss_history': [],
            'ratio_loss_history': [],
            'best_loss': float('inf'),
            'S_mae_history': [],
            'S_r2_history': [],
            'k_pm25_mae_history': [],
            'k_pm25_r2_history': [],
            'k_pm10_mae_history': [],
            'k_pm10_r2_history': [],
            'best_metrics': {},
            # 分区域统计历史
            'region_S_mae_history': {r: [] for r in 'ABCDE'},
            'region_S_r2_history': {r: [] for r in 'ABCDE'},
            'region_k25_mae_history': {r: [] for r in 'ABCDE'},
            'region_k25_r2_history': {r: [] for r in 'ABCDE'},
            'region_k10_mae_history': {r: [] for r in 'ABCDE'},
            'region_k10_r2_history': {r: [] for r in 'ABCDE'},
            'region_sample_count_history': {r: [] for r in 'ABCDE'},
        }

        best_loss = float('inf')
        best_metrics = {}
        patience_counter = 0
        patience = 50  # 增加早停耐心值

        for epoch in range(epochs):
            # 全程使用同一个dataloader，置信度加权自动处理样本质量差异

            epoch_loss = 0.0
            epoch_param_loss = 0.0
            epoch_ratio_loss = 0.0
            num_batches = 0

            all_pred_S = []
            all_pred_k_pm25 = []
            all_pred_k_pm10 = []
            all_true_S = []
            all_true_k_pm25 = []
            all_true_k_pm10 = []

            # 分区域收集预测值
            region_preds = {r: {'S': [], 'k25': [], 'k10': []} for r in 'ABCDE'}
            region_trues = {r: {'S': [], 'k25': [], 'k10': []} for r in 'ABCDE'}

            # 使用生成器迭代批次
            batch_iter = iter(dataloader)
            pbar = tqdm(range(n_batches), desc=f"Epoch {epoch+1}/{epochs}")

            for batch_idx in pbar:
                try:
                    batch = next(batch_iter)
                except StopIteration:
                    break

                signals, features, region_codes, station_types, target, confidence = batch

                # signals和features保持列表形式，在forward中逐个处理
                signals = [s.to(device) for s in signals]
                features = [f.to(device) for f in features]
                target = target.to(device)
                confidence = confidence.to(device)

                # 区域感知+类型感知的forward
                pred_params = self.actor(signals, features, region_codes, station_types)

                total_loss, param_loss, ratio_loss = criterion(pred_params, target, confidence)

                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=0.5)
                optimizer.step()

                epoch_loss += total_loss.item()
                epoch_param_loss += param_loss.item()
                epoch_ratio_loss += ratio_loss.item()
                num_batches += 1

                # 收集预测值
                pred_mu = pred_params.detach().cpu().numpy()
                true_mu = target.detach().cpu().numpy()

                pred_S = pred_mu[:, 0] * (S_MAX - S_MIN) / 2 + (S_MAX + S_MIN) / 2
                pred_k_pm25 = pred_mu[:, 1] * (K_PM25_MAX - K_PM25_MIN) / 2 + (K_PM25_MAX + K_PM25_MIN) / 2
                pred_k_pm10 = pred_mu[:, 2] * (K_PM10_MAX - K_PM10_MIN) / 2 + (K_PM10_MAX + K_PM10_MIN) / 2

                true_S = true_mu[:, 0] * (S_MAX - S_MIN) / 2 + (S_MAX + S_MIN) / 2
                true_k_pm25 = true_mu[:, 1] * (K_PM25_MAX - K_PM25_MIN) / 2 + (K_PM25_MAX + K_PM25_MIN) / 2
                true_k_pm10 = true_mu[:, 2] * (K_PM10_MAX - K_PM10_MIN) / 2 + (K_PM10_MAX + K_PM10_MIN) / 2

                all_pred_S.extend(pred_S)
                all_pred_k_pm25.extend(pred_k_pm25)
                all_pred_k_pm10.extend(pred_k_pm10)
                all_true_S.extend(true_S)
                all_true_k_pm25.extend(true_k_pm25)
                all_true_k_pm10.extend(true_k_pm10)

                # 按区域分组收集
                for i, region in enumerate(region_codes):
                    if region in region_preds:
                        region_preds[region]['S'].append(pred_S[i])
                        region_preds[region]['k25'].append(pred_k_pm25[i])
                        region_preds[region]['k10'].append(pred_k_pm10[i])
                        region_trues[region]['S'].append(true_S[i])
                        region_trues[region]['k25'].append(true_k_pm25[i])
                        region_trues[region]['k10'].append(true_k_pm10[i])

                # 清理临时变量
                del batch, signals, features, target, confidence
                del pred_params, total_loss, param_loss, ratio_loss
                del pred_mu, true_mu, pred_S, pred_k_pm25, pred_k_pm10, true_S, true_k_pm25, true_k_pm10

            avg_loss = epoch_loss / num_batches
            avg_param_loss = epoch_param_loss / num_batches
            avg_ratio_loss = epoch_ratio_loss / num_batches

            train_stats['loss_history'].append(avg_loss)
            train_stats['param_loss_history'].append(avg_param_loss)
            train_stats['ratio_loss_history'].append(avg_ratio_loss)

            # 计算指标
            pred_S_arr = np.array(all_pred_S)
            pred_k_pm25_arr = np.array(all_pred_k_pm25)
            pred_k_pm10_arr = np.array(all_pred_k_pm10)
            true_S_arr = np.array(all_true_S)
            true_k_pm25_arr = np.array(all_true_k_pm25)
            true_k_pm10_arr = np.array(all_true_k_pm10)

            S_mae = np.mean(np.abs(pred_S_arr - true_S_arr))
            S_r2 = self._calculate_r2(true_S_arr, pred_S_arr)
            k_pm25_mae = np.mean(np.abs(pred_k_pm25_arr - true_k_pm25_arr))
            k_pm25_r2 = self._calculate_r2(true_k_pm25_arr, pred_k_pm25_arr)
            k_pm10_mae = np.mean(np.abs(pred_k_pm10_arr - true_k_pm10_arr))
            k_pm10_r2 = self._calculate_r2(true_k_pm10_arr, pred_k_pm10_arr)

            train_stats['S_mae_history'].append(S_mae)
            train_stats['S_r2_history'].append(S_r2)
            train_stats['k_pm25_mae_history'].append(k_pm25_mae)
            train_stats['k_pm25_r2_history'].append(k_pm25_r2)
            train_stats['k_pm10_mae_history'].append(k_pm10_mae)
            train_stats['k_pm10_r2_history'].append(k_pm10_r2)

            # 计算分区域指标
            region_metrics = {}
            for region in 'ABCDE':
                if len(region_preds[region]['S']) > 0:
                    r_pred_S = np.array(region_preds[region]['S'])
                    r_pred_k25 = np.array(region_preds[region]['k25'])
                    r_pred_k10 = np.array(region_preds[region]['k10'])
                    r_true_S = np.array(region_trues[region]['S'])
                    r_true_k25 = np.array(region_trues[region]['k25'])
                    r_true_k10 = np.array(region_trues[region]['k10'])

                    r_S_mae = np.mean(np.abs(r_pred_S - r_true_S))
                    r_S_r2 = self._calculate_r2(r_true_S, r_pred_S)
                    r_k25_mae = np.mean(np.abs(r_pred_k25 - r_true_k25))
                    r_k25_r2 = self._calculate_r2(r_true_k25, r_pred_k25)
                    r_k10_mae = np.mean(np.abs(r_pred_k10 - r_true_k10))
                    r_k10_r2 = self._calculate_r2(r_true_k10, r_pred_k10)

                    region_metrics[region] = {
                        'n': len(r_pred_S),
                        'S_mae': r_S_mae, 'S_r2': r_S_r2,
                        'k25_mae': r_k25_mae, 'k25_r2': r_k25_r2,
                        'k10_mae': r_k10_mae, 'k10_r2': r_k10_r2,
                    }

                    train_stats['region_S_mae_history'][region].append(r_S_mae)
                    train_stats['region_S_r2_history'][region].append(r_S_r2)
                    train_stats['region_k25_mae_history'][region].append(r_k25_mae)
                    train_stats['region_k25_r2_history'][region].append(r_k25_r2)
                    train_stats['region_k10_mae_history'][region].append(r_k10_mae)
                    train_stats['region_k10_r2_history'][region].append(r_k10_r2)
                    train_stats['region_sample_count_history'][region].append(len(r_pred_S))
                else:
                    region_metrics[region] = {'n': 0}
                    train_stats['region_S_mae_history'][region].append(0.0)
                    train_stats['region_S_r2_history'][region].append(0.0)
                    train_stats['region_k25_mae_history'][region].append(0.0)
                    train_stats['region_k25_r2_history'][region].append(0.0)
                    train_stats['region_k10_mae_history'][region].append(0.0)
                    train_stats['region_k10_r2_history'][region].append(0.0)
                    train_stats['region_sample_count_history'][region].append(0)

            scheduler.step()

            # 每10轮打印（在清理内存之前）
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"\n  Epoch {epoch+1} 详细指标:")
                print(f"    总损失: {avg_loss:.6f}")
                print(f"    分项: param={avg_param_loss:.4f}, ratio={avg_ratio_loss:.4f}")
                print(f"    整体: S MAE={S_mae:.4f}, R²={S_r2:.4f} | k_pm25 MAE={k_pm25_mae:.4f}, R²={k_pm25_r2:.4f} | k_pm10 MAE={k_pm10_mae:.4f}, R²={k_pm10_r2:.4f}")

                # 分区域指标表格
                print(f"    分区域指标:")
                print(f"    {'区域':^4} {'样本数':^6} {'S MAE':^8} {'S R²':^8} {'k25 MAE':^8} {'k25 R²':^8} {'k10 MAE':^8} {'k10 R²':^8}")
                for region in 'ABCDE':
                    m = region_metrics[region]
                    if m['n'] > 0:
                        print(f"    {region:^4} {m['n']:^6} {m['S_mae']:^8.4f} {m['S_r2']:^8.4f} {m['k25_mae']:^8.4f} {m['k25_r2']:^8.4f} {m['k10_mae']:^8.4f} {m['k10_r2']:^8.4f}")
                    else:
                        print(f"    {region:^4} {0:^6} {'N/A':^8} {'N/A':^8} {'N/A':^8} {'N/A':^8} {'N/A':^8} {'N/A':^8}")
            else:
                print(f"  Epoch {epoch+1}: Loss={avg_loss:.6f}")

            # 早停
            if avg_loss < best_loss:
                best_loss = avg_loss
                train_stats['best_loss'] = best_loss
                patience_counter = 0

                best_metrics = {
                    'epoch': epoch + 1,
                    'loss': best_loss,
                    'param_loss': avg_param_loss,
                    'ratio_loss': avg_ratio_loss,
                    'S_mae': S_mae, 'S_r2': S_r2,
                    'k_pm25_mae': k_pm25_mae, 'k_pm25_r2': k_pm25_r2,
                    'k_pm10_mae': k_pm10_mae, 'k_pm10_r2': k_pm10_r2,
                }
                train_stats['best_metrics'] = best_metrics

                torch.save(self.actor.state_dict(), PRETRAINED_MODEL_FILE)
                print(f"  ✓ 保存最佳模型 (Epoch {epoch+1})")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\n  早停触发（patience={patience}）")
                    break

            # ========== 方案3: 及时清理中间数据 ==========
            # 清理迭代器和进度条
            del batch_iter, pbar

            # 清理累积的预测值列表
            del all_pred_S, all_pred_k_pm25, all_pred_k_pm10
            del all_true_S, all_true_k_pm25, all_true_k_pm10
            del pred_S_arr, pred_k_pm25_arr, pred_k_pm10_arr
            del true_S_arr, true_k_pm25_arr, true_k_pm10_arr

            # 清理分区域字典
            for region in 'ABCDE':
                region_preds[region].clear()
                region_trues[region].clear()
            del region_preds, region_trues, region_metrics

            # 清理PyTorch缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        # 评估
        self.actor.load_state_dict(torch.load(PRETRAINED_MODEL_FILE, map_location=device))
        pm_metrics = self.evaluate_pm_accuracy_realtime()

        train_stats['pm_metrics'] = pm_metrics
        train_stats['best_metrics']['pm25_mae'] = pm_metrics['pm25_mae']
        train_stats['best_metrics']['pm25_r2'] = pm_metrics['pm25_r2']
        train_stats['best_metrics']['pm25_rel_error'] = pm_metrics['pm25_rel_error']
        train_stats['best_metrics']['pm10_mae'] = pm_metrics['pm10_mae']
        train_stats['best_metrics']['pm10_r2'] = pm_metrics['pm10_r2']
        train_stats['best_metrics']['pm10_rel_error'] = pm_metrics['pm10_rel_error']

        # 打印结果
        print("\n" + "=" * 60)
        print("预训练完成!")
        print("=" * 60)
        print(f"最佳Epoch: {best_metrics['epoch']}")
        print(f"最佳Loss: {best_loss:.6f}")
        print(f"\n最佳参数误差指标（整体）:")
        print(f"  S:     MAE={best_metrics['S_mae']:.4f}, R²={best_metrics['S_r2']:.4f}")
        print(f"  k_pm25: MAE={best_metrics['k_pm25_mae']:.4f}, R²={best_metrics['k_pm25_r2']:.4f}")
        print(f"  k_pm10: MAE={best_metrics['k_pm10_mae']:.4f}, R²={best_metrics['k_pm10_r2']:.4f}")
        print(f"\nPM浓度误差指标（实时Fernald反演）:")
        print(f"  PM2.5: MAE={pm_metrics['pm25_mae']:.4f}, R²={pm_metrics['pm25_r2']:.4f}, RelErr={pm_metrics['pm25_rel_error']:.2f}%")
        print(f"  PM10:  MAE={pm_metrics['pm10_mae']:.4f}, R²={pm_metrics['pm10_r2']:.4f}, RelErr={pm_metrics['pm10_rel_error']:.2f}%")

        # 打印分区域最终指标
        if pm_metrics.get('region_metrics'):
            print(f"\n分区域PM浓度误差指标:")
            print(f"{'区域':^4} {'样本数':^6} {'PM2.5 MAE':^10} {'PM2.5 R²':^10} {'PM10 MAE':^10} {'PM10 R²':^10}")
            for region in 'ABCDE':
                rm = pm_metrics['region_metrics'].get(region, {})
                if rm.get('n', 0) > 0:
                    print(f"{region:^4} {rm['n']:^6} {rm['pm25_mae']:^10.4f} {rm['pm25_r2']:^10.4f} {rm['pm10_mae']:^10.4f} {rm['pm10_r2']:^10.4f}")

        print(f"\n模型已保存到: {PRETRAINED_MODEL_FILE}")

        # 保存统计
        stats_file = os.path.join(self.output_dir, 'pretrain_stats.json')
        with open(stats_file, 'w', encoding='utf-8') as f:
            stats_to_save = {}
            for key, value in train_stats.items():
                if isinstance(value, list) and len(value) > 0 and isinstance(value[0], (np.floating, np.ndarray)):
                    stats_to_save[key] = [float(v) for v in value]
                elif isinstance(value, dict):
                    # 处理分区域统计字典
                    stats_to_save[key] = {}
                    for k, v in value.items():
                        if isinstance(v, list) and len(v) > 0 and isinstance(v[0], (np.floating, np.ndarray)):
                            stats_to_save[key][k] = [float(x) for x in v]
                        elif isinstance(v, (np.floating, float)):
                            stats_to_save[key][k] = float(v)
                        else:
                            stats_to_save[key][k] = v
                else:
                    stats_to_save[key] = value
            json.dump(stats_to_save, f, ensure_ascii=False, indent=2)

        return train_stats

    def _calculate_r2(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """计算R²"""
        if len(y_true) < 2:
            return 0.0
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        return 1 - ss_res / ss_tot

    def evaluate_pm_accuracy_realtime(self) -> Dict:
        """评估PM浓度预测精度（实时Fernald反演，分区域统计，内存优化）"""
        print("\n评估PM浓度预测精度（实时Fernald反演）...")

        all_pred_pm25 = []
        all_pred_pm10 = []
        all_true_pm25 = []
        all_true_pm10 = []
        fail_count = 0

        # 分区域收集
        region_pm = {r: {'pred_pm25': [], 'pred_pm10': [], 'true_pm25': [], 'true_pm10': []} for r in 'ABCDE'}

        # 内存优化：每处理一定数量样本后清理
        cleanup_interval = 500
        processed_count = 0

        for record in tqdm(self.data, desc="实时反演评估"):
            signal = record['sector_signal']
            features = record['station_features']
            distances = record['distances']
            true_pm25 = record['true_pm25']
            true_pm10 = record['true_pm10']
            station_dist = record['station_distance']
            region_code = record.get('region', 'A')
            station_type = record.get('station_type', 'A')

            # 信号归一化
            signal_clean = np.nan_to_num(signal, nan=0.0)
            signal_norm = (signal_clean - self.normalization['signal_mean']) / \
                         np.maximum(self.normalization['signal_std'], 1e-6)
            signal_tensor = torch.FloatTensor(signal_norm).to(device)

            # 站点特征归一化（按类型）
            feature_mean = self.normalization['feature_mean_by_type'][station_type]
            feature_std = self.normalization['feature_std_by_type'][station_type]
            features_norm = (features - feature_mean) / np.maximum(feature_std, 1e-6)
            features_tensor = [torch.FloatTensor(features_norm).to(device)]

            with torch.no_grad():
                pred_mu = self.actor([signal_tensor], features_tensor, [region_code], [station_type])

            pred_S = pred_mu[0, 0].item() * (S_MAX - S_MIN) / 2 + (S_MAX + S_MIN) / 2
            pred_k_pm25 = pred_mu[0, 1].item() * (K_PM25_MAX - K_PM25_MIN) / 2 + (K_PM25_MAX + K_PM25_MIN) / 2
            pred_k_pm10 = pred_mu[0, 2].item() * (K_PM10_MAX - K_PM10_MIN) / 2 + (K_PM10_MAX + K_PM10_MIN) / 2

            pred_S = max(S_MIN, min(S_MAX, pred_S))
            pred_k_pm25 = max(K_PM25_MIN, min(K_PM25_MAX, pred_k_pm25))
            pred_k_pm10 = max(K_PM10_MIN, min(K_PM10_MAX, pred_k_pm10))

            # 清理临时tensor
            del signal_tensor, features_tensor, pred_mu

            try:
                station_idx = self.fernald.get_station_idx(distances, station_dist)
                signal_agg = np.nanmean(signal, axis=1)
                nan_rows = np.isnan(signal_agg)
                if np.any(nan_rows):
                    valid_mean = signal_agg[~nan_rows]
                    if len(valid_mean) > 0:
                        fill_value = np.min(valid_mean[valid_mean > 1e-10])
                    else:
                        fill_value = 1e-10
                    signal_agg[nan_rows] = fill_value

                alpha_profile, info = self.fernald.run_inversion(
                    signal_agg, distances, pred_S, pred_k_pm25,
                    station_idx, true_pm25
                )

                alpha_site_realtime = info['alpha_site']

                pred_pm25 = alpha_site_realtime * 1000.0 / pred_k_pm25
                pred_pm10 = alpha_site_realtime * 1000.0 / pred_k_pm10

                all_pred_pm25.append(pred_pm25)
                all_pred_pm10.append(pred_pm10)
                all_true_pm25.append(true_pm25)
                all_true_pm10.append(true_pm10)

                # 分区域收集
                if region_code in region_pm:
                    region_pm[region_code]['pred_pm25'].append(pred_pm25)
                    region_pm[region_code]['pred_pm10'].append(pred_pm10)
                    region_pm[region_code]['true_pm25'].append(true_pm25)
                    region_pm[region_code]['true_pm10'].append(true_pm10)

                # 定期清理内存
                processed_count += 1
                if processed_count % cleanup_interval == 0:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()

            except Exception:
                fail_count += 1
                continue

        print(f"  成功评估: {len(all_pred_pm25)} 条")
        if fail_count > 0:
            print(f"  反演失败: {fail_count} 条")

        pred_pm25_arr = np.array(all_pred_pm25)
        pred_pm10_arr = np.array(all_pred_pm10)
        true_pm25_arr = np.array(all_true_pm25)
        true_pm10_arr = np.array(all_true_pm10)

        pm25_mae = np.mean(np.abs(pred_pm25_arr - true_pm25_arr))
        pm25_rel_error = np.mean(np.abs(pred_pm25_arr - true_pm25_arr) /
                                 np.maximum(true_pm25_arr, 10.0)) * 100
        pm25_r2 = self._calculate_r2(true_pm25_arr, pred_pm25_arr)

        pm10_mae = np.mean(np.abs(pred_pm10_arr - true_pm10_arr))
        pm10_rel_error = np.mean(np.abs(pred_pm10_arr - true_pm10_arr) /
                                 np.maximum(true_pm10_arr, 20.0)) * 100
        pm10_r2 = self._calculate_r2(true_pm10_arr, pred_pm10_arr)

        print(f"  PM2.5: MAE={pm25_mae:.4f}, R²={pm25_r2:.4f}, RelErr={pm25_rel_error:.2f}%")
        print(f"  PM10:  MAE={pm10_mae:.4f}, R²={pm10_r2:.4f}, RelErr={pm10_rel_error:.2f}%")

        # 分区域统计
        region_metrics = {}
        print(f"\n  分区域PM浓度误差指标:")
        print(f"  {'区域':^4} {'样本数':^6} {'PM2.5 MAE':^10} {'PM2.5 R²':^10} {'PM2.5 RelErr':^12} {'PM10 MAE':^10} {'PM10 R²':^10} {'PM10 RelErr':^12}")

        for region in 'ABCDE':
            if len(region_pm[region]['pred_pm25']) > 0:
                r_pred_pm25 = np.array(region_pm[region]['pred_pm25'])
                r_pred_pm10 = np.array(region_pm[region]['pred_pm10'])
                r_true_pm25 = np.array(region_pm[region]['true_pm25'])
                r_true_pm10 = np.array(region_pm[region]['true_pm10'])

                r_pm25_mae = np.mean(np.abs(r_pred_pm25 - r_true_pm25))
                r_pm25_rel = np.mean(np.abs(r_pred_pm25 - r_true_pm25) / np.maximum(r_true_pm25, 10.0)) * 100
                r_pm25_r2 = self._calculate_r2(r_true_pm25, r_pred_pm25)
                r_pm10_mae = np.mean(np.abs(r_pred_pm10 - r_true_pm10))
                r_pm10_rel = np.mean(np.abs(r_pred_pm10 - r_true_pm10) / np.maximum(r_true_pm10, 20.0)) * 100
                r_pm10_r2 = self._calculate_r2(r_true_pm10, r_pred_pm10)

                region_metrics[region] = {
                    'n': len(r_pred_pm25),
                    'pm25_mae': r_pm25_mae, 'pm25_r2': r_pm25_r2, 'pm25_rel_error': r_pm25_rel,
                    'pm10_mae': r_pm10_mae, 'pm10_r2': r_pm10_r2, 'pm10_rel_error': r_pm10_rel,
                }
                print(f"  {region:^4} {len(r_pred_pm25):^6} {r_pm25_mae:^10.4f} {r_pm25_r2:^10.4f} {r_pm25_rel:^12.2f}% {r_pm10_mae:^10.4f} {r_pm10_r2:^10.4f} {r_pm10_rel:^12.2f}%")
            else:
                region_metrics[region] = {'n': 0}
                print(f"  {region:^4} {0:^6} {'N/A':^10} {'N/A':^10} {'N/A':^12} {'N/A':^10} {'N/A':^10} {'N/A':^12}")

        return {
            'pm25_mae': pm25_mae, 'pm25_r2': pm25_r2,
            'pm25_rel_error': pm25_rel_error,
            'pm10_mae': pm10_mae, 'pm10_r2': pm10_r2,
            'pm10_rel_error': pm10_rel_error,
            'sample_count': len(all_pred_pm25),
            'fail_count': fail_count,
            'region_metrics': region_metrics,
        }

    def load_model(self, model_file: str = PRETRAINED_MODEL_FILE) -> bool:
        """加载模型"""
        if not os.path.exists(model_file):
            print(f"警告: 模型文件不存在: {model_file}")
            return False

        self.actor.load_state_dict(torch.load(model_file, map_location=device))
        print(f"模型已加载: {model_file}")
        return True

    def run_pretrain(self) -> Dict:
        """运行完整预训练流程"""
        print("\n" + "=" * 60)
        print("预监督训练流水线")
        print("=" * 60)
        print("损失函数: PhysicsGuidedLoss（参数匹配 + S×k比例约束）")
        print("评估方法: 实时Fernald反演")
        print_config()

        if not self.load_data():
            return {}

        stats = self.train()

        return stats


def load_pretrained_model(model_file: str = PRETRAINED_MODEL_FILE) -> CombinedActor:
    """加载预训练模型"""
    actor = CombinedActor()
    actor.load_state_dict(torch.load(model_file, map_location=device))
    return actor


if __name__ == "__main__":
    pretrainer = PretrainModel()

    print("\n选择运行模式:")
    print("  1. 从伪标签数据训练")
    print("  2. 加载已有模型并评估")

    choice = input("请输入模式编号（默认1）：").strip()

    if choice == '2':
        pretrainer.load_model()
        pretrainer.evaluate_pm_accuracy_realtime()
    else:
        pretrainer.run_pretrain()