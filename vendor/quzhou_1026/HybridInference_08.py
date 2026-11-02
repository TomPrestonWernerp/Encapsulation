#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
混合推理与反演模块 - 改进版

功能：
1. 支持预监督模型（区域感知网络架构）
2. 采用混合精调策略反演省控站点PM浓度
3. Fernald反演方法与PseudoLabelGenerator_05/PretrainModel_06完全一致
4. 支持分批次数据加载（内存优化）
5. 分区域统计和推理

改进要点（v3）：
- 网络架构与PretrainModel_06.py完全一致（区域感知+类型感知）
- 支持processed_data批次文件加载
- 分区域推理和统计

混合精调策略：
- 神经网络预测S参数（气溶胶类型特征，不精调）
- k值基于真实PM浓度反推精调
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
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from scipy.ndimage import gaussian_filter
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# 导入全局配置
from config import (
    OUTPUT_DIR, PROCESSED_DATA_FILE, PRETRAINED_MODEL_FILE,
    INVERSION_PARAMS_FILE, S_MIN, S_MAX, K_PM25_MIN, K_PM25_MAX, K_PM10_MIN, K_PM10_MAX,
    STATIONS, TRAINING_STATION_SECTORS, YAW_ANGLE, STATION_FEATURE_DIM,
    ANGLE_RESOLUTION, ANGLE_MIN, ANGLE_MAX, ANGLE_GATES,
    MOLECULAR_LIDAR_RATIO, MOLECULAR_EXTINCTION_1550NM,
    PM_MIN_PHYSICAL, PM_MAX_PHYSICAL, PM_GROWTH_FACTOR,
    device
)

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150


# ==================== Fernald反演引擎（与PseudoLabelGenerator_05完全一致）====================

class FernaldInversionEngine:
    """
    Fernald反演引擎 - 完全复用PseudoLabelGenerator_05的实现

    保持一致性：
    - 分子消光系数: α_mol = MOLECULAR_EXTINCTION_1550NM (config, km⁻¹)
    - 分子lidar ratio: S_mol = 8π/3
    - 参考点选择: 远端稳定区搜索
    - 边界值计算: 基于真实PM估算
    - 站点alpha提取: ±5门平均
    """

    def __init__(self):
        self.alpha_mol_km = MOLECULAR_EXTINCTION_1550NM  # 分子消光系数 (km⁻¹)
        self.S_mol = MOLECULAR_LIDAR_RATIO  # 分子消光-后向散射比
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
        """选择参考点 - 与PseudoLabelGenerator_05一致"""
        n = len(X_r)
        X_clean = self.preprocess_signal(X_r)

        # 搜索范围：远端稳定区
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
        """基于真实PM计算边界值 - 与PseudoLabelGenerator_05一致

        α 上下限由浓度物理范围反推（随 k 自适应），取代写死的 clip(0.01, 0.35)。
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
        """Fernald后向积分 - 与PseudoLabelGenerator_05一致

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
        """完整反演 - 与PseudoLabelGenerator_05一致"""
        # 选择参考点
        ref_idx = self.find_reference_point(signal, distances, station_idx)

        # 计算边界值（基于真实PM）
        alpha_ref, beta_ref = self.calculate_boundary_from_pm(true_pm25, S, k_pm25)

        # Fernald积分（β 上限由浓度物理上限反推，替代相对上限 beta_ref*2）
        beta_max = self.compute_beta_max(S, k_pm25, beta_ref=beta_ref)
        alpha_profile = self.fernald_backward(signal, distances, S, ref_idx, alpha_ref, beta_ref,
                                              beta_max=beta_max)

        # 提取站点位置alpha（±5门平均）
        window = 5
        start_i = max(0, station_idx - window)
        end_i = min(len(alpha_profile), station_idx + window + 1)
        alpha_site = np.mean(alpha_profile[start_i:end_i])

        info = {
            'ref_idx': ref_idx,
            'ref_dist': float(distances[ref_idx]),
            'alpha_ref': float(alpha_ref),
            'alpha_site': float(alpha_site),
        }

        return alpha_profile, info

    def get_station_idx(self, distances: np.ndarray, station_dist_km: float) -> int:
        """站点距离门索引"""
        idx = np.argmin(np.abs(distances - station_dist_km))
        return max(5, min(idx, len(distances) - 10))


# ==================== 神经网络定义（与PretrainModel_06完全一致）====================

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


# ==================== 混合推理器 ====================

class HybridInferencer:
    """混合推理器 - 支持预监督模型和分批次数据加载"""

    def __init__(self, model_type: str = 'pretrain'):
        """
        初始化

        Args:
            model_type: 模型类型
                'pretrain' - 使用预监督模型(pretrained_combined.pth)
        """
        self.model_type = model_type
        self.model = None

        self.fernald = FernaldInversionEngine()

        self.processed_data = []
        self.normalization = {}
        self.inversion_results = []

        self.output_dir = OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)

    def extract_core_angle_signal(self, sector_signal: np.ndarray,
                                   station_azimuth: float,
                                   sector_width: float = 15.0,
                                   core_width: float = 2.0) -> Tuple[np.ndarray, int]:
        """提取站点位置单角度索引的信号"""
        n_sector_angles = sector_signal.shape[1]
        sector_min = station_azimuth - sector_width
        sector_max = station_azimuth + sector_width
        sector_angles = np.linspace(sector_min, sector_max, n_sector_angles)
        center_idx = np.argmin(np.abs(sector_angles - station_azimuth))
        signal_core = sector_signal[:, center_idx]

        return signal_core, center_idx

    def load_models(self) -> bool:
        """加载模型 - 预训练模型"""
        print("\n" + "=" * 60)
        print("加载模型")
        print("=" * 60)

        print("模型类型: 预监督模型（区域感知网络）")
        self.model = CombinedActor().to(device)

        if os.path.exists(PRETRAINED_MODEL_FILE):
            self.model.load_state_dict(
                torch.load(PRETRAINED_MODEL_FILE, map_location=device)
            )
            print(f"[OK] 加载预监督模型: {PRETRAINED_MODEL_FILE}")
        else:
            print(f"[错误] 预监督模型文件不存在: {PRETRAINED_MODEL_FILE}")
            return False

        self.model.eval()
        print("[OK] 模型已设置为评估模式")

        return True

    def load_processed_data(self) -> bool:
        """加载处理数据（支持分批次加载）"""
        print("\n" + "=" * 60)
        print("加载处理数据")
        print("=" * 60)

        output_dir = os.path.dirname(PROCESSED_DATA_FILE)

        # 先检查是否有批次文件
        batch_files = sorted(glob.glob(os.path.join(output_dir, 'processed_data_batch_*.pkl')))

        if batch_files:
            # 从批次文件加载数据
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

            # 尝试加载元数据
            if os.path.exists(PROCESSED_DATA_FILE):
                try:
                    with open(PROCESSED_DATA_FILE, 'rb') as f:
                        meta_only = pickle.load(f)
                        metadata = meta_only.get('metadata', {})
                except:
                    pass

            self.processed_data = all_data
            self.normalization = metadata.get('normalization', {})
            print(f"[OK] 加载处理数据: {len(all_data)} 条 (从 {len(batch_files)} 个批次文件)")

        else:
            # 没有批次文件，从单文件加载
            if not os.path.exists(PROCESSED_DATA_FILE):
                print(f"[错误] 处理数据文件不存在: {PROCESSED_DATA_FILE}")
                return False

            try:
                with open(PROCESSED_DATA_FILE, 'rb') as f:
                    data_dict = pickle.load(f)

                self.processed_data = data_dict.get('data', [])
                self.normalization = data_dict.get('normalization', {})
                print(f"[OK] 加载 {len(self.processed_data)} 条数据")

            except Exception as e:
                print(f"[错误] 数据加载失败: {e}")
                return False

        # 如果没有归一化参数，计算默认值
        if not self.normalization:
            print("[警告] 无归一化参数，将使用默认值")
            self.normalization = {
                'signal_mean': 0.0,
                'signal_std': 1.0,
                'feature_mean_by_type': {'A': np.zeros(18), 'B': np.zeros(18), 'C': np.zeros(16)},
                'feature_std_by_type': {'A': np.ones(18), 'B': np.ones(18), 'C': np.ones(16)},
            }

        # 统计站点分布
        station_counts = {}
        for record in self.processed_data:
            station = record.get('station_name', '未知')
            station_counts[station] = station_counts.get(station, 0) + 1

        print("站点分布:")
        for station, count in sorted(station_counts.items()):
            print(f"  {station}: {count} 条")

        # 统计区域分布
        region_counts = {}
        for record in self.processed_data:
            region = record.get('region_code', 'A')
            region_counts[region] = region_counts.get(region, 0) + 1

        print("\n区域分布:")
        for region in 'ABCDE':
            if region in region_counts:
                print(f"  {region}区: {region_counts[region]} 条")

        return True

    def get_station_region(self, station_name: str) -> str:
        """获取站点所属区域码（A~E，与训练时的 region_code 保持一致）"""
        # 优先从 processed_data 记录读取（FeatureFusion_04 写入的 region_code 字段）
        for record in self.processed_data:
            if record.get('station_name') == station_name:
                code = record.get('region_code')
                if code:
                    return code
                break
        # 回退：查五区域划分配置
        sector_cfg = TRAINING_STATION_SECTORS.get(station_name, {})
        return sector_cfg.get('region_code', 'A')

    def get_station_type(self, station_name: str) -> str:
        """获取站点数据类型（A/B/C）"""
        for record in self.processed_data:
            if record.get('station_name') == station_name:
                stype = record.get('station_type')
                if stype:
                    return stype
                break
        if station_name in STATIONS:
            return STATIONS[station_name].get('station_type', 'A')
        return 'A'  # 默认A型

    def inference_single(self, record: Dict, refine_threshold: float = 0.1) -> Dict:
        """
        单样本混合推理（使用站点位置单角度信号）

        Args:
            record: 数据记录
            refine_threshold: k值精调阈值（误差超过此比例时精调）

        Returns:
            反演结果字典
        """
        # 提取数据
        signal = record.get('sector_signal')
        features = record.get('station_features')
        distances = record.get('distances')
        station_dist = record.get('station_distance', 3.0)
        station_azimuth = record.get('station_azimuth', 150.0)
        station_name = record.get('station_name', '')
        time = record.get('time')

        # 真实PM来源：processed_data 中无 PM25/PM10 顶层字段，
        # 真实值存于 station_features（索引0=PM25，索引1=PM10），与 PseudoLabelGenerator_05 一致
        true_pm25 = 50.0
        true_pm10 = 80.0
        if features is not None and len(features) >= 2:
            if not np.isnan(features[0]):
                true_pm25 = float(features[0])
            if not np.isnan(features[1]):
                true_pm10 = float(features[1])

        # 获取区域编码和站点类型（region_code 为 FeatureFusion_04 写入的字段）
        region_code = record.get('region_code') or self.get_station_region(station_name)
        station_type = record.get('station_type') or self.get_station_type(station_name)

        # 检查数据完整性
        if signal is None or features is None or distances is None:
            return None

        # 归一化（处理NaN值，与PretrainModel_06.py一致）
        signal_mean = self.normalization.get('signal_mean', 0)
        signal_std = self.normalization.get('signal_std', 1)

        # 按站点类型获取归一化参数
        feature_mean_by_type = self.normalization.get('feature_mean_by_type', {})
        feature_std_by_type = self.normalization.get('feature_std_by_type', {})

        feature_mean = feature_mean_by_type.get(station_type, np.zeros(len(features)))
        feature_std = feature_std_by_type.get(station_type, np.ones(len(features)))

        # 处理NaN值后再归一化
        signal_clean = np.nan_to_num(signal, nan=0.0)
        signal_norm = (signal_clean - signal_mean) / max(signal_std, 1e-6)
        features_norm = (features - feature_mean) / np.maximum(feature_std, 1e-6)

        signal_tensor = torch.FloatTensor(signal_norm).to(device)
        features_tensor = torch.FloatTensor(features_norm).to(device)

        # 神经网络推理（区域感知+类型感知）
        with torch.no_grad():
            # 新网络需要传递列表形式的数据
            mu = self.model(
                [signal_tensor],           # list of tensors
                [features_tensor],         # list of tensors
                [region_code],             # list of region codes
                [station_type]             # list of station types
            )

        # 转换为物理参数
        S_pred = mu[0, 0].item() * (S_MAX - S_MIN) / 2 + (S_MAX + S_MIN) / 2
        k_pm25_pred = mu[0, 1].item() * (K_PM25_MAX - K_PM25_MIN) / 2 + (K_PM25_MAX + K_PM25_MIN) / 2
        k_pm10_pred = mu[0, 2].item() * (K_PM10_MAX - K_PM10_MIN) / 2 + (K_PM10_MAX + K_PM10_MIN) / 2

        # 参数边界约束
        S_pred = np.clip(S_pred, S_MIN, S_MAX)
        k_pm25_pred = np.clip(k_pm25_pred, K_PM25_MIN, K_PM25_MAX)
        k_pm10_pred = np.clip(k_pm10_pred, K_PM10_MIN, K_PM10_MAX)

        # ===== Fernald反演（使用站点位置单角度信号）=====
        # 提取站点方位角对应的单角度信号（而非整个扇形±15°平均）
        # 物理意义：站点PM测量在站点位置，反演信号也应精确对应该位置
        if station_azimuth is not None:
            signal_core, core_idx = self.extract_core_angle_signal(
                signal, station_azimuth, sector_width=15.0
            )
            # 处理单角度信号中的NaN（该角度可能被遮挡）
            signal_for_inversion = np.nan_to_num(signal_core, nan=0.0)
        else:
            # 如果没有站点方位角信息，fallback到扇形平均（使用nanmean）
            signal_for_inversion = np.nanmean(signal, axis=1)
            # 填充全NaN行
            nan_rows = np.isnan(signal_for_inversion)
            if np.any(nan_rows):
                valid_mean = signal_for_inversion[~nan_rows]
                if len(valid_mean) > 0:
                    fill_value = np.min(valid_mean[valid_mean > 1e-10])
                else:
                    fill_value = 1e-10
                signal_for_inversion[nan_rows] = fill_value

        # 站点距离门索引
        station_idx = self.fernald.get_station_idx(distances, station_dist)

        try:
            # 执行Fernald反演（使用站点位置单角度信号）
            alpha_profile, info = self.fernald.run_inversion(
                signal_for_inversion, distances, S_pred, k_pm25_pred, station_idx, true_pm25
            )

            alpha_site = info['alpha_site']

        except Exception as e:
            # 反演失败时返回None
            return None

        # ===== k值精调 =====
        # PM2.5精调
        pm25_initial = alpha_site * 1000.0 / k_pm25_pred
        pm25_error = abs(pm25_initial - true_pm25) / max(true_pm25, 5.0)

        k_pm25_final = k_pm25_pred
        refined_pm25 = False

        if pm25_error >= refine_threshold and true_pm25 > 0:
            # 反推最优k值（防止除零）
            k_pm25_refined = alpha_site * 1000.0 / max(true_pm25, 1.0)
            k_pm25_refined = np.clip(k_pm25_refined, K_PM25_MIN * 0.5, K_PM25_MAX * 1.5)
            k_pm25_final = k_pm25_refined
            refined_pm25 = True

        # PM10精调
        pm10_initial = alpha_site * 1000.0 / k_pm10_pred
        pm10_error = abs(pm10_initial - true_pm10) / max(true_pm10, 10.0)

        k_pm10_final = k_pm10_pred
        refined_pm10 = False

        if pm10_error >= refine_threshold and true_pm10 > 0:
            # 反推最优k值（防止除零）
            k_pm10_refined = alpha_site * 1000.0 / max(true_pm10, 1.0)
            k_pm10_refined = np.clip(k_pm10_refined, K_PM10_MIN * 0.5, K_PM10_MAX * 1.5)
            # 物理约束：k_pm10 ≤ k_pm25 × 0.85（与config.py文档一致）
            if k_pm10_refined > k_pm25_final * 0.85:
                k_pm10_refined = k_pm25_final * 0.85
            k_pm10_final = k_pm10_refined
            refined_pm10 = True

        # ===== 最终浓度计算 =====
        pm25_final = alpha_site * 1000.0 / k_pm25_final
        pm10_final = alpha_site * 1000.0 / k_pm10_final

        # 计算误差
        pm25_mae = abs(pm25_final - true_pm25)
        pm10_mae = abs(pm10_final - true_pm10)
        pm25_rel_error = pm25_mae / max(true_pm25, 5.0)
        pm10_rel_error = pm10_mae / max(true_pm10, 10.0)

        # 构建结果
        result = {
            'time': time,
            'station_name': station_name,
            'region': self.get_station_region(station_name),
            'model_type': self.model_type,

            # 真实值
            'true_pm25': true_pm25,
            'true_pm10': true_pm10,

            # 预测参数
            'S': S_pred,
            'k_pm25_initial': k_pm25_pred,
            'k_pm25_final': k_pm25_final,
            'k_pm10_initial': k_pm10_pred,
            'k_pm10_final': k_pm10_final,

            # Fernald反演信息
            'alpha_site': alpha_site,
            'alpha_ref': info['alpha_ref'],
            'ref_dist': info['ref_dist'],
            'station_idx': station_idx,

            # 预测浓度
            'pm25_initial': pm25_initial,
            'pm25_final': pm25_final,
            'pm10_initial': pm10_initial,
            'pm10_final': pm10_final,

            # 误差
            'pm25_mae': pm25_mae,
            'pm10_mae': pm10_mae,
            'pm25_rel_error': pm25_rel_error,
            'pm10_rel_error': pm10_rel_error,

            # 精调标志
            'refined_pm25': refined_pm25,
            'refined_pm10': refined_pm10,
        }

        return result

    def run_batch_inference(self, stations: List[str] = None) -> List[Dict]:
        """
        批量推理

        Args:
            stations: 要处理的站点列表（默认处理所有省控站点）
        """
        print("\n" + "=" * 60)
        print("批量混合推理")
        print("=" * 60)

        # 默认处理省控站点
        if stations is None:
            stations = list(STATIONS.keys())

        print(f"目标站点: {stations}")

        # 过滤数据
        target_data = [
            d for d in self.processed_data
            if d.get('station_name') in stations
        ]

        print(f"待处理数据: {len(target_data)} 条")

        # 单角度信号提取统计
        single_angle_count = 0
        fallback_count = 0

        self.inversion_results = []
        fail_count = 0

        for record in tqdm(target_data, desc="混合推理"):
            # 检查是否有站点方位角信息（用于单角度提取）
            has_azimuth = record.get('station_azimuth') is not None

            result = self.inference_single(record)

            if result is not None:
                self.inversion_results.append(result)
                if has_azimuth:
                    single_angle_count += 1
                else:
                    fallback_count += 1
            else:
                fail_count += 1

        print(f"[OK] 成功: {len(self.inversion_results)} 条")
        if fail_count > 0:
            print(f"[警告] 失败: {fail_count} 条")

        # 输出单角度提取统计
        print(f"\n[单角度信号统计]")
        print(f"  使用站点位置单角度信号: {single_angle_count} 条 ({single_angle_count/len(self.inversion_results)*100:.1f}%)")
        if fallback_count > 0:
            print(f"  Fallback扇形平均: {fallback_count} 条 ({fallback_count/len(self.inversion_results)*100:.1f}%)")

        return self.inversion_results

    def time_series_analysis(self) -> Dict:
        """时序分析"""
        print("\n" + "=" * 60)
        print("时序分析")
        print("=" * 60)

        if not self.inversion_results:
            print("[警告] 无反演结果")
            return {}

        # 按站点分组
        results_by_station = {}
        for r in self.inversion_results:
            station = r['station_name']
            if station not in results_by_station:
                results_by_station[station] = []
            results_by_station[station].append(r)

        # 按时间排序
        for station, results in results_by_station.items():
            results.sort(key=lambda x: x['time'])

        # 分析统计
        analysis = {
            'overall': self._analyze_overall(),
            'by_station': {},
            'by_time_period': {},
            'by_concentration_range': {},
        }

        # 各站点分析
        for station, results in results_by_station.items():
            analysis['by_station'][station] = self._analyze_station(results)

        # 时段分析
        analysis['by_time_period'] = self._analyze_time_periods()

        # 浓度段分析
        analysis['by_concentration_range'] = self._analyze_concentration_ranges()

        return analysis

    def _analyze_overall(self) -> Dict:
        """整体统计"""
        pm25_maes = [r['pm25_mae'] for r in self.inversion_results]
        pm10_maes = [r['pm10_mae'] for r in self.inversion_results]
        pm25_rel_errors = [r['pm25_rel_error'] for r in self.inversion_results]
        pm10_rel_errors = [r['pm10_rel_error'] for r in self.inversion_results]

        # R²计算
        true_pm25 = np.array([r['true_pm25'] for r in self.inversion_results])
        pred_pm25 = np.array([r['pm25_final'] for r in self.inversion_results])
        true_pm10 = np.array([r['true_pm10'] for r in self.inversion_results])
        pred_pm10 = np.array([r['pm10_final'] for r in self.inversion_results])

        pm25_r2 = self._calculate_r2(true_pm25, pred_pm25)
        pm10_r2 = self._calculate_r2(true_pm10, pred_pm10)

        # 精调统计
        refined_pm25_count = sum(1 for r in self.inversion_results if r['refined_pm25'])
        refined_pm10_count = sum(1 for r in self.inversion_results if r['refined_pm10'])

        return {
            'sample_count': len(self.inversion_results),
            'pm25_mae': np.mean(pm25_maes),
            'pm25_mae_median': np.median(pm25_maes),
            'pm25_rel_error': np.mean(pm25_rel_errors) * 100,
            'pm25_r2': pm25_r2,
            'pm10_mae': np.mean(pm10_maes),
            'pm10_mae_median': np.median(pm10_maes),
            'pm10_rel_error': np.mean(pm10_rel_errors) * 100,
            'pm10_r2': pm10_r2,
            'refined_pm25_count': refined_pm25_count,
            'refined_pm10_count': refined_pm10_count,
            'refined_pm25_pct': refined_pm25_count / len(self.inversion_results) * 100,
            'refined_pm10_pct': refined_pm10_count / len(self.inversion_results) * 100,
        }

    def _analyze_station(self, results: List[Dict]) -> Dict:
        """单站点统计"""
        pm25_maes = [r['pm25_mae'] for r in results]
        pm10_maes = [r['pm10_mae'] for r in results]
        pm25_rel_errors = [r['pm25_rel_error'] for r in results]
        pm10_rel_errors = [r['pm10_rel_error'] for r in results]

        true_pm25 = np.array([r['true_pm25'] for r in results])
        pred_pm25 = np.array([r['pm25_final'] for r in results])
        true_pm10 = np.array([r['true_pm10'] for r in results])
        pred_pm10 = np.array([r['pm10_final'] for r in results])

        # S值统计
        S_values = [r['S'] for r in results]

        # k值统计
        k_pm25_initial = [r['k_pm25_initial'] for r in results]
        k_pm25_final = [r['k_pm25_final'] for r in results]
        k_pm10_initial = [r['k_pm10_initial'] for r in results]
        k_pm10_final = [r['k_pm10_final'] for r in results]

        # 精调统计
        refined_pm25_count = sum(1 for r in results if r['refined_pm25'])
        refined_pm10_count = sum(1 for r in results if r['refined_pm10'])
        refined_pm25_pct = refined_pm25_count / len(results) * 100
        refined_pm10_pct = refined_pm10_count / len(results) * 100

        # k值精调幅度（平均变化比例）
        k_pm25_change_pct = np.mean([
            abs(r['k_pm25_final'] - r['k_pm25_initial']) / r['k_pm25_initial'] * 100
            for r in results if r['refined_pm25']
        ]) if refined_pm25_count > 0 else 0

        k_pm10_change_pct = np.mean([
            abs(r['k_pm10_final'] - r['k_pm10_initial']) / r['k_pm10_initial'] * 100
            for r in results if r['refined_pm10']
        ]) if refined_pm10_count > 0 else 0

        return {
            'sample_count': len(results),
            'pm25_mae': np.mean(pm25_maes),
            'pm25_mae_median': np.median(pm25_maes),
            'pm25_rel_error': np.mean(pm25_rel_errors) * 100,
            'pm25_r2': self._calculate_r2(true_pm25, pred_pm25),
            'pm10_mae': np.mean(pm10_maes),
            'pm10_mae_median': np.median(pm10_maes),
            'pm10_rel_error': np.mean(pm10_rel_errors) * 100,
            'pm10_r2': self._calculate_r2(true_pm10, pred_pm10),
            'S_mean': np.mean(S_values),
            'S_std': np.std(S_values),
            'S_range': [min(S_values), max(S_values)],
            'k_pm25_mean': np.mean(k_pm25_final),
            'k_pm25_std': np.std(k_pm25_final),
            'k_pm10_mean': np.mean(k_pm10_final),
            'k_pm10_std': np.std(k_pm10_final),
            'refined_pm25_count': refined_pm25_count,
            'refined_pm10_count': refined_pm10_count,
            'refined_pm25_pct': refined_pm25_pct,
            'refined_pm10_pct': refined_pm10_pct,
            'k_pm25_change_pct': k_pm25_change_pct,
            'k_pm10_change_pct': k_pm10_change_pct,
            'pm25_error_below_10_pct': sum(1 for e in pm25_rel_errors if e < 0.1) / len(results) * 100,
            'pm10_error_below_10_pct': sum(1 for e in pm10_rel_errors if e < 0.1) / len(results) * 100,
        }

    def _analyze_time_periods(self) -> Dict:
        """时段分析"""
        # 时段划分
        period_defs = {
            '夜间(00-06)': range(0, 6),
            '早高峰(07-09)': range(7, 10),
            '白天(10-16)': range(10, 17),
            '晚高峰(17-19)': range(17, 20),
            '夜间前期(20-23)': range(20, 24),
        }

        period_stats = {}

        for period_name, hours in period_defs.items():
            period_results = [
                r for r in self.inversion_results
                if r['time'].hour in hours
            ]

            if period_results:
                pm25_rel_errors = [r['pm25_rel_error'] for r in period_results]
                pm10_rel_errors = [r['pm10_rel_error'] for r in period_results]

                period_stats[period_name] = {
                    'count': len(period_results),
                    'pm25_rel_error': np.mean(pm25_rel_errors) * 100,
                    'pm10_rel_error': np.mean(pm10_rel_errors) * 100,
                    'pm25_mae': np.mean([r['pm25_mae'] for r in period_results]),
                    'pm10_mae': np.mean([r['pm10_mae'] for r in period_results]),
                }

        return period_stats

    def _analyze_concentration_ranges(self) -> Dict:
        """浓度段分析"""
        # 浓度段划分
        conc_defs = [
            (0, 35, '优(<35)'),
            (35, 75, '良(35-75)'),
            (75, 115, '轻污染(75-115)'),
            (115, 150, '中污染(115-150)'),
            (150, 500, '重污染(>150)'),
        ]

        conc_stats = {}

        for low, high, name in conc_defs:
            range_results = [
                r for r in self.inversion_results
                if low <= r['true_pm25'] < high
            ]

            if range_results:
                pm25_rel_errors = [r['pm25_rel_error'] for r in range_results]
                pm10_rel_errors = [r['pm10_rel_error'] for r in range_results]

                conc_stats[name] = {
                    'count': len(range_results),
                    'pm25_rel_error': np.mean(pm25_rel_errors) * 100,
                    'pm10_rel_error': np.mean(pm10_rel_errors) * 100,
                    'pm25_mae': np.mean([r['pm25_mae'] for r in range_results]),
                    'pm10_mae': np.mean([r['pm10_mae'] for r in range_results]),
                    'pm25_range': [low, high],
                }

        return conc_stats

    def _calculate_r2(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """计算R²"""
        if len(y_true) < 2:
            return 0.0
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        return 1 - ss_res / ss_tot

    def generate_visualization(self):
        """生成可视化图表"""
        print("\n生成可视化图表...")

        if not self.inversion_results:
            print("[警告] 无数据可可视化")
            return

        # 创建多子图
        fig = plt.figure(figsize=(20, 16))

        # ===== 1. PM2.5时序对比 =====
        ax1 = plt.subplot(3, 2, 1)
        self._plot_time_series(ax1, 'PM2.5')

        # ===== 2. PM10时序对比 =====
        ax2 = plt.subplot(3, 2, 2)
        self._plot_time_series(ax2, 'PM10')

        # ===== 3. PM2.5误差演变 =====
        ax3 = plt.subplot(3, 2, 3)
        self._plot_error_evolution(ax3, 'PM2.5')

        # ===== 4. PM10误差演变 =====
        ax4 = plt.subplot(3, 2, 4)
        self._plot_error_evolution(ax4, 'PM10')

        # ===== 5. 时段误差对比 =====
        ax5 = plt.subplot(3, 2, 5)
        self._plot_period_comparison(ax5)

        # ===== 6. 浓度段误差对比 =====
        ax6 = plt.subplot(3, 2, 6)
        self._plot_concentration_comparison(ax6)

        plt.suptitle(f'省控站点PM浓度反演时序分析 (模型: {self.model_type})', fontsize=16, fontweight='bold')
        plt.tight_layout()

        # 保存
        output_path = os.path.join(self.output_dir, f'time_series_analysis_{self.model_type}.png')
        plt.savefig(output_path, dpi=200, bbox_inches='tight')
        plt.close()

        print(f"[OK] 时序分析图已保存: {output_path}")

    def _plot_time_series(self, ax, pollutant: str):
        """绘制时序对比图"""
        # 按时间排序
        sorted_results = sorted(self.inversion_results, key=lambda x: x['time'])

        # 键名映射：PM2.5 -> pm25, PM10 -> pm10（去掉点号）
        key_map = {'PM2.5': 'pm25', 'PM10': 'pm10'}
        key_suffix = key_map.get(pollutant, pollutant.lower().replace('.', ''))

        times = [r['time'] for r in sorted_results]
        true_vals = [r[f'true_{key_suffix}'] for r in sorted_results]
        pred_vals = [r[f'{key_suffix}_final'] for r in sorted_results]

        # 按站点分组绘制
        stations = set(r['station_name'] for r in sorted_results)

        for station in stations:
            station_results = [r for r in sorted_results if r['station_name'] == station]
            station_times = [r['time'] for r in station_results]
            station_true = [r[f'true_{key_suffix}'] for r in station_results]
            station_pred = [r[f'{key_suffix}_final'] for r in station_results]

            ax.plot(station_times, station_true, 'o-', label=f'{station}真实', markersize=3, alpha=0.7)
            ax.plot(station_times, station_pred, 'x--', label=f'{station}预测', markersize=3, alpha=0.7)

        ax.set_xlabel('时间')
        ax.set_ylabel(f'{pollutant}浓度 (μg/m³)')
        ax.set_title(f'{pollutant}时序对比：真实vs预测')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H'))
        ax.tick_params(axis='x', rotation=45)

    def _plot_error_evolution(self, ax, pollutant: str):
        """绘制误差演变图"""
        sorted_results = sorted(self.inversion_results, key=lambda x: x['time'])

        # 键名映射：PM2.5 -> pm25, PM10 -> pm10（去掉点号）
        key_map = {'PM2.5': 'pm25', 'PM10': 'pm10'}
        key_suffix = key_map.get(pollutant, pollutant.lower().replace('.', ''))

        times = [r['time'] for r in sorted_results]
        rel_errors = [r[f'{key_suffix}_rel_error'] * 100 for r in sorted_results]

        # 按站点绘制
        stations = set(r['station_name'] for r in sorted_results)
        colors = {'东阳环保大楼': 'blue', '广厦学院': 'green'}

        for station in stations:
            station_results = [r for r in sorted_results if r['station_name'] == station]
            station_times = [r['time'] for r in station_results]
            station_errors = [r[f'{key_suffix}_rel_error'] * 100 for r in station_results]

            ax.plot(station_times, station_errors, 'o-',
                   label=station, color=colors.get(station, 'gray'),
                   markersize=4, alpha=0.7)

        # 添加10%阈值线
        ax.axhline(y=10, color='red', linestyle='--', label='10%阈值', alpha=0.5)

        ax.set_xlabel('时间')
        ax.set_ylabel('相对误差 (%)')
        ax.set_title(f'{pollutant}误差演变')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H'))
        ax.tick_params(axis='x', rotation=45)

    def _plot_period_comparison(self, ax):
        """绘制时段误差对比"""
        period_stats = self._analyze_time_periods()

        periods = list(period_stats.keys())
        pm25_errors = [period_stats[p]['pm25_rel_error'] for p in periods]
        pm10_errors = [period_stats[p]['pm10_rel_error'] for p in periods]

        x = range(len(periods))
        width = 0.35

        bars1 = ax.bar([i - width/2 for i in x], pm25_errors, width, label='PM2.5', color='steelblue')
        bars2 = ax.bar([i + width/2 for i in x], pm10_errors, width, label='PM10', color='coral')

        ax.set_xlabel('时段')
        ax.set_ylabel('平均相对误差 (%)')
        ax.set_title('各时段误差对比')
        ax.set_xticks(x)
        ax.set_xticklabels(periods, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        # 添加数值标签
        for bar in bars1:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)

    def _plot_concentration_comparison(self, ax):
        """绘制浓度段误差对比"""
        conc_stats = self._analyze_concentration_ranges()

        conc_ranges = list(conc_stats.keys())
        pm25_errors = [conc_stats[c]['pm25_rel_error'] for c in conc_ranges]
        counts = [conc_stats[c]['count'] for c in conc_ranges]

        bars = ax.bar(conc_ranges, pm25_errors, color='steelblue', alpha=0.7)

        ax.set_xlabel('PM2.5浓度段')
        ax.set_ylabel('平均相对误差 (%)')
        ax.set_title('各浓度段误差对比')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3, axis='y')

        # 添加样本数标注
        for i, (bar, count) in enumerate(zip(bars, counts)):
            height = bar.get_height()
            ax.annotate(f'{height:.1f}%\n(n={count})',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)

    def print_statistics(self, analysis: Dict):
        """打印统计报告"""
        print("\n" + "=" * 60)
        print("反演统计报告")
        print("=" * 60)

        overall = analysis.get('overall', {})

        print("\n【整体统计】")
        print(f"  样本数: {overall.get('sample_count', 0)}")
        print(f"  PM2.5: MAE={overall.get('pm25_mae', 0):.2f} μg/m³, "
              f"相对误差={overall.get('pm25_rel_error', 0):.2f}%, "
              f"R²={overall.get('pm25_r2', 0):.4f}")
        print(f"  PM10:  MAE={overall.get('pm10_mae', 0):.2f} μg/m³, "
              f"相对误差={overall.get('pm10_rel_error', 0):.2f}%, "
              f"R²={overall.get('pm10_r2', 0):.4f}")
        print(f"  k值精调比例: PM2.5={overall.get('refined_pm25_pct', 0):.1f}%, "
              f"PM10={overall.get('refined_pm10_pct', 0):.1f}%")

        print("\n【各站点统计】")
        for station, stats in analysis.get('by_station', {}).items():
            print(f"\n  {station}:")
            print(f"    PM2.5: MAE={stats.get('pm25_mae', 0):.2f}, "
                  f"误差={stats.get('pm25_rel_error', 0):.2f}%, "
                  f"R²={stats.get('pm25_r2', 0):.4f}")
            print(f"    PM10:  MAE={stats.get('pm10_mae', 0):.2f}, "
                  f"误差={stats.get('pm10_rel_error', 0):.2f}%, "
                  f"R²={stats.get('pm10_r2', 0):.4f}")
            print(f"    S值: 均值={stats.get('S_mean', 0):.1f} sr, "
                  f"标准差={stats.get('S_std', 0):.1f} sr")
            print(f"    k值: PM2.5均值={stats.get('k_pm25_mean', 0):.2f} m²/g, "
                  f"PM10均值={stats.get('k_pm10_mean', 0):.2f} m²/g")
            print(f"    k值精调比例: PM2.5={stats.get('refined_pm25_pct', 0):.1f}% "
                  f"(n={stats.get('refined_pm25_count', 0)}), "
                  f"PM10={stats.get('refined_pm10_pct', 0):.1f}% "
                  f"(n={stats.get('refined_pm10_count', 0)})")
            print(f"    k值精调幅度: PM2.5平均变化={stats.get('k_pm25_change_pct', 0):.1f}%, "
                  f"PM10平均变化={stats.get('k_pm10_change_pct', 0):.1f}%")
            print(f"    误差<10%比例: PM2.5={stats.get('pm25_error_below_10_pct', 0):.1f}%, "
                  f"PM10={stats.get('pm10_error_below_10_pct', 0):.1f}%")

        print("\n【时段统计】")
        for period, stats in analysis.get('by_time_period', {}).items():
            print(f"  {period}: n={stats.get('count', 0)}, "
                  f"PM2.5误差={stats.get('pm25_rel_error', 0):.2f}%, "
                  f"PM10误差={stats.get('pm10_rel_error', 0):.2f}%")

        print("\n【浓度段统计】")
        for conc_range, stats in analysis.get('by_concentration_range', {}).items():
            print(f"  {conc_range}: n={stats.get('count', 0)}, "
                  f"PM2.5误差={stats.get('pm25_rel_error', 0):.2f}%")

    def save_results(self):
        """保存反演结果"""
        if not self.inversion_results:
            print("[警告] 无结果可保存")
            return

        # 转换为DataFrame
        df = pd.DataFrame(self.inversion_results)

        # 时间列格式化
        df['time'] = df['time'].apply(lambda x: x.strftime('%Y-%m-%d %H:%M') if hasattr(x, 'strftime') else str(x))

        # 保存CSV
        output_file = INVERSION_PARAMS_FILE.replace('.csv', f'_hybrid_{self.model_type}.csv')
        df.to_csv(output_file, index=False, encoding='utf-8-sig')

        print(f"\n[OK] 结果已保存: {output_file}")
        print(f"     共 {len(df)} 条记录")

    def run_full_pipeline(self, stations: List[str] = None) -> Dict:
        """运行完整推理流程"""
        print("\n" + "=" * 60)
        print(f"混合推理流水线 (模型类型: 预监督模型)")
        print("=" * 60)
        print("\n[特性说明]:")
        print("  - 网络架构: 区域感知+类型感知（与PretrainModel_06一致）")
        print("  - 信号提取: 使用站点位置单角度信号")
        print("  - k值约束: k_pm10 ≤ k_pm25 × 0.85")
        print("  - 分批次加载: 支持processed_data_batch_*.pkl")

        # 1. 加载模型
        if not self.load_models():
            return {}

        # 2. 加载数据
        if not self.load_processed_data():
            return {}

        # 3. 批量推理
        self.run_batch_inference(stations)

        # 4. 时序分析
        analysis = self.time_series_analysis()

        # 5. 打印统计
        self.print_statistics(analysis)

        # 6. 生成可视化
        self.generate_visualization()

        # 7. 保存结果
        self.save_results()

        return analysis


# ==================== 主程序 ====================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("HybridInference_08 混合推理模块")
    print("=" * 60)

    # 创建推理器（默认使用预监督模型）
    inferencer = HybridInferencer(model_type='pretrain')

    # 运行推理（默认处理训练站点）
    # 可通过参数指定站点列表，如 stations=['03康鹏化学', '12建橙新材']
    analysis = inferencer.run_full_pipeline()

    print("\n" + "=" * 60)
    print("推理完成!")
    print("=" * 60)