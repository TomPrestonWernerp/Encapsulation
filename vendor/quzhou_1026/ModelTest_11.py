#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
模型测试模块 - 端到端反演流水线

功能：
  利用【1数据/1雷达数据/3测试数据】的雷达原始数据与对应时段的微站监测数据，
  模拟实际浓度反演过程进行模型测试。

单个扫描周期的处理流程：
  1. 加载雷达原始 JSON（250距离门 × 500角度门）
  2. 信号校正（使用训练阶段标定的 calibration_params.pkl + blocked_angles.json）
  3. 与5个训练站点的空气质量/气象数据做特征融合（归一化参数取自训练阶段保存结果）
  4. 区域感知网络基础参数预测（pretrained_combined.pth）
  5. 五区域混合精调（由站点真实PM反推k值）
  6. 逐角度参数融合 → 角度平滑 → 物理约束 → Fernald 网格化浓度反演
  7. 保存该帧反演结果（消光系数 / PM2.5 / PM10）
  然后进入下一个扫描周期。

全部帧处理完毕后，进行站点反演效果统计分析（训练站点 + 验证站点），
统计指标包括 相对误差(MRE) / MAE / RMSE / R²。

设计说明：
  - 反演内核复用 GridInversion_09.GridInverter（精调/融合/平滑/约束/网格计算完全一致）
  - 雷达加载、信号校正、扇形提取、特征构建复用 FeatureFusion_04 的组件
  - 遮挡角度、标定参数、归一化参数、预测模型均取训练阶段已生成的产物

输出（4测试结果/模型测试/）：
  YYYYMMDD/HHMMSS_inversion.json  逐帧反演结果
                                  （格式参照 0说明文档/20251116000742_inversion.json）
  model_test_summary.csv          逐帧参数汇总
  station_eval.csv                站点反演效果统计（训练站点+验证站点）
"""
import os
import io
import json
import pickle
import gc
import contextlib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from tqdm import tqdm

# 导入全局配置
from config import (
    TESTING_DATA_DIR, TEST_RESULTS_DIR, PROCESSED_DATA_FILE,
    TRAINING_STATIONS_DIR, VALIDATION_STATIONS_DIR, METEOROLOGY_SOURCE_STATION,
    STATIONS, VALIDATION_STATIONS, TRAINING_STATION_SECTORS,
    DISTANCE_GATES,
    BLOCKED_ANGLES_FILE, CALIBRATION_PARAMS_FILE, PRETRAINED_MODEL_FILE,
)

# 复用特征融合组件（雷达加载 / 信号校正 / 扇形提取 / 特征构建）
from FeatureFusion_04 import (
    RadarDataLoader, RadarSignalCorrector, SectorSignalExtractor, get_feature_builder
)

# 复用网格化反演组件（精调内核 / 网络 / 五区域常量）
from GridInversion_09 import (
    GridInverter, REGION_CODES, STATION_OF_REGION, REGION_OF_STATION
)

# 输出目录
MODEL_TEST_DIR = os.path.join(TEST_RESULTS_DIR, '模型测试')
os.makedirs(MODEL_TEST_DIR, exist_ok=True)


def check_training_artifacts() -> bool:
    """
    校验模型测试所需的训练阶段产物是否齐全

    遮挡角度、标定参数、归一化参数、预测模型都必须取自训练阶段已生成的结果。
    这些文件缺失时下游组件会「静默降级」——遮挡掩膜变成空列表、归一化退化为
    zeros/ones——反演仍能跑完，但结果不可信。故此处显式检查并终止。

    Returns:
        True 表示全部就绪
    """
    print("\n" + "=" * 60)
    print("校验训练阶段产物")
    print("=" * 60)

    required = [
        (BLOCKED_ANGLES_FILE, '遮挡角度', 'BlockedAngleAnalysis_02.py'),
        (CALIBRATION_PARAMS_FILE, '雷达标定参数', 'DataCorrection_03.py'),
        (PROCESSED_DATA_FILE, '训练归一化参数', 'FeatureFusion_04.py'),
        (PRETRAINED_MODEL_FILE, '预监督模型', 'PretrainModel_06.py'),
    ]

    missing = []
    for path, label, producer in required:
        if os.path.exists(path):
            print(f"  [OK] {label}: {path}")
        else:
            print(f"  [缺失] {label}: {path}")
            print(f"         请先运行 {producer}")
            missing.append(label)

    if missing:
        print(f"\n[错误] 训练阶段产物不完整，缺少: {', '.join(missing)}")
        print("       继续运行会导致对应环节静默降级，结果不可信，故终止。")
        return False

    # 文件存在但遮挡列表为空，同样属于「静默失效」，一并拦截
    try:
        with open(BLOCKED_ANGLES_FILE, 'r', encoding='utf-8') as f:
            blocked = json.load(f).get('blocked_angles', []) or []
        if len(blocked) == 0:
            print("  [错误] blocked_angles.json 中 blocked_angles 为空，"
                  "遮挡掩膜将完全不生效")
            return False
        print(f"  [OK] 遮挡角度数量: {len(blocked)}")
    except Exception as e:
        print(f"  [错误] blocked_angles.json 解析失败: {e}")
        return False

    print("[OK] 训练阶段产物校验通过")
    return True


class ModelTester(GridInverter):
    """
    端到端模型测试器

    继承 GridInverter 以复用其五区域精调与网格反演内核，
    并重写数据来源（测试期雷达 + 训练阶段归一化参数 + 逐帧落盘）。
    """

    def __init__(self, start_time: Optional[datetime] = None,
                 end_time: Optional[datetime] = None):
        """
        Args:
            start_time: 测试开始时间（含）
            end_time: 测试结束时间（含）
        """
        super().__init__(model_type='pretrain')

        # 输出目录改为 4测试结果/模型测试
        self.output_dir = MODEL_TEST_DIR
        os.makedirs(self.output_dir, exist_ok=True)

        self.start_time = start_time
        self.end_time = end_time

        # ===== 雷达数据加载（测试期目录）=====
        self.radar_loader = RadarDataLoader(TESTING_DATA_DIR)

        # ===== 信号校正器（训练阶段标定参数 + 遮挡角度）=====
        print("\n初始化信号校正器（使用训练阶段标定结果）...")
        try:
            self.corrector = RadarSignalCorrector(strict_mode=True)
        except RuntimeError as e:
            print(f"\n[严重错误] 信号校正器初始化失败: {e}")
            print("          请先运行 DataCorrection_03.py 生成 calibration_params.pkl")
            raise
        self.apply_correction = True

        # 扇形区域信号提取器
        self.sector_extractor = SectorSignalExtractor()

        # ===== 站点与气象监测数据（分钟级索引）=====
        self.station_rows = {}        # {station_name: {minute: pd.Series}}
        self.meteorology_rows = {}    # 14华友钴新材料的分钟级索引
        self.station_obs_data = {}    # {station_name: DataFrame[time, PM25_obs, PM10_obs]}
        self.obs_index = {}           # {station_name: {Timestamp: (PM25, PM10)}}

        # ===== 逐帧精简统计（避免保存全部网格导致内存溢出）=====
        self.frame_stats = []

        # 每帧网格尺寸：250×500×float64 ≈ 1MB，4个网格约 4MB
        # 若全量保留 770 帧将占用约 3GB，故每帧处理完立即提取精简信息并释放

    # ==================== 训练阶段产物加载 ====================

    def load_normalization(self) -> bool:
        """
        加载训练阶段保存的归一化参数

        来源：FeatureFusion_04.py 输出的 processed_data.pkl 的 metadata.normalization
              结构为 {signal_mean, signal_std, feature_by_type{A,B,C:{mean,std,...}}}
        转换为推理所需结构 {signal_mean, signal_std, feature_mean_by_type, feature_std_by_type}
        """
        print("\n" + "=" * 60)
        print("加载训练阶段归一化参数")
        print("=" * 60)

        if not os.path.exists(PROCESSED_DATA_FILE):
            print(f"[错误] 未找到训练阶段元数据: {PROCESSED_DATA_FILE}")
            print("       请先运行 FeatureFusion_04.py 完成训练数据处理")
            return False

        try:
            with open(PROCESSED_DATA_FILE, 'rb') as f:
                meta = pickle.load(f)
        except Exception as e:
            print(f"[错误] 读取元数据失败: {e}")
            return False

        norm = meta.get('metadata', {}).get('normalization', {})
        if not norm:
            print("[错误] 元数据中无 normalization 字段")
            return False

        signal_mean = norm.get('signal_mean')
        signal_std = norm.get('signal_std')
        if signal_mean is None or signal_std is None:
            print("[错误] 缺少信号归一化参数")
            return False

        feature_mean_by_type = {}
        feature_std_by_type = {}

        # 主格式：feature_by_type（FeatureFusion_04 保存格式）
        feature_by_type = norm.get('feature_by_type', {})
        # 兼容格式：feature_mean_by_type / feature_std_by_type
        legacy_mean = norm.get('feature_mean_by_type', {})
        legacy_std = norm.get('feature_std_by_type', {})

        for stype in ['A', 'B', 'C']:
            entry = feature_by_type.get(stype)
            if entry is not None and entry.get('mean') is not None:
                feature_mean_by_type[stype] = np.array(entry['mean'], dtype=np.float64)
                feature_std_by_type[stype] = np.array(entry['std'], dtype=np.float64)
            elif stype in legacy_mean:
                feature_mean_by_type[stype] = np.array(legacy_mean[stype], dtype=np.float64)
                feature_std_by_type[stype] = np.array(legacy_std[stype], dtype=np.float64)

        if not feature_mean_by_type:
            print("[错误] 未找到任何站点类型的特征归一化参数")
            return False

        # 防止除零
        for stype in list(feature_std_by_type.keys()):
            feature_std_by_type[stype] = np.maximum(feature_std_by_type[stype], 1e-6)

        self.normalization = {
            'signal_mean': float(signal_mean),
            'signal_std': max(float(signal_std), 1e-6),
            'feature_mean_by_type': feature_mean_by_type,
            'feature_std_by_type': feature_std_by_type,
        }

        print(f"[OK] 信号归一化: mean={signal_mean:.4f}, std={signal_std:.4f}")
        for stype in ['A', 'B', 'C']:
            if stype in feature_mean_by_type:
                print(f"[OK] {stype}型特征归一化: 维度={len(feature_mean_by_type[stype])}")
        print("[说明] 归一化参数全部来自训练阶段，测试期不重新统计")

        return True

    def load_station_data(self) -> bool:
        """
        加载5个训练站点的空气质量数据与气象数据（分钟级索引）

        与 FeatureFusion_04.DataFusionPipeline.load_all_station_data 口径一致。
        """
        print("\n" + "=" * 60)
        print("加载训练站点监测数据与气象数据（分钟级时间索引）")
        print("=" * 60)

        load_errors = []

        for station_name, station_info in STATIONS.items():
            file_path = os.path.join(TRAINING_STATIONS_DIR,
                                     os.path.basename(station_info['data_file']))

            if not os.path.exists(file_path):
                load_errors.append(station_name)
                print(f"  [警告] {station_name}: 文件不存在 {file_path}")
                continue

            try:
                df = pd.read_excel(file_path, engine='openpyxl')

                # 时间列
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
                    load_errors.append(station_name)
                    print(f"  [警告] {station_name}: 未找到时间列")
                    continue

                df['time'] = pd.to_datetime(df[time_col], errors='coerce')
                df = df.dropna(subset=['time'])
                if len(df) == 0:
                    load_errors.append(station_name)
                    continue

                # 按分钟建立索引（精确到分钟，与FeatureFusion_04一致）
                time_indexed = {}
                for _, row in df.iterrows():
                    minute_time = row['time'].replace(second=0, microsecond=0)
                    time_indexed[minute_time] = row

                self.station_rows[station_name] = time_indexed
                print(f"  [OK] {station_name}: {len(time_indexed)} 个分钟级时间点")

                # 同时构造评估用的监测数据表
                obs_df = self._build_obs_dataframe(df)
                if obs_df is not None:
                    self.station_obs_data[station_name] = obs_df
                    self.obs_index[station_name] = self._build_obs_index(obs_df)

            except Exception as e:
                load_errors.append(station_name)
                print(f"  [错误] {station_name} 加载失败: {e}")

        if len(load_errors) == len(STATIONS):
            print("[错误] 所有训练站点数据加载失败")
            return False

        # 气象数据来源站点（14华友钴新材料）
        self.meteorology_rows = self.station_rows.get(METEOROLOGY_SOURCE_STATION, {})
        if self.meteorology_rows:
            print(f"  [OK] 气象数据来源: {METEOROLOGY_SOURCE_STATION}, "
                  f"{len(self.meteorology_rows)} 个时间点")
        else:
            print(f"  [警告] 气象数据来源站点 {METEOROLOGY_SOURCE_STATION} 未加载成功")

        print(f"\n[OK] 成功加载 {len(self.station_rows)} 个训练站点")

        # 加载验证站点监测数据（仅用于最终评估，不参与反演）
        self._load_validation_station_data()

        return True

    def _load_validation_station_data(self) -> None:
        """加载验证站点监测数据（仅用于最终统计评估）"""
        print("\n[验证站点监测数据（仅用于评估）]")

        count = 0
        for station_name, info in VALIDATION_STATIONS.items():
            file_name = info.get('data_file', '')
            if not file_name:
                continue

            file_path = os.path.join(VALIDATION_STATIONS_DIR,
                                     os.path.basename(file_name))
            if not os.path.exists(file_path):
                file_path = os.path.join(os.path.dirname(TRAINING_STATIONS_DIR),
                                         file_name)

            if not os.path.exists(file_path):
                print(f"  [警告] {station_name}: 文件不存在")
                continue

            try:
                df = pd.read_excel(file_path, engine='openpyxl')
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
                    continue

                df['time'] = pd.to_datetime(df[time_col], errors='coerce')
                df = df.dropna(subset=['time'])
                if len(df) == 0:
                    continue

                obs_df = self._build_obs_dataframe(df)
                if obs_df is not None:
                    self.station_obs_data[station_name] = obs_df
                    self.obs_index[station_name] = self._build_obs_index(obs_df)
                    count += 1

            except Exception as e:
                print(f"  [警告] {station_name} 加载失败: {e}")

        print(f"  [OK] 成功加载 {count} 个验证站点")

    @staticmethod
    def _build_obs_dataframe(df: pd.DataFrame) -> Optional[pd.DataFrame]:
        """从原始监测表构建 time/PM25_obs/PM10_obs 三元组"""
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
            return None

        out = pd.DataFrame()
        out['time'] = df['time'].dt.floor('min')
        out['PM25_obs'] = pd.to_numeric(df[pm25_col], errors='coerce')
        out['PM10_obs'] = (pd.to_numeric(df[pm10_col], errors='coerce')
                           if pm10_col is not None else np.nan)
        out.loc[out['PM25_obs'] < 0, 'PM25_obs'] = np.nan
        out.loc[out['PM10_obs'] < 0, 'PM10_obs'] = np.nan

        out = out.dropna(subset=['PM25_obs']).sort_values('time').reset_index(drop=True)
        return out if len(out) > 0 else None

    @staticmethod
    def _build_obs_index(obs_df: pd.DataFrame) -> Dict:
        """
        构建分钟级监测数据索引 {Timestamp: (PM25, PM10)}

        预先建索引以避免逐帧逐站点扫描整列
        （全量测试期约 7820 帧 × 14 站点，逐行扫描将是上亿次运算）。
        与 Visualization_10.GridVisualization._build_obs_index 口径一致。
        """
        if obs_df is None or len(obs_df) == 0:
            return {}
        return {t: (p25, p10) for t, p25, p10 in
                zip(obs_df['time'],
                    obs_df['PM25_obs'].values,
                    obs_df['PM10_obs'].values)}

    @staticmethod
    def _lookup_obs(obs_index: Dict, radar_time, tolerance_min: int = 5):
        """
        在监测数据索引中查找与雷达时刻匹配的记录

        匹配规则（与项目时间匹配规则一致）：
          精确匹配(0分钟) → 一级容差(±1分钟) → ±2…±5分钟

        Args:
            obs_index: _build_obs_index 构建的索引
            radar_time: 雷达时刻
            tolerance_min: 最大时间容差（分钟）

        Returns:
            (PM25, PM10)，无匹配返回 (None, None)
        """
        if not obs_index:
            return None, None

        try:
            target = pd.Timestamp(radar_time).floor('min')
            for offset in range(0, tolerance_min + 1):
                signs = [0] if offset == 0 else [1, -1]
                for sign in signs:
                    key = target + pd.Timedelta(minutes=sign * offset)
                    if key in obs_index:
                        return obs_index[key]
        except Exception:
            pass

        return None, None

    # ==================== 站点/气象数据匹配 ====================

    def _match_station_row(self, radar_time: datetime, station_name: str):
        """按分钟精确匹配站点数据（精确→±1分钟→±5分钟）"""
        index = self.station_rows.get(station_name, {})
        return self._lookup_row(index, radar_time)

    def _match_meteorology_row(self, radar_time: datetime):
        """匹配气象数据（14华友钴新材料）"""
        return self._lookup_row(self.meteorology_rows, radar_time)

    @staticmethod
    def _lookup_row(index: Dict, radar_time: datetime):
        """在分钟级索引中查找记录（精确→±1分钟→±5分钟）"""
        if not index:
            return None

        exact_time = radar_time.replace(second=0, microsecond=0)
        if exact_time in index:
            return index[exact_time]

        for delta in (-1, 1):
            t = exact_time + timedelta(minutes=delta)
            if t in index:
                return index[t]

        for delta in range(-5, 6):
            if abs(delta) <= 1:
                continue
            t = exact_time + timedelta(minutes=delta)
            if t in index:
                return index[t]

        return None

    # ==================== 测试期雷达文件 ====================

    def get_test_radar_files(self) -> List[str]:
        """获取测试期雷达文件，并按时间段筛选"""
        files = self.radar_loader.get_radar_files()
        if not files:
            return []

        if self.start_time is None and self.end_time is None:
            return files

        filtered = []
        for fp in files:
            t = self.radar_loader.parse_file_time(os.path.basename(fp))
            if t is None:
                continue
            if self.start_time is not None and t < self.start_time:
                continue
            if self.end_time is not None and t > self.end_time:
                continue
            filtered.append(fp)

        return filtered

    # ==================== 单帧记录构造（特征融合） ====================

    def build_records(self, radar_data: Dict, radar_time: datetime) -> Dict[str, Dict]:
        """
        对单个扫描周期构造5个训练站点的记录

        与 FeatureFusion_04.process_all_radar_data 的口径一致：
        按站点区域划分提取扇形信号，按站点类型构建特征向量。

        Args:
            radar_data: 雷达数据（signals/distances/angles）
            radar_time: 雷达时刻

        Returns:
            {station_name: record}
        """
        signal_matrix = radar_data['signals']
        distances = radar_data['distances']
        meteorology_row = self._match_meteorology_row(radar_time)

        records = {}

        for station_name, info in STATIONS.items():
            # 区域配置（五区域角度划分方案）
            sector_cfg = TRAINING_STATION_SECTORS.get(station_name, {})
            sector_start = sector_cfg.get('sector_start',
                                          info.get('sector_start', info['azimuth'] - 15.0))
            sector_end = sector_cfg.get('sector_end',
                                        info.get('sector_end', info['azimuth'] + 15.0))
            region_code = sector_cfg.get('region_code', info.get('region', 'A'))
            station_type = info.get('station_type', 'A')

            # 匹配该时刻的站点监测数据
            station_row = self._match_station_row(radar_time, station_name)
            if station_row is None:
                continue

            # 构建特征向量（归一化在反演阶段按训练参数进行）
            builder, builder_type = get_feature_builder(station_name)
            time_str = str(radar_time)
            try:
                if builder_type == 'B':
                    # B型站点使用本站气象数据
                    features, _ = builder.build_features(station_row, time_str)
                else:
                    # A/C型站点使用14华友钴新材料的气象数据
                    features, _ = builder.build_features(station_row,
                                                         meteorology_row, time_str)
            except Exception as e:
                print(f"  [警告] {station_name} 特征构建失败: {e}")
                continue

            # 提取扇形区域信号
            sector_signal, sector_indices = self.sector_extractor.extract_sector_signal(
                signal_matrix, sector_start, sector_end
            )
            if len(sector_indices) == 0:
                continue

            records[station_name] = {
                'time': radar_time,
                'station_name': station_name,
                'station_type': station_type,
                'region_code': region_code,
                'radar_signal': signal_matrix,
                'sector_signal': sector_signal,
                'sector_indices': sector_indices,
                'sector_start': sector_start,
                'sector_end': sector_end,
                'distances': distances,
                'angles': radar_data['angles'],
                'station_features': features,
                'feature_dim': len(features),
                'station_distance': info['distance'],
                'station_azimuth': info['azimuth'],
            }

        return records

    # ==================== 逐帧反演 ====================

    def process_one_frame(self, file_path: str, verbose: bool = False) -> Optional[Dict]:
        """
        处理单个扫描周期

        Args:
            file_path: 雷达JSON文件路径
            verbose: 是否输出详细过程（首帧开启，便于检查）

        Returns:
            该帧的反演结果字典，失败返回None
        """
        file_name = os.path.basename(file_path)
        radar_time = self.radar_loader.parse_file_time(file_name)
        if radar_time is None:
            print(f"[警告] 文件名时间解析失败: {file_name}")
            return None

        # 1. 加载雷达原始数据
        radar_data = self.radar_loader.load_json_data(file_path)
        if radar_data is None:
            print(f"[警告] 雷达数据加载失败: {file_name}")
            return None

        # 2. 信号校正（训练阶段标定参数 + 遮挡角度掩膜）
        if self.apply_correction and self.corrector is not None:
            try:
                corrected, _ = self.corrector.apply_corrections(
                    radar_data['signals'],
                    radar_data['distances'],
                    apply_occlusion=True,
                    visualize=False
                )
                radar_data['signals'] = corrected
            except Exception as e:
                print(f"[警告] {file_name} 信号校正失败: {e}")
                return None

        # 3. 特征融合（构造5个站点记录）
        records = self.build_records(radar_data, radar_time)
        if not records:
            print(f"[警告] {file_name} 无有效站点记录")
            return None

        # 4-6. 五区域精调 + 参数融合 + 网格化浓度反演（复用 GridInversion_09 内核）
        if verbose:
            result = self.run_grid_inversion(records, radar_time)
        else:
            # 静默模式：抑制逐帧冗余输出（保留tqdm进度条到stderr）
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                result = self.run_grid_inversion(records, radar_time)

        # 记录本帧的站点覆盖情况（用于定位微站数据缺口）
        if result is not None:
            result['station_count'] = len(records)
            result['station_total'] = len(STATIONS)
            result['stations_recorded'] = sorted(records.keys())

        return result

    def save_frame_json(self, result: Dict, time: datetime) -> str:
        """
        保存单帧反演结果JSON

        格式参照 0说明文档/20251116000742_inversion.json：
          JSON数组，每个元素对应一个角度，字段为
          Date / HAngle / DistanceArray / AlphaArray / PM25Array / PM10Array
          每个元素占一行（紧凑无缩进）

        Returns:
            输出文件路径
        """
        alpha_grid = result['alpha_grid']
        pm25_grid = result['pm25_grid']
        pm10_grid = result['pm10_grid']
        angles = result['angles']
        distances = result['distances']

        date_str = time.strftime('%Y-%m-%d %H:%M:%S')
        distance_list = [round(float(d), 4) for d in distances]

        def _to_list(arr):
            return [round(float(v), 4) if not np.isnan(v) else None for v in arr]

        lines = []
        for angle_idx in range(len(angles)):
            record = {
                'Date': date_str,
                'HAngle': round(float(angles[angle_idx]), 2),
                'DistanceArray': distance_list,
                'AlphaArray': _to_list(alpha_grid[:, angle_idx]),
                'PM25Array': _to_list(pm25_grid[:, angle_idx]),
                'PM10Array': _to_list(pm10_grid[:, angle_idx]),
            }
            lines.append(json.dumps(record, ensure_ascii=False,
                                    separators=(',', ':')))

        day_dir = os.path.join(self.output_dir, time.strftime('%Y%m%d'))
        os.makedirs(day_dir, exist_ok=True)
        out_path = os.path.join(day_dir, f'{time.strftime("%Y%m%d%H%M%S")}_inversion.json')

        with open(out_path, 'w', encoding='utf-8') as f:
            f.write('[\n')
            f.write(',\n'.join(lines))
            f.write('\n]')

        return out_path

    @staticmethod
    def _safe_nanmean(arr: np.ndarray) -> float:
        """安全的 NaN 均值（全NaN或空数组返回NaN）"""
        if arr is None or arr.size == 0:
            return np.nan
        if np.all(np.isnan(arr)):
            return np.nan
        return float(np.nanmean(arr))

    def extract_frame_stats(self, result: Dict, time: datetime) -> Dict:
        """
        提取单帧的精简统计信息

        完整网格约 4MB/帧，全量保留会导致内存溢出，
        故每帧处理后立即提取站点位置数值与区域参数，然后释放网格。

        Returns:
            {time, pm25_mean, ..., region_params, stations}
        """
        pm25_grid = result['pm25_grid']
        pm10_grid = result['pm10_grid']
        alpha_grid = result['alpha_grid']
        distances = result['distances']
        angles = result['angles']

        stats = {
            'time': time,
            'station_count': int(result.get('station_count', 0)),
            'station_total': int(result.get('station_total', len(STATIONS))),
            'stations_recorded': list(result.get('stations_recorded', [])),
            'pm25_mean': self._safe_nanmean(pm25_grid),
            'pm10_mean': self._safe_nanmean(pm10_grid),
            'S_mean': float(np.mean(result['S_grid'])),
            'k_pm25_mean': float(np.mean(result['k_pm25_grid'])),
            'k_pm10_mean': float(np.mean(result['k_pm10_grid'])),
            'region_params': {},
            'stations': {},
        }

        # 五区域精调参数
        for region, p in result.get('region_params', {}).items():
            stats['region_params'][region] = {
                'station_name': p.get('station_name'),
                'S': float(p.get('S', np.nan)),
                'k_pm25': float(p.get('k_pm25', np.nan)),
                'k_pm10': float(p.get('k_pm10', np.nan)),
                'alpha_site': (float(p['alpha_site'])
                               if p.get('alpha_site') is not None else np.nan),
                'pm25': float(p.get('pm25', np.nan)),
                'pm10': float(p.get('pm10', np.nan)),
            }

        # 全部站点位置（5训练 + 9验证）的反演值（±3距离门平均）
        all_stations = dict(STATIONS)
        all_stations.update(VALIDATION_STATIONS)

        window = 3
        for name, info in all_stations.items():
            dist_idx = int(np.argmin(np.abs(distances - info['distance'])))
            angle_idx = int(np.argmin(np.abs(angles - info['azimuth'])))
            d0 = max(0, dist_idx - window)
            d1 = min(DISTANCE_GATES, dist_idx + window + 1)

            stats['stations'][name] = {
                'pm25': self._safe_nanmean(pm25_grid[d0:d1, angle_idx]),
                'pm10': self._safe_nanmean(pm10_grid[d0:d1, angle_idx]),
                'alpha': self._safe_nanmean(alpha_grid[d0:d1, angle_idx]),
                'S': float(result['S_grid'][angle_idx]),
                'k_pm25': float(result['k_pm25_grid'][angle_idx]),
                'k_pm10': float(result['k_pm10_grid'][angle_idx]),
            }

        return stats

    # ==================== 主流程 ====================

    def run_test(self) -> List[Dict]:
        """执行测试期逐帧反演"""
        print("\n" + "=" * 60)
        print("模型测试 - 逐扫描周期反演")
        print("=" * 60)

        # 0. 校验训练阶段产物（缺失即终止，避免静默降级）
        if not check_training_artifacts():
            return []

        # 1. 加载预监督模型（训练阶段产物）
        if not self.load_models():
            return []

        # 2. 加载训练阶段归一化参数
        if not self.load_normalization():
            return []

        # 3. 加载站点与气象监测数据
        if not self.load_station_data():
            return []

        # 4. 获取测试期雷达文件
        files = self.get_test_radar_files()
        if not files:
            print("[错误] 时间段内无可用雷达文件")
            return []

        if self.start_time or self.end_time:
            print(f"\n[时间段筛选]")
            print(f"  开始: {self.start_time if self.start_time else '不限'}")
            print(f"  结束: {self.end_time if self.end_time else '不限'}")
        print(f"\n[OK] 待处理扫描周期: {len(files)} 帧")

        # 5. 逐帧反演
        self.frame_stats = []
        fail_count = 0
        json_count = 0
        first_saved = None

        for i, file_path in enumerate(tqdm(files, desc="逐帧反演")):
            # 首帧输出完整过程，便于检查；其余帧静默
            verbose = (i == 0)

            try:
                result = self.process_one_frame(file_path, verbose=verbose)
            except Exception as e:
                print(f"[错误] {os.path.basename(file_path)} 处理异常: {e}")
                fail_count += 1
                continue

            if result is None:
                fail_count += 1
                continue

            radar_time = result['time']

            # 7. 保存该帧反演结果
            try:
                out_path = self.save_frame_json(result, radar_time)
                json_count += 1
                if first_saved is None:
                    first_saved = out_path
            except Exception as e:
                print(f"[警告] {radar_time} 结果保存失败: {e}")

            # 提取精简统计后释放网格（控制内存）
            self.frame_stats.append(self.extract_frame_stats(result, radar_time))
            del result
            gc.collect()

        print(f"\n[完成] 成功反演 {len(self.frame_stats)} 帧, 失败 {fail_count} 帧")
        print(f"[完成] 已保存 {json_count} 个反演结果文件")
        if first_saved:
            print(f"[示例] 首帧文件: {first_saved}")

        # 站点覆盖情况（定位微站数据缺口）
        self._print_station_coverage()

        return self.frame_stats

    # ==================== 结果汇总与站点评估 ====================

    def _print_station_coverage(self) -> None:
        """
        汇总逐帧的站点覆盖情况

        某帧若匹配不到某站点的微站数据（±5 分钟内无记录），该站点记录会被跳过，
        对应区域不参与精调。逐帧打印会淹没日志，故只在全部帧处理完后统一汇总。
        """
        if not self.frame_stats:
            return

        total_frames = len(self.frame_stats)
        n_stations = len(STATIONS)
        full_frames = sum(
            1 for fs in self.frame_stats
            if fs.get('station_count', 0) >= fs.get('station_total', n_stations)
        )

        print(f"\n[站点覆盖] {n_stations} 站点齐全的帧: "
              f"{full_frames}/{total_frames} ({full_frames / total_frames:.1%})")

        missing = {name: 0 for name in STATIONS}
        for fs in self.frame_stats:
            recorded = set(fs.get('stations_recorded') or [])
            for name in STATIONS:
                if name not in recorded:
                    missing[name] += 1

        absent = {k: v for k, v in missing.items() if v > 0}
        if not absent:
            print("  所有帧均包含全部训练站点记录")
            return

        print("  各站点缺数据的帧数:")
        for name, n in sorted(absent.items(), key=lambda kv: -kv[1]):
            print(f"    {name}: {n}/{total_frames} 帧 ({n / total_frames:.1%})")

    def save_summary_csv(self) -> Optional[str]:
        """保存逐帧参数汇总CSV"""
        if not self.frame_stats:
            return None

        rows = []
        for fs in self.frame_stats:
            row = {
                'time': fs['time'],
                'station_count': fs.get('station_count', 0),
                'station_total': fs.get('station_total', len(STATIONS)),
                'S_mean': fs['S_mean'],
                'k_pm25_mean': fs['k_pm25_mean'],
                'k_pm10_mean': fs['k_pm10_mean'],
                'pm25_mean': fs['pm25_mean'],
                'pm10_mean': fs['pm10_mean'],
            }
            for region in REGION_CODES:
                p = fs['region_params'].get(region)
                if p is None:
                    row[f'{region}_S'] = np.nan
                    row[f'{region}_k_pm25'] = np.nan
                    row[f'{region}_k_pm10'] = np.nan
                    row[f'{region}_pm25_true'] = np.nan
                else:
                    row[f'{region}_S'] = p['S']
                    row[f'{region}_k_pm25'] = p['k_pm25']
                    row[f'{region}_k_pm10'] = p['k_pm10']
                    row[f'{region}_pm25_true'] = p['pm25']
            rows.append(row)

        df = pd.DataFrame(rows)
        out_path = os.path.join(self.output_dir, 'model_test_summary.csv')
        df.to_csv(out_path, index=False, encoding='utf-8-sig')
        print(f"\n[OK] 逐帧参数汇总已保存: {out_path}")
        return out_path

    @staticmethod
    def _compute_metrics(pred: np.ndarray, obs: np.ndarray) -> Dict:
        """计算评估指标：MRE / MAE / RMSE / R²"""
        pred = np.asarray(pred, dtype=float)
        obs = np.asarray(obs, dtype=float)
        mask = (~np.isnan(pred)) & (~np.isnan(obs))
        pred, obs = pred[mask], obs[mask]

        if len(pred) == 0:
            return {'N': 0, 'MRE': np.nan, 'MAE': np.nan, 'RMSE': np.nan, 'R2': np.nan}

        mre = float(np.mean(np.abs(pred - obs) / np.maximum(obs, 1.0)))
        mae = float(np.mean(np.abs(pred - obs)))
        rmse = float(np.sqrt(np.mean((pred - obs) ** 2)))

        if len(pred) > 1 and np.std(obs) > 0:
            r2 = float(1 - np.sum((obs - pred) ** 2) / np.sum((obs - np.mean(obs)) ** 2))
        else:
            r2 = np.nan

        return {'N': len(pred), 'MRE': mre, 'MAE': mae, 'RMSE': rmse, 'R2': r2}

    def _evaluate_group(self, station_dict: Dict, role: str) -> List[Dict]:
        """
        对一组站点做反演效果评估（网格提取值 vs 微站实测值）

        Args:
            station_dict: 站点配置字典（STATIONS 或 VALIDATION_STATIONS）
            role: 角色标签（'训练站点' / '验证站点'）

        Returns:
            评估记录列表
        """
        rows = []

        for name in station_dict.keys():
            obs_df = self.station_obs_data.get(name)
            index = self.obs_index.get(name, {})
            if obs_df is None or not index:
                continue

            pred25, obs25, pred10, obs10 = [], [], [], []

            for fs in self.frame_stats:
                st = fs['stations'].get(name)
                if st is None:
                    continue

                p25 = st['pm25']
                if np.isnan(p25):
                    continue

                o25, o10 = self._lookup_obs(index, fs['time'])
                if o25 is None or pd.isna(o25):
                    continue

                pred25.append(p25)
                obs25.append(float(o25))

                if not pd.isna(o10) and not np.isnan(st['pm10']):
                    pred10.append(st['pm10'])
                    obs10.append(float(o10))

            if len(pred25) == 0:
                continue

            m25 = self._compute_metrics(np.array(pred25), np.array(obs25))
            m10 = self._compute_metrics(np.array(pred10), np.array(obs10))

            region = REGION_OF_STATION.get(name)
            for pollutant, m in (('PM2.5', m25), ('PM10', m10)):
                rows.append({
                    'role': role,
                    'region': region if region else '-',
                    'station': name,
                    'pollutant': pollutant,
                    'N': m['N'],
                    'MRE': round(m['MRE'], 4) if not np.isnan(m['MRE']) else np.nan,
                    'MAE': round(m['MAE'], 4) if not np.isnan(m['MAE']) else np.nan,
                    'RMSE': round(m['RMSE'], 4) if not np.isnan(m['RMSE']) else np.nan,
                    'R2': round(m['R2'], 4) if not np.isnan(m['R2']) else np.nan,
                })

        return rows

    def analyze_stations(self) -> Optional[pd.DataFrame]:
        """站点反演效果统计分析（训练站点 + 验证站点）"""
        print("\n" + "=" * 60)
        print("站点反演效果统计分析")
        print("=" * 60)

        if not self.frame_stats:
            print("[警告] 无可用反演结果")
            return None

        print(f"\n参与统计的反演帧数: {len(self.frame_stats)}")

        rows = []
        rows += self._evaluate_group(STATIONS, '训练站点')
        rows += self._evaluate_group(VALIDATION_STATIONS, '验证站点')

        if not rows:
            print("[警告] 无有效匹配数据（可能是监测数据缺失或时间不重叠）")
            return None

        df = pd.DataFrame(rows)

        # 逐站点打印
        for role in ['训练站点', '验证站点']:
            sub = df[df['role'] == role]
            if len(sub) == 0:
                continue

            print(f"\n[{role}]")
            print(f"{'站点':<22} {'污染物':^8} {'N':^6} {'MRE(%)':^10} "
                  f"{'MAE':^10} {'RMSE':^10} {'R²':^10}")
            print("-" * 84)

            for _, r in sub.iterrows():
                r2_str = f"{r['R2']:.4f}" if not pd.isna(r['R2']) else "N/A"
                mre_str = f"{r['MRE']*100:.2f}" if not pd.isna(r['MRE']) else "N/A"
                mae_str = f"{r['MAE']:.2f}" if not pd.isna(r['MAE']) else "N/A"
                rmse_str = f"{r['RMSE']:.2f}" if not pd.isna(r['RMSE']) else "N/A"
                print(f"{r['station']:<22} {r['pollutant']:^8} {r['N']:^6} "
                      f"{mre_str:^10} {mae_str:^10} {rmse_str:^10} {r2_str:^10}")

            # 分组汇总
            for pollutant in ['PM2.5', 'PM10']:
                psub = sub[sub['pollutant'] == pollutant]
                if len(psub) == 0:
                    continue
                total_n = int(psub['N'].sum())
                mean_mre = psub['MRE'].mean() * 100
                mean_mae = psub['MAE'].mean()
                mean_rmse = psub['RMSE'].mean()
                print(f"{'  └ 平均':<22} {pollutant:^8} {total_n:^6} "
                      f"{mean_mre:^10.2f} {mean_mae:^10.2f} {mean_rmse:^10.2f}")

        # 保存
        out_path = os.path.join(self.output_dir, 'station_eval.csv')
        df.to_csv(out_path, index=False, encoding='utf-8-sig')
        print(f"\n[OK] 站点评估结果已保存: {out_path}")

        return df

    def analyze_region_selfconsistency(self) -> None:
        """
        五区域精调自洽性检查

        反演值由精调 alpha_site 与 k 反算（k 由同一真实PM反推），
        指标变差说明 k 触发了边界约束 [0.5*MIN, 1.5*MAX]。
        """
        print("\n" + "=" * 60)
        print("五区域精调自洽性检查")
        print("=" * 60)

        if not self.frame_stats:
            return

        region_data = {r: {'pred': [], 'true': [], 'k_pm25': [], 'S': []}
                       for r in REGION_CODES}

        for fs in self.frame_stats:
            for region, p in fs['region_params'].items():
                alpha_site = p.get('alpha_site', np.nan)
                k25 = p.get('k_pm25', np.nan)
                if np.isnan(alpha_site) or np.isnan(k25) or k25 <= 0:
                    continue
                region_data[region]['pred'].append(alpha_site * 1000.0 / k25)
                region_data[region]['true'].append(p['pm25'])
                region_data[region]['k_pm25'].append(k25)
                region_data[region]['S'].append(p['S'])

        print(f"\n{'区域':^5} {'站点':^22} {'N':^6} {'MRE(%)':^10} {'MAE':^10} "
              f"{'RMSE':^10} {'R²':^10}")
        print("-" * 90)

        for region in REGION_CODES:
            d = region_data[region]
            if len(d['pred']) == 0:
                print(f"{region:^5} {'无数据':^22}")
                continue

            m = self._compute_metrics(np.array(d['pred']), np.array(d['true']))
            station_name = STATION_OF_REGION.get(region, '')
            r2_str = f"{m['R2']:.4f}" if not np.isnan(m['R2']) else "N/A"
            print(f"{region:^5} {station_name:^22} {m['N']:^6} "
                  f"{m['MRE']*100:^10.2f} {m['MAE']:^10.3f} "
                  f"{m['RMSE']:^10.3f} {r2_str:^10}")

        print("\n[说明] 该表为自洽性检查：k 未被约束截断时 MRE≈0、R²≈1；")
        print("       指标变差说明 k 触发了边界约束（常见于近距离站点）。")
        print("       独立泛化精度见上方「站点反演效果统计分析」。")

    # ==================== 入口 ====================

    def run_full_pipeline(self) -> None:
        """运行完整模型测试流程"""
        print("\n" + "=" * 60)
        print("ModelTest_11 模型测试流水线")
        print("=" * 60)
        print("说明：遮挡角度 / 标定参数 / 归一化参数 / 预测模型")
        print("      均取自训练阶段已生成的产物；测试期不重新统计")

        # 逐帧反演
        self.run_test()

        if not self.frame_stats:
            print("\n[错误] 无有效反演结果，流程终止")
            return

        # 逐帧参数汇总
        self.save_summary_csv()

        # 站点反演效果统计
        self.analyze_stations()

        # 五区域精调自洽性检查
        self.analyze_region_selfconsistency()

        print("\n" + "=" * 60)
        print("模型测试完成!")
        print("=" * 60)
        print(f"输出目录: {self.output_dir}")
        print(f"  逐帧反演结果: YYYYMMDD/HHMMSS_inversion.json")
        print(f"  逐帧参数汇总: model_test_summary.csv")
        print(f"  站点评估结果: station_eval.csv")


# ==================== 主程序 ====================

def _parse_time_str(time_str: str, is_end: bool = False) -> Optional[datetime]:
    """
    解析时间字符串

    支持格式（精度由粗到细自动识别）：
      YYYY-MM-DD
      YYYY-MM-DD HH
      YYYY-MM-DD HH:MM
      YYYY-MM-DD HH:MM:SS

    is_end=True 时补齐到该精度的末尾：
      日期 → 23:59:59；小时 → MM:59:59；分钟 → SS=59
    """
    if not time_str:
        return None

    s = time_str.strip().replace('/', '-')
    if not s:
        return None

    formats = (
        ('%Y-%m-%d', 'day'),
        ('%Y-%m-%d %H', 'hour'),
        ('%Y-%m-%d %H:%M', 'minute'),
        ('%Y-%m-%d %H:%M:%S', 'second'),
    )

    for fmt, precision in formats:
        try:
            dt = datetime.strptime(s, fmt)
        except ValueError:
            continue

        if not is_end:
            return dt
        if precision == 'day':
            return dt.replace(hour=23, minute=59, second=59)
        if precision == 'hour':
            return dt.replace(minute=59, second=59)
        if precision == 'minute':
            return dt.replace(second=59)
        return dt

    return None


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("ModelTest_11 模型测试模块")
    print("=" * 60)
    print("\n利用【1数据/1雷达数据/3测试数据】进行端到端反演测试")
    print("测试期范围: 2026-08-27 ~ 2026-10-12")

    print("\n请选择测试范围:")
    print("  1. 指定时间段（精确到小时）")
    print("  2. 全量测试期")

    mode_choice = input("请输入选择（默认1）：").strip()

    start_time = None
    end_time = None

    if mode_choice != '2':
        print("\n请输入测试时间段（格式：YYYY-MM-DD HH，也支持 HH:MM / HH:MM:SS）：")
        start_str = input("  开始时间（如 2026-08-27 08）：").strip()
        end_str = input("  结束时间（如 2026-08-27 12）：").strip()

        start_time = _parse_time_str(start_str, is_end=False)
        end_time = _parse_time_str(end_str, is_end=True)

        if start_str and start_time is None:
            print("[警告] 开始时间格式错误，将从头开始处理")
        if end_str and end_time is None:
            print("[警告] 结束时间格式错误，将处理到最后")

        if start_time is None and end_time is None:
            print("[警告] 未输入有效时间段，将处理全量测试期")

    tester = ModelTester(start_time=start_time, end_time=end_time)
    tester.run_full_pipeline()
