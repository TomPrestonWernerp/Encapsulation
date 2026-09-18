#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ModelTest_11.py —— 端到端模型测试（JSON 原始数据 → 逐帧浓度反演）

定位
----
从所选时间段的起点开始**逐帧**跑通完整链路，每取一帧雷达数据就独立走完：

    JSON 原始帧 → 信号校正 → 站点/气象特征融合 → 数据归一化
        → 预训练模型参数预测 → 站点 k 值混合精调 → 网格化反演 → 写出该帧结果

然后取下一帧重复，直到时间段结束；**整段处理完后再统一汇总反演误差**。
网格化的消光系数与浓度逐帧落盘，不在内存中累积。

本脚本**不做 JSON→Excel 转换**：原始帧由 JsonRadarLoader 直接解析，
角度插值仍复用 FeatureFusion_04.RadarDataLoader._interpolate_angles_only，
保证与训练阶段的信号预处理口径一致。

与训练流程的区别：不做标定、不生成伪标签、不训练。所有物理与统计常量都取自
已固化的产物（3中间结果/）。

输出
----
只保存最终的逐帧反演结果：

    4测试结果/逐帧反演结果/<日期>/<YYYYMMDDHHMMSS>_inversion.json

不保存 Excel 中间文件、融合 pkl、网格 pkl/csv、可视化图与报告文件。
逐帧结果的统计摘要与站点回算误差直接打印到控制台。

复用的源码（只读引用，不修改）
------------------------------
- FeatureFusion_04.py : RadarDataLoader（子类化，覆写读取）/ RadarSignalCorrector /
                        StationFeatureBuilder / SectorSignalExtractor
- GridInversion_09.py : GridInverter（子类化，覆写 load_station_data_for_time）

用法
----
    python ModelTest_11.py                        # 直接运行：先交互询问反演时间段（回车=全量）
    python ModelTest_11.py --list                 # 只列出将处理的帧，不计算
    python ModelTest_11.py --max-frames 20        # 快速试跑
    python ModelTest_11.py --dates 20251116       # 只跑指定日期
    python ModelTest_11.py --start "2025-11-16 08" --end "2025-11-17 12"   # 命令行指定时段（不再提问）
    python ModelTest_11.py --no-prompt            # 不提问；未指定时段则全量（无人值守）
    python ModelTest_11.py --no-correction        # 关闭信号校正（仅对比验证）
    python ModelTest_11.py --quiet                # 屏蔽逐帧明细，只看进度与汇总
    python ModelTest_11.py --allow-no-occlusion   # 遮挡文件缺失时仍继续（结果不可用于定量评估）
    python ModelTest_11.py --out "4测试结果/我的测试"
"""
import argparse
import contextlib
import json
import os
import pickle
import re
import sys
import time
import warnings
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ==================== 全局配置 ====================
from config import (
    PROCESSED_DATA_FILE, PRETRAINED_MODEL_FILE,
    CALIBRATION_PARAMS_FILE, BLOCKED_ANGLES_FILE,
    STATIONS, METEOROLOGY_STATION,
    DISTANCE_GATES, ANGLE_GATES,
)

# ==================== 复用训练阶段模块 ====================
from FeatureFusion_04 import (
    RadarDataLoader,
    RadarSignalCorrector,
    StationFeatureBuilder,
    SectorSignalExtractor,
)
from GridInversion_09 import GridInverter

warnings.filterwarnings('ignore')

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TEST_DATA_ROOT = os.path.join(PROJECT_ROOT, "1数据", "3测试数据")
DEFAULT_OUT_ROOT = os.path.join(PROJECT_ROOT, "4测试结果", "逐帧反演结果")

# 站点名称常量（与 config.STATIONS 的键一致；GridInversion_09 与
# FeatureFusion_04 内部同样硬编码了这两个名字，改名需三处同步）
STATION_A = '东阳环保大楼'
STATION_B = '广厦学院'

# 站点位置回算时的距离门窗口（与 GridInversion_09:3047 保持一致）
STATION_WINDOW = 3


# ====================================================================
# 通用工具
# ====================================================================

def _banner(title: str):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def _human_size(n: int) -> str:
    v = float(n)
    for unit in ('B', 'KB', 'MB', 'GB'):
        if v < 1024 or unit == 'GB':
            return f"{v:.1f}{unit}"
        v /= 1024.0
    return f"{v:.1f}GB"


class _NullWriter:
    """丢弃所有写入内容，用于临时屏蔽被复用模块内部的逐帧打印"""

    def write(self, s):
        return len(s)

    def flush(self):
        pass


_NULL_SINK = _NullWriter()


def _maybe_quiet(quiet: bool):
    """
    quiet=True 时返回把 stdout 重定向到空设备的上下文管理器，否则返回空上下文。

    只包裹逐帧调用，不影响本脚本自身的进度输出；
    被包裹代码抛出的异常仍会正常向外传播，异常处理与打印在上下文之外。
    """
    return contextlib.redirect_stdout(_NULL_SINK) if quiet else contextlib.nullcontext()


def _parse_hour_bound(text: Optional[str], is_end: bool) -> Optional[str]:
    """
    把用户给的时间边界归一化为 'YYYYMMDDHH'（文件名前 10 位即可直接比较）。

    接受的形式：
        '2025-11-16 08'  '2025-11-16_08'  '2025-11-16T08'  '2025111608'
        '2025-11-16'     → 只写日期：起点取当日 00 时，终点取当日 23 时
        '20251116'
    """
    if text is None:
        return None

    digits = re.sub(r'\D', '', text)
    if len(digits) >= 10:
        bound = digits[:10]
    elif len(digits) == 8:
        bound = digits + ('23' if is_end else '00')
    else:
        raise ValueError(f"无法解析时间边界: {text!r}（示例：'2025-11-16 08' 或 2025111608）")

    # 校验合法性
    datetime.strptime(bound, '%Y%m%d%H')
    return bound


# 从自由文本里提取时间片段，用于交互输入（如 "2025-11-16 08" 或 "2025111608"）
_TIME_TOKEN_RE = re.compile(r'\d{4}[-_/]?\d{2}[-_/]?\d{2}(?:[\s_T]*\d{1,2})?')


def _prompt_time_range() -> Tuple[Optional[str], Optional[str]]:
    """
    交互式询问反演时间段（精确到小时）。返回归一化后的 (start, end)，可为 None。

    直接回车或输入"全量"即返回 (None, None)；连续 3 次无法解析则按全量处理。
    stdin 不可读（管道/无人值守）时同样回落到全量。
    """
    print("\n请输入反演时间段（精确到小时）：")
    print("  · 直接回车                     → 全量反演")
    print("  · 2025-11-16 08 ~ 2025-11-18 12  （起点 ~ 终点）")
    print("  · 2025-11-16 08                  （只填起点，终点不限）")
    print("  · 2025-11-16 ~ 2025-11-18        （只写日期：起点取当日 00 时、终点取 23 时）")

    for attempt in range(3):
        try:
            raw = input("时间段：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n（未读取到输入，按全量处理）")
            return None, None

        if not raw or raw in ('全量', '全部', 'all', 'ALL', '-', '~'):
            print("  → 全量反演")
            return None, None

        text = raw.replace('～', '~').replace('至', '~').replace('到', '~')
        if '~' in text:
            parts = [p.strip() for p in text.split('~')]
            s_text = parts[0] or None
            e_text = (parts[1] or None) if len(parts) > 1 else None
        else:
            tokens = _TIME_TOKEN_RE.findall(text)
            if len(tokens) >= 2:
                s_text, e_text = tokens[0], tokens[-1]
            elif len(tokens) == 1:
                s_text, e_text = tokens[0], None
            else:
                s_text, e_text = text, None      # 交给解析函数报错

        try:
            start = _parse_hour_bound(s_text, is_end=False)
            end = _parse_hour_bound(e_text, is_end=True)
        except ValueError as exc:
            print(f"  [无法解析] {exc}")
            continue

        if start and end and start > end:
            print(f"  [无法解析] 起始时间晚于结束时间：{start} > {end}")
            continue

        print(f"  → 反演时间段: {start or '不限'} ~ {end or '不限'}")
        return start, end

    print("  多次输入无效，按全量处理")
    return None, None


# ====================================================================
# JSON 逐帧读取器
# ====================================================================

class JsonRadarLoader(RadarDataLoader):
    """
    直接从 PPI JSON 读取单帧，替代基类的 Excel 读取路径。

    保留基类的 unified_distances / unified_angles / blocked_angles 初始化，
    以及 _interpolate_angles_only()（角度插值到 500 门）——这是与训练阶段
    保持一致的关键步骤，因此不自行实现。

    JSON 结构（与 Json2Excel_01.py 处理的结构相同）：
        顶层为记录列表，每条记录含 Date / HAngle / DistanceArray / ValueArray。
    """

    @staticmethod
    def discover_frames(radar_root: str,
                        date_filter: Optional[List[str]] = None,
                        start_hour: Optional[str] = None,
                        end_hour: Optional[str] = None) -> List[str]:
        """
        递归找出所有帧 JSON，按文件名（即时间戳）排序。

        date_filter            : 只保留这些日期（文件名前 8 位），如 ['20251116']
        start_hour / end_hour  : 'YYYYMMDDHH'，闭区间，按文件名前 10 位比较
        """
        frames: List[str] = []
        if not os.path.isdir(radar_root):
            return frames

        for sub_root, _dirs, fnames in os.walk(radar_root):
            for fn in fnames:
                if not fn.lower().endswith('.json'):
                    continue
                if date_filter and fn[:8] not in date_filter:
                    continue
                stamp = fn[:10]          # YYYYMMDDHH
                if start_hour and stamp < start_hour:
                    continue
                if end_hour and stamp > end_hour:
                    continue
                frames.append(os.path.join(sub_root, fn))

        return sorted(frames)

    def load_frame(self, json_path: str) -> Optional[Dict]:
        """
        解析单帧 PPI JSON，返回与基类 load_sheet_data() 相同结构的字典，
        使下游（校正器 / 扇形提取 / 特征融合）无需任何适配。

        距离与角度的处理口径与 Excel 路径完全一致：
          - 距离取 DistanceArray（与 Excel 路径写入的首列同源）
          - 信号取各角度 ValueArray，按 Date 排序以保证列序稳定
          - 截断到 DISTANCE_GATES 个距离门、取整为 int32
          - 角度线性插值到统一的 ANGLE_GATES 门
        """
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            if not isinstance(data, list) or not data:
                return None

            sorted_data = sorted(data, key=lambda x: x['Date'])
            n_angle = len(sorted_data)
            if n_angle < 400:
                # 与 Excel 路径 load_sheet_data():1036 的判定一致
                return None

            raw_distances = np.asarray(data[0]['DistanceArray'], dtype=np.float32)
            raw_angles = np.asarray([float(r['HAngle']) for r in sorted_data], dtype=np.float32)

            n_dist = len(raw_distances)
            raw_signals = np.full((n_dist, n_angle), np.nan, dtype=np.float32)
            for j, rec in enumerate(sorted_data):
                va = rec.get('ValueArray') or []
                m = min(n_dist, len(va))
                if m > 0:
                    raw_signals[:m, j] = va[:m]

            # 截断到 DISTANCE_GATES（与 Excel 路径 max_distance_gates=250 等价）
            if n_dist > DISTANCE_GATES:
                raw_distances = raw_distances[:DISTANCE_GATES]
                raw_signals = raw_signals[:DISTANCE_GATES, :]

            # 取整为整数光子计数（与 Excel 路径 np.round(...).astype(np.int32) 一致）
            raw_signals = np.nan_to_num(raw_signals, nan=0.0)
            raw_signals = np.round(raw_signals).astype(np.int32)

            signals_interp = self._interpolate_angles_only(
                raw_distances, raw_angles, raw_signals
            )

            time = self.parse_sheet_time(os.path.splitext(os.path.basename(json_path))[0])

            return {
                'time': time,
                'sheet_name': os.path.splitext(os.path.basename(json_path))[0],
                'source_file': json_path,
                'raw_distances': raw_distances,
                'raw_angles': raw_angles,
                'raw_signals': raw_signals,
                'signals': signals_interp,
                'distances': raw_distances,
                'angles': self.unified_angles,
            }

        except Exception as exc:
            print(f"    [警告] {os.path.basename(json_path)} 解析失败: {exc}")
            return None


# ====================================================================
# Step 0：预检
# ====================================================================

def step0_precheck(args) -> Dict:
    """校验测试数据与固化产物；缺关键项立即中止"""
    _banner("Step 0  预检")

    info = {'errors': [], 'warnings': []}
    root = os.path.abspath(args.data_root)
    info['data_root'] = root

    if not os.path.isdir(root):
        info['errors'].append(f"测试数据根目录不存在: {root}")
        return info

    radar_root = os.path.join(root, "1雷达数据")
    air_dir = os.path.join(root, "2空气质量数据")
    meteo_dir = os.path.join(root, "3气象数据")
    info.update({'radar_root': radar_root, 'air_dir': air_dir, 'meteo_dir': meteo_dir})

    for label, path in (("雷达数据", radar_root), ("空气质量数据", air_dir), ("气象数据", meteo_dir)):
        if os.path.isdir(path):
            print(f"  [OK] {label}: {path}")
        else:
            info['errors'].append(f"{label}目录不存在: {path}")

    # ---- 固化产物 ----
    print("\n固化产物:")
    for label, path in (("标定参数", CALIBRATION_PARAMS_FILE),
                        ("预训练模型", PRETRAINED_MODEL_FILE),
                        ("训练集元数据", PROCESSED_DATA_FILE)):
        if os.path.exists(path):
            print(f"  [OK] {label}: {path}  ({_human_size(os.path.getsize(path))})")
        else:
            info['errors'].append(f"{label}缺失: {path}")

    if os.path.exists(BLOCKED_ANGLES_FILE):
        try:
            with open(BLOCKED_ANGLES_FILE, 'r', encoding='utf-8') as f:
                n_blocked = len(json.load(f).get('blocked_angles', []))
            print(f"  [OK] 遮挡角度: {BLOCKED_ANGLES_FILE}  ({n_blocked} 个角度)")
        except Exception as exc:
            info['errors'].append(f"遮挡角度文件无法解析: {exc}")
    else:
        msg = (f"遮挡角度文件缺失: {BLOCKED_ANGLES_FILE}\n"
               f"       缺失时遮挡区信号会被当作有效信号参与反演，且原流程不会报错。\n"
               f"       请先运行 BlockedAngleAnalysis_02.py，或显式传入 --allow-no-occlusion 承担该风险。")
        if args.allow_no_occlusion:
            info['warnings'].append(msg)
            print(f"  [警告] {msg}")
        else:
            info['errors'].append(msg)

    # ---- 统计帧 ----
    if not info['errors']:
        try:
            start_hour = _parse_hour_bound(args.start, is_end=False)
            end_hour = _parse_hour_bound(args.end, is_end=True)
        except ValueError as exc:
            info['errors'].append(str(exc))
            return info

        if start_hour and end_hour and start_hour > end_hour:
            info['errors'].append(
                f"起始时间晚于结束时间: {start_hour} > {end_hour}"
            )
            return info

        info['start_hour'] = start_hour
        info['end_hour'] = end_hour

        if start_hour or end_hour:
            print(f"\n反演时间段: {start_hour or '不限'} ~ {end_hour or '不限'}  (精确到小时)")

        frames = JsonRadarLoader.discover_frames(
            radar_root, args.dates, start_hour, end_hour
        )
        info['frames'] = frames

        by_date: Dict[str, int] = {}
        for fp in frames:
            by_date[os.path.basename(fp)[:8]] = by_date.get(os.path.basename(fp)[:8], 0) + 1

        print(f"\n雷达帧统计:")
        for d in sorted(by_date):
            print(f"  {d}: {by_date[d]} 帧")
        print(f"  合计: {len(frames)} 帧，{len(by_date)} 天")
        if args.max_frames:
            print(f"  （--max-frames {args.max_frames}：实际最多处理 {args.max_frames} 帧）")

    return info


# ====================================================================
# Step 1：站点与气象数据装载
# ====================================================================

def _load_station_tables(air_dir: str) -> Dict[str, Dict[datetime, pd.Series]]:
    """
    读取省控站点小时监测数据，返回 {站点名: {整点时间: 数据行}}。

    时间列与列名的识别规则沿用 FeatureFusion_04.load_all_station_data()。
    """
    tables: Dict[str, Dict[datetime, pd.Series]] = {}

    for station_name, station_info in STATIONS.items():
        file_path = os.path.join(air_dir, station_info['data_file'])
        if not os.path.exists(file_path):
            print(f"  [警告] {station_name}: 文件不存在 {file_path}")
            continue

        df = pd.read_excel(file_path)
        time_col = None
        for col in ['时间', 'datetime', 'date', '时间戳', 'timestamp']:
            if col in df.columns:
                time_col = col
                break
        if time_col is None:
            for col in df.columns:
                if '时间' in str(col).lower() or 'time' in str(col).lower():
                    time_col = col
                    break
        if time_col is None:
            print(f"  [警告] {station_name}: 未找到时间列")
            continue

        df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
        df = df.dropna(subset=[time_col])

        indexed: Dict[datetime, pd.Series] = {}
        for _, row in df.iterrows():
            indexed[row[time_col].replace(minute=0, second=0, microsecond=0)] = row

        tables[station_name] = indexed
        print(f"  [OK] {station_name}: {len(indexed)} 个整点")

    return tables


def _load_meteorology_table(meteo_dir: str, filename: str) -> Optional[Dict[datetime, pd.Series]]:
    """读取气象报表，返回 {整点时间: 数据行}"""
    file_path = os.path.join(meteo_dir, filename)
    if not os.path.exists(file_path):
        print(f"  [警告] 气象文件不存在: {file_path}")
        return None

    df = pd.read_excel(file_path)
    time_col = None
    for col in ['时间', 'datetime', 'date', '监测时间', 'Datetime']:
        if col in df.columns:
            time_col = col
            break
    if time_col is None:
        print("  [警告] 气象文件未找到时间列")
        return None

    df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
    df = df.dropna(subset=[time_col])

    indexed: Dict[datetime, pd.Series] = {}
    for _, row in df.iterrows():
        indexed[row[time_col].replace(minute=0, second=0, microsecond=0)] = row

    print(f"  [OK] 气象站点: {len(indexed)} 个整点")
    return indexed


# ====================================================================
# 归一化参数（训练集常量，整段只加载一次）
# ====================================================================

def step_normalization() -> Dict:
    """
    归一化参数的唯一权威来源是 processed_data.pkl 的**顶层 normalization 键**
    （写入方 FeatureFusion_04.py:1545，读取方 06/08/09 同样取顶层）。

    该文件约 2.3 GB，每次运行都要完整反序列化（本脚本只输出逐帧结果，
    不落任何中间文件，故不设磁盘缓存）。
    """
    _banner("Step 1  归一化参数")

    src_size = os.path.getsize(PROCESSED_DATA_FILE)
    print(f"  读取 {PROCESSED_DATA_FILE}  ({_human_size(src_size)}) ...")
    t0 = time.time()
    with open(PROCESSED_DATA_FILE, 'rb') as f:
        data_dict = pickle.load(f)

    norm = data_dict.get('normalization', {})
    n_records = len(data_dict.get('data', []))
    del data_dict  # 及时释放

    if 'signal_mean' not in norm or 'feature_mean' not in norm:
        raise RuntimeError(
            "processed_data.pkl 顶层 normalization 缺少 signal_mean / feature_mean，"
            "无法保证与训练集一致"
        )

    print(f"  [OK] 用时 {time.time()-t0:.1f}s，训练记录 {n_records} 条")
    print(f"       signal_mean={norm['signal_mean']:.6f}  signal_std={norm['signal_std']:.6f}")
    return norm


# ====================================================================
# 网格反演器（站点数据逐帧注入）
# ====================================================================

class TestGridInverter(GridInverter):
    """
    测试态网格反演器。

    唯一改动：覆盖 load_station_data_for_time()。
    基类实现（GridInversion_09.py:1056-1096）会硬读 PROCESSED_DATA_FILE
    —— 那是训练态的 2.3 GB 文件，测试数据不在其中。本子类改为使用
    set_frame() 注入的"当前帧"站点数据，其余逻辑（参数预测、k 值精调、
    三级区域融合、物理约束、PM 网格计算）全部沿用基类，不做复制。
    """

    def __init__(self, model_type: str, normalization: Dict):
        super().__init__(model_type=model_type)
        self.normalization = normalization
        self._current_records: Dict[str, Dict] = {}

    def set_frame(self, distances: np.ndarray, station_records: Dict[str, Dict]):
        """
        注入"当前帧"的距离门基线与站点数据。

        distances 用于纠正基类内部所有 self.distances 的引用：原始 JSON 的
        DistanceArray 从 -0.24 km 起步（步长 0.03），而 config 的
        linspace(0, 7.5, 250) 从 0 起步，两者相差约 8 个门；若沿用 config 网格
        定位站点，锚定位置会比真实站点距离近约 0.26 km。注入后，基类内的精调
        定位（:1502）、参考点搜索（:1503）、后向积分（:1510）与校正因子计算
        （:2117-2127）全部落到物理正确的门上（不改动 GridInversion_09.py 源码）。
        """
        self.distances = np.asarray(distances, dtype=float)
        self._current_records = station_records or {}

    def load_station_data_for_time(self, time: datetime) -> bool:
        # 逐帧流水线中当前帧已由 set_frame() 注入，time 仅用于对齐基类调用约定
        # 先清空，避免上一帧的残值被误判为"加载成功"
        self.station_features_A = None
        self.station_features_B = None
        self.sector_signal_A = None
        self.sector_signal_B = None

        rec_a = self._current_records.get(STATION_A)
        if rec_a is not None:
            self.station_features_A = rec_a['station_features']
            self.station_pm25_A = rec_a['PM25']
            self.station_pm10_A = rec_a['PM10']
            self.sector_signal_A = rec_a['sector_signal']

        rec_b = self._current_records.get(STATION_B)
        if rec_b is not None:
            self.station_features_B = rec_b['station_features']
            self.station_pm25_B = rec_b['PM25']
            self.station_pm10_B = rec_b['PM10']
            self.sector_signal_B = rec_b['sector_signal']

        return (self.station_features_A is not None) and (self.station_features_B is not None)


# ====================================================================
# 逐帧流水线：校正 → 融合 → 归一化 → 预测 → k精调 → 网格反演 → 输出
# ====================================================================

def run_per_frame_pipeline(frames: List[str],
                           radar_root: str,
                           air_dir: str,
                           meteo_dir: str,
                           normalization: Dict,
                           out_root: str,
                           max_frames: Optional[int],
                           apply_correction: bool,
                           model_type: str = 'pretrain',
                           quiet: bool = False) -> Dict:
    """
    从时间段起点开始逐帧处理。每取一帧雷达数据，独立走完整条链：

        JSON 解析 → 信号校正 → 站点/气象特征融合 → 数据归一化
            → 预训练模型参数预测 → 站点 k 值混合精调 → 网格化反演 → 写出该帧结果

    然后再取下一帧，重复上述过程；网格化消光系数与浓度逐帧落盘，不在内存中
    累积（单帧含 6 个 250×500 网格，累积数百帧会占用 GB 级内存）。
    整段处理结束后，才统一汇总反演误差。

    说明：归一化参数是训练集常量，一次性载入后逐帧应用，语义上等同于"每帧都
    做归一化"；站点表、气象表、模型同样只加载一次。

    跳过规则：帧解析失败、整点无站点数据、两站点未同时具备数据的帧都不反演，
    分别计数上报。
    """
    _banner("Step 2  逐帧反演（校正 → 融合 → 归一化 → 预测 → k精调 → 网格反演）")

    # ---- 共享资源：整段只加载一次 ----
    print("加载站点监测数据:")
    station_tables = _load_station_tables(air_dir)
    if not station_tables:
        raise RuntimeError("未加载到任何站点监测数据")

    print("\n加载气象数据:")
    meteo_table = _load_meteorology_table(meteo_dir, METEOROLOGY_STATION['data_file'])

    # 气象覆盖预检：StationFeatureBuilder 在严格模式下遇到整点无气象会抛
    # RuntimeError（FeatureFusion_04.py:118-119），故逐帧捕获跳过而非整体中断
    if meteo_table:
        keys = sorted(meteo_table.keys())
        print(f"      气象时间范围: {keys[0]} ~ {keys[-1]}")
        test_dates = {os.path.basename(fp)[:8] for fp in frames}
        covered = {k.strftime('%Y%m%d') for k in keys} & test_dates
        missing = sorted(test_dates - covered)
        if missing:
            print(f"  [警告] 气象数据未覆盖以下测试日期: {missing}")
            print("         这些日期的帧将因气象缺失被跳过（严格模式不允许填默认值）。")
    else:
        print("  [警告] 未加载到气象数据，所有帧都会被跳过")

    # ---- 复用训练阶段组件（严格模式，缺参数即报错）----
    corrector = RadarSignalCorrector(strict_mode=True) if apply_correction else None
    feature_builder = StationFeatureBuilder(strict_mode=True)
    sector_extractor = SectorSignalExtractor()
    loader = JsonRadarLoader(radar_root)

    inverter = TestGridInverter(model_type, normalization)
    inverter.output_dir = out_root
    os.makedirs(out_root, exist_ok=True)
    if not inverter.load_models():
        raise RuntimeError("预训练模型加载失败")

    obs_tables = _load_obs_tables(air_dir)

    # ---- 误差与参数统计：逐帧累计，整段结束后统一汇总 ----
    acc = {name: {'pred': [], 'obs': []} for name in STATIONS}
    agg = {'S': [], 'k_pm25': [], 'k_pm10': [], 'pm25': [], 'pm10': []}

    skipped = {'bad_frame': 0, 'no_station': 0, 'feature_fail': 0, 'incomplete': 0}
    n_parsed = 0
    n_written = 0
    n_failed = 0
    bytes_written = 0
    t0 = time.time()

    for i, fp in enumerate(frames, 1):
        if max_frames is not None and n_parsed >= max_frames:
            break

        # ---------- 1. 取一帧雷达数据 ----------
        frame = loader.load_frame(fp)
        if frame is None or frame['time'] is None:
            skipped['bad_frame'] += 1
            continue
        n_parsed += 1
        radar_time = frame['time']
        hour_time = radar_time.replace(minute=0, second=0, microsecond=0)

        # ---------- 2. 信号校正（去遮挡 + 分区域重叠校正）----------
        # 校正器每帧会打印 4 行遮挡/重叠统计（FeatureFusion_04.py:518-519,638-639）
        if corrector is not None:
            with _maybe_quiet(quiet):
                signals, _log = corrector.apply_corrections(
                    frame['signals'],
                    frame['distances'],
                    apply_occlusion=True,
                    visualize=False,
                    sample_idx=n_parsed
                )
        else:
            signals = frame['signals']

        # ---------- 3. 站点/气象特征融合（该帧的两个站点）----------
        meteo_row = meteo_table.get(hour_time) if meteo_table else None
        station_records: Dict[str, Dict] = {}

        for station_name in STATIONS:
            station_row = station_tables.get(station_name, {}).get(hour_time)
            if station_row is None:
                continue

            station_info = STATIONS[station_name]
            try:
                features, _warn = feature_builder.build_features(
                    station_row, meteo_row, str(radar_time)
                )
            except RuntimeError as exc:
                # 严格模式下气象缺失会抛错（FeatureFusion_04.py:118-119）
                skipped['feature_fail'] += 1
                if skipped['feature_fail'] <= 5:
                    print(f"    [跳过] {radar_time} {station_name}: {exc}")
                elif skipped['feature_fail'] == 6:
                    print("    [跳过] 后续同类跳过不再逐条打印")
                continue

            station_records[station_name] = {
                'station_features': features,
                'sector_signal': sector_extractor.extract_sector_signal(
                    signals, station_info['azimuth'], station_info['sector_width']
                ),
                'PM25': features[0],
                'PM10': features[1],
            }

        if not station_records:
            skipped['no_station'] += 1
            continue
        if len(station_records) < 2:
            # 网格反演需要 A/B 两组参数同时预测；缺一个站点时基类会退化为
            # "整帧使用默认站点值"（GridInversion_09.py:2004-2018），故跳过
            skipped['incomplete'] += 1
            continue

        # ---------- 4. 注入该帧并反演（归一化参数已在逆变器中就位）----------
        inverter.set_frame(frame['distances'], station_records)
        radar_record = {'radar_signal': signals, 'distances': frame['distances']}

        try:
            # 基类 run_grid_inversion 每帧会打印数十行（Step1-2、精调结果、
            # 网格计算参数统计等），--quiet 时整体屏蔽；异常仍在上下文外处理
            with _maybe_quiet(quiet):
                result = inverter.run_grid_inversion(radar_record, radar_time)
        except Exception as exc:
            n_failed += 1
            print(f"  [警告] {radar_time} 反演失败: {exc}")
            continue

        if not result:
            n_failed += 1
            continue

        # ---------- 5. 写出该帧的网格化消光系数与浓度 ----------
        bytes_written += _write_frame_result(result, out_root)

        # ---------- 6. 累计误差配对与参数（不保留网格，保持内存平稳）----------
        _collect_station_metrics(result, obs_tables, acc)
        agg['S'].append(float(np.mean(result['S_grid'])))
        agg['k_pm25'].append(float(np.mean(result['k_pm25_grid'])))
        agg['k_pm10'].append(float(np.mean(result['k_pm10_grid'])))
        agg['pm25'].append(float(np.nanmean(result['pm25_grid'])))
        agg['pm10'].append(float(np.nanmean(result['pm10_grid'])))
        n_written += 1
        del result

        if n_parsed % 10 == 0:
            print(f"  进度 {i}/{len(frames)}  已输出 {n_written} 帧  "
                  f"用时 {time.time()-t0:.0f}s")

    print(f"\n逐帧反演完成: 解析 {n_parsed} 帧，成功输出 {n_written} 帧，失败 {n_failed} 帧")
    print(f"  跳过: 帧解析失败 {skipped['bad_frame']}, 整点无站点数据 {skipped['no_station']}, "
          f"两站点不齐 {skipped['incomplete']}, 特征构建失败 {skipped['feature_fail']}")
    print(f"  输出体积: {_human_size(bytes_written)}   用时 {time.time()-t0:.0f}s")

    return {
        'n_parsed': n_parsed,
        'n_written': n_written,
        'n_failed': n_failed,
        'acc': acc,
        'agg': agg,
        'elapsed': time.time() - t0,
        'out_root': out_root,
    }


def _profile_to_list(profile: np.ndarray) -> List[Optional[float]]:
    """一维距离廓线转列表：NaN → null，其余保留 4 位小数（与 inversion_ref.json 一致）"""
    return [None if np.isnan(v) else round(float(v), 4) for v in profile]


def _write_frame_result(result: Dict, out_root: str) -> int:
    """
    写出单帧反演结果，格式参照 0说明文档/inversion_ref.json。

    结构：顶层为 ANGLE_GATES(500) 条角度记录，每个角度一条，每条含整条距离廓线：

        Date            'YYYY-MM-DD HH:MM:SS'，同帧内所有记录相同
        HAngle          该角度（雷达角度，2 位小数）
        DistanceArray   距离廓线（DISTANCE_GATES 个，4 位小数），同帧内所有记录相同
        AlphaArray      该角度的气溶胶消光系数廓线
        PM25Array       该角度的 PM2.5 浓度廓线
        PM10Array       该角度的 PM10 浓度廓线

    三个数据廓线长度均为 DISTANCE_GATES，NaN 以 null 表示，数值保留 4 位小数。
    排版上，每个大括号（一个角度射线的反演数据）独占一行，不逐项换行。

    路径：<out_root>/<YYYYMMDD>/<YYYYMMDDHHMMSS>_inversion.json
    """
    t = result['time']
    day_dir = os.path.join(out_root, t.strftime('%Y%m%d'))
    os.makedirs(day_dir, exist_ok=True)
    fp = os.path.join(day_dir, f"{t.strftime('%Y%m%d%H%M%S')}_inversion.json")

    angles = result['angles']
    alpha_grid = result['alpha_grid']
    pm25_grid = result['pm25_grid']
    pm10_grid = result['pm10_grid']

    date_str = t.strftime('%Y-%m-%d %H:%M:%S')
    distance_list = [round(float(d), 4) for d in result['distances']]

    records = []
    for j in range(len(angles)):
        record = {
            'Date': date_str,
            'HAngle': round(float(angles[j]), 2),
            'DistanceArray': distance_list,
            'AlphaArray': _profile_to_list(alpha_grid[:, j]),
            'PM25Array': _profile_to_list(pm25_grid[:, j]),
            'PM10Array': _profile_to_list(pm10_grid[:, j]),
        }
        # 一个角度射线（一个大括号）的全部内容独占一行，不逐项换行
        records.append(json.dumps(record, ensure_ascii=False, separators=(', ', ': ')))

    with open(fp, 'w', encoding='utf-8') as f:
        f.write('[\n')
        f.write(',\n'.join('  ' + s for s in records))
        f.write('\n]\n')

    return os.path.getsize(fp)



# ====================================================================
# 站点回算误差（仅用于控制台摘要）
# ====================================================================

def _load_obs_tables(air_dir: str) -> Dict[str, Tuple[pd.DataFrame, str, Optional[str]]]:
    """读测试目录下的站点实测数据，供回算误差比对"""
    tables: Dict[str, Tuple[pd.DataFrame, str, Optional[str]]] = {}
    for station_name, station_info in STATIONS.items():
        fp = os.path.join(air_dir, station_info['data_file'])
        if not os.path.exists(fp):
            continue
        df = pd.read_excel(fp)
        if '时间' not in df.columns:
            continue
        df['time'] = pd.to_datetime(df['时间'], format='%Y-%m-%d %H', errors='coerce')
        if df['time'].isna().all():
            # 兼容其它时间格式：退回宽松解析并按整点归整
            df['time'] = pd.to_datetime(df['时间'], errors='coerce').dt.floor('H')
        df = df.dropna(subset=['time'])

        pm25_col = next((c for c in ['PM2.5', 'PM25', 'pm25', 'PM2_5'] if c in df.columns), None)
        pm10_col = next((c for c in ['PM10', 'pm10'] if c in df.columns), None)
        if pm25_col:
            # 监测数据用 '--' 表示缺失（FeatureFusion_04._safe_get 同样识别该标记），
            # 统一转为数值，非数值一律变 NaN
            df[pm25_col] = pd.to_numeric(df[pm25_col], errors='coerce')
            if pm10_col:
                df[pm10_col] = pd.to_numeric(df[pm10_col], errors='coerce')
            n_valid = int(df[pm25_col].notna().sum())
            print(f"  [OK] {station_name} 实测PM2.5: {n_valid} 条有效")
            tables[station_name] = (df, pm25_col, pm10_col)
    return tables


def _collect_station_metrics(result: Dict,
                             obs_tables: Dict[str, Tuple[pd.DataFrame, str, Optional[str]]],
                             acc: Dict[str, Dict[str, List[float]]]):
    """累计"网格反演值 vs 实测值"配对（逐帧调用，内存占用极小）"""
    hour_str = result['time'].strftime('%Y-%m-%d %H')

    for station_name in (STATION_A, STATION_B):
        entry = obs_tables.get(station_name)
        if entry is None:
            continue
        df, pm25_col, _pm10_col = entry
        station_info = STATIONS[station_name]

        d_idx = int(np.argmin(np.abs(result['distances'] - station_info['distance'])))
        a_idx = int(np.argmin(np.abs(result['angles'] - station_info['azimuth'])))
        d0 = max(0, d_idx - STATION_WINDOW)
        d1 = min(DISTANCE_GATES, d_idx + STATION_WINDOW + 1)

        pred = np.nanmean(result['pm25_grid'][d0:d1, a_idx])
        if np.isnan(pred):
            continue

        match = df[df['time'].dt.strftime('%Y-%m-%d %H') == hour_str]
        if len(match) == 0:
            continue
        # 监测数据中的 '--' 等缺失标记统一按 NaN 处理
        obs = pd.to_numeric(match[pm25_col].values[0], errors='coerce')
        if pd.isna(obs):
            continue

        acc[station_name]['pred'].append(float(pred))
        acc[station_name]['obs'].append(float(obs))


def _print_station_summary(acc: Dict[str, Dict[str, List[float]]]):
    """打印站点回算误差与归一化参数核对信息"""
    _banner("站点回算误差（网格值 vs 实测，PM2.5）")

    any_done = False
    for station_name in STATIONS:
        pred = acc.get(station_name, {}).get('pred', [])
        obs = acc.get(station_name, {}).get('obs', [])
        if len(pred) < 5:
            print(f"  {station_name}: 有效配对样本 {len(pred)} 条，不足以统计")
            continue

        any_done = True
        p = np.asarray(pred)
        o = np.asarray(obs)
        err = p - o
        mb = float(np.mean(err))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((o - o.mean()) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float('nan')

        print(f"  {station_name} (n={len(p)}):")
        print(f"      MB = {mb:+.2f}  RMSE = {rmse:.2f}  R² = {r2:.3f}"
              f"   实测均值 = {o.mean():.2f}  反演均值 = {p.mean():.2f}")

    if not any_done:
        print("  （无足够配对样本；请确认实测数据覆盖测试日期）")


def _print_param_summary(agg: Dict[str, List[float]]):
    """打印逐帧参数与浓度的全局均值（结果文件按参考格式只存廓线，统计在此汇总）"""
    _banner("反演参数汇总（全帧平均）")
    if not agg or not agg.get('S'):
        print("  （无数据）")
        return

    labels = [
        ('S', 'S', 'sr'),
        ('k_pm25', 'k_pm25', 'm²/g'),
        ('k_pm10', 'k_pm10', 'm²/g'),
        ('pm25', 'PM2.5 网格均值', 'μg/m³'),
        ('pm10', 'PM10 网格均值', 'μg/m³'),
    ]
    n = len(agg['S'])
    print(f"  参与统计帧数: {n}")
    for key, label, unit in labels:
        vals = np.asarray(agg.get(key, []), dtype=float)
        if vals.size == 0:
            continue
        print(f"  {label:16s} 均值 = {vals.mean():8.3f} {unit:6s}"
              f"  范围 [{vals.min():.3f}, {vals.max():.3f}]")


# ====================================================================
# 入口
# ====================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='ModelTest_11 端到端模型测试（JSON 原始数据 → 逐帧浓度反演）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument('--data-root', default=DEFAULT_TEST_DATA_ROOT,
                   help=f'测试数据根目录（默认 {DEFAULT_TEST_DATA_ROOT}）')
    p.add_argument('--out', default=None,
                   help=f'逐帧反演结果输出目录（默认 {DEFAULT_OUT_ROOT}；'
                        '同名结果会被覆盖，需要保留多轮时指定独立目录）')
    p.add_argument('--dates', nargs='*', default=None,
                   help='只处理指定日期，如 --dates 20251116 20251117')
    p.add_argument('--start', default=None,
                   help="反演起始时间（精确到小时），如 '2025-11-16 08' 或 2025111608；"
                        "只写日期则从当日 00 时起")
    p.add_argument('--end', default=None,
                   help="反演结束时间（精确到小时），如 '2025-11-18 12' 或 2025111812；"
                        "只写日期则到当日 23 时止")
    p.add_argument('--no-prompt', action='store_true',
                   help='不进行交互式提问。未通过 --start/--end 指定时间段时直接按全量处理'
                        '（供无人值守/批量运行使用）')
    p.add_argument('--max-frames', type=int, default=None,
                   help='最多处理多少帧（快速试跑）')
    p.add_argument('--list', action='store_true',
                   help='只列出将处理的帧，不计算')
    p.add_argument('--no-correction', action='store_true',
                   help='关闭雷达信号校正（仅用于对比验证）')
    p.add_argument('--allow-no-occlusion', action='store_true',
                   help='遮挡角度文件缺失时仍继续（结果不可用于定量评估）')
    p.add_argument('--quiet', action='store_true',
                   help='屏蔽被复用模块内部的逐帧打印（FeatureFusion_04 的遮挡/重叠统计、'
                        'GridInversion_09 的 Step 明细与参数统计），只保留本脚本的进度与汇总')
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        sys.stdout.reconfigure(errors='replace')
    except Exception:
        pass

    # ---------- 时间段：命令行参数优先；都没给则交互询问 ----------
    # 询问结果已归一化为 'YYYYMMDDHH'，_parse_hour_bound 会原样接受，故直接回填
    if not (args.start or args.end) and not args.no_prompt:
        args.start, args.end = _prompt_time_range()

    timings: Dict[str, float] = {}
    t_start = time.time()

    # ---------- Step 0：预检 ----------
    t0 = time.time()
    pre = step0_precheck(args)
    timings['Step0 预检'] = time.time() - t0

    if pre['errors']:
        print("\n[中止] 预检未通过:")
        for e in pre['errors']:
            print(f"  - {e}")
        return 2

    frames = pre.get('frames', [])
    if not frames:
        print("\n[中止] 未发现任何雷达 JSON 帧")
        return 2

    if args.list:
        print("\n[--list] 将处理的帧:")
        if pre.get('start_hour') or pre.get('end_hour'):
            print(f"  时间段: {pre.get('start_hour') or '不限'} ~ {pre.get('end_hour') or '不限'}")
        print(f"  时间跨度: {os.path.basename(frames[0])[:14]} ~ "
              f"{os.path.basename(frames[-1])[:14]}")
        for fp in frames[:20]:
            print(f"  {os.path.basename(fp)}")
        if len(frames) > 20:
            print(f"  ... 其余 {len(frames)-20} 帧")
        return 0

    out_root = os.path.abspath(args.out) if args.out else DEFAULT_OUT_ROOT
    os.makedirs(out_root, exist_ok=True)
    print(f"\n逐帧反演结果输出目录: {out_root}")

    # ---------- Step 1：归一化参数（训练集常量，整段只加载一次）----------
    t0 = time.time()
    normalization = step_normalization()
    timings['Step1 归一化参数'] = time.time() - t0

    # ---------- Step 2：逐帧反演 ----------
    # 从时间段起点开始，每帧独立走完 校正 → 融合 → 归一化 → 模型预测 → k精调 → 网格反演
    t0 = time.time()
    stats = run_per_frame_pipeline(
        frames, pre['radar_root'], pre['air_dir'], pre['meteo_dir'],
        normalization, out_root,
        args.max_frames, not args.no_correction,
        model_type='pretrain', quiet=args.quiet
    )
    timings['Step2 逐帧反演'] = time.time() - t0

    if not stats.get('n_written'):
        print("\n[中止] 未产生任何反演结果")
        return 4

    # ---------- 时间段反演结束后，统一汇总反演误差 ----------
    _print_station_summary(stats.get('acc', {}))
    _print_param_summary(stats.get('agg', {}))

    _banner("全部完成")
    print(f"  解析帧数: {stats['n_parsed']}   成功输出: {stats['n_written']}"
          f"   失败: {stats['n_failed']}")
    print(f"  输出目录: {stats['out_root']}")
    print("")
    for stage, secs in timings.items():
        print(f"  {stage}: {secs:.1f}s")
    print(f"  总用时: {time.time()-t_start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
