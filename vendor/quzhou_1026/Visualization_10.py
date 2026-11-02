#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
可视化模块 - 网格化反演结果可视化

功能1: 读取grid_inversion结果，绘制圆形极坐标平面图（含偏航角校正）
       - 一张图片保留三个子图：消光系数、PM2.5浓度、PM10浓度（从左到右）
功能2: 将图片按时间顺序拼接成动态视频
1

偏航角校正说明:
- 雷达角度0°实际指向正北偏东84°（YAW_ANGLE=84）
- 地理角度 = 雷达角度 + YAW_ANGLE
- 例如: 雷达角度0° → 地理角度84°（指向正北偏东84°）
"""
import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, Normalize, to_rgb
from datetime import datetime
from tqdm import tqdm
import warnings
import imageio  # 用于更可靠的GIF生成
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 导入全局配置
from config import (
    OUTPUT_DIR, PROJECT_ROOT, ATMOSPHERE_DATA_DIR,
    TRAINING_STATIONS_DIR, VALIDATION_STATIONS_DIR,
    RADAR_RANGE, RADAR_RESOLUTION, DISTANCE_GATES,
    ANGLE_RESOLUTION, ANGLE_GATES, ANGLE_MIN, ANGLE_MAX,
    YAW_ANGLE, VALIDATION_STATIONS, STATIONS,
    TRAINING_STATION_SECTORS, SECTOR_ANGLES,
    S_MIN, S_MAX, K_PM25_MIN, K_PM25_MAX, K_PM10_MIN, K_PM10_MAX,
    BLOCKED_ANGLES_FILE
)

# 复用 GridInversion_09 的分片结果仓库（该模块 __main__ 有守卫，导入无副作用），
# 避免在两个文件里各维护一份实现
from GridInversion_09 import GridResultStore

# ==================== 五区域常量（与GridInversion_09保持一致）====================
REGION_CODES = ['A', 'B', 'C', 'D', 'E']

# 区域码 -> 锚定站点名称
STATION_OF_REGION = {cfg['region_code']: name
                     for name, cfg in TRAINING_STATION_SECTORS.items()}
# 站点名称 -> 区域码
REGION_OF_STATION = {name: cfg['region_code']
                     for name, cfg in TRAINING_STATION_SECTORS.items()}
# 区域码 -> (角度起, 角度止)
REGION_RANGES = {code: (cfg['start'], cfg['end'])
                 for code, cfg in SECTOR_ANGLES.items()}

# ==================== 浓度色阶配置 ====================
# 颗粒物（PM2.5 / PM10）色阶：分成 6 个浓度区间，由低到高依次为
#   绿(0~20) / 黄(20~40) / 橙(40~60) / 红(60~80) / 紫(80~100) / 褐红(100~150)
# 同一区间内颜色由浅到深连续渐变（区间内颜色越深代表浓度越高），
# 区间交界处颜色跳变形成清晰台阶，保证 6 个区间互相可区分。
# 达到或超过 PM_COLOR_VMAX(150) 的网格统一取最后一档止色（与 150 完全同色）。
PM_COLOR_VMIN = 0.0
PM_COLOR_VMAX = 150.0


def _pm_band(hi, base_hex, k_light=0.35, k_dark=0.25):
    """
    由区间主色生成 (区间上界, 起色[浅], 止色[深])。

    起色向白混合 k_light、止色向黑混合 k_dark，实现「区间内数值由低到高、
    颜色由浅变深」；相邻区间在边界处从上一档止色跳到下一档起色，形成清晰台阶。
    """
    c = np.array(to_rgb(base_hex), dtype=float)
    light = tuple(np.clip(c + (1.0 - c) * k_light, 0.0, 1.0))
    dark = tuple(np.clip(c * (1.0 - k_dark), 0.0, 1.0))
    return (float(hi), light, dark)


# 每项为 (区间上界, 起色[浅], 止色[深])；主色按用户指定
PM_BANDS = [
    _pm_band(20.0,  '#00E400'),   #    0 ~  20   绿
    _pm_band(40.0,  '#FFFF00'),   #   20 ~  40   黄
    _pm_band(60.0,  '#FF7E00'),   #   40 ~  60   橙
    _pm_band(80.0,  '#FF0000'),   #   60 ~  80   红
    _pm_band(100.0, '#99004C'),   #   80 ~ 100   紫
    _pm_band(150.0, '#7E0023'),   #  100 ~ 150   褐红（≥150 与此同色）
]
# α（消光系数）色阶上限 (km⁻¹)
ALPHA_COLOR_VMAX = 0.3
# α 色阶分段数：离散分段渲染，相邻档位颜色差异明显
COLOR_LEVELS = 20
# 颗粒物 0 或缺失（NaN）值的固定颜色：不参与色阶渐变，单独着色
# （沿用旧色阶的最浅色 E8F5E9，视觉上接近「无数据」；如需改成灰色可用 '#D9D9D9'）
PM_NODATA_COLOR = '#E8F5E9'

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
warnings.filterwarnings('ignore')


class GridVisualization:
    """网格化反演结果可视化类"""

    def __init__(self, model_type: str = 'pretrain'):
        """
        初始化可视化器

        Args:
            model_type: 模型类型 ('pretrain' 或 'rl')
        """
        self.model_type = model_type

        # 输入文件路径
        self.input_file = os.path.join(OUTPUT_DIR, f'grid_inversion_{model_type}.pkl')
        # 分片结果（优先）与分片清单
        self.parts_dir = os.path.join(OUTPUT_DIR, f'grid_inversion_{model_type}_parts')
        self.manifest_file = os.path.join(OUTPUT_DIR,
                                          f'grid_inversion_{model_type}_manifest.json')

        # 输出文件夹
        self.images_dir = os.path.join(OUTPUT_DIR, f'grid_images_{model_type}')
        self.video_file = os.path.join(OUTPUT_DIR, f'grid_video_{model_type}.mp4')
        # 分钟级时间序列
        self.station_csv_file = os.path.join(OUTPUT_DIR, f'station_timeseries_{model_type}.csv')
        # 小时级时间序列
        self.station_hourly_csv_file = os.path.join(OUTPUT_DIR, f'station_timeseries_{model_type}_hourly.csv')
        # 评估结果文件
        self.eval_result_file = os.path.join(OUTPUT_DIR, f'evaluation_result_{model_type}.csv')

        # 创建输出目录
        os.makedirs(self.images_dir, exist_ok=True)

        # 加载结果数据
        self.results = None
        self.distances = np.linspace(0, RADAR_RANGE, DISTANCE_GATES)
        self.angles = np.linspace(ANGLE_MIN, ANGLE_MAX, ANGLE_GATES)

        # ==================== 浓度色阶 ====================
        # 颗粒物：6 个浓度区间，区间内浅→深渐变，区间边界跳变（保证区间区分度）
        self.pm_color_vmax = PM_COLOR_VMAX
        self.pm_color_levels = COLOR_LEVELS

        self.pm25_cmap, self.pm25_norm, self.pm25_bounds = self._build_band_cmap(
            PM_BANDS, PM_COLOR_VMIN, PM_COLOR_VMAX)
        self.pm10_cmap, self.pm10_norm, self.pm10_bounds = self._build_band_cmap(
            PM_BANDS, PM_COLOR_VMIN, PM_COLOR_VMAX)
        # α：保持离散分段
        self.alpha_cmap, self.alpha_norm, self.alpha_bounds = self._build_level_cmap(
            'viridis', COLOR_LEVELS, 0.0, ALPHA_COLOR_VMAX)

        # 颗粒物 0 / 缺失值用独立固定色，不参与色阶渐变
        # （绘制时把 0 与 NaN 一起 mask 掉，由 set_bad 着色）
        self.pm25_cmap.set_bad(PM_NODATA_COLOR)
        self.pm10_cmap.set_bad(PM_NODATA_COLOR)

        # 验证站点位置
        self.validation_stations = VALIDATION_STATIONS

        # 站点监测数据
        self.station_obs_data = {}

        # 加载遮挡角度（包含距离信息）
        self.blocked_angles = self._load_blocked_angles()
        self.occlusion_intervals = self._load_occlusion_intervals()
        self.blocked_mask = self._build_blocked_mask() if self.blocked_angles else None

    @staticmethod
    def _build_band_cmap(bands, vmin: float, vmax: float):
        """
        构建颗粒物的「区间内渐变 + 区间边界跳变」色带。

        - 区间内：颜色由起色（浅）到止色（深）线性渐变，代表该区间内浓度由低到高；
        - 区间边界：上界处颜色直接跳变到下一区间的起色，形成清晰台阶，
          使各浓度区间在图上互相可区分；
        - 上限截断：配合 Normalize(clip=True)，≥ vmax 的值统一取最后一档的止色。

        注意：区间按【实际浓度值】归一化，而非按区间序号等分 ——
        各区间宽度不等（20/20/20/20/20/50），等分会把色带与实际浓度错位。

        Args:
            bands: [(区间上界, 起色, 止色), ...]，区间下界为上一项的上界（首项为 vmin）
            vmin / vmax: 色阶量程

        Returns:
            (cmap, norm, boundaries)：boundaries 为各区间上界，供色条刻度使用
        """
        eps = 1e-4          # 边界跳变的归一化宽度（近似垂直跳变）
        span = max(float(vmax) - float(vmin), 1e-9)
        stops = []
        prev = float(vmin)
        for (hi, c_from, c_to) in bands:
            lo_n = (prev - vmin) / span
            hi_n = (hi - vmin) / span
            stops.append((lo_n, c_from))
            stops.append((max(hi_n - eps, lo_n), c_to))
            prev = hi
        # 末端再钉一次最后一档止色，保证 ≥vmax 与 vmax 完全同色
        stops.append((1.0, bands[-1][2]))

        cmap = LinearSegmentedColormap.from_list('pm_bands', stops, N=512)
        norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
        boundaries = [vmin] + [b[0] for b in bands]
        return cmap, norm, boundaries

    @staticmethod
    def _build_level_cmap(base_name: str, n_levels: int, vmin: float, vmax: float):
        """
        构建「离散分段 + 上限截断」的色带与归一化器。

        - 离散分段：把 [vmin, vmax] 等分为 n_levels 档，每档一个固定颜色。
          相邻档位颜色差异明显，比连续色带更容易分辨数值差异（大幅提升区分度）。
        - 上限截断：BoundaryNorm(clip=True)，凡 ≥ vmax 的值全部落入最后一档，
          因此渲染颜色完全相同。

        Returns:
            (cmap, norm, boundaries)
        """
        base = plt.get_cmap(base_name)
        colors = [base(i / (n_levels - 1)) for i in range(n_levels)]
        cmap = LinearSegmentedColormap.from_list(
            f'{base_name}_{n_levels}', colors, N=n_levels)
        boundaries = np.linspace(vmin, vmax, n_levels + 1)
        norm = BoundaryNorm(boundaries, ncolors=n_levels, clip=True)
        return cmap, norm, boundaries

    @staticmethod
    def _station_prefix(station_name: str) -> str:
        """站点名称 -> 时间序列列名前缀（去掉序号前缀）"""
        prefix = station_name.lstrip('0123456789')
        return prefix if prefix else station_name

    def _load_one_station_obs(self, station_name: str, file_path: str) -> bool:
        """
        加载单个站点的监测数据（分钟级时间索引）

        Args:
            station_name: 站点名称
            file_path: 数据文件路径

        Returns:
            是否加载成功
        """
        if not os.path.exists(file_path):
            print(f"[警告] {station_name}: 数据文件不存在 {file_path}")
            return False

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
                print(f"[警告] {station_name}: 未找到时间列，列名={list(df.columns)}")
                return False

            df['time'] = pd.to_datetime(df[time_col], errors='coerce')
            df = df.dropna(subset=['time'])
            if len(df) == 0:
                print(f"[警告] {station_name}: 无有效时间记录")
                return False
            # 精确到分钟（与FeatureFusion_04/GridInversion_09一致）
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
                print(f"[警告] {station_name}: 未找到PM2.5列，列名={list(df.columns)}")
                return False

            obs_data = pd.DataFrame()
            obs_data['time'] = df['time']
            obs_data['PM25_obs'] = pd.to_numeric(df[pm25_col], errors='coerce')
            if pm10_col is not None:
                obs_data['PM10_obs'] = pd.to_numeric(df[pm10_col], errors='coerce')
            else:
                obs_data['PM10_obs'] = np.nan

            # 负值为异常值，置NaN
            obs_data.loc[obs_data['PM25_obs'] < 0, 'PM25_obs'] = np.nan
            obs_data.loc[obs_data['PM10_obs'] < 0, 'PM10_obs'] = np.nan

            obs_data = obs_data.sort_values('time').reset_index(drop=True)
            self.station_obs_data[station_name] = obs_data

            valid_pm25 = int(obs_data['PM25_obs'].notna().sum())
            valid_pm10 = int(obs_data['PM10_obs'].notna().sum())
            print(f"[OK] {station_name}: {len(obs_data)} 条记录 "
                  f"(有效PM2.5={valid_pm25}, PM10={valid_pm10})")
            return True

        except Exception as e:
            print(f"[错误] 加载 {station_name} 失败: {e}")
            return False

    def load_station_obs_data(self) -> bool:
        """
        加载全部微站监测数据（5个训练站点 + 9个验证站点）

        训练站点用于评估「参与精调的区域」，验证站点用于评估「泛化能力」。

        Returns:
            是否成功加载
        """
        print("\n" + "=" * 60)
        print("加载微站监测数据（训练站点 + 验证站点）")
        print("=" * 60)

        # 训练站点（5个）
        print("\n[训练站点]")
        for station_name, info in STATIONS.items():
            file_name = info.get('data_file', '')
            file_path = os.path.join(TRAINING_STATIONS_DIR, os.path.basename(file_name))
            if not os.path.exists(file_path):
                file_path = os.path.join(ATMOSPHERE_DATA_DIR, file_name)
            self._load_one_station_obs(station_name, file_path)

        # 验证站点（9个）
        print("\n[验证站点]")
        for station_name, info in VALIDATION_STATIONS.items():
            file_name = info.get('data_file', '')
            file_path = os.path.join(VALIDATION_STATIONS_DIR, os.path.basename(file_name))
            if not os.path.exists(file_path):
                file_path = os.path.join(ATMOSPHERE_DATA_DIR, file_name)
            self._load_one_station_obs(station_name, file_path)

        print(f"\n[OK] 成功加载 {len(self.station_obs_data)} 个站点")
        return len(self.station_obs_data) > 0

    @staticmethod
    def _build_obs_index(obs_df: pd.DataFrame) -> dict:
        """构建分钟级监测数据索引 {Timestamp: (PM25, PM10)}，避免逐行扫描"""
        if obs_df is None or len(obs_df) == 0:
            return {}
        return {t: (p25, p10) for t, p25, p10 in
                zip(obs_df['time'],
                    obs_df['PM25_obs'].values,
                    obs_df['PM10_obs'].values)}

    @staticmethod
    def _lookup_obs(obs_index: dict, radar_time, tolerance_min: int = 5):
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

    def compute_evaluation_metrics(self, pred: np.ndarray, obs: np.ndarray) -> dict:
        """
        计算评估指标

        Args:
            pred: 预测值数组
            obs: 观测值数组（已去除缺失值）

        Returns:
            评估指标字典
        """
        # 只保留双方都有效的数据
        valid_mask = (~np.isnan(pred)) & (~np.isnan(obs))
        pred_valid = pred[valid_mask]
        obs_valid = obs[valid_mask]

        if len(pred_valid) < 2:
            return {
                'MRE': np.nan,
                'MAE': np.nan,
                'RMSE': np.nan,
                'R2': np.nan,
                'N': 0
            }

        # 平均相对误差 (Mean Relative Error)
        # 使用obs_valid作为基准，避免除零问题
        obs_safe = np.maximum(obs_valid, 1.0)  # PM浓度最低设为1避免除零
        mre = np.mean(np.abs(pred_valid - obs_valid) / obs_safe)

        # MAE
        mae = mean_absolute_error(obs_valid, pred_valid)

        # RMSE
        rmse = np.sqrt(mean_squared_error(obs_valid, pred_valid))

        # R²
        r2 = r2_score(obs_valid, pred_valid)

        return {
            'MRE': mre,
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
            'N': len(pred_valid)
        }

    def compute_grid_statistics(self, result: dict) -> dict:
        """
        计算单个时刻雷达平面的 α / PM2.5 / PM10 统计量。

        统计基于有效网格点（忽略 NaN），方差为总体方差（np.var, ddof=0）。

        Args:
            result: 单时刻反演结果（含 alpha_grid / pm25_grid / pm10_grid）

        Returns:
            {'α': {...}, 'PM2.5': {...}, 'PM10': {...}}
            每项含 mean / max / min / var / n_valid / nan_pct；无有效数据时为 None
        """
        out = {}
        for key, name in (('alpha_grid', 'α'),
                          ('pm25_grid', 'PM2.5'),
                          ('pm10_grid', 'PM10')):
            grid = result.get(key)
            if grid is None:
                out[name] = None
                continue

            grid = np.asarray(grid)
            valid = grid[~np.isnan(grid)]
            if valid.size == 0:
                out[name] = None
                continue

            out[name] = {
                'mean': float(np.mean(valid)),
                'max': float(np.max(valid)),
                'min': float(np.min(valid)),
                'var': float(np.var(valid)),
                'n_valid': int(valid.size),
                'nan_pct': float((grid.size - valid.size) / grid.size * 100.0),
            }
        return out

    def print_grid_statistics(self):
        """逐时刻打印雷达平面反演结果的 α / PM2.5 / PM10 统计量"""
        if not self.results:
            print("[警告] 无反演结果，跳过统计输出")
            return

        n_times = len(self.results)
        print("\n" + "=" * 100)
        print(f"逐时刻雷达平面反演结果统计（模型: {self.model_type}，共 {n_times} 个时刻）")
        print("=" * 100)
        print("  说明：仅统计有效网格点（忽略 NaN）；方差为总体方差 np.var；"
              f"PM 色阶上限 {self.pm_color_vmax:.0f} μg/m³")

        for i, result in enumerate(self.results, 1):
            t = result.get('time')
            t_str = t.strftime('%Y-%m-%d %H:%M:%S') if hasattr(t, 'strftime') else str(t)
            stats = self.compute_grid_statistics(result)

            print(f"\n[{i}/{n_times}] {t_str}")
            print(f"  {'变量':<7}{'均值':>15}{'最大值':>15}{'最小值':>15}"
                  f"{'方差':>17}{'有效点':>10}{'NaN占比':>10}")
            print("  " + "-" * 87)

            for name in ('α', 'PM2.5', 'PM10'):
                s = stats.get(name)
                if s is None:
                    print(f"  {name:<7}{'无有效数据':>15}")
                    continue
                print(f"  {name:<7}{s['mean']:>15.6g}{s['max']:>15.6g}"
                      f"{s['min']:>15.6g}{s['var']:>17.6g}"
                      f"{s['n_valid']:>10d}{s['nan_pct']:>9.2f}%")

        print("\n" + "=" * 100)

    def evaluate_minute_level(self, df_minute: pd.DataFrame) -> pd.DataFrame:
        """
        评估分钟级反演数据与站点监测数据

        Args:
            df_minute: 分钟级反演时间序列

        Returns:
            评估结果DataFrame
        """
        print("\n" + "=" * 60)
        print("功能4a: 分钟级数据评估")
        print("=" * 60)

        # 加载站点监测数据
        if not self.load_station_obs_data():
            print("[错误] 无法加载站点监测数据")
            return None

        eval_results = []

        # 遍历所有已加载监测数据的站点（5个训练站点 + 9个验证站点）
        for station_name in self.station_obs_data.keys():
            prefix = self._station_prefix(station_name)
            col_pm25 = f'{prefix}_PM25'
            col_pm10 = f'{prefix}_PM10'

            if col_pm25 not in df_minute.columns:
                print(f"[警告] {station_name}: 时间序列中无 {col_pm25} 列，跳过")
                continue

            obs_data = self.station_obs_data[station_name]
            obs_index = self._build_obs_index(obs_data)

            # 分钟级匹配（精确→±1分钟→±5分钟）
            pred_pm25_list, pred_pm10_list = [], []
            obs_pm25_list, obs_pm10_list = [], []

            for _, row in df_minute.iterrows():
                pred25 = row[col_pm25]
                if pd.isna(pred25):
                    continue

                obs25, obs10 = self._lookup_obs(obs_index, row['time'])
                if obs25 is None or pd.isna(obs25):
                    continue

                pred_pm25_list.append(float(pred25))
                pred_pm10_list.append(float(row[col_pm10]) if pd.notna(row[col_pm10]) else np.nan)
                obs_pm25_list.append(float(obs25))
                obs_pm10_list.append(float(obs10) if pd.notna(obs10) else np.nan)

            if len(pred_pm25_list) == 0:
                print(f"[警告] {station_name} 分钟级数据无匹配")
                continue

            region = REGION_OF_STATION.get(station_name)
            role = f'{region}区' if region else '验证站点'
            print(f"\n[站点] {station_name} ({role})")
            print(f"  匹配记录数: {len(pred_pm25_list)}")

            # 提取预测值和观测值
            pred_pm25 = np.array(pred_pm25_list, dtype=float)
            pred_pm10 = np.array(pred_pm10_list, dtype=float)
            obs_pm25 = np.array(obs_pm25_list, dtype=float)
            obs_pm10 = np.array(obs_pm10_list, dtype=float)

            # 计算评估指标
            metrics_pm25 = self.compute_evaluation_metrics(pred_pm25, obs_pm25)
            metrics_pm10 = self.compute_evaluation_metrics(pred_pm10, obs_pm10)

            # 打印结果
            print(f"\n  PM2.5评估结果:")
            print(f"    样本数: {metrics_pm25['N']}")
            print(f"    平均相对误差(MRE): {metrics_pm25['MRE']:.4f} ({metrics_pm25['MRE']*100:.2f}%)")
            print(f"    MAE: {metrics_pm25['MAE']:.2f} μg/m³")
            print(f"    RMSE: {metrics_pm25['RMSE']:.2f} μg/m³")
            print(f"    R²: {metrics_pm25['R2']:.4f}")

            print(f"\n  PM10评估结果:")
            print(f"    样本数: {metrics_pm10['N']}")
            print(f"    平均相对误差(MRE): {metrics_pm10['MRE']:.4f} ({metrics_pm10['MRE']*100:.2f}%)")
            print(f"    MAE: {metrics_pm10['MAE']:.2f} μg/m³")
            print(f"    RMSE: {metrics_pm10['RMSE']:.2f} μg/m³")
            print(f"    R²: {metrics_pm10['R2']:.4f}")

            # 保存结果
            eval_results.append({
                'station': station_name,
                'level': '分钟级',
                'pollutant': 'PM2.5',
                'MRE': metrics_pm25['MRE'],
                'MAE': metrics_pm25['MAE'],
                'RMSE': metrics_pm25['RMSE'],
                'R2': metrics_pm25['R2'],
                'N': metrics_pm25['N']
            })
            eval_results.append({
                'station': station_name,
                'level': '分钟级',
                'pollutant': 'PM10',
                'MRE': metrics_pm10['MRE'],
                'MAE': metrics_pm10['MAE'],
                'RMSE': metrics_pm10['RMSE'],
                'R2': metrics_pm10['R2'],
                'N': metrics_pm10['N']
            })

        return pd.DataFrame(eval_results)

    def evaluate_hourly_level(self, df_hourly: pd.DataFrame) -> pd.DataFrame:
        """
        评估小时级反演数据与站点监测数据

        Args:
            df_hourly: 小时级反演时间序列

        Returns:
            评估结果DataFrame
        """
        print("\n" + "=" * 60)
        print("功能4b: 小时级数据评估")
        print("=" * 60)

        # 确保已加载站点监测数据
        if len(self.station_obs_data) == 0:
            if not self.load_station_obs_data():
                print("[错误] 无法加载站点监测数据")
                return None

        eval_results = []

        # 遍历所有已加载监测数据的站点（5个训练站点 + 9个验证站点）
        for station_name in self.station_obs_data.keys():
            prefix = self._station_prefix(station_name)
            col_pm25 = f'{prefix}_PM25'
            col_pm10 = f'{prefix}_PM10'

            if col_pm25 not in df_hourly.columns:
                print(f"[警告] {station_name}: 时间序列中无 {col_pm25} 列，跳过")
                continue

            obs_data = self.station_obs_data[station_name].copy()

            # 监测数据按小时取平均（与反演小时级数据口径一致）
            obs_data['hour'] = obs_data['time'].dt.strftime('%Y-%m-%d %H')
            obs_hourly = (obs_data.groupby('hour')[['PM25_obs', 'PM10_obs']]
                          .mean().reset_index())

            # df_hourly的time列格式为字符串 'YYYY-MM-DD HH'
            df_h = df_hourly[['time', col_pm25, col_pm10]].copy()
            df_h['hour'] = df_h['time']

            merged = df_h.merge(obs_hourly, on='hour', how='inner')

            if len(merged) == 0:
                print(f"[警告] {station_name} 小时级数据无匹配")
                continue

            region = REGION_OF_STATION.get(station_name)
            role = f'{region}区' if region else '验证站点'
            print(f"\n[站点] {station_name} ({role})")
            print(f"  匹配记录数: {len(merged)}")

            # 提取预测值和观测值
            pred_pm25 = merged[col_pm25].values
            pred_pm10 = merged[col_pm10].values
            obs_pm25 = merged['PM25_obs'].values
            obs_pm10 = merged['PM10_obs'].values

            # 计算评估指标
            metrics_pm25 = self.compute_evaluation_metrics(pred_pm25, obs_pm25)
            metrics_pm10 = self.compute_evaluation_metrics(pred_pm10, obs_pm10)

            # 打印结果
            print(f"\n  PM2.5评估结果:")
            print(f"    样本数: {metrics_pm25['N']}")
            print(f"    平均相对误差(MRE): {metrics_pm25['MRE']:.4f} ({metrics_pm25['MRE']*100:.2f}%)")
            print(f"    MAE: {metrics_pm25['MAE']:.2f} μg/m³")
            print(f"    RMSE: {metrics_pm25['RMSE']:.2f} μg/m³")
            print(f"    R²: {metrics_pm25['R2']:.4f}")

            print(f"\n  PM10评估结果:")
            print(f"    样本数: {metrics_pm10['N']}")
            print(f"    平均相对误差(MRE): {metrics_pm10['MRE']:.4f} ({metrics_pm10['MRE']*100:.2f}%)")
            print(f"    MAE: {metrics_pm10['MAE']:.2f} μg/m³")
            print(f"    RMSE: {metrics_pm10['RMSE']:.2f} μg/m³")
            print(f"    R²: {metrics_pm10['R2']:.4f}")

            # 保存结果
            eval_results.append({
                'station': station_name,
                'level': '小时级',
                'pollutant': 'PM2.5',
                'MRE': metrics_pm25['MRE'],
                'MAE': metrics_pm25['MAE'],
                'RMSE': metrics_pm25['RMSE'],
                'R2': metrics_pm25['R2'],
                'N': metrics_pm25['N']
            })
            eval_results.append({
                'station': station_name,
                'level': '小时级',
                'pollutant': 'PM10',
                'MRE': metrics_pm10['MRE'],
                'MAE': metrics_pm10['MAE'],
                'RMSE': metrics_pm10['RMSE'],
                'R2': metrics_pm10['R2'],
                'N': metrics_pm10['N']
            })

        return pd.DataFrame(eval_results)

    def load_results(self) -> bool:
        """
        加载网格化反演结果。

        优先读取分片结果（grid_inversion_{model}_manifest.json + *_parts/part_*.pkl），
        由 GridResultStore 按需加载，避免把所有时刻的 250×500 网格一次性读入内存；
        未找到分片清单时回退读取旧的单文件 pkl。
        """
        self.results = None

        # ---------- 1) 优先：分片结果 ----------
        if os.path.exists(self.manifest_file):
            try:
                with open(self.manifest_file, 'r', encoding='utf-8') as f:
                    mf = json.load(f)
                part_files = mf.get('part_files', [])
                if part_files:
                    self.results = GridResultStore(
                        part_files=part_files,
                        model_type=mf.get('model_type', self.model_type),
                        grid_shape=mf.get('grid_shape'),
                        part_counts=mf.get('part_counts'),
                        times=mf.get('times'),
                    )
                    print(f"[OK] 加载分片结果: {len(self.results)} 个时刻 "
                          f"（{len(part_files)} 个分片，按需加载，清单写入于 "
                          f"{mf.get('written_at', '未知')}）")
                else:
                    print(f"[警告] 分片清单无 part_files 字段，回退单文件模式")
            except Exception as e:
                print(f"[警告] 分片清单加载失败: {e}，回退单文件模式")
                self.results = None

        # ---------- 1.5) 分片存在但清单缺失：运行很可能中断，尽力恢复部分结果 ----------
        if self.results is None and os.path.isdir(self.parts_dir):
            part_files = sorted(
                os.path.join(self.parts_dir, n)
                for n in os.listdir(self.parts_dir)
                if n.startswith('part_') and n.endswith('.pkl'))
            if part_files:
                self.results = GridResultStore(part_files, self.model_type)
                print(f"[警告] 未找到分片清单: {self.manifest_file}")
                print(f"[警告] 但发现 {len(part_files)} 个分片文件，"
                      f"推测 GridInversion_09.py 上次运行被中断")
                print(f"[提示] 已加载这 {len(self.results)} 个时刻的【部分】结果；"
                      f"需要完整结果请重跑 GridInversion_09.py")

        # ---------- 2) 回退：旧的单文件 pkl ----------
        if self.results is None:
            if not os.path.exists(self.input_file):
                print(f"[错误] 分片清单与单文件均不存在:")
                print(f"        分片清单: {self.manifest_file}")
                print(f"        单文件  : {self.input_file}")
                print(f"        请先运行 GridInversion_09.py 生成结果")
                return False
            try:
                with open(self.input_file, 'rb') as f:
                    data = pickle.load(f)
                self.results = data.get('results', [])
                print(f"[OK] 加载 {len(self.results)} 个时刻的反演结果（旧单文件模式）")
                print(f"[提示] 未找到分片清单，建议重跑 GridInversion_09.py 以启用按需加载")
            except Exception as e:
                print(f"[错误] 单文件加载失败: {e}")
                return False

        # ---------- 3) 结构校验 ----------
        if len(self.results) > 0:
            first_result = self.results[0]
            print(f"[验证] 数据结构包含的键: {list(first_result.keys())}")

            pm25_shape = first_result['pm25_grid'].shape
            print(f"[验证] PM2.5网格形状: {pm25_shape} (期望: {DISTANCE_GATES}×{ANGLE_GATES})")

            angles_loaded = first_result.get('angles', self.angles)
            print(f"[验证] 角度范围: {angles_loaded[0]:.1f}° ~ {angles_loaded[-1]:.1f}°")

        return len(self.results) > 0

    def radar_to_geo_angle(self, radar_angle: float) -> float:
        """
        雷达角度转换为地理角度

        Args:
            radar_angle: 雷达扫描角度（度）

        Returns:
            地理方位角（相对于正北，顺时针）
        """
        # 地理角度 = 雷达角度 + 偏航角
        geo_angle = radar_angle + YAW_ANGLE

        # 转换到0-360范围
        geo_angle = geo_angle % 360

        return geo_angle

    def geo_to_radar_angle(self, geo_angle: float) -> float:
        """
        地理角度转换为雷达角度

        Args:
            geo_angle: 地理方位角（相对于正北）

        Returns:
            雷达扫描角度
        """
        radar_angle = geo_angle - YAW_ANGLE

        # 调整到雷达角度范围
        while radar_angle < ANGLE_MIN:
            radar_angle += 360
        while radar_angle > ANGLE_MAX:
            radar_angle -= 360

        return radar_angle

    def find_station_indices(self, station_distance: float, station_radar_angle: float) -> tuple:
        """
        找到站点在网格中的位置

        Args:
            station_distance: 站点距离
            station_radar_angle: 站点的雷达角度 (度)
                                注意：config.py中的azimuth字段是雷达角度

        Returns:
            (distance_idx, angle_idx)
        """
        # 找距离索引
        distance_idx = np.argmin(np.abs(self.distances - station_distance))

        # 找角度索引（直接使用雷达角度）
        angle_idx = np.argmin(np.abs(self.angles - station_radar_angle))

        return distance_idx, angle_idx

    # ==================== 遮挡角度处理 ====================

    def _load_blocked_angles(self) -> list:
        """加载遮挡角度列表（雷达角度坐标系）"""
        if os.path.exists(BLOCKED_ANGLES_FILE):
            try:
                with open(BLOCKED_ANGLES_FILE, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                blocked = data.get('blocked_angles', [])
                print(f"[OK] 加载 {len(blocked)} 个遮挡角度")
                return blocked
            except Exception as e:
                print(f"[警告] 加载遮挡角度失败: {e}")
        return []

    def _load_occlusion_intervals(self) -> list:
        """
        加载遮挡区间信息（包含距离信息）

        Returns:
            遮挡区间列表，每个元素包含：
            - radar_start, radar_end: 雷达角度范围
            - occl_start, occl_end: 遮挡距离范围（km）
        """
        if os.path.exists(BLOCKED_ANGLES_FILE):
            try:
                with open(BLOCKED_ANGLES_FILE, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                intervals = data.get('occlusion_intervals_geo', [])
                if intervals:
                    print(f"[OK] 加载 {len(intervals)} 个遮挡区间（含距离信息）")
                return intervals
            except Exception as e:
                print(f"[警告] 加载遮挡区间失败: {e}")
        return []

    def _build_blocked_mask(self) -> np.ndarray:
        """
        构建遮挡角度掩码

        Returns:
            bool数组，长度=ANGLE_GATES，True=该角度被遮挡
        """
        mask = np.zeros(ANGLE_GATES, dtype=bool)
        if not self.blocked_angles:
            return mask

        for blocked_angle in self.blocked_angles:
            idx = np.argmin(np.abs(self.angles - blocked_angle))
            mask[idx] = True

        blocked_count = np.sum(mask)
        print(f"[信息] 遮挡角度掩码: {blocked_count}/{ANGLE_GATES} 个角度门被标记")
        return mask

    def _mark_blocked_as_nan(self, grid_data: np.ndarray) -> np.ndarray:
        """
        将网格数据中遮挡区域标记为NaN（考虑距离信息）

        遮挡逻辑：
        - occl_start: 遮挡起始距离（从该距离开始被遮挡）
        - 小于occl_start的距离是有效的（信号可到达）
        - 大于等于occl_start的距离是遮挡区域（信号被阻挡）

        重要修正：
        - near_full类型的区间表示遮挡从近场边界开始，实际可能只是少数角度
        - 使用occl_start_range中的最大值作为遮挡起始距离（更保守）
        - 只处理partial类型的遮挡区间

        Args:
            grid_data: 原始网格数据 (DISTANCE_GATES × ANGLE_GATES)

        Returns:
            标记后的网格数据，遮挡区域为NaN
        """
        if not self.occlusion_intervals:
            # 没有距离信息，回退到简单按角度标记
            if self.blocked_mask is None or not np.any(self.blocked_mask):
                return grid_data
            result = grid_data.copy()
            blocked_indices = np.where(self.blocked_mask)[0]
            result[:, blocked_indices] = np.nan
            return result

        result = grid_data.copy()

        # 遍历每个遮挡区间
        for interval in self.occlusion_intervals:
            radar_start = interval.get('radar_start')
            radar_end = interval.get('radar_end')
            occl_type = interval.get('type', 'partial')

            # 跳过near_full类型（这些区间可能只是边界角度，不应影响全局）
            if occl_type == 'near_full':
                continue

            # 获取遮挡起始距离
            occl_start = interval.get('occl_start', 0)

            # 使用occl_start_range的最大值（更保守的估计）
            occl_start_range = interval.get('occl_start_range', [occl_start])
            if isinstance(occl_start_range, list) and len(occl_start_range) >= 2:
                # 取范围中的最大值作为遮挡起始距离
                occl_start = max(occl_start_range)

            # 找到遮挡起始距离对应的距离门索引
            occl_start_idx = np.argmin(np.abs(self.distances - occl_start))

            # 找到该角度范围内的所有角度门索引
            for angle_idx, angle in enumerate(self.angles):
                if radar_start <= angle <= radar_end:
                    # 从遮挡起始距离到探测末端都标记为NaN
                    # 遮挡起始距离之前的数据保留（有效信号）
                    result[occl_start_idx:, angle_idx] = np.nan

        return result

    def diagnose_angle_anomalies(self):
        """
        诊断各角度PM2.5异常状况：绘制PM2.5随角度变化的曲线
        对所有时刻和所有距离门取平均，识别高值角度

        注意：高值角度不一定是问题！
        - 站点核心区（各区域锚定站点附近）PM值本来就应该较高
        - 因为这些区域使用站点真实PM反推边界值，结果更准确
        - 本方法仅用于分析，诊断结果不应替换遮挡掩码
        """
        print("\n" + "=" * 60)
        print("角度异常诊断：PM2.5随雷达角度变化")
        print("=" * 60)

        if not self.results:
            if not self.load_results():
                print("[错误] 无数据可分析")
                return

        # 对每个角度，累加所有时刻、所有距离门的PM2.5
        angle_pm25_sum = np.zeros(ANGLE_GATES)
        angle_alpha_sum = np.zeros(ANGLE_GATES)
        count = 0

        for result in tqdm(self.results, desc="诊断分析"):
            pm25 = np.nan_to_num(result['pm25_grid'], nan=0)
            alpha = np.nan_to_num(result['alpha_grid'], nan=0)
            angle_pm25_sum += np.mean(pm25, axis=0)  # 对各距离门取平均
            angle_alpha_sum += np.mean(alpha, axis=0)
            count += 1

        angle_pm25_mean = angle_pm25_sum / count
        angle_alpha_mean = angle_alpha_sum / count

        # 找异常角度：超过全局均值 + 2倍标准差
        global_mean = np.mean(angle_pm25_mean)
        global_std = np.std(angle_pm25_mean)
        threshold = global_mean + 2 * global_std
        anomaly_mask = angle_pm25_mean > threshold
        anomaly_indices = np.where(anomaly_mask)[0]

        print(f"\n全局PM2.5均值: {global_mean:.1f} μg/m³, 标准差: {global_std:.1f}")
        print(f"异常阈值(均值+2σ): {threshold:.1f} μg/m³")
        print(f"异常角度数: {len(anomaly_indices)} / {ANGLE_GATES}")

        if len(anomaly_indices) > 0:
            print(f"\n异常角度列表（雷达角度坐标系）:")

            for idx in anomaly_indices:
                radar_angle = self.angles[idx]
                geo_angle = self.radar_to_geo_angle(radar_angle)
                pm25_val = angle_pm25_mean[idx]
                alpha_val = angle_alpha_mean[idx]
                blocked_tag = " [遮挡标记]" if (self.blocked_mask is not None and self.blocked_mask[idx]) else ""

                # 判断是否位于某区域站点核心区（±5°）
                station_tag = ""
                for region in REGION_CODES:
                    azimuth = STATIONS[STATION_OF_REGION[region]]['azimuth']
                    if abs(radar_angle - azimuth) <= 5:
                        station_tag = f" [{region}区核心]"
                        break

                print(f"  索引{idx:3d}: 雷达{radar_angle:6.2f}° → 地理{geo_angle:5.1f}°, "
                      f"PM2.5={pm25_val:.1f}, alpha={alpha_val:.4f}{blocked_tag}{station_tag}")

        # 绘制诊断图
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))

        radar_angles = self.angles
        geo_angles = np.array([self.radar_to_geo_angle(a) for a in radar_angles])

        # 五区域站点方位角与配色
        region_colors = {region: color for region, color in zip(
            REGION_CODES, ['green', 'blue', 'cyan', 'magenta', 'orange'])}
        region_azimuths = {r: STATIONS[STATION_OF_REGION[r]]['azimuth']
                           for r in REGION_CODES}

        # 子图1：PM2.5随角度变化
        ax1.plot(radar_angles, angle_pm25_mean, 'b-', lw=1.5, label='PM2.5均值')
        ax1.axhline(global_mean, color='gray', ls='--', label=f'全局均值={global_mean:.1f}')
        ax1.axhline(threshold, color='r', ls='--', label=f'异常阈值={threshold:.1f}')

        # 标注各区域站点核心区背景
        y_max = max(angle_pm25_mean.max() * 1.1, threshold * 1.2)
        for region in REGION_CODES:
            az = region_azimuths[region]
            ax1.axvspan(az - 5, az + 5, alpha=0.15, color=region_colors[region],
                        label=f'{region}区核心(±5°)')

        if len(anomaly_indices) > 0:
            ax1.scatter(radar_angles[anomaly_indices], angle_pm25_mean[anomaly_indices],
                       color='red', s=30, zorder=5, label=f'异常角度({len(anomaly_indices)}个)')
        # 标注遮挡角度
        if self.blocked_mask is not None:
            blocked_angles_plot = radar_angles[self.blocked_mask]
            ax1.scatter(blocked_angles_plot, angle_pm25_mean[self.blocked_mask],
                       color='green', marker='x', s=20, zorder=3, label='预识别遮挡角度')

        # 标注各区域站点位置
        for region in REGION_CODES:
            ax1.axvline(region_azimuths[region], color=region_colors[region],
                        ls=':', lw=2, alpha=0.7)

        ax1.set_xlabel('雷达角度 (°)')
        ax1.set_ylabel('PM2.5均值 (μg/m³)')
        ax1.set_title('各角度PM2.5均值（站点核心区PM值较高是正常的）')
        ax1.legend(fontsize=8, loc='upper right')
        ax1.grid(True, alpha=0.3)

        # 添加地理角度标注（在顶部）
        ax1_twin = ax1.twiny()
        tick_positions = np.linspace(radar_angles[0], radar_angles[-1], 9)
        tick_labels = [f'{self.radar_to_geo_angle(a):.0f}°' for a in tick_positions]
        ax1_twin.set_xlim(ax1.get_xlim())
        ax1_twin.set_xticks(tick_positions)
        ax1_twin.set_xticklabels(tick_labels, fontsize=8)
        ax1_twin.set_xlabel('地理方位角', fontsize=10)

        # 子图2：alpha随角度变化
        ax2.plot(radar_angles, angle_alpha_mean, 'g-', lw=1.5, label='α均值')
        if len(anomaly_indices) > 0:
            ax2.scatter(radar_angles[anomaly_indices], angle_alpha_mean[anomaly_indices],
                       color='red', s=30, zorder=5, label='异常角度')
        if self.blocked_mask is not None:
            ax2.scatter(radar_angles[self.blocked_mask], angle_alpha_mean[self.blocked_mask],
                       color='green', marker='x', s=20, zorder=3, label='预识别遮挡角度')
        ax2.set_xlabel('雷达角度 (°)')
        ax2.set_ylabel('消光系数α均值 (km⁻¹)')
        ax2.set_title('各角度消光系数α均值 (所有时刻×所有距离门平均)')
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3)

        ax2_twin = ax2.twiny()
        ax2_twin.set_xlim(ax2.get_xlim())
        ax2_twin.set_xticks(tick_positions)
        ax2_twin.set_xticklabels(tick_labels, fontsize=8)
        ax2_twin.set_xlabel('地理方位角', fontsize=10)

        plt.suptitle('角度异常诊断分析', fontsize=14, fontweight='bold')
        plt.tight_layout()

        # 保存诊断图
        save_path = os.path.join(OUTPUT_DIR, f'diagnosis_angle_anomaly_{self.model_type}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\n[OK] 诊断图已保存: {save_path}")

        return anomaly_indices

    def plot_single_frame(self, result: dict, save_path: str) -> None:
        """
        绘制单个时刻的圆形极坐标图
        修改：三个子图从左到右分别是消光系数、PM2.5浓度、PM10浓度

        注意：不再对遮挡区域做任何处理，直接使用原始网格数据
        有数据就是有数据，没数据就是没数据

        Args:
            result: 单个时刻的反演结果
            save_path: 图片保存路径
        """
        time = result['time']
        pm25_grid = result['pm25_grid']
        pm10_grid = result['pm10_grid']
        alpha_grid = result['alpha_grid']
        S_grid = result['S_grid']
        k_pm25_grid = result['k_pm25_grid']
        k_pm10_grid = result['k_pm10_grid']

        # ===== 诊断信息：打印NaN统计 =====
        alpha_nan_pct = np.mean(np.isnan(alpha_grid)) * 100
        pm25_nan_pct = np.mean(np.isnan(pm25_grid)) * 100
        pm10_nan_pct = np.mean(np.isnan(pm10_grid)) * 100
        print(f"\n[{time.strftime('%H:%M:%S')}] NaN比例: α={alpha_nan_pct:.1f}%, PM2.5={pm25_nan_pct:.1f}%, PM10={pm10_nan_pct:.1f}%")

        # 检查是否有有效数据
        alpha_valid = np.sum(~np.isnan(alpha_grid))
        pm25_valid = np.sum(~np.isnan(pm25_grid))
        print(f"  有效数据点: α={alpha_valid}, PM2.5={pm25_valid}")

        # 直接使用原始网格数据，不对遮挡区域做任何处理
        # 有数据就是有数据，没数据就是没数据（NaN值会自动显示为灰色）
        # 移除遮挡区域标记逻辑，保持数据原样

        # 创建极坐标网格
        radar_angles = self.angles  # 雷达角度
        # 注意：config.py中的站点azimuth是雷达角度，不是地理角度
        # 需要转换为地理角度用于极坐标显示：地理角度 = 雷达角度 + 84°
        geo_angles = np.array([self.radar_to_geo_angle(a) for a in radar_angles])  # 地理角度

        # 转换为弧度
        # 当设置了 set_theta_zero_location('N') 和 set_theta_direction(-1) 后，
        # 极坐标系统与地理方位角系统一致（0°=北，90°=东，顺时针增加）
        polar_angles_rad = np.deg2rad(geo_angles)

        # 创建距离网格
        r = self.distances

        # 创建1x3子图布局（从左到右：消光系数、PM2.5、PM10）
        fig = plt.figure(figsize=(18, 6))

        # meshgrid: R是距离，Theta是角度
        R, Theta = np.meshgrid(r, polar_angles_rad)

        # ===== 子图1: 消光系数分布（左侧） =====
        ax1 = fig.add_subplot(131, projection='polar')

        # 将NaN替换为0，使灰白色区域显示为最小值颜色
        alpha_plot = np.nan_to_num(alpha_grid.T, nan=0)

        im1 = ax1.pcolormesh(Theta, R, alpha_plot, cmap=self.alpha_cmap,
                             norm=self.alpha_norm, shading='auto')

        ax1.set_theta_zero_location('N')  # 0°在正北
        ax1.set_theta_direction(-1)  # 顺时针方向
        ax1.set_rlim(0, RADAR_RANGE)
        ax1.set_rticks([0, 2, 4, 6])
        ax1.set_title('消光系数 α (km⁻¹)', fontsize=14, pad=20)

        # 添加色条
        cbar1 = plt.colorbar(im1, ax=ax1, pad=0.1, shrink=0.7,
                             ticks=self.alpha_bounds[::4])
        cbar1.set_label('α (km⁻¹)', fontsize=10)

        # 标记站点位置
        # 注意：config.py中的azimuth是雷达角度，需要转换为地理角度用于极坐标显示
        for name, info in STATIONS.items():
            station_r = info['distance']
            station_radar_angle = info['azimuth']  # 这是雷达角度
            station_geo_angle = self.radar_to_geo_angle(station_radar_angle)  # 转换为地理角度
            station_polar_rad = np.deg2rad(station_geo_angle)
            ax1.plot(station_polar_rad, station_r, 'b^', markersize=10)
            ax1.annotate(name, (station_polar_rad, station_r), fontsize=8,
                        ha='center', va='bottom', color='blue')

        for name, info in VALIDATION_STATIONS.items():
            station_r = info['distance']
            station_radar_angle = info['azimuth']  # 这是雷达角度
            station_geo_angle = self.radar_to_geo_angle(station_radar_angle)  # 转换为地理角度
            station_polar_rad = np.deg2rad(station_geo_angle)
            ax1.plot(station_polar_rad, station_r, 'g^', markersize=10)
            ax1.annotate(name, (station_polar_rad, station_r), fontsize=8,
                        ha='center', va='bottom', color='green')

        # ===== 子图2: PM2.5浓度分布（中间） =====
        ax2 = fig.add_subplot(132, projection='polar')

        # 0 或缺失值统一 mask 掉，由 cmap.set_bad 用固定色着色（不参与色阶渐变）
        pm25_plot = np.ma.masked_where(
            ~(np.isfinite(pm25_grid.T) & (pm25_grid.T > 0)), pm25_grid.T)

        im2 = ax2.pcolormesh(Theta, R, pm25_plot, cmap=self.pm25_cmap,
                             norm=self.pm25_norm, shading='auto')

        ax2.set_theta_zero_location('N')
        ax2.set_theta_direction(-1)
        ax2.set_rlim(0, RADAR_RANGE)
        ax2.set_rticks([0, 2, 4, 6])
        ax2.set_title('PM2.5浓度 (μg/m³)', fontsize=14, pad=20)

        # 色条：6 个浓度区间的边界刻度；最高档标注为 ≥PM_COLOR_VMAX（该值及以上同色）
        pm_ticks = self.pm25_bounds
        cbar2 = plt.colorbar(im2, ax=ax2, pad=0.1, shrink=0.7, ticks=pm_ticks)
        cbar2.ax.set_yticklabels(
            [f'{t:.0f}' for t in pm_ticks[:-1]] + [f'≥{self.pm_color_vmax:.0f}'])
        cbar2.set_label('PM2.5 (μg/m³)', fontsize=10)

        # 标记站点位置
        for name, info in STATIONS.items():
            station_r = info['distance']
            station_radar_angle = info['azimuth']  # 雷达角度
            station_geo_angle = self.radar_to_geo_angle(station_radar_angle)  # 转换为地理角度
            station_polar_rad = np.deg2rad(station_geo_angle)
            ax2.plot(station_polar_rad, station_r, 'b^', markersize=10)

        for name, info in VALIDATION_STATIONS.items():
            station_r = info['distance']
            station_radar_angle = info['azimuth']  # 雷达角度
            station_geo_angle = self.radar_to_geo_angle(station_radar_angle)  # 转换为地理角度
            station_polar_rad = np.deg2rad(station_geo_angle)
            ax2.plot(station_polar_rad, station_r, 'g^', markersize=10)

        # ===== 子图3: PM10浓度分布（右侧） =====
        ax3 = fig.add_subplot(133, projection='polar')

        # 0 或缺失值统一 mask 掉，由 cmap.set_bad 用固定色着色（不参与色阶渐变）
        pm10_plot = np.ma.masked_where(
            ~(np.isfinite(pm10_grid.T) & (pm10_grid.T > 0)), pm10_grid.T)

        im3 = ax3.pcolormesh(Theta, R, pm10_plot, cmap=self.pm10_cmap,
                             norm=self.pm10_norm, shading='auto')

        ax3.set_theta_zero_location('N')
        ax3.set_theta_direction(-1)
        ax3.set_rlim(0, RADAR_RANGE)
        ax3.set_rticks([0, 2, 4, 6])
        ax3.set_title('PM10浓度 (μg/m³)', fontsize=14, pad=20)

        # 色条：6 个浓度区间的边界刻度；最高档标注为 ≥PM_COLOR_VMAX（该值及以上同色）
        cbar3 = plt.colorbar(im3, ax=ax3, pad=0.1, shrink=0.7, ticks=pm_ticks)
        cbar3.ax.set_yticklabels(
            [f'{t:.0f}' for t in pm_ticks[:-1]] + [f'≥{self.pm_color_vmax:.0f}'])
        cbar3.set_label('PM10 (μg/m³)', fontsize=10)

        # 标记站点位置
        for name, info in STATIONS.items():
            station_r = info['distance']
            station_radar_angle = info['azimuth']  # 雷达角度
            station_geo_angle = self.radar_to_geo_angle(station_radar_angle)  # 转换为地理角度
            station_polar_rad = np.deg2rad(station_geo_angle)
            ax3.plot(station_polar_rad, station_r, 'b^', markersize=10)

        for name, info in VALIDATION_STATIONS.items():
            station_r = info['distance']
            station_radar_angle = info['azimuth']  # 雷达角度
            station_geo_angle = self.radar_to_geo_angle(station_radar_angle)  # 转换为地理角度
            station_polar_rad = np.deg2rad(station_geo_angle)
            ax3.plot(station_polar_rad, station_r, 'g^', markersize=10)

        # ===== 标题显示时间 =====
        time_str = time.strftime('%Y-%m-%d %H:%M:%S')
        fig.suptitle(f'网格化反演结果 - {time_str}', fontsize=16, fontweight='bold')

        plt.tight_layout(rect=[0, 0, 1, 0.92])
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    def check_existing_images(self) -> tuple:
        """
        检查图片目录中已有的图片文件

        Returns:
            (exist_count, image_paths): 已存在图片数量和路径列表
        """
        if not os.path.exists(self.images_dir):
            return 0, []

        # 获取所有png文件
        image_files = sorted([f for f in os.listdir(self.images_dir) if f.endswith('.png')])
        image_paths = [os.path.join(self.images_dir, f) for f in image_files]

        return len(image_files), image_paths

    def generate_all_frames(self, skip_if_exist: bool = True) -> list:
        """
        功能1: 生成所有时刻的极坐标平面图

        Args:
            skip_if_exist: 如果图片已存在且数量匹配，是否跳过生成

        Returns:
            图片文件路径列表
        """
        print("\n" + "=" * 60)
        print("功能1: 生成极坐标平面图（三子图：消光系数、PM2.5、PM10）")
        print("=" * 60)

        # 先检查已有图片
        exist_count, exist_paths = self.check_existing_images()

        # 加载结果数据以获取预期数量
        if not self.load_results():
            return []

        expected_count = len(self.results)

        # 判断是否跳过生成
        if skip_if_exist and exist_count > 0:
            # 检查数量是否匹配
            if exist_count >= expected_count:
                print(f"\n[提示] 图片目录已存在 {exist_count} 张图片")
                print(f"[提示] 预期需要 {expected_count} 张图片，数量匹配")
                print(f"[OK] 跳过图片生成，使用已有图片")
                print(f"[OK] 图片保存路径: {self.images_dir}")
                return exist_paths
            elif exist_count > 0:
                print(f"\n[提示] 图片目录已存在 {exist_count} 张图片")
                print(f"[提示] 预期需要 {expected_count} 张图片，数量不匹配")
                print(f"[提示] 将重新生成所有图片...")
            else:
                print(f"\n[提示] 图片目录为空，开始生成图片...")

        # 打印偏航角校正验证信息
        print("\n[偏航角校正验证]")
        print(f"  雷达偏航角(YAW_ANGLE): {YAW_ANGLE}°")
        print(f"  雷达角度范围: {ANGLE_MIN}° ~ {ANGLE_MAX}°")

        # 验证几个关键角度的转换
        test_angles = [0, 90, 180, 270]
        for radar_angle in test_angles:
            geo_angle = self.radar_to_geo_angle(radar_angle)
            back_radar = self.geo_to_radar_angle(geo_angle)
            print(f"  雷达角度 {radar_angle}° → 地理角度 {geo_angle:.1f}° → 反算雷达角度 {back_radar:.1f}°")

        # 验证站点位置转换
        print("\n[站点位置验证]")
        print("  注意：config.py中的azimuth是雷达角度，不是地理方位角")
        for name, info in STATIONS.items():
            radar_angle = info['azimuth']  # 这是雷达角度
            geo_angle = self.radar_to_geo_angle(radar_angle)  # 转换为地理角度
            print(f"  {name}: 雷达角度 {radar_angle}° → 地理方位角 {geo_angle:.1f}°")

        for name, info in VALIDATION_STATIONS.items():
            radar_angle = info['azimuth']  # 这是雷达角度
            geo_angle = self.radar_to_geo_angle(radar_angle)  # 转换为地理角度
            dist_idx, angle_idx = self.find_station_indices(info['distance'], radar_angle)
            print(f"  {name}: 雷达角度 {radar_angle}° → 地理方位角 {geo_angle:.1f}°, "
                  f"网格位置({dist_idx}, {angle_idx})")

        # 打印遮挡角度处理信息
        if self.occlusion_intervals:
            print("\n[遮挡区域信息（仅供参考）]")
            print(f"  共 {len(self.occlusion_intervals)} 个遮挡区间")
            print(f"  [处理方式] 不对遮挡区域做任何处理，直接使用原始网格数据")
            print(f"  [说明] 有数据就是有数据，没数据就是没数据（NaN显示为灰色）")
            # 显示几个典型遮挡区间的信息
            print(f"  示例遮挡区间（前3个）:")
            for i, interval in enumerate(self.occlusion_intervals[:3]):
                print(f"    角度 {interval.get('radar_start', 0):.1f}° ~ {interval.get('radar_end', 0):.1f}°: "
                      f"遮挡距离 {interval.get('occl_start', 0):.2f}km ~ {interval.get('occl_end', RADAR_RANGE):.2f}km")
        elif self.blocked_mask is not None and np.any(self.blocked_mask):
            print("\n[遮挡角度信息（仅供参考）]")
            print(f"  共 {np.sum(self.blocked_mask)} 个角度门被标记为遮挡")
            print(f"  [处理方式] 不对遮挡区域做任何处理，直接使用原始网格数据")
        else:
            print("\n[遮挡角度] 无遮挡角度数据")

        # 清空已有图片（如果需要重新生成）
        if exist_count > 0 and exist_count < expected_count:
            print(f"\n[提示] 清空已有图片...")
            for path in exist_paths:
                try:
                    os.remove(path)
                except:
                    pass

        # 生成图片
        image_paths = []
        print(f"\n开始生成 {expected_count} 个时刻的图片...")

        for i, result in enumerate(tqdm(self.results, desc="生成图片")):
            time = result['time']
            time_str = time.strftime('%Y%m%d_%H%M%S')
            save_path = os.path.join(self.images_dir, f'grid_{time_str}.png')

            # 如果文件已存在且跳过生成，则不重复生成
            if skip_if_exist and os.path.exists(save_path):
                image_paths.append(save_path)
                continue

            self.plot_single_frame(result, save_path)
            image_paths.append(save_path)

        print(f"\n[OK] 图片处理完成: {len(image_paths)} 张")
        print(f"[OK] 图片保存路径: {self.images_dir}")

        return image_paths

    def create_video(self, fps: int = 5, time_range: tuple = None) -> str:
        """
        功能2: 将图片拼接成动态视频（使用imageio生成GIF，更可靠）

        Args:
            fps: 帧率（每秒多少帧）
            time_range: 时间范围 (start_time, end_time)，格式为字符串
                        例如 ('2025-11-15 08:00:00', '2025-11-15 12:00:00')
                        如果为None，则使用全部图片

        Returns:
            视频文件路径
        """
        print("\n" + "=" * 60)
        print("功能2: 生成动态视频")
        print("=" * 60)

        # 获取所有图片
        image_files = sorted([f for f in os.listdir(self.images_dir) if f.endswith('.png')])

        if len(image_files) == 0:
            print("[错误] 没有找到图片文件")
            return ""

        print(f"[OK] 找到 {len(image_files)} 个图片文件")

        # 按时间顺序排序
        image_paths = [os.path.join(self.images_dir, f) for f in image_files]

        # 根据时间范围筛选图片
        if time_range is not None:
            start_time, end_time = time_range
            start_dt = datetime.strptime(start_time, '%Y-%m-%d %H:%M:%S')
            end_dt = datetime.strptime(end_time, '%Y-%m-%d %H:%M:%S')

            print(f"\n[提示] 按时间范围筛选图片...")
            print(f"  开始时间: {start_time}")
            print(f"  结束时间: {end_time}")

            filtered_paths = []
            for path in image_paths:
                # 从文件名提取时间
                filename = os.path.basename(path)
                time_str = filename.replace('grid_', '').replace('.png', '')
                try:
                    file_dt = datetime.strptime(time_str, '%Y%m%d_%H%M%S')
                    if start_dt <= file_dt <= end_dt:
                        filtered_paths.append(path)
                except:
                    continue

            image_paths = filtered_paths
            print(f"[OK] 筛选后共 {len(image_paths)} 张图片")
        else:
            print(f"\n[提示] 使用全部图片生成视频")

        if len(image_paths) == 0:
            print("[警告] 时间范围内没有找到图片")
            return ""

        # 保存为GIF（使用imageio，更可靠）
        gif_file = self.video_file.replace('.mp4', '.gif')

        # 如果有时间范围，在文件名中加入时间范围标识
        if time_range is not None:
            start_str = start_time.replace(':', '').replace(' ', '_').replace('-', '')
            end_str = end_time.replace(':', '').replace(' ', '_').replace('-', '')
            gif_file = gif_file.replace('.gif', f'_range_{start_str}_{end_str}.gif')

        print(f"\n开始生成GIF (帧率: {fps} fps)...")
        print(f"[提示] 共 {len(image_paths)} 张图片...")
        print(f"[提示] 输出文件: {gif_file}")

        try:
            # 使用imageio生成GIF（全量，不抽样）
            # 采用逐帧写入方式，避免内存溢出
            with imageio.get_writer(gif_file, mode='I', fps=fps, subrectangles=True) as writer:
                for i, path in enumerate(tqdm(image_paths, desc="生成GIF帧")):
                    img = imageio.imread(path)
                    writer.append_data(img)

            print(f"\n[OK] GIF已保存: {gif_file}")
            print(f"[OK] GIF包含 {len(image_paths)} 帧")
            self.video_file = gif_file

        except Exception as e:
            print(f"[警告] GIF生成失败: {e}")
            print(f"[提示] 跳过视频生成，继续执行后续功能...")
            gif_file = ""
            self.video_file = ""

        plt.close()

        return self.video_file

    def extract_station_timeseries(self) -> pd.DataFrame:
        """
        功能3: 提取省控站点和乡镇站点位置的PM浓度时间序列
        - 输出分钟级数据（原始雷达时间戳）
        - 输出小时级数据（按小时取平均）

        说明：网格数据来自 GridInversion_09 的五区域分区域精调结果，
              站点位置直接取该区域精调后的 alpha/k 计算得到的 PM 浓度

        Returns:
            分钟级时间序列DataFrame
        """
        print("\n" + "=" * 60)
        print("功能3: 提取站点时间序列（省控+乡镇）")
        print("=" * 60)

        if not self.load_results():
            return None

        # 初始化数据列表
        timeseries_data = []

        # 合并所有站点
        all_stations = {}
        # 省控站点（用于训练）
        for name, info in STATIONS.items():
            all_stations[name] = info
        # 乡镇站点（用于验证）
        for name, info in VALIDATION_STATIONS.items():
            all_stations[name] = info

        print(f"\n提取站点: {list(all_stations.keys())}")
        print(f"共 {len(self.results)} 个时刻待处理...")

        # 检查是否为五区域精调结果（GridInversion_09 输出）
        if len(self.results) > 0:
            first_result = self.results[0]
            if 'region_params' in first_result:
                region_params = first_result['region_params']
                print(f"\n[信息] GridInversion 五区域精调结果（{len(region_params)} 个区域）")
                for region in REGION_CODES:
                    p = region_params.get(region)
                    if p is None:
                        continue
                    print(f"  {region}区({p.get('station_name', '')}): "
                          f"S={p.get('S', np.nan):.1f} sr, "
                          f"k_pm25={p.get('k_pm25', np.nan):.3f}, "
                          f"k_pm10={p.get('k_pm10', np.nan):.3f} m²/g, "
                          f"真实PM2.5={p.get('pm25', np.nan):.1f}")
            elif 'k_pm25_A_refined' in first_result:
                print(f"\n[警告] 检测到旧版（A/B双站点）反演结果结构，"
                      f"建议重新运行 GridInversion_09.py 生成五区域结果")

        for result in tqdm(self.results, desc="提取站点数据"):
            time = result['time']
            # 直接使用原始网格数据，不对遮挡区域做任何处理
            # 有数据就是有数据，没数据就是没数据（NaN值会自动显示为灰色）
            pm25_grid = result['pm25_grid']
            pm10_grid = result['pm10_grid']
            alpha_grid = result['alpha_grid']
            S_grid = result['S_grid']
            k_pm25_grid = result['k_pm25_grid']
            k_pm10_grid = result['k_pm10_grid']

            # 不再对遮挡区域做任何处理，直接使用原始数据

            # 提取每个站点
            row = {'time': time}

            for name, info in all_stations.items():
                dist_idx, angle_idx = self.find_station_indices(
                    info['distance'], info['azimuth']
                )

                # 提取站点位置的数据（取±3个距离门平均）
                window = 3
                dist_start = max(0, dist_idx - window)
                dist_end = min(DISTANCE_GATES, dist_idx + window + 1)

                # 直接从网格提取PM值（GridInversion已正确计算，站点位置用精调k值）
                pm25_val = np.nanmean(pm25_grid[dist_start:dist_end, angle_idx])
                pm10_val = np.nanmean(pm10_grid[dist_start:dist_end, angle_idx])
                alpha_val = np.nanmean(alpha_grid[dist_start:dist_end, angle_idx])
                S_val = S_grid[angle_idx]
                k_pm25_val = k_pm25_grid[angle_idx]
                k_pm10_val = k_pm10_grid[angle_idx]

                # 添加到行（列名前缀：去掉站点名中的序号前缀）
                prefix = self._station_prefix(name)

                row[f'{prefix}_PM25'] = pm25_val
                row[f'{prefix}_PM10'] = pm10_val
                row[f'{prefix}_alpha'] = alpha_val
                row[f'{prefix}_S'] = S_val
                row[f'{prefix}_k_pm25'] = k_pm25_val
                row[f'{prefix}_k_pm10'] = k_pm10_val

            timeseries_data.append(row)

        # 创建DataFrame（分钟级）
        df_minute = pd.DataFrame(timeseries_data)
        df_minute['time'] = pd.to_datetime(df_minute['time'])

        # ===== 保存分钟级CSV =====
        df_minute.to_csv(self.station_csv_file, index=False, encoding='utf-8-sig')

        print(f"\n[OK] 分钟级时间序列数据已保存: {self.station_csv_file}")
        print(f"[OK] 数据维度: {df_minute.shape[0]} 行 × {df_minute.shape[1]} 列")
        print(f"[OK] 列名: {list(df_minute.columns)}")

        # ===== 按小时取平均 =====
        print("\n处理小时级数据...")

        # 提取小时（格式：2025-11-15 00）
        df_minute['hour'] = df_minute['time'].dt.strftime('%Y-%m-%d %H')

        # 获取数值列（除了time和hour）
        numeric_cols = df_minute.columns.drop(['time', 'hour'])

        # 按hour分组，对数值列取平均
        df_hourly = df_minute.groupby('hour')[numeric_cols].mean().reset_index()

        # 重命名hour列为time
        df_hourly.rename(columns={'hour': 'time'}, inplace=True)

        # 保存小时级CSV
        df_hourly.to_csv(self.station_hourly_csv_file, index=False, encoding='utf-8-sig')

        print(f"\n[OK] 小时级时间序列数据已保存: {self.station_hourly_csv_file}")
        print(f"[OK] 数据维度: {df_hourly.shape[0]} 行 × {df_hourly.shape[1]} 列")

        # ===== 打印统计信息 =====
        def _print_station_stats(title, station_names):
            """打印指定站点集合的浓度统计"""
            print(f"\n[{title}]")
            for name in station_names:
                prefix = self._station_prefix(name)
                col_pm25 = f'{prefix}_PM25'
                if col_pm25 not in df_minute.columns:
                    print(f"  {name}: 无数据列，跳过")
                    continue
                pm25_mean = df_minute[col_pm25].mean()
                pm10_mean = df_minute[f'{prefix}_PM10'].mean()
                S_mean = df_minute[f'{prefix}_S'].mean()
                k_pm25_mean = df_minute[f'{prefix}_k_pm25'].mean()
                k_pm10_mean = df_minute[f'{prefix}_k_pm10'].mean()
                print(f"  {name}: PM2.5={pm25_mean:.1f}, PM10={pm10_mean:.1f}, "
                      f"S={S_mean:.1f}, k_pm25={k_pm25_mean:.3f}, k_pm10={k_pm10_mean:.3f}")

        # 训练站点统计（五区域锚定站点，参与精调）
        _print_station_stats("训练站点浓度统计（五区域锚定，参与精调）",
                             list(STATIONS.keys()))

        # 验证站点统计（不参与精调，用于泛化评估）
        _print_station_stats("验证站点浓度统计（不参与精调，用于验证）",
                             list(VALIDATION_STATIONS.keys()))

        # 小时级数据预览
        print("\n[小时级数据预览（前5行）]")
        print(df_hourly.head())

        # ===== 功能4: 计算评估指标 =====
        # 分钟级评估
        eval_minute = self.evaluate_minute_level(df_minute)

        # 小时级评估
        eval_hourly = self.evaluate_hourly_level(df_hourly)

        # 合并评估结果并保存
        if eval_minute is not None and eval_hourly is not None:
            eval_all = pd.concat([eval_minute, eval_hourly], ignore_index=True)
            eval_all.to_csv(self.eval_result_file, index=False, encoding='utf-8-sig')
            print(f"\n[OK] 评估结果已保存: {self.eval_result_file}")

            # 打印汇总表格
            print("\n" + "=" * 60)
            print("评估结果汇总表")
            print("=" * 60)
            print(eval_all.to_string(index=False))

        return df_minute

    def run_full_pipeline(self, fps: int = 5, skip_video: bool = False,
                          skip_generate: bool = True, video_time_range: tuple = None) -> None:
        """
        运行完整的可视化流程

        Args:
            fps: 视频帧率
            skip_video: 是否跳过视频生成（图片量大时可跳过以节省时间）
            skip_generate: 如果图片已存在，是否跳过图片生成（默认True）
            video_time_range: 视频时间范围 (start_time, end_time)
                             例如 ('2025-11-15 08:00:00', '2025-11-15 12:00:00')
                             如果为None，则使用全部图片生成视频
        """
        print("\n" + "=" * 60)
        print("网格化反演结果可视化流程")
        print("=" * 60)

        # 先加载数据用于诊断
        if not self.load_results():
            print("[错误] 无法加载数据，流程终止")
            return

        # 逐时刻统计 α / PM2.5 / PM10 的均值、最大值、最小值、方差并打印
        self.print_grid_statistics()

        # 角度异常诊断（分析高值条带来源，仅用于分析，不修改遮挡掩码）
        anomaly_indices = self.diagnose_angle_anomalies()

        # 注意：不使用诊断结果替换遮挡掩码！
        # 原因：诊断发现的"异常高值"往往是站点核心区（PM值本来就较高），
        # 不应该被当作遮挡处理。遮挡掩码只应来自blocked_angles.json
        if anomaly_indices is not None and len(anomaly_indices) > 0:
            print(f"\n[提示] 诊断发现 {len(anomaly_indices)} 个PM值异常角度（可能是站点核心区）")
            print(f"[提示] 使用预设遮挡掩码（来自blocked_angles.json），不替换")

        # 功能1: 生成图片（如果已存在则跳过）
        image_paths = self.generate_all_frames(skip_if_exist=skip_generate)

        if len(image_paths) == 0:
            print("[错误] 没有图片可用，流程终止")
            return

        # 功能2: 生成视频（可选跳过）
        if skip_video:
            print("\n[提示] 已跳过视频生成")
        else:
            self.create_video(fps=fps, time_range=video_time_range)

        # 功能3+4: 提取站点时间序列并计算评估指标
        self.extract_station_timeseries()

        print("\n" + "=" * 60)
        print("可视化流程完成!")
        print("=" * 60)
        print(f"图片目录: {self.images_dir}")
        print(f"图片数量: {len(image_paths)}")
        if self.video_file:
            print(f"视频文件: {self.video_file}")
        else:
            print(f"视频文件: 未生成")
        print(f"分钟级站点CSV: {self.station_csv_file}")
        print(f"小时级站点CSV: {self.station_hourly_csv_file}")
        print(f"评估结果CSV: {self.eval_result_file}")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Visualization_10 网格化反演结果可视化")
    print("=" * 60)

    print("\n模型类型: 预监督模型 (pretrain)")
    print("  （与 GridInversion_09.py 输出的 grid_inversion_pretrain.pkl 对应）")
    model_type = 'pretrain'

    # 检查已有图片
    visualizer = GridVisualization(model_type=model_type)
    exist_count, _ = visualizer.check_existing_images()

    if exist_count > 0:
        print(f"\n[提示] 已发现 {exist_count} 张现有图片")
        print("\n是否重新生成图片?")
        print("  1. 使用已有图片（推荐，节省时间）")
        print("  2. 重新生成所有图片")

        gen_choice = input("请输入选择（默认1）：").strip()
        skip_generate = gen_choice != '2'
    else:
        print(f"\n[提示] 图片目录为空，需要生成图片")
        skip_generate = False  # 需要生成

    print("\n是否生成视频/GIF?")
    print("  1. 生成视频")
    print("  2. 跳过视频生成（仅生成图片和时间序列）")

    video_choice = input("请输入选择（默认2）：").strip()
    skip_video = video_choice != '1'

    video_time_range = None
    fps = 5

    if not skip_video:
        print("\n请选择视频时间范围:")
        print("  1. 全部时间段")
        print("  2. 指定部分时间段（推荐，生成更快）")

        time_choice = input("请输入选择（默认2）：").strip()

        if time_choice == '2':
            print("\n请输入时间范围（格式：YYYY-MM-DD HH:MM:SS）")
            start_time = input("开始时间（默认 2025-11-15 08:00:00）：").strip()
            end_time = input("结束时间（默认 2025-11-15 12:00:00）：").strip()

            # 使用默认值如果输入为空
            if not start_time:
                start_time = '2025-11-15 08:00:00'
            if not end_time:
                end_time = '2025-11-15 12:00:00'

            video_time_range = (start_time, end_time)
            print(f"\n[确认] 视频时间范围: {start_time} ~ {end_time}")
        else:
            video_time_range = None
            print(f"\n[确认] 使用全部时间段生成视频")

        print("\n请选择视频帧率:")
        print("  1. 5 fps（推荐）")
        print("  2. 10 fps（较快）")
        print("  3. 2 fps（慢速展示）")

        fps_choice = input("请输入选择（默认1）：").strip()
        fps = 5 if fps_choice != '2' and fps_choice != '3' else (10 if fps_choice == '2' else 2)

    visualizer.run_full_pipeline(fps=fps, skip_video=skip_video,
                                  skip_generate=skip_generate, video_time_range=video_time_range)