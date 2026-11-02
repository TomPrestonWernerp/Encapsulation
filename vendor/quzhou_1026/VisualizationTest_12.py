#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
模型测试结果可视化模块（ModelTest_11 输出 → 图表）

数据来源：
  4测试结果/模型测试/YYYYMMDD/YYYYMMDDHHMMSS_inversion.json
      ModelTest_11.py 的逐帧反演结果（500 条角度记录，字段
      Date / HAngle / DistanceArray / AlphaArray / PM25Array / PM10Array）
  4测试结果/模型测试/model_test_summary.csv
      逐帧五区域精调参数（JSON 中不含 S/k，用于补全时间序列的 S/k 列）

绘图口径与 Visualization_10.py 完全一致（直接继承 GridVisualization）：
  功能1: 逐帧三子图圆形极坐标图（消光系数 / PM2.5 / PM10，252° 偏航角校正）
  功能2: 图片按时间拼接为 GIF
  功能3: 14 个站点（5 训练 + 9 验证）浓度/参数时间序列（分钟级 + 小时级）
  功能4: 站点分钟级 / 小时级评估（MRE / MAE / RMSE / R²）

输出目录：4测试结果/模型测试/可视化/
  grid_images/grid_YYYYMMDD_HHMMSS.png   逐帧平面图
  grid_video.gif                         动态图
  station_timeseries.csv                 分钟级站点时间序列
  station_timeseries_hourly.csv          小时级站点时间序列
  evaluation_result.csv                  站点评估指标

说明：
  - 逐帧 JSON 只有 Alpha/PM25/PM10 三个场，没有逐角度 S/k。为保持与
    Visualization_10 相同的列口径，S/k 由 model_test_summary.csv 的五区域
    精调值按【区域角度范围】回填（区域常数）；区域覆盖范围之外
    （-90°~-31°、111°~270°）用该帧全网格均值兜底。这是展示口径的近似，
    不影响浓度与消光系数。
  - 不对逐帧结果做任何物理量重算，所有数值均取自 ModelTest_11 的产物。
  - 不执行 Visualization_10 的「角度异常诊断」：该诊断面向 GridInversion 全时段
    结果，且其输出路径固定在 3中间结果，与本模块「结果只写 4测试结果」的约束冲突。
"""
import os
import glob
import json
import numpy as np
import pandas as pd
from datetime import datetime

# 导入全局配置
from config import (
    TEST_RESULTS_DIR, RADAR_RANGE, DISTANCE_GATES,
    ANGLE_MIN, ANGLE_MAX, ANGLE_GATES,
    VALIDATION_STATIONS,
)

# 复用 Visualization_10 的绘图实现（色阶 / 极坐标 / 时间序列 / 评估）
# 该模块 __main__ 有守卫，导入无副作用
from Visualization_10 import (
    GridVisualization,
    PM_BANDS, PM_COLOR_VMIN, PM_COLOR_VMAX, COLOR_LEVELS,
    ALPHA_COLOR_VMAX, PM_NODATA_COLOR,
    REGION_CODES, STATION_OF_REGION, REGION_RANGES,
)

# ModelTest_11 输出目录
MODEL_TEST_DIR = os.path.join(TEST_RESULTS_DIR, '模型测试')


class JsonFrameStore:
    """
    ModelTest_11 逐帧 JSON 的轻量结果仓库

    接口与 GridInversion_09.GridResultStore 对齐（__len__ / __iter__ / __getitem__），
    但按需读取单个 JSON，避免把全部帧的 250×500 网格一次性读入内存
    （770 帧约 2~3 GB）。
    """

    def __init__(self, loader, files):
        self._loader = loader
        self._files = list(files)
        self.times = [loader.parse_frame_time(p) for p in self._files]

    def __len__(self):
        return len(self._files)

    def __bool__(self):
        return bool(self._files)

    def __iter__(self):
        for i in range(len(self._files)):
            yield self[i]

    def __getitem__(self, key):
        if isinstance(key, slice):
            return [self[i] for i in range(*key.indices(len(self._files)))]
        return self._loader.load_frame(self._files[key])

    def __repr__(self):
        return f'JsonFrameStore({len(self._files)} frames)'


class ModelTestVisualization(GridVisualization):
    """ModelTest_11 逐帧反演结果可视化"""

    def __init__(self, model_test_dir: str = MODEL_TEST_DIR):
        # 说明：此处不调用 super().__init__()，因为基类会把默认图片目录建在
        # 3中间结果（OUTPUT_DIR）。下面复制其与绘图相关的初始化（色阶 / 遮挡 /
        # 网格坐标），保证与 Visualization_10 使用同一套色阶和极坐标口径。
        self.model_type = 'modeltest'
        self.model_test_dir = model_test_dir

        # ===== 输出目录（全部落在 4测试结果 内）=====
        self.vis_dir = os.path.join(model_test_dir, '可视化')
        self.images_dir = os.path.join(self.vis_dir, 'grid_images')
        self.video_file = os.path.join(self.vis_dir, 'grid_video.gif')
        self.station_csv_file = os.path.join(self.vis_dir, 'station_timeseries.csv')
        self.station_hourly_csv_file = os.path.join(
            self.vis_dir, 'station_timeseries_hourly.csv')
        self.eval_result_file = os.path.join(self.vis_dir, 'evaluation_result.csv')
        os.makedirs(self.images_dir, exist_ok=True)

        # ===== 网格坐标 =====
        self.results = None
        self.distances = np.linspace(0, RADAR_RANGE, DISTANCE_GATES)
        self.angles = np.linspace(ANGLE_MIN, ANGLE_MAX, ANGLE_GATES)

        # ===== 色阶（与 Visualization_10.__init__ 保持一致）=====
        self.pm_color_vmax = PM_COLOR_VMAX
        self.pm_color_levels = COLOR_LEVELS

        self.pm25_cmap, self.pm25_norm, self.pm25_bounds = self._build_band_cmap(
            PM_BANDS, PM_COLOR_VMIN, PM_COLOR_VMAX)
        self.pm10_cmap, self.pm10_norm, self.pm10_bounds = self._build_band_cmap(
            PM_BANDS, PM_COLOR_VMIN, PM_COLOR_VMAX)
        self.alpha_cmap, self.alpha_norm, self.alpha_bounds = self._build_level_cmap(
            'viridis', COLOR_LEVELS, 0.0, ALPHA_COLOR_VMAX)

        # 颗粒物 0 / 缺失值用固定色，不参与色阶渐变
        self.pm25_cmap.set_bad(PM_NODATA_COLOR)
        self.pm10_cmap.set_bad(PM_NODATA_COLOR)

        self.validation_stations = VALIDATION_STATIONS
        self.station_obs_data = {}

        # ===== 遮挡角度（仅用于诊断信息展示，不影响绘制）=====
        self.blocked_angles = self._load_blocked_angles()
        self.occlusion_intervals = self._load_occlusion_intervals()
        self.blocked_mask = self._build_blocked_mask() if self.blocked_angles else None

        # ===== 逐帧区域参数（用于补全 S/k 时间序列列）=====
        self.region_summary = {}
        self._load_region_summary()

    # ==================== 逐帧 JSON 读取 ====================

    @staticmethod
    def parse_frame_time(file_path: str) -> datetime:
        """从文件名解析扫描时刻（YYYYMMDDHHMMSS_inversion.json）"""
        stem = os.path.basename(file_path)
        if stem.endswith('_inversion.json'):
            stem = stem[:-len('_inversion.json')]
        return datetime.strptime(stem, '%Y%m%d%H%M%S')

    @staticmethod
    def _to_array(values) -> np.ndarray:
        """JSON 数组 -> float 数组（null -> NaN）"""
        if not values:
            return np.array([], dtype=float)
        return np.array([np.nan if v is None else float(v) for v in values],
                        dtype=float)

    def load_frame(self, file_path: str) -> dict:
        """
        读取单个扫描周期的反演 JSON，还原为与 GridInversion_09 一致的结果字典

        Returns:
            {time, alpha_grid, pm25_grid, pm10_grid, S_grid, k_pm25_grid,
             k_pm10_grid, angles, distances, region_params, source_file}
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            records = json.load(f)

        alpha = np.full((DISTANCE_GATES, ANGLE_GATES), np.nan, dtype=np.float64)
        pm25 = np.full((DISTANCE_GATES, ANGLE_GATES), np.nan, dtype=np.float64)
        pm10 = np.full((DISTANCE_GATES, ANGLE_GATES), np.nan, dtype=np.float64)

        for rec in records or []:
            angle = rec.get('HAngle')
            if angle is None:
                continue
            j = int(np.argmin(np.abs(self.angles - float(angle))))

            for key, grid in (('AlphaArray', alpha),
                              ('PM25Array', pm25),
                              ('PM10Array', pm10)):
                arr = self._to_array(rec.get(key))
                n = min(len(arr), DISTANCE_GATES)
                if n > 0:
                    grid[:n, j] = arr[:n]

        time = self.parse_frame_time(file_path)
        S_grid, k25_grid, k10_grid, region_params = self._build_param_arrays(time)

        return {
            'time': time,
            'alpha_grid': alpha,
            'pm25_grid': pm25,
            'pm10_grid': pm10,
            'S_grid': S_grid,
            'k_pm25_grid': k25_grid,
            'k_pm10_grid': k10_grid,
            'angles': self.angles,
            'distances': self.distances,
            'region_params': region_params,
            'source_file': file_path,
        }

    # ==================== 区域参数回填 ====================

    def _load_region_summary(self) -> None:
        """
        读取 ModelTest_11 的逐帧参数汇总（五区域精调 S/k）

        JSON 逐帧结果只含 Alpha/PM25/PM10，不含 S/k。为保持与 Visualization_10
        相同的站点时间序列列口径，这里把区域精调值按区域角度范围回填成逐角度数组。
        """
        self.region_summary = {}
        path = os.path.join(self.model_test_dir, 'model_test_summary.csv')

        if not os.path.exists(path):
            print(f"[提示] 未找到逐帧参数汇总: {path}")
            print("       S/k 时间序列列将为空（不影响浓度与消光系数）")
            return

        try:
            df = pd.read_csv(path)
        except Exception as e:
            print(f"[警告] 读取 {path} 失败: {e}")
            return

        if 'time' not in df.columns:
            print(f"[警告] {path} 缺少 time 列，跳过区域参数回填")
            return

        df['time'] = pd.to_datetime(df['time'], errors='coerce')
        has_k10 = any(f'{r}_k_pm10' in df.columns for r in REGION_CODES)

        for _, row in df.iterrows():
            t = row['time']
            if pd.isna(t):
                continue

            def _num(col):
                """取行内数值（缺列 / NaN 返回 NaN）"""
                if col not in df.columns:
                    return np.nan
                v = row[col]
                return float(v) if pd.notna(v) else np.nan

            # 旧版汇总表没有「区域_k_pm10」列：用该帧全网格的 k_pm10/k_pm25
            # 比例做估算（仅用于时间序列展示；重跑 ModelTest_11 可得到精调值）
            k25_mean = _num('k_pm25_mean')
            k10_mean = _num('k_pm10_mean')
            k10_ratio = (k10_mean / k25_mean
                         if np.isfinite(k25_mean) and k25_mean > 0
                         and np.isfinite(k10_mean) else np.nan)

            regions = {}
            for region in REGION_CODES:
                col_S = f'{region}_S'
                if col_S not in df.columns or pd.isna(row[col_S]):
                    continue

                k25 = _num(f'{region}_k_pm25')
                k10 = _num(f'{region}_k_pm10')
                if np.isnan(k10) and np.isfinite(k10_ratio) and np.isfinite(k25):
                    # 估算值须满足物理约束 k_pm10 ≤ 0.85·k_pm25
                    k10 = min(k25 * k10_ratio, k25 * 0.85)

                regions[region] = {
                    'S': _num(col_S),
                    'k_pm25': k25,
                    'k_pm10': k10,
                    'pm25_true': _num(f'{region}_pm25_true'),
                }

            self.region_summary[pd.Timestamp(t)] = {
                'regions': regions,
                'S_mean': _num('S_mean'),
                'k_pm25_mean': k25_mean,
                'k_pm10_mean': k10_mean,
            }

        print(f"[OK] 读取逐帧区域参数: {len(self.region_summary)} 个时刻")
        if not has_k10:
            print("[提示] 汇总表无「区域_k_pm10」列（旧版 ModelTest 输出）："
                  "k_pm10 由该帧 k_pm10_mean/k_pm25_mean 比例估算；"
                  "重跑 ModelTest_11.py 可获得区域精调值")

    def _build_param_arrays(self, time: datetime):
        """
        由区域精调参数构造逐角度的 S / k_pm25 / k_pm10 数组

        区域范围内取该区域精调值；覆盖范围之外用该帧全网格均值兜底。

        Returns:
            (S_grid, k_pm25_grid, k_pm10_grid, region_params)
        """
        S_grid = np.full(ANGLE_GATES, np.nan)
        k25_grid = np.full(ANGLE_GATES, np.nan)
        k10_grid = np.full(ANGLE_GATES, np.nan)
        region_params = {}

        entry = self.region_summary.get(pd.Timestamp(time))
        if entry is None:
            return S_grid, k25_grid, k10_grid, region_params

        for region, p in entry['regions'].items():
            start, end = REGION_RANGES[region]
            mask = (self.angles >= start) & (self.angles < end)
            S_grid[mask] = p['S']
            k25_grid[mask] = p['k_pm25']
            k10_grid[mask] = p['k_pm10']

            region_params[region] = {
                'station_name': STATION_OF_REGION.get(region),
                'S': p['S'],
                'k_pm25': p['k_pm25'],
                'k_pm10': p['k_pm10'],
                'pm25': p['pm25_true'],
                'pm10': np.nan,
            }

        outside = np.isnan(S_grid)
        if np.any(outside):
            S_grid[outside] = entry['S_mean']
            k25_grid[outside] = entry['k_pm25_mean']
            k10_grid[outside] = entry['k_pm10_mean']

        return S_grid, k25_grid, k10_grid, region_params

    # ==================== 数据加载 ====================

    def load_results(self) -> bool:
        """
        扫描 ModelTest_11 输出的逐帧 JSON，构建按需加载的结果仓库

        支持两种存放方式：
          模型测试/YYYYMMDD/YYYYMMDDHHMMSS_inversion.json  （ModelTest_11 默认）
          模型测试/YYYYMMDDHHMMSS_inversion.json
        """
        # 已加载则直接复用（主流程会多次调用）
        if self.results:
            return True

        files = []
        for pattern in (os.path.join(self.model_test_dir, '*', '*_inversion.json'),
                        os.path.join(self.model_test_dir, '*_inversion.json')):
            files.extend(glob.glob(pattern))

        # 只保留文件名以 14 位时间戳开头的文件（避免误读同目录下的其他 JSON）
        files = sorted({
            p for p in files
            if os.path.basename(p).split('_')[0].isdigit()
            and len(os.path.basename(p).split('_')[0]) == 14
        })

        if not files:
            self.results = None
            print("[错误] 未找到逐帧反演结果")
            print(f"        查找目录: {self.model_test_dir}")
            print("        请先运行 ModelTest_11.py 生成 YYYYMMDD/*_inversion.json")
            return False

        self.results = JsonFrameStore(self, files)
        print(f"[OK] 加载逐帧反演结果: {len(files)} 帧（按需读取）")
        print(f"     时间范围: {self.results.times[0]} ~ {self.results.times[-1]}")
        print(f"     数据目录: {self.model_test_dir}")
        return True

    # ==================== 主流程 ====================

    def run_full_pipeline(self, fps: int = 5, skip_video: bool = False,
                          skip_generate: bool = True,
                          video_time_range: tuple = None,
                          print_stats: bool = False) -> None:
        """
        运行完整可视化流程（步骤与 Visualization_10.run_full_pipeline 对应）

        Args:
            fps: GIF 帧率
            skip_video: 是否跳过 GIF 生成
            skip_generate: 图片已存在时是否跳过生成
            video_time_range: (start_str, end_str)，格式 YYYY-MM-DD HH:MM:SS
            print_stats: 是否逐帧打印 α/PM 统计（逐帧 JSON 需重复读取，默认关闭）
        """
        print("\n" + "=" * 60)
        print("模型测试结果可视化流程")
        print("=" * 60)

        if not self.load_results():
            print("[错误] 无法加载数据，流程终止")
            return

        # 逐时刻统计（可选，会额外遍历一遍全部 JSON）
        if print_stats:
            self.print_grid_statistics()

        # 功能1: 生成图片
        image_paths = self.generate_all_frames(skip_if_exist=skip_generate)
        if len(image_paths) == 0:
            print("[错误] 没有图片可用，流程终止")
            return

        # 功能2: 生成 GIF
        if skip_video:
            print("\n[提示] 已跳过视频生成")
        else:
            self.create_video(fps=fps, time_range=video_time_range)

        # 功能3+4: 站点时间序列 + 评估
        self.extract_station_timeseries()

        print("\n" + "=" * 60)
        print("可视化流程完成!")
        print("=" * 60)
        print(f"输出目录: {self.vis_dir}")
        print(f"图片目录: {self.images_dir}")
        print(f"图片数量: {len(image_paths)}")
        if skip_video:
            print("视频文件: 未生成（已跳过）")
        else:
            print(f"视频文件: {self.video_file or '未生成'}")
        print(f"分钟级站点CSV: {self.station_csv_file}")
        print(f"小时级站点CSV: {self.station_hourly_csv_file}")
        print(f"评估结果CSV: {self.eval_result_file}")


# ==================== 主程序 ====================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("VisualizationTest_11 模型测试结果可视化")
    print("=" * 60)
    print("\n数据来源: 4测试结果/模型测试/YYYYMMDD/*_inversion.json")
    print("输出目录: 4测试结果/模型测试/可视化/")

    visualizer = ModelTestVisualization()

    # 先扫描数据（拿到时间范围，用于视频默认区间）
    if not visualizer.load_results():
        raise SystemExit(1)

    data_start = visualizer.results.times[0].strftime('%Y-%m-%d %H:%M:%S')
    data_end = visualizer.results.times[-1].strftime('%Y-%m-%d %H:%M:%S')

    # 检查已有图片
    exist_count, _ = visualizer.check_existing_images()

    if exist_count > 0:
        print(f"\n[提示] 已发现 {exist_count} 张现有图片")
        print("\n是否重新生成图片?")
        print("  1. 使用已有图片（推荐，节省时间）")
        print("  2. 重新生成所有图片")

        gen_choice = input("请输入选择（默认1）：").strip()
        skip_generate = gen_choice != '2'
    else:
        print("\n[提示] 图片目录为空，需要生成图片")
        skip_generate = False

    print("\n是否生成视频/GIF?")
    print("  1. 生成视频")
    print("  2. 跳过视频生成（仅生成图片和时间序列）")

    video_choice = input("请输入选择（默认2）：").strip()
    skip_video = video_choice != '1'

    video_time_range = None
    fps = 5
    print_stats = False

    if not skip_video:
        print("\n请选择视频时间范围:")
        print("  1. 全部时间段")
        print("  2. 指定部分时间段（推荐，生成更快）")

        time_choice = input("请输入选择（默认2）：").strip()

        if time_choice == '2':
            print(f"\n请输入时间范围（格式：YYYY-MM-DD HH:MM:SS）")
            start_time = input(f"开始时间（默认 {data_start}）：").strip()
            end_time = input(f"结束时间（默认 {data_end}）：").strip()

            if not start_time:
                start_time = data_start
            if not end_time:
                end_time = data_end

            video_time_range = (start_time, end_time)
            print(f"\n[确认] 视频时间范围: {start_time} ~ {end_time}")
        else:
            print(f"\n[确认] 使用全部时间段生成视频")

        print("\n请选择视频帧率:")
        print("  1. 5 fps（推荐）")
        print("  2. 10 fps（较快）")
        print("  3. 2 fps（慢速展示）")

        fps_choice = input("请输入选择（默认1）：").strip()
        fps = 10 if fps_choice == '2' else (2 if fps_choice == '3' else 5)

    print("\n是否逐帧打印 α / PM 统计?")
    print("  1. 不打印（推荐，速度快）")
    print("  2. 打印（需额外遍历一遍全部帧）")

    stats_choice = input("请输入选择（默认1）：").strip()
    print_stats = stats_choice == '2'

    visualizer.run_full_pipeline(
        fps=fps, skip_video=skip_video,
        skip_generate=skip_generate,
        video_time_range=video_time_range,
        print_stats=print_stats,
    )
