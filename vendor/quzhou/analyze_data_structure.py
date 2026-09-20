#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
读取微站点位信息和统计数据结构
"""
import os
import pandas as pd
import json

# 项目根目录
PROJECT_ROOT = r"E:\openclaw_workspace\Test_QZ"

# 1. 读取微站点位信息
station_info_path = os.path.join(PROJECT_ROOT, "1数据", "2微站数据", "微站点位信息.xlsx")
print("=" * 80)
print("微站点位信息")
print("=" * 80)

if os.path.exists(station_info_path):
    df = pd.read_excel(station_info_path)
    print(df.to_string())
    print("\n列名:", list(df.columns))
    print("站点数量:", len(df))
else:
    print(f"文件不存在: {station_info_path}")

# 2. 统计雷达数据目录
print("\n" + "=" * 80)
print("雷达数据目录统计")
print("=" * 80)

radar_dir = os.path.join(PROJECT_ROOT, "1数据", "1雷达数据")
date_dirs = sorted([d for d in os.listdir(radar_dir) if d.startswith("202608")])
print(f"日期目录数: {len(date_dirs)}")
print(f"日期范围: {date_dirs[0]} ~ {date_dirs[-1]}")

total_files = 0
date_counts = {}
for date_dir in date_dirs:
    date_path = os.path.join(radar_dir, date_dir)
    json_files = [f for f in os.listdir(date_path) if f.endswith(".json")]
    count = len(json_files)
    date_counts[date_dir] = count
    total_files += count
    print(f"  {date_dir}: {count} 文件")

print(f"\n总文件数: {total_files}")

# 3. 统计微站数据文件
print("\n" + "=" * 80)
print("微站数据文件统计")
print("=" * 80)

microstation_dir = os.path.join(PROJECT_ROOT, "1数据", "2微站数据")
xlsx_files = sorted([f for f in os.listdir(microstation_dir) if f.endswith(".xlsx")])
print(f"Excel文件数: {len(xlsx_files)}")
for f in xlsx_files:
    print(f"  {f}")