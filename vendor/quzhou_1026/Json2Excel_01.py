#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
JSON雷达数据转Excel

按照新的目录结构处理【1雷达数据】目录：
- 1标定数据/（2026-08-07 ~ 2026-08-16）
- 2训练数据/（2026-08-17 ~ 2026-08-26）
- 3测试数据/（2026-08-27 ~ 2026-10-12）

每个日期目录下的JSON文件转换为Excel，每个JSON文件对应一个sheet
"""
import os
import json
import pandas as pd
from tqdm import tqdm
import re

# 获取项目根目录
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# 源数据目录
SOURCE_ROOT = os.path.join(PROJECT_ROOT, "1数据", "1雷达数据")

# 数据子目录
DATA_SUBDIRS = ["1标定数据", "2训练数据", "3测试数据"]

# JSON文件后缀（252表示偏航角）
JSON_SUFFIX = "_252_PPI.json"


def process_json_file(filepath, excel_writer, sheet_name_base):
    """
    处理单个JSON文件，写入Excel的一个sheet

    Args:
        filepath: JSON文件路径
        excel_writer: pd.ExcelWriter对象
        sheet_name_base: sheet名称基础（不含非法字符）

    Returns:
        是否成功处理
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if not data or not isinstance(data, list):
            return False

        # 按角度排序
        sorted_data = sorted(data, key=lambda x: x.get('HAngle', 0))

        # 获取距离数组
        base_distances = sorted_data[0].get('DistanceArray', [])
        if not base_distances:
            return False

        # 构建数据矩阵
        matrix = []
        angle_headers = ['距离(km)']  # 第一列是距离

        # 收集所有角度作为列名
        for record in sorted_data:
            angle = record.get('HAngle', 0)
            angle_headers.append(f"{angle:.2f}°")

        # 按距离门构建行
        for dist_idx in range(len(base_distances)):
            row = [base_distances[dist_idx]]
            for record in sorted_data:
                value_array = record.get('ValueArray', [])
                if dist_idx < len(value_array):
                    row.append(value_array[dist_idx])
                else:
                    row.append(None)
            matrix.append(row)

        # 创建DataFrame
        df = pd.DataFrame(matrix, columns=angle_headers)

        # 生成sheet名称（最长31字符）
        sheet_name = re.sub(r'[\\/*?:[\]]', '', sheet_name_base)[:31]

        # 写入Excel
        df.to_excel(excel_writer, sheet_name=sheet_name, index=False)

        return True

    except Exception as e:
        print(f"    [错误] 处理文件 {os.path.basename(filepath)}: {str(e)}")
        return False


def process_date_folder(date_folder, output_folder):
    """
    处理单个日期目录

    Args:
        date_folder: 日期目录路径
        output_folder: 输出Excel目录

    Returns:
        处理的文件数量
    """
    if not os.path.exists(date_folder):
        return 0

    # 获取所有JSON文件（直接在日期目录下）
    json_files = sorted([f for f in os.listdir(date_folder)
                         if f.endswith(JSON_SUFFIX)])

    if not json_files:
        return 0

    # 创建输出目录
    os.makedirs(output_folder, exist_ok=True)

    # 输出Excel文件路径
    date_name = os.path.basename(date_folder)
    excel_path = os.path.join(output_folder, f"{date_name}.xlsx")

    print(f"\n处理日期: {date_name} ({len(json_files)} 个文件)")

    processed_count = 0

    with pd.ExcelWriter(excel_path, engine='xlsxwriter') as writer:
        for json_file in tqdm(json_files, desc=f"  转换"):
            filepath = os.path.join(date_folder, json_file)

            # 从文件名提取时间作为sheet名
            # 文件名格式: 20260815000557_252_PPI.json
            time_str = json_file.split('_')[0]  # 20260815000557
            sheet_name = f"{time_str[:8]}_{time_str[8:]}"  # 20260815_000557

            if process_json_file(filepath, writer, sheet_name):
                processed_count += 1

    print(f"  输出: {excel_path}")

    return processed_count


def process_subdir(subdir_name, source_root, progress_info=None):
    """
    处理一个数据子目录（标定/训练/测试）

    Args:
        subdir_name: 子目录名称
        source_root: 源根目录
        progress_info: 进度信息字符串

    Returns:
        (处理日期数, 处理文件数)
    """
    subdir_path = os.path.join(source_root, subdir_name)

    if not os.path.exists(subdir_path):
        print(f"[跳过] 目录不存在: {subdir_path}")
        return 0, 0

    # 输出目录：在同一级创建Excel版本目录
    # 例如：1标定数据/ -> 1标定数据_Excel/
    output_root = os.path.join(source_root, f"{subdir_name}_Excel")
    os.makedirs(output_root, exist_ok=True)

    print("\n" + "=" * 60)
    print(f"处理目录: {subdir_name}")
    if progress_info:
        print(f"用途: {progress_info}")
    print("=" * 60)

    # 获取所有日期目录
    date_folders = sorted([d for d in os.listdir(subdir_path)
                          if os.path.isdir(os.path.join(subdir_path, d))])

    print(f"找到 {len(date_folders)} 个日期目录")

    total_dates = 0
    total_files = 0

    for date_folder in date_folders:
        date_path = os.path.join(subdir_path, date_folder)

        if not os.path.isdir(date_path):
            continue

        file_count = process_date_folder(date_path, output_root)

        if file_count > 0:
            total_dates += 1
            total_files += file_count

    print(f"\n{subdir_name} 统计:")
    print(f"  处理日期数: {total_dates}")
    print(f"  处理文件数: {total_files}")
    print(f"  输出目录: {output_root}")

    return total_dates, total_files


def main():
    """主函数"""
    print("=" * 60)
    print("JSON雷达数据转Excel")
    print("=" * 60)
    print(f"源目录: {SOURCE_ROOT}")
    print(f"子目录: {DATA_SUBDIRS}")
    print(f"文件后缀: {JSON_SUFFIX}")

    # 检查源目录
    if not os.path.exists(SOURCE_ROOT):
        print(f"\n[错误] 源目录不存在: {SOURCE_ROOT}")
        return

    # 用途说明
    subdir_info = {
        "1标定数据": "雷达系统参数标定（2026-08-07 ~ 2026-08-16）",
        "2训练数据": "模型训练（2026-08-17 ~ 2026-08-26）",
        "3测试数据": "独立测试验证（2026-08-27 ~ 2026-10-12）"
    }

    # 处理每个子目录
    total_stats = {"dates": 0, "files": 0}

    for subdir in DATA_SUBDIRS:
        dates, files = process_subdir(subdir, SOURCE_ROOT, subdir_info.get(subdir))
        total_stats["dates"] += dates
        total_stats["files"] += files

    # 总结
    print("\n" + "=" * 60)
    print("转换完成！")
    print("=" * 60)
    print(f"总处理日期数: {total_stats['dates']}")
    print(f"总处理文件数: {total_stats['files']}")
    print("\n输出目录结构:")
    for subdir in DATA_SUBDIRS:
        output_dir = os.path.join(SOURCE_ROOT, f"{subdir}_Excel")
        if os.path.exists(output_dir):
            excel_count = len([f for f in os.listdir(output_dir) if f.endswith('.xlsx')])
            print(f"  {subdir}_Excel/: {excel_count} 个Excel文件")


if __name__ == "__main__":
    main()