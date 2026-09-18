#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
JSON雷达数据转Excel，并将结果文件移动到根目录以日期命名
"""
import os
import json
import pandas as pd
from tqdm import tqdm
import re
import shutil
from datetime import datetime


def ensure_mirror_structure(source_root, target_root, current_path):
    """
    在目标路径创建与源路径相同的文件夹结构
    """
    relative_path = os.path.relpath(current_path, source_root)
    mirror_path = os.path.join(target_root, relative_path)
    os.makedirs(mirror_path, exist_ok=True)
    return mirror_path


def process_json_folder(source_folder, target_folder):
    """处理单个文件夹内的所有JSON文件到目标文件夹"""
    json_files = sorted([f for f in os.listdir(source_folder) if f.endswith('.json')])
    if not json_files:
        return None

    # 在目标位置创建Excel文件
    excel_name = f"{os.path.basename(source_folder)}_results.xlsx"
    excel_path = os.path.join(target_folder, excel_name)

    with pd.ExcelWriter(excel_path, engine='xlsxwriter') as writer:
        for filename in tqdm(json_files, desc=f"处理 {os.path.basename(source_folder)}"):
            filepath = os.path.join(source_folder, filename)

            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                if not data:
                    continue

                # 数据处理
                sorted_data = sorted(data, key=lambda x: x['Date'])
                base_distances = data[0]['DistanceArray']

                matrix = []
                angle_headers = []
                for record in sorted_data:
                    angle_headers.append(f"{record['HAngle']}°")

                for dist_idx, distance in enumerate(base_distances):
                    row = [distance]
                    for record in sorted_data:
                        row.append(record['ValueArray'][dist_idx] if dist_idx < len(record['ValueArray']) else None)
                    matrix.append(row)

                df = pd.DataFrame(matrix, columns=['距离(km)'] + angle_headers)

                # 生成sheet名称
                sheet_name = re.sub(r'[\\/*?:[\]]', '', filename[:30])

                # 写入Excel
                df.to_excel(writer, sheet_name=sheet_name, index=False)

                # 格式设置
                workbook = writer.book
                worksheet = writer.sheets[sheet_name]

                header_format = workbook.add_format({
                    'bold': True, 'text_wrap': True, 'align': 'center',
                    'valign': 'vcenter', 'bg_color': '#D7E4BC', 'border': 1
                })

                for col_num, value in enumerate(df.columns.values):
                    worksheet.write(0, col_num, value, header_format)

                worksheet.set_column(0, 0, 12)
                worksheet.set_column(1, df.shape[1] - 1, 10)
                worksheet.freeze_panes(1, 1)

            except Exception as e:
                print(f"处理文件 {filename} 出错: {str(e)}")

    return excel_path


def move_raw_results_to_root(target_root):
    """
    将所有 Raw_results.xlsx 文件移动到根目录，并以日期文件夹名命名
    """
    print("\n" + "=" * 60)
    print("步骤2: 移动并重命名Excel文件")
    print("=" * 60)

    moved_count = 0
    skipped_count = 0

    for root, dirs, files in os.walk(target_root):
        # 跳过根目录本身
        if root == target_root:
            continue

        for file in files:
            if file == "Raw_results.xlsx":
                # 获取日期文件夹名
                parent_dir = os.path.dirname(root)
                folder_name = os.path.basename(parent_dir)
                source_path = os.path.join(root, file)
                target_path = os.path.join(target_root, f"{folder_name}.xlsx")

                if os.path.exists(target_path):
                    print(f"跳过: {folder_name}.xlsx 已存在")
                    skipped_count += 1
                    continue

                try:
                    shutil.move(source_path, target_path)
                    print(f"已移动: {folder_name} → {folder_name}.xlsx")
                    moved_count += 1
                except Exception as e:
                    print(f"移动失败: {source_path}, 错误: {e}")

    print(f"\n移动完成！共移动 {moved_count} 个文件，跳过 {skipped_count} 个文件")
    return moved_count, skipped_count


def mirror_convert(source_root, target_root):
    """镜像转换整个文件夹结构"""
    results = []

    print("=" * 60)
    print("步骤1: JSON转Excel")
    print("=" * 60)

    # 遍历源文件夹结构
    for root, dirs, files in os.walk(source_root):
        # 跳过没有JSON文件的文件夹
        if not any(f.endswith('.json') for f in files):
            continue

        # 在目标位置创建对应文件夹
        mirror_path = ensure_mirror_structure(source_root, target_root, root)

        # 处理当前文件夹
        excel_path = process_json_folder(root, mirror_path)
        if excel_path:
            results.append(excel_path)

    print(f"\n转换完成！共处理 {len(results)} 个文件夹")

    # 移动文件到根目录
    move_raw_results_to_root(target_root)

    # 清理空文件夹
    cleanup_empty_folders(target_root)

    return results


def cleanup_empty_folders(target_root):
    """清理空文件夹"""
    print("\n" + "=" * 60)
    print("步骤3: 清理空文件夹")
    print("=" * 60)

    cleaned_count = 0
    for root, dirs, files in os.walk(target_root, topdown=False):
        if root == target_root:
            continue
        if not os.listdir(root):  # 空文件夹
            try:
                os.rmdir(root)
                print(f"已删除空文件夹: {os.path.basename(root)}")
                cleaned_count += 1
            except Exception as e:
                print(f"删除失败: {root}, 错误: {e}")

    # 尝试删除Raw文件夹（如果还存在且为空）
    for root, dirs, files in os.walk(target_root, topdown=False):
        if os.path.basename(root) == "Raw" and not os.listdir(root):
            try:
                os.rmdir(root)
                parent = os.path.dirname(root)
                if not os.listdir(parent):
                    os.rmdir(parent)
                print(f"已删除: Raw文件夹")
                cleaned_count += 1
            except:
                pass

    print(f"\n清理完成！共删除 {cleaned_count} 个空文件夹")


if __name__ == "__main__":
    source_root = r"F:\2项目参与\大气所\浙江省生态环境行业领域科技项目\算法嵌入模型对接\颗粒物浓度反演封装-0916\1数据\1雷达数据\雷达数据8-10月"
    target_root = r"F:\2项目参与\大气所\浙江省生态环境行业领域科技项目\算法嵌入模型对接\颗粒物浓度反演封装-0916\1数据\1雷达数据\雷达数据8-10月（Excel）"

    print(f"源目录: {source_root}")
    print(f"目标目录: {target_root}")
    print()

    # 清空目标文件夹（可选）
    if os.path.exists(target_root):
        shutil.rmtree(target_root)
    os.makedirs(target_root)

    # 执行转换并移动
    result_summary = mirror_convert(source_root, target_root)
    print("\n全部完成！")