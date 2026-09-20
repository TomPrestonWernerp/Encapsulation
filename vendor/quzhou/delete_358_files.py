#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
删除【1数据/1雷达数据】中不是以"_84_PPI.json"结尾的文件

保留条件：文件名以 "_84_PPI.json" 结尾
删除条件：文件名不以 "_84_PPI.json" 结尾的其他JSON文件
"""
import os
import glob

# 获取项目根目录
script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)
data_dir = os.path.join(project_dir, "1数据", "1雷达数据")

print("=" * 60)
print("清理非84_PPI.json文件")
print("=" * 60)
print(f"数据目录: {data_dir}")
print(f"目录是否存在: {os.path.exists(data_dir)}")

if not os.path.exists(data_dir):
    print("[错误] 数据目录不存在!")
    exit(1)

# 查找所有JSON文件
all_json_pattern = os.path.join(data_dir, "**", "*.json")
all_json_files = glob.glob(all_json_pattern, recursive=True)

print(f"\n找到 {len(all_json_files)} 个JSON文件")

# 筛选需要删除的文件（不以_84_PPI.json结尾）
files_to_delete = []
files_to_keep = []

for f in all_json_files:
    if f.endswith("_84_PPI.json"):
        files_to_keep.append(f)
    else:
        files_to_delete.append(f)

print(f"  - 保留（_84_PPI.json）: {len(files_to_keep)} 个")
print(f"  - 待删除（非_84_PPI.json）: {len(files_to_delete)} 个")

if len(files_to_delete) == 0:
    print("\n没有需要删除的文件")
else:
    # 统计待删除文件的类型
    print("\n待删除文件类型统计:")
    type_count = {}
    for f in files_to_delete:
        # 提取文件后缀类型
        filename = os.path.basename(f)
        if "_354_PPI.json" in filename:
            ftype = "_354_PPI.json"
        elif "_358_PPI.json" in filename:
            ftype = "_358_PPI.json"
        elif "_FIX.json" in filename:
            ftype = "_FIX.json"
        elif "_0_PPI.json" in filename:
            ftype = "_0_PPI.json"
        else:
            ftype = filename.split("_")[-1] if "_" in filename else "other"
        type_count[ftype] = type_count.get(ftype, 0) + 1

    for ftype, count in sorted(type_count.items(), key=lambda x: -x[1]):
        print(f"  {ftype}: {count} 个")

    # 显示部分示例文件
    print("\n示例待删除文件路径:")
    for f in files_to_delete[:10]:
        print(f"  {os.path.basename(f)}")
    if len(files_to_delete) > 10:
        print(f"  ... 还有 {len(files_to_delete)-10} 个文件")

    # 确认删除
    print("\n" + "=" * 60)
    confirm = input("确认删除这些文件? (输入 y 确认): ")

    if confirm.lower() == 'y':
        deleted_count = 0
        failed_count = 0

        for file_path in files_to_delete:
            try:
                os.remove(file_path)
                deleted_count += 1
            except Exception as e:
                print(f"删除失败: {file_path}, 错误: {e}")
                failed_count += 1

        print(f"\n删除完成！")
        print(f"  成功删除: {deleted_count} 个")
        print(f"  删除失败: {failed_count} 个")
        print(f"  保留文件: {len(files_to_keep)} 个")
    else:
        print("取消删除")