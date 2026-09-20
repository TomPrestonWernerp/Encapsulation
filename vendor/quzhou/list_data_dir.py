#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""列出1数据目录结构"""
import os

data_dir = r'E:\openclaw_workspace\Test_QZ\1数据'

print("=" * 60)
print("【1数据】目录结构")
print("=" * 60)

for root, dirs, files in os.walk(data_dir):
    level = root.replace(data_dir, '').count(os.sep)
    indent = ' ' * 2 * level
    folder_name = os.path.basename(root) if root != data_dir else '1数据'
    print(f'{indent}├── {folder_name}/')

    # 只显示一级和二级目录，不显示文件
    if level < 2:
        subindent = ' ' * 2 * (level + 1)
        for dir_name in sorted(dirs):
            print(f'{subindent}├── {dir_name}/')

    # 如果是Raw目录，显示文件数量
    if 'Raw' in root and files:
        file_count = len(files)
        print(f'{subindent}    ({file_count} 个JSON文件)')

print("\n完成！")