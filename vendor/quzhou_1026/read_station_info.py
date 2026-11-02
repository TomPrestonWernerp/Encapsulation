#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
读取微站点位信息并输出
"""
import pandas as pd
import os
import json

# 文件路径
file_path = r"E:\openclaw_workspace\Test_QZ\1数据\2微站数据\微站点位信息.xlsx"

print("=" * 100)
print("读取微站点位信息")
print("=" * 100)

if os.path.exists(file_path):
    # 读取Excel文件
    df = pd.read_excel(file_path)

    print(f"\n文件路径: {file_path}")
    print(f"站点数量: {len(df)}")
    print(f"列名: {list(df.columns)}")

    print("\n" + "-" * 100)
    print("完整数据:")
    print("-" * 100)

    # 设置pandas显示选项
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', None)

    print(df.to_string())

    # 保存为JSON方便后续使用
    result = []
    for _, row in df.iterrows():
        record = {}
        for col in df.columns:
            val = row[col]
            if pd.isna(val):
                record[col] = None
            else:
                record[col] = str(val) if isinstance(val, str) else val
        result.append(record)

    json_file = r"E:\openclaw_workspace\Test_QZ\5运行日志\微站点位信息.json"
    os.makedirs(os.path.dirname(json_file), exist_ok=True)
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n已保存JSON到: {json_file}")

else:
    print(f"文件不存在: {file_path}")