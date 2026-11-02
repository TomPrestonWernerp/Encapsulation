#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试期雷达数据导入工具

用途：
  从衢州原始数据根目录（一级子文件夹按日期命名，二级含 PM25 / RAW / SPS）
  把每个日期下 PM25 文件夹中的所有 .json 复制到
  【1数据/1雷达数据/3测试数据/<日期>/】，保持日期分组不变。

目录约定：
  源目录/
    20260901/
      PM25/20260901000103_252_PPI.json   ← 复制这些
      RAW/
      SPS/
    20260902/
      PM25/...

用法：
  python CopyTestPM25Data.py                      # 使用默认路径，跳过已存在的文件
  python CopyTestPM25Data.py --dry-run            # 只统计，不复制
  python CopyTestPM25Data.py --overwrite          # 覆盖同名文件
  python CopyTestPM25Data.py --dates 20260901,20260902
  python CopyTestPM25Data.py --source "D:/其他原始数据" --dest "E:/.../3测试数据"

说明：
  - 只复制 .json（大小写不敏感），不递归子目录。
  - 同名文件默认跳过；--overwrite 才覆盖。
  - 若文件名前缀的 8 位日期与所在日期文件夹不一致，仅告警，仍会复制。
"""
import os
import sys
import shutil
import argparse
from datetime import datetime

from tqdm import tqdm

from config import TESTING_DATA_DIR

# 默认源目录（衢州原始雷达数据根目录）
DEFAULT_SOURCE = r"E:\openclaw_workspace\衢州项目资料\ZJQZKC_330803_06_01"
# 源目录中存放待导入 JSON 的二级子文件夹
SOURCE_SUBFOLDER = 'PM25'


def parse_args():
    parser = argparse.ArgumentParser(
        description='把原始雷达数据 PM25 文件夹中的 JSON 导入到 3测试数据',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', default=DEFAULT_SOURCE,
                        help=f'原始数据根目录（默认：{DEFAULT_SOURCE}）')
    parser.add_argument('--dest', default=TESTING_DATA_DIR,
                        help=f'目标目录（默认：{TESTING_DATA_DIR}）')
    parser.add_argument('--overwrite', action='store_true',
                        help='覆盖目标目录中的同名文件（默认跳过）')
    parser.add_argument('--dry-run', action='store_true',
                        help='只统计不复制')
    parser.add_argument('--dates', default='',
                        help='只处理指定日期，逗号分隔，例如 20260901,20260902')
    return parser.parse_args()


def list_date_dirs(source_dir: str, only_dates: set) -> list:
    """
    列出源目录下的一级子文件夹（日期目录）

    Args:
        source_dir: 源根目录
        only_dates: 指定日期集合（空集合表示全部）

    Returns:
        日期字符串列表（升序）
    """
    dates = []
    skipped = []

    for name in sorted(os.listdir(source_dir)):
        path = os.path.join(source_dir, name)
        if not os.path.isdir(path):
            continue

        if not (len(name) == 8 and name.isdigit()):
            skipped.append(name)
            continue
        if only_dates and name not in only_dates:
            continue
        dates.append(name)

    if skipped:
        print(f"[提示] 跳过非日期命名的子文件夹: {', '.join(skipped)}")

    return dates


def collect_json_files(pm25_dir: str, date_str: str) -> list:
    """
    收集 PM25 文件夹中的 .json 文件（不递归）

    Returns:
        文件名列表（升序）
    """
    files = []
    for name in sorted(os.listdir(pm25_dir)):
        path = os.path.join(pm25_dir, name)
        if os.path.isfile(path) and name.lower().endswith('.json'):
            files.append(name)
    return files


def copy_one(src_path: str, dst_path: str, overwrite: bool, dry_run: bool) -> str:
    """
    复制单个文件

    Returns:
        'copied' / 'skipped' / 'failed'
    """
    if os.path.exists(dst_path) and not overwrite:
        return 'skipped'

    if dry_run:
        return 'copied'

    try:
        shutil.copy2(src_path, dst_path)   # 保留修改时间，便于追溯
        return 'copied'
    except Exception as e:
        print(f"  [错误] 复制失败 {os.path.basename(src_path)}: {e}")
        return 'failed'


def main() -> int:
    args = parse_args()

    source_dir = os.path.abspath(args.source)
    dest_dir = os.path.abspath(args.dest)

    print("=" * 70)
    print("测试期雷达数据导入（PM25 → 3测试数据）")
    print("=" * 70)
    print(f"源目录  : {source_dir}")
    print(f"目标目录: {dest_dir}")
    print(f"模式    : {'试运行（不复制）' if args.dry_run else '复制'}"
          f"{'，覆盖同名文件' if args.overwrite else '，跳过同名文件'}")

    if not os.path.isdir(source_dir):
        print(f"\n[错误] 源目录不存在: {source_dir}")
        return 1

    only_dates = {d.strip() for d in args.dates.split(',') if d.strip()}
    dates = list_date_dirs(source_dir, only_dates)

    if only_dates:
        missing = sorted(only_dates - set(dates))
        if missing:
            print(f"[警告] 以下指定日期在源目录中不存在: {', '.join(missing)}")

    if not dates:
        print("\n[错误] 未找到任何日期文件夹")
        return 1

    print(f"\n待处理日期: {len(dates)} 个 → {', '.join(dates)}")

    if not args.dry_run:
        os.makedirs(dest_dir, exist_ok=True)

    started = datetime.now()
    total_copied = total_skipped = total_failed = 0
    rows = []
    failed_dates = []

    for date_str in dates:
        pm25_dir = os.path.join(source_dir, date_str, SOURCE_SUBFOLDER)
        if not os.path.isdir(pm25_dir):
            print(f"\n[跳过] {date_str}: 未找到 {SOURCE_SUBFOLDER} 文件夹")
            failed_dates.append(date_str)
            continue

        files = collect_json_files(pm25_dir, date_str)
        if not files:
            print(f"\n[跳过] {date_str}: {SOURCE_SUBFOLDER} 中无 .json 文件")
            continue

        dst_date_dir = os.path.join(dest_dir, date_str)
        if not args.dry_run:
            os.makedirs(dst_date_dir, exist_ok=True)

        copied = skipped = failed = 0
        bad_prefix = 0

        for name in tqdm(files, desc=f"{date_str}", unit="file"):
            # 文件名前缀日期与所在文件夹不一致时告警（不影响复制）
            if not name.startswith(date_str):
                bad_prefix += 1

            src_path = os.path.join(pm25_dir, name)
            dst_path = os.path.join(dst_date_dir, name)
            status = copy_one(src_path, dst_path, args.overwrite, args.dry_run)

            if status == 'copied':
                copied += 1
            elif status == 'skipped':
                skipped += 1
            else:
                failed += 1

        if bad_prefix:
            print(f"  [提示] {date_str}: {bad_prefix} 个文件名前缀与日期文件夹不一致")

        rows.append((date_str, len(files), copied, skipped, failed))
        total_copied += copied
        total_skipped += skipped
        total_failed += failed

    # ===== 汇总 =====
    elapsed = (datetime.now() - started).total_seconds()

    print("\n" + "=" * 70)
    print("导入汇总")
    print("=" * 70)
    print(f"{'日期':<12}{'源文件数':>10}{'已复制':>10}{'已跳过':>10}{'失败':>8}")
    print("-" * 70)
    for date_str, n_src, copied, skipped, failed in rows:
        print(f"{date_str:<12}{n_src:>10}{copied:>10}{skipped:>10}{failed:>8}")
    print("-" * 70)
    print(f"{'合计':<12}{sum(r[1] for r in rows):>10}"
          f"{total_copied:>10}{total_skipped:>10}{total_failed:>8}")
    print(f"\n耗时: {elapsed:.1f} 秒")
    print(f"目标目录: {dest_dir}")

    if args.dry_run:
        print("\n[提示] 当前为试运行模式，未实际复制任何文件；"
              "去掉 --dry-run 即可执行复制")

    if failed_dates:
        print(f"\n[警告] 以下日期缺少 {SOURCE_SUBFOLDER} 文件夹: "
              f"{', '.join(failed_dates)}")

    return 1 if total_failed else 0


if __name__ == "__main__":
    sys.exit(main())
