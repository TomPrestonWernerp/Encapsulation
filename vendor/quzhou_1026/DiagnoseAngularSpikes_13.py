#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DiagnoseAngularSpikes_18  反演浓度沿角度的突变诊断（只读）

────────────────────────────────────────────────────────────────────────
要回答的问题
────────────────────────────────────────────────────────────────────────
可视化上出现两类不合理现象：
  (1) 某一条射线或某一个扇形浓度明显偏高（红），两侧骤降（绿）；
  (2) 一片绿色扇形里伸出几条红色射线。

浓度 = α × 1000 / k，所以突变可能来自三层：
    PM 层  —— 最终浓度网格
    α  层  —— Fernald 反演剖面（参考点逐角度跳动、Case A/B 切换）
    k  层  —— 逐角度融合的参数（Step 4 平滑 / Step 5 约束）

本脚本沿【角度轴】统计相邻角的相对差，三层并排对比：
    · k 层突变 dominant     → 问题在参数融合/平滑/区域边界（Step 3-5）
    · α 层突变但 k 平滑     → 问题在反演层（参考点选择 / Case A/B）
    · PM 突变幅度 ≈ α 突变  → 直接继承反演结果

另外单独量化 5 个【区域中心角度】与左右邻居的比值 —— 这些角度走的是
「复用精调缓存 alpha_profile」的特例分支（GridInversion_09:2489-2511），
若比值显著偏离 1，就证实了「几条红色射线」的来源。

────────────────────────────────────────────────────────────────────────
口径
────────────────────────────────────────────────────────────────────────
相邻角相对差： rel(j) = |X(j+1) − X(j)| / max(X(j), eps)
只在两角都有效（有限且 >0）的位置统计；取逐帧的 median / P95 / P99，
再对帧求均值（避免把 169 帧的全部数值一次性载入内存）。

本脚本只读：不修改任何数据 / 代码 / 模型。
输出
    5运行日志/angular_spike_diag_summary.txt   汇总（防截断）
    5运行日志/angular_spike_diag.png           分布图 / 中心角度对比
"""
import os
import json
import warnings

import numpy as np
import matplotlib.pyplot as plt

from config import LOG_DIR
from DiagnoseDensityRadial_16 import load_grid_store

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

# ==================== 诊断参数 ====================
MODEL_TYPE = 'pretrain'
SPIKE_THRESHOLD = 0.30          # 相邻角相对差 > 30% 记为「突变」
CENTER_OFFSETS = (-2, -1, 1, 2)  # 中心角度对比的邻居偏移
REGIONS = ['A', 'B', 'C', 'D', 'E']
# 每帧最多取多少条角度对参与统计（500 门全取也可，这里全取）
MAX_FRAMES = None

OUT_TXT = os.path.join(LOG_DIR, 'angular_spike_diag_summary.txt')
OUT_PNG = os.path.join(LOG_DIR, 'angular_spike_diag.png')

_LOGLINES = []


def log(msg=''):
    print(msg)
    _LOGLINES.append(str(msg))


def _save_txt():
    with open(OUT_TXT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(_LOGLINES))


# ==================== 统计工具 ====================

def adjacent_rel_diff(grid):
    """
    沿角度轴的相邻相对差分布。

    grid: (n_dist, n_angle)。返回 (median, p95, p99, frac>阈值) 与本帧有效对数。
    """
    a = np.asarray(grid, dtype=float)
    if a.ndim != 2 or a.shape[1] < 2:
        return None
    lo = a[:, :-1]
    hi = a[:, 1:]
    ok = np.isfinite(lo) & np.isfinite(hi) & (lo > 0) & (hi > 0)
    if not np.any(ok):
        return None
    rel = np.abs(hi[ok] - lo[ok]) / np.maximum(lo[ok], 1e-6)
    return (float(np.median(rel)), float(np.percentile(rel, 95)),
            float(np.percentile(rel, 99)), float(np.mean(rel > SPIKE_THRESHOLD)),
            int(rel.size))


def safe_grid(result, key):
    """取网格数组；容许 1D（S/k 是逐角度序列）与 2D（PM/α 是 距离×角度）"""
    g = result.get(key)
    if g is None:
        return None
    g = np.asarray(g, dtype=float)
    if g.ndim not in (1, 2):
        return None
    return g


# ==================== 主流程 ====================

def main():
    log("=" * 100)
    log("DiagnoseAngularSpikes_18  反演浓度沿角度的突变诊断（只读）")
    log("=" * 100)
    log(f"\n配置: 模型={MODEL_TYPE}，突变阈值={SPIKE_THRESHOLD:.0%}，"
        f"中心角度对比偏移={CENTER_OFFSETS}")

    # ---------- [1/4] 加载 ----------
    log("\n[1/4] 加载网格结果")
    store, manifest, mpath = load_grid_store()
    if store is None:
        log("  [错误] 未找到 grid_inversion manifest，请先运行 GridInversion_09.py")
        _save_txt()
        return
    n_total = len(store)
    log(f"  [OK] {n_total} 个时刻，{len(store.part_files)} 个分片")

    # ---------- [2/4] 三层相邻差 ----------
    log("\n[2/4] 沿角度轴的相邻相对差（三层并排）")
    layers = {
        'PM2.5': 'pm25_grid',
        'alpha': 'alpha_grid',
        'k_pm25': 'k_pm25_grid',
        'S': 'S_grid',
    }
    # 逐帧指标累积
    acc = {name: {'med': [], 'p95': [], 'p99': [], 'frac': [], 'n': 0}
           for name in layers}

    # 中心角度比值：region -> offset -> [ratio...]
    center_ratio = {r: {off: [] for off in CENTER_OFFSETS} for r in REGIONS}
    center_hits = {r: 0 for r in REGIONS}

    case_a_total = case_b_total = 0
    frames = 0

    for result in store:
        if MAX_FRAMES is not None and frames >= MAX_FRAMES:
            break
        frames += 1

        for name, key in layers.items():
            g = safe_grid(result, key)
            if g is None:
                continue
            # k/S 是 1D（逐角度），广播成 (1, n_angle) 统一处理
            if g.ndim == 1:
                g = g[np.newaxis, :]
            res = adjacent_rel_diff(g)
            if res is None:
                continue
            med, p95, p99, frac, n = res
            acc[name]['med'].append(med)
            acc[name]['p95'].append(p95)
            acc[name]['p99'].append(p99)
            acc[name]['frac'].append(frac)
            acc[name]['n'] += n

        case_a_total += int(result.get('case_A_count', 0) or 0)
        case_b_total += int(result.get('case_B_count', 0) or 0)

        # 中心角度 vs 邻居
        info = result.get('region_angle_info') or {}
        center_idx = info.get('center_idx') or {}
        pm = safe_grid(result, 'pm25_grid')
        if pm is None:
            continue
        n_ang = pm.shape[1]
        for region in REGIONS:
            c = center_idx.get(region)
            if c is None:
                continue
            c = int(c)
            if not (0 <= c < n_ang):
                continue
            center_hits[region] += 1
            for off in CENTER_OFFSETS:
                j = c + off
                if not (0 <= j < n_ang):
                    continue
                a = pm[:, c]
                b = pm[:, j]
                ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
                if not np.any(ok):
                    continue
                center_ratio[region][off].append(
                    float(np.median(a[ok] / b[ok])))

    if frames == 0:
        log("  [错误] 无可用时刻")
        _save_txt()
        return

    log(f"  [OK] 参与统计 {frames} 个时刻")
    log("")
    log(f"  {'图层':<10}{'median':^10}{'P95':^10}{'P99':^10}"
        f"{'突变占比(>30%)':^18}{'参与对数':^14}")
    log("  " + "-" * 96)
    for name in layers:
        a = acc[name]
        if not a['med']:
            log(f"  {name:<10}{'—':^10}")
            continue
        log(f"  {name:<10}{np.mean(a['med']):^10.4f}{np.mean(a['p95']):^10.4f}"
            f"{np.mean(a['p99']):^10.4f}{np.mean(a['frac']):^18.2%}{a['n']:^14d}")

    log("\n  判读：")
    log("    · k/S 的突变占比明显高于 α ⇒ 问题在参数层（Step 3-5：逐角度融合/平滑/区域边界）")
    log("    · α 的突变明显高于 k      ⇒ 问题在反演层（参考点逐角度跳动 / Case A/B 切换）")
    log("    · PM 与 α 的 P95 接近    ⇒ 浓度直接继承反演结果，先修反演层")

    # ---------- [3/4] 中心角度 ----------
    log("\n[3/4] 区域中心角度 vs 邻居（中心角度走的是复用缓存 α 剖面的特例分支）")
    log("-" * 100)
    hdr = f"  {'区域':<6}{'帧数':^8}"
    for off in CENTER_OFFSETS:
        hdr += f"{f'c{off:+d}/c':^14}"
    log(hdr)
    for region in REGIONS:
        if center_hits[region] == 0:
            continue
        line = f"  {region:<6}{center_hits[region]:^8}"
        for off in CENTER_OFFSETS:
            vals = center_ratio[region][off]
            line += f"{np.median(vals):^14.3f}" if vals else f"{'—':^14}"
        log(line)
    log("\n  比值 = 中心角度 PM / 邻居 PM 的中位数。接近 1.000 表示中心角度与邻居连续；")
    log("  显著偏离 1（如 >1.3 或 <0.77）说明特例分支与统一反演路径不一致。")

    all_offs = [v for r in REGIONS for off in CENTER_OFFSETS
                for v in center_ratio[r][off]]
    if all_offs:
        arr = np.asarray(all_offs)
        log(f"\n  全部中心-邻居比值的绝对值偏离中位数 |ratio−1| = "
            f"{np.median(np.abs(arr - 1.0)):.4f}（P95 = "
            f"{np.percentile(np.abs(arr - 1.0), 95):.4f}）")

    # ---------- [4/4] Case 统计 ----------
    log("\n[4/4] Case A / Case B 统计（相邻角度切换会造成 α 形状突变）")
    log("-" * 100)
    tot = case_a_total + case_b_total
    if tot > 0:
        log(f"  Case A（参考点 > 站点距离）: {case_a_total} 门次 "
            f"({case_a_total / tot:.1%})")
        log(f"  Case B（参考点 ≤ 站点距离）: {case_b_total} 门次 "
            f"({case_b_total / tot:.1%})")
        log("  若 Case B 占比高，建议检查相邻角度是否在同一 Case（切换点即突变点）。")
    else:
        log("  [提示] 结果里没有 case_A/B 计数（可能是旧版数据）")

    _save_txt()
    make_plot(acc, layers, center_ratio, center_hits)
    print(f"[OK] 汇总已保存: {OUT_TXT}")


def make_plot(acc, layers, center_ratio, center_hits):
    try:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

        # (1) 三层 P95 对比
        ax = axes[0]
        names = [n for n in layers if acc[n]['p95']]
        p95 = [np.mean(acc[n]['p95']) for n in names]
        p99 = [np.mean(acc[n]['p99']) for n in names]
        x = np.arange(len(names))
        ax.bar(x - 0.2, p95, 0.4, label='P95')
        ax.bar(x + 0.2, p99, 0.4, label='P99')
        ax.axhline(SPIKE_THRESHOLD, color='r', ls='--', lw=1,
                   label=f'突变阈值 {SPIKE_THRESHOLD:.0%}')
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylabel('相邻角相对差')
        ax.set_title('各图层沿角度的相邻相对差\n（谁高说明突变主要来自哪一层）')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # (2) 中心角度比值
        ax = axes[1]
        regions = [r for r in REGIONS if center_hits[r] > 0]
        offsets = list(CENTER_OFFSETS)
        data = []
        labels = []
        for r in regions:
            for off in offsets:
                vals = center_ratio[r][off]
                if vals:
                    data.append(vals)
                    labels.append(f'{r}{off:+d}')
        if data:
            bp = ax.boxplot(data, showfliers=False, patch_artist=True)
            for patch in bp['boxes']:
                patch.set_facecolor('#AEC7E8')
            ax.set_xticks(range(1, len(labels) + 1))
            ax.set_xticklabels(labels, rotation=45, fontsize=7)
            ax.axhline(1.0, color='k', ls=':', lw=1)
            ax.set_ylabel('中心角度 PM / 邻居 PM')
            ax.set_title('区域中心角度与邻居的比值\n（偏离 1 说明特例分支造成突变）')
            ax.tick_params(axis='x', rotation=45, labelsize=7)
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, '无中心角度数据', ha='center', va='center')

        plt.tight_layout()
        plt.savefig(OUT_PNG, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[OK] 诊断图已保存: {OUT_PNG}")
    except Exception as e:
        print(f"[警告] 绘图失败: {e}")


if __name__ == "__main__":
    main()
