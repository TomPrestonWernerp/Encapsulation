#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DiagnoseDensityRadial_16  反演浓度场的径向分布诊断（只读，为浓度层去偏提供标定依据）

────────────────────────────────────────────────────────────────────────
背景
────────────────────────────────────────────────────────────────────────
信号层拉平已放弃（会污染 α/k 的标定）。改为在 GridInversion_09 输出的
【浓度网格】上乘一个只随距离变化的因子 G(r)。本脚本只做「量化」，不改任何东西。

关键问题：浓度场的「远高近低」有多少是仪器/反演的系统响应，多少是真实空间结构？
判据是对比【清洁时段】与【全时段】的平均径向剖面：

    · 两者接近        → 倾斜主要是系统响应，去偏安全
    · 清洁时段明显更平 → 全时段含真实空间结构，去偏需保守（γ<1 或缩窄修正区）
    · 清洁时段反向/无规律 → 还有别的机制，去偏解决不了

清洁时段的定义与 DataCorrection_03 一致：取 5 个训练站点 PM25 均值的低分位
（默认 P25）。清洁时段大气近似水平均匀，其径向剖面反映的是系统响应。

────────────────────────────────────────────────────────────────────────
口径对齐（重要）
────────────────────────────────────────────────────────────────────────
GridInversion_09 的验证站点评估是 `pm25_grid[dist_idx-3 : dist_idx+4, angle]`
（window=3，见 :3243/:3262），即 ±3 个距离门 ≈ ±0.090 km。
故后续去偏因子 G(r) 的站点保护半径必须 > 0.09 km；本脚本按 r_protect=0.5 km
估算，并顺带输出 5 个训练站点距离处的原始浓度，作为 G 必定等于 1 的锚点。

本脚本只读：不修改任何数据 / 代码 / 模型。
输出
    5运行日志/density_radial_diag_summary.txt   汇总（防截断）
    5运行日志/density_radial_diag.png           剖面 / 站点锚点
"""
import os
import json
import warnings
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

from config import (
    INTERMEDIATE_DIR, LOG_DIR, STATIONS,
)
from GridInversion_09 import GridResultStore
from FeatureFusion_04 import load_processed_data

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

# ==================== 诊断参数 ====================
MODEL_TYPE = 'pretrain'
CLEAN_PERCENTILE = 25          # 清洁时段阈值：站点 PM25 均值低于该分位
REF_BAND_KM = (3.0, 5.0)       # 归一化参考段（与既有诊断保持一致）
NEAR_BAND_KM = (0.5, 1.5)
FAR_BAND_KM = (5.0, 7.2)
FLAT_BAND_KM = (2.0, 7.2)      # σ(lnC) 评估范围
BIN_EDGES_KM = [0.3, 0.5, 0.8, 1.2, 1.6, 2.2, 3.0, 4.0, 5.0, 6.0, 7.2]
R_PROTECT_KM = 0.50            # 站点保护半径（> 评估窗口 ±0.09 km）
D0_KM = 0.50                   # 保护带外的平滑过渡宽度

OUT_TXT = os.path.join(LOG_DIR, 'density_radial_diag_summary.txt')
OUT_PNG = os.path.join(LOG_DIR, 'density_radial_diag.png')

_LOGLINES = []


def log(msg=''):
    print(msg)
    _LOGLINES.append(str(msg))


def _save_txt():
    with open(OUT_TXT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(_LOGLINES))


# ==================== 加载 ====================

def load_grid_store():
    """读 manifest → GridResultStore（逐分片迭代，不一次性载入全部网格）

    注意路径：GridInversion_09 的 self.output_dir = config.OUTPUT_DIR，
    而 OUTPUT_DIR 就是 INTERMEDIATE_DIR，所以 manifest 与分片目录都在【3中间结果】。
       3中间结果/grid_inversion_pretrain_manifest.json
       3中间结果/grid_inversion_pretrain_parts/part_xxxx.pkl
    """
    manifest = os.path.join(INTERMEDIATE_DIR,
                            f'grid_inversion_{MODEL_TYPE}_manifest.json')
    if not os.path.exists(manifest):
        return None, None, None
    with open(manifest, 'r', encoding='utf-8') as f:
        m = json.load(f)

    part_files = m.get('part_files', [])
    if not part_files:
        return None, None, None

    # manifest 里可能是相对/绝对路径，做一次兼容解析
    resolved = []
    for p in part_files:
        if os.path.isabs(p) and os.path.exists(p):
            resolved.append(p)
        elif os.path.exists(p):
            resolved.append(os.path.abspath(p))
        else:
            alt = os.path.join(INTERMEDIATE_DIR, p)
            resolved.append(alt if os.path.exists(alt) else p)

    store = GridResultStore(
        resolved, MODEL_TYPE,
        grid_shape=m.get('grid_shape'),
        part_counts=m.get('part_counts'),
        times=m.get('times'),
    )
    return store, m, manifest


def load_train_station_pm():
    """
    读 processed_data，建立 {time: 5 个训练站点 PM25 均值}

    processed_data 的 station_features[0] 是 PM25（A/B/C 型同位置）。
    """
    data = load_processed_data()
    recs = data.get('data', []) if isinstance(data, dict) else data
    by_time = defaultdict(list)
    for r in recs:
        t = r.get('time')
        sf = r.get('station_features')
        if t is None or sf is None or len(sf) == 0:
            continue
        v = float(sf[0])
        if np.isfinite(v) and v > 0:
            by_time[t].append(v)
    return {t: float(np.mean(v)) for t, v in by_time.items()}


# ==================== 统计工具 ====================

def _spearman(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def seg_mean(prof, dists, lo, hi):
    m = (dists >= lo) & (dists <= hi) & np.isfinite(prof)
    return float(np.mean(prof[m])) if np.any(m) else np.nan


def metrics(prof, dists):
    """返回 (ρ, 近场/参考, 远场/参考, σ(lnC))"""
    ref = seg_mean(prof, dists, *REF_BAND_KM)
    near = seg_mean(prof, dists, *NEAR_BAND_KM)
    far = seg_mean(prof, dists, *FAR_BAND_KM)
    ok = np.isfinite(prof) & (prof > 0) & (dists > 0)
    rho = _spearman(dists[ok], prof[ok])
    sig = np.nan
    if ref and np.isfinite(ref) and ref > 0:
        b = ((dists >= FLAT_BAND_KM[0]) & (dists <= FLAT_BAND_KM[1])
             & np.isfinite(prof) & (prof > 0))
        if np.any(b):
            sig = float(np.std(np.log(prof[b] / ref)))
    return rho, (near / ref if ref else np.nan), (far / ref if ref else np.nan), sig


# ==================== 主流程 ====================

def main():
    log("=" * 100)
    log("DiagnoseDensityRadial_16  反演浓度场径向分布诊断（只读）")
    log("=" * 100)
    log(f"\n配置: 模型={MODEL_TYPE}，清洁阈值=P{CLEAN_PERCENTILE}，"
        f"参考段={REF_BAND_KM} km，站点保护半径={R_PROTECT_KM} km")

    # ---------- [1/4] 加载网格结果 ----------
    log("\n[1/4] 加载网格反演结果")
    store, manifest, mpath = load_grid_store()
    if store is None:
        log(f"  [错误] 未找到 manifest: "
            f"{os.path.join(INTERMEDIATE_DIR, f'grid_inversion_{MODEL_TYPE}_manifest.json')}")
        log("         请先运行 GridInversion_09.py")
        _save_txt()
        return
    n_times = len(store)
    log(f"  [OK] {n_times} 个时刻，{len(store.part_files)} 个分片")
    log(f"       manifest: {mpath}")

    # ---------- [2/4] 逐时刻提取径向剖面 + 站点 PM ----------
    log("\n[2/4] 逐时刻提取径向浓度剖面")
    pm_by_time = load_train_station_pm()
    log(f"  [OK] processed_data 覆盖 {len(pm_by_time)} 个时刻的站点 PM25")

    dists = None
    prof25_list, prof10_list, pm_list = [], [], []
    mismatched = 0

    for r in store:
        g25 = r.get('pm25_grid')
        g10 = r.get('pm10_grid')
        d = r.get('distances')
        if g25 is None or d is None:
            continue
        if dists is None:
            dists = np.asarray(d, dtype=np.float64)

        with np.errstate(invalid='ignore'):
            p25 = np.nanmean(np.where(g25 > 0, g25, np.nan), axis=1)
            p10 = (np.nanmean(np.where(g10 > 0, g10, np.nan), axis=1)
                   if g10 is not None else np.full(len(dists), np.nan))

        prof25_list.append(np.asarray(p25, dtype=float))
        prof10_list.append(np.asarray(p10, dtype=float))

        pm = pm_by_time.get(r.get('time'))
        if pm is None:
            mismatched += 1
            pm_list.append(np.nan)
        else:
            pm_list.append(float(pm))

    if not prof25_list or dists is None:
        log("  [错误] 没有可用的网格结果")
        _save_txt()
        return

    P25 = np.vstack(prof25_list)          # (n_times, n_gates)
    P10 = np.vstack(prof10_list)
    pm_arr = np.asarray(pm_list, dtype=float)
    log(f"  [OK] 参与统计 {len(prof25_list)} 个时刻"
        f"（其中 {mismatched} 个在 processed_data 中找不到 PM，不计入清洁分组）")

    valid_pm = pm_arr[np.isfinite(pm_arr)]
    if len(valid_pm) == 0:
        log("  [错误] 无可用站点 PM，无法划分清洁时段")
        _save_txt()
        return
    thr = float(np.percentile(valid_pm, CLEAN_PERCENTILE))
    log(f"  站点 PM25 分布: 中位={np.median(valid_pm):.2f}，"
        f"P{CLEAN_PERCENTILE}={thr:.2f} μg/m³")
    log(f"  → 清洁时段: 站点 PM25 < {thr:.2f} μg/m³")

    def agg(P):
        """
        逐门聚合。必须用【每门的有效时刻数】作分母：
        某门的 nanmean 在部分时刻可能是 NaN，若统一除以时刻总数，
        会把该门均值系统性拉低（DiagnoseRangeProfile_12 早期版本踩过这个坑）。
        """
        ok = np.isfinite(P) & (P > 0)
        s = np.where(ok, P, 0.0).sum(axis=0)
        c = ok.sum(axis=0)
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)

    clean_mask = np.isfinite(pm_arr) & (pm_arr < thr)
    n_clean = int(clean_mask.sum())
    log(f"  清洁时刻数: {n_clean}/{len(pm_arr)}")

    prof25_all = agg(P25)
    prof10_all = agg(P10)
    prof25_clean = agg(P25[clean_mask]) if n_clean > 0 else np.full(len(dists), np.nan)
    prof10_clean = agg(P10[clean_mask]) if n_clean > 0 else np.full(len(dists), np.nan)

    # 归一到参考段，便于对比形状
    def norm(p):
        b = seg_mean(p, dists, *REF_BAND_KM)
        return p / b if b and np.isfinite(b) else p

    n25_all, n25_clean = norm(prof25_all), norm(prof25_clean)
    n10_all, n10_clean = norm(prof10_all), norm(prof10_clean)

    # ---------- [3/4] 报告 ----------
    log("\n[3/4] 径向剖面指标（相对参考段归一化）")
    log("-" * 100)
    log(f"  {'工况':<16}{'ρ(C,r)':^11}{'近场/参考':^13}{'远场/参考':^13}{'σ(lnC)':^11}")
    for nm, p in (('PM2.5 全时段', n25_all), ('PM2.5 清洁时段', n25_clean),
                  ('PM10 全时段', n10_all), ('PM10 清洁时段', n10_clean)):
        rho, nr, fr_, sg = metrics(p, dists)
        log(f"  {nm:<16}{rho:^11.4f}{nr:^13.4f}{fr_:^13.4f}{sg:^11.4f}")
    log("\n  判读：清洁时段与全时段若接近 ⇒ 倾斜主要是系统响应，去偏安全；")
    log("        若清洁时段明显更平 ⇒ 全时段的倾斜含真实结构，去偏需保守。")

    log("\n  分段剖面（相对参考段）")
    log("-" * 100)
    log(f"  {'距离段(km)':^14}{'PM2.5全':^12}{'PM2.5清洁':^12}"
        f"{'PM10全':^12}{'PM10清洁':^12}")
    for lo, hi in zip(BIN_EDGES_KM[:-1], BIN_EDGES_KM[1:]):
        m = (dists >= lo) & (dists <= hi)
        if not np.any(m):
            continue
        log(f"  {f'{lo:.1f}~{hi:.1f}':^14}"
            f"{np.nanmean(n25_all[m]):^12.4f}{np.nanmean(n25_clean[m]):^12.4f}"
            f"{np.nanmean(n10_all[m]):^12.4f}{np.nanmean(n10_clean[m]):^12.4f}")

    # ---------- [4/4] 站点锚点 ----------
    log("\n[4/4] 训练站点锚点（去偏因子在这些距离处必须 = 1）")
    log("-" * 100)
    log(f"  {'站点':<18}{'距离(km)':^12}{'PM2.5全':^12}{'PM2.5清洁':^12}"
        f"{'保护带(km)':^22}")
    site_d = []
    for name, info in STATIONS.items():
        if info.get('type') != 'train':
            continue
        rd = float(info['distance'])
        site_d.append(rd)
        i = int(np.argmin(np.abs(dists - rd)))
        log(f"  {name:<18}{rd:^12.3f}{n25_all[i]:^12.4f}{n25_clean[i]:^12.4f}"
            f"{f'[{rd - R_PROTECT_KM:.2f}, {rd + R_PROTECT_KM:.2f}]':^22}")
    site_d = sorted(site_d)
    if site_d:
        log(f"\n  保护带合并结果: [{site_d[0] - R_PROTECT_KM:.2f}, "
            f"{site_d[-1] + R_PROTECT_KM:.2f}] km 内 G≡1（含 smoothstep 过渡另加 {D0_KM} km）")
        log(f"  ⇒ 可见的去偏区段: < {site_d[0] - R_PROTECT_KM - D0_KM:.2f} km "
            f"与 > {site_d[-1] + R_PROTECT_KM + D0_KM:.2f} km")
    log("\n  注：GridInversion_09 的站点评估窗口是 ±3 个距离门 = ±0.090 km（:3243），")
    log(f"      R_PROTECT_KM={R_PROTECT_KM} 已充分覆盖，站点浓度可保证逐位不变。")

    _save_txt()
    make_plot(dists, n25_all, n25_clean, n10_all, n10_clean, site_d)
    print(f"[OK] 汇总已保存: {OUT_TXT}")


def make_plot(dists, n25_all, n25_clean, n10_all, n10_clean, site_d):
    try:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

        for ax, (a_all, a_clean, title) in zip(
                axes, [(n25_all, n25_clean, 'PM2.5'),
                       (n10_all, n10_clean, 'PM10')]):
            ax.plot(dists, a_all, 'b-', lw=2.0, label='全时段')
            ax.plot(dists, a_clean, 'r-', lw=2.0, label='清洁时段')
            ax.axhline(1.0, color='k', ls=':', lw=1)
            ax.axvspan(REF_BAND_KM[0], REF_BAND_KM[1], color='green', alpha=0.10,
                       label='参考段')
            for rd in site_d:
                ax.axvspan(rd - R_PROTECT_KM, rd + R_PROTECT_KM,
                           color='orange', alpha=0.12)
            ax.set_xlabel('径向距离 (km)')
            ax.set_ylabel('浓度 / 参考段')
            ax.set_title(f'{title} 平均径向剖面（相对参考段）\n'
                         '橙色带 = 训练站点保护带（G≡1）')
            ax.set_ylim(0, max(2.5, np.nanpercentile(a_all, 98) * 1.2))
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(OUT_PNG, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[OK] 诊断图已保存: {OUT_PNG}")
    except Exception as e:
        print(f"[警告] 绘图失败: {e}")


if __name__ == "__main__":
    main()
