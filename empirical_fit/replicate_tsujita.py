# -*- coding: utf-8 -*-
"""
Tsujita et al. (2025, J Vis 25(1):13) 公开数据 → 精确复刻其 "serial effect" 分析。

数据（OSF, DOI 10.17605/OSF.IO/8CG63, exp_data_for_archive.xlsx）

论文方法（原文 "Data analysis" 逐字核实，已复现数值）:
  1. 按当前朝向(stimulus_tilt)分块。
  2. 每块内做「当前反应 response_tilt ~ 前一朝向 pre_tilt」线性回归，取斜率。
  3. 所有块的斜率平均 = "serial effect"（越高 = 序列依赖越强）。
  4. 剔除:
     (a) |前一刺激 - 当前刺激| = |dif_prenow| > 18°  (16.5%，循 Cicchini 2017)
     (b) |反应误差 dif_stires| > 90°   (1.4%，镜像误反应)
     (c) 块内 Grubbs 异常值          (1.2%)
  5. 反转已含在数据里（memo 核实）:
     知觉阶段(cond 3)偶数trial反转「反应」→ 取回知觉序列;
     反应阶段(cond 2)偶数trial反转「刺激」→ 取回「被要求的反应」序列(=反转后的刺激)。
  6. 前一朝向统一用 pre_tilt（已反转）:
     知觉阶段 = 前一「刺激」; 反应阶段 = 前一「被要求的反应」(=反转后的前一刺激)。
     —— 这是复现的关键：反应阶段用 pre_tilt 而非 pre_res。

用法: python replicate_tsujita.py
输出: console 数值(对比论文) + results/fig_tsujita_serial_effect.png
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA = os.path.join(os.path.dirname(__file__), 'data', 'tsujita_exp_data.xlsx')
OUTDIR = os.path.join(os.path.dirname(__file__), 'results')
EXCLUDE = {4, 8, 6, 13}   # memo: 4,8 低ADOS; 6 高龄; 13 多误反应


def grubbs_remove(values, alpha=0.05):
    """迭代 Grubbs 检验剔除块内响应离群值，返回保留的布尔 mask。"""
    idx = list(range(len(values)))
    v = list(map(float, values))
    while len(v) >= 3:
        n = len(v)
        mean = np.mean(v)
        std = np.std(v, ddof=1)
        if std < 1e-9:
            break
        g = max(abs(x - mean) for x in v) / std
        tcrit = stats.t.ppf(1 - alpha / (2 * n), n - 2)
        gcrit = (n - 1) / np.sqrt(n) * np.sqrt(tcrit ** 2 / (n - 2 + tcrit ** 2))
        if g > gcrit:
            worst = max(range(n), key=lambda i: abs(v[i] - mean))
            v.pop(worst); idx.pop(worst)
        else:
            break
    mask = np.zeros(len(values), dtype=bool)
    for i in idx:
        mask[i] = True
    return mask


def serial_effect(d, xcol):
    """d 已按条件+组+被试剔除过滤。返回 (serial_effect, n_used)。"""
    slopes = []
    for cur, dd in d.groupby('stimulus_tilt'):
        if len(dd) < 3:
            continue
        keep = grubbs_remove(dd['response_tilt'].values)
        dd = dd[keep]
        if len(dd) < 3:
            continue
        slope, _ = np.polyfit(dd[xcol].values, dd['response_tilt'].values, 1)
        slopes.append(slope)
    return (np.mean(slopes) if slopes else np.nan), sum(
        len(dd) for _, dd in d.groupby('stimulus_tilt'))


def per_subject_serial(d, xcol):
    """逐被试 serial effect（用于组间 Welch t 检验）。"""
    out = {}
    for sub, dd in d.groupby('sub'):
        out[sub] = serial_effect(dd, xcol)[0]
    return out


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    df = pd.read_excel(DATA, sheet_name='dt_for_archive')
    df = df[~df['sub'].isin(EXCLUDE)].copy()

    # 两个阶段: (condition, 标签)。前一朝向统一用 pre_tilt；剔除统一用 dif_prenow。
    stages = [
        (3, 'Perceptual\n(similar-stimulus)'),
        (2, 'Response\n(similar-response)'),
    ]

    results = {}          # (cond, asd) -> (serial_effect, per_subj dict)

    for cond, slab in stages:
        for asd in [0, 1]:
            d = df[(df['condition'] == cond) & (df['ASD'] == asd)]
            # 剔除 (a) |前一刺激-当前刺激|>18°  (b) |误差|>90°
            d = d[(d['dif_prenow'].abs() <= 18) & (d['dif_stires'].abs() <= 90)]
            per = per_subject_serial(d, 'pre_tilt')
            pooled, _ = serial_effect(d, 'pre_tilt')
            results[(cond, asd)] = (pooled, per)

    # ---- 打印对比论文 ----
    print("=== 复刻 serial effect（对比论文 Fig.2，均为逐被试均值）===")
    print(f"{'':32s} 复刻    论文")
    paper = {(3, 0): 0.142, (3, 1): 0.042, (2, 0): 0.105, (2, 1): 0.096}
    for cond, slab in stages:
        for asd, glab in [(0, 'NT'), (1, 'ASD')]:
            per = results[(cond, asd)][1]
            vals = [v for v in per.values() if np.isfinite(v)]
            print(f"  {slab.split(chr(10))[0]:18s} {glab}: "
                  f"{np.mean(vals):+.3f}   {paper[(cond,asd)]:+.3f}")

    # ---- 组间 Welch t 检验（逐被试）----
    print("\n=== 组间 Welch t 检验（逐被试 serial effect）===")
    for cond, slab in stages:
        nt = np.array([v for v in results[(cond, 0)][1].values() if np.isfinite(v)])
        asd = np.array([v for v in results[(cond, 1)][1].values() if np.isfinite(v)])
        t, p = stats.ttest_ind(asd, nt, equal_var=False)
        d = (np.mean(asd) - np.mean(nt)) / np.sqrt(
            ((len(asd)-1)*np.var(asd, ddof=1) + (len(nt)-1)*np.var(nt, ddof=1))
            / (len(asd)+len(nt)-2))
        print(f"  {slab.split(chr(10))[0]:18s}: NT M={np.mean(nt):+.3f} (n={len(nt)}), "
              f"ASD M={np.mean(asd):+.3f} (n={len(asd)}), "
              f"t={t:.2f}, p={p:.3f}, g={d:.2f}")

    # ---- 图: 复刻 Fig.2 ----
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    colors = {0: '#2a7bbd', 1: '#d95f02'}
    for i, (cond, slab) in enumerate(stages):
        ax = axes[i]
        nt = np.array([v for v in results[(cond, 0)][1].values() if np.isfinite(v)])
        asd = np.array([v for v in results[(cond, 1)][1].values() if np.isfinite(v)])
        t, p = stats.ttest_ind(asd, nt, equal_var=False)
        for j, (vals, asd_flag) in enumerate([(nt, 0), (asd, 1)]):
            x = j + np.random.default_rng(0).normal(0, 0.04, len(vals))
            ax.scatter(x, vals, s=18, color=colors[asd_flag], alpha=0.55, zorder=3)
            m = np.mean(vals)
            ci = 1.96 * stats.sem(vals)
            ax.errorbar(j, m, yerr=ci, fmt='o', ms=9, color=colors[asd_flag],
                        lw=2, capsize=5, zorder=4)
            ax.annotate(f'M={m:.3f}', (j, m), textcoords='offset points',
                        xytext=(0, 12), ha='center', fontsize=9, color=colors[asd_flag])
        # 显著性括号
        sig = 'n.s.' if p >= 0.05 else ('*' if p >= 0.01 else '**')
        ymax = max(np.mean(nt) + 1.96*stats.sem(nt),
                   np.mean(asd) + 1.96*stats.sem(asd))
        yb = ymax + 0.07
        ax.plot([0, 0, 1, 1], [yb, yb + 0.02, yb + 0.02, yb], color='0.2', lw=1)
        ax.text(0.5, yb + 0.035, f'{sig}  p = {p:.3f}', ha='center',
                va='bottom', fontsize=9)
        ax.axhline(0, color='0.7', lw=0.8)
        ax.set_xticks([0, 1]); ax.set_xticklabels(['NT', 'ASD'])
        ax.set_title(slab, fontsize=10)
        ax.set_ylabel('Serial effect' if i == 0 else '')
        ax.set_ylim(-0.25, 0.6)
    fig.suptitle('Serial dependence (replication of Tsujita et al. 2025)',
                 fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, 'fig_tsujita_serial_effect.png'), dpi=200,
                bbox_inches='tight')
    print("\nSaved: results/fig_tsujita_serial_effect.png")


if __name__ == '__main__':
    main()
