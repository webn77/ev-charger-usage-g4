#!/usr/bin/env python3
"""베이스라인 − 입지 모델 MAE 차이의 부트스트랩 분포 그림 (2026-12-03, 덱 통계 검증 장).
입력: out/demand_location_boot.json (demand_location_boot.py) → assignments/g4_deck/assets/img/boot_mae_diff.png
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, 'out', 'demand_location_boot.json')))
for f in ('Pretendard', 'Apple SD Gothic Neo', 'AppleGothic'):
    if any(f in x.name for x in fm.fontManager.ttflist):
        plt.rcParams['font.family'] = f; break
plt.rcParams['axes.unicode_minus'] = False
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=160)
for ax, (name, col) in zip(axes, (('급속', '#1f5c45'), ('완속', '#2b5a8a'))):
    v = np.array(d[name]['boot_busi']); lo, hi = d[name]['diff_95']
    pt = d[name]['mae_busi'] - d[name]['mae_loc']
    ax.hist(v, bins=40, color=col, alpha=.75, edgecolor='white')
    ax.axvspan(lo, hi, color=col, alpha=.10)
    ax.axvline(0, color='#c0392b', lw=2, ls='--'); ax.axvline(pt, color='#222', lw=1.5)
    ax.set_xlim(min(-0.08, v.min() - .02), v.max() + .02)
    ymax = ax.get_ylim()[1]
    ax.text(0, ymax * .95, ' 0 = 차이 없음', color='#c0392b', fontsize=11, va='top')
    ax.text(pt, ymax * .80, f' 관측값 {pt:.2f}%p', fontsize=11, va='top')
    ax.set_title(f'{name} — 95% CI {lo:.2f} ~ {hi:.2f} (0 미포함) · 0 이하 {np.mean(v <= 0)*100:.1f}%', fontsize=13)
    ax.set_xlabel('베이스라인 MAE − 입지 모델 MAE (%p, 클수록 입지 모델이 나음)', fontsize=11)
    ax.set_ylabel('부트스트랩 횟수 (총 500)', fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
out = os.path.join(HERE, '..', 'assignments', 'g4_deck', 'assets', 'img', 'boot_mae_diff.png')
fig.savefig(out); print(out)
for n in d:
    v = np.array(d[n]['boot_busi']); print(n, '0 이하 비율', np.mean(v <= 0), 'CI', d[n]['diff_95'])
