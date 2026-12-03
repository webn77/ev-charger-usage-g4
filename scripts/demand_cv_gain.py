#!/usr/bin/env python3
"""LightGBM 과 사업자 × 시설 평균의 차이 구간. 학습 시군구 재표본 500번. 시험 지역은 읽지 않는다.

  .venv/bin/python -I scripts/demand_cv_gain.py
"""
import json, os
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
SEED, BOOT = 7, 500
NUM = ['n', 'out_mean', 'out_max', 'h24', 'bldPark', 'f500', 's500', 'f2k', 's2k', 'pk500', 'pkSp500']
CAT = ['kind', 'kindDetail', 'zcode', 'busi', 'parkFree', 'limit', 'floor', 'traffic', 'method', 'conn']
df = pd.read_json(OUT + '/demand_table.jsonl', lines=True, dtype={'zscode': str, 'zcode': str, 'conn': str})
df = df[~df['test']].reset_index(drop=True)
for c in NUM: df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
for c in CAT: df[c] = df[c].astype(str)

def hit(y, p, r):
    k = round(len(y) * .1)
    return len(set(np.argsort(-y, kind='stable')[:k]) & set(np.lexsort((r.random(len(p)), -p))[:k])) / k

res = {}
for fast, name in ((True, '급속'), (False, '완속')):
    d = df[df.fast == fast].reset_index(drop=True); y = d.y.to_numpy(); g = d.zscode.to_numpy()
    b, m = np.zeros(len(d)), np.zeros(len(d))
    for tr, te in GroupKFold(5, shuffle=True, random_state=SEED).split(d, y, g):
        T, E = d.iloc[tr], d.iloc[te]; mean = y[tr].mean()
        key = lambda x: x.busi + '|' + x.kind
        b[te] = key(E).map(T.groupby(key(T)).y.mean()).fillna(E.busi.map(T.groupby('busi').y.mean())).fillna(mean)
        a, c = T[NUM + CAT].copy(), E[NUM + CAT].copy()
        for k in CAT:
            lv = sorted(a[k].unique()); a[k] = pd.Categorical(a[k], lv); c[k] = pd.Categorical(c[k], lv)
        mdl = lgb.LGBMRegressor(n_estimators=400, learning_rate=.03, num_leaves=31, min_child_samples=20, subsample=.8,
                                subsample_freq=1, colsample_bytree=.7, cat_smooth=30, random_state=SEED, verbose=-1, n_jobs=-1)
        mdl.fit(a, T.y); m[te] = np.clip(mdl.predict(c), 0, 100)
    groups = pd.Series(np.arange(len(d))).groupby(g).apply(lambda s: s.to_numpy()).to_numpy()
    r = np.random.default_rng(SEED); dm, dh, bm, bh = [], [], [], []
    for _ in range(BOOT):
        i = np.concatenate(r.choice(groups, len(groups))); yy = y[i]
        ea, eb = np.abs(m[i] - yy).mean(), np.abs(b[i] - yy).mean()
        ha, hb = hit(yy, m[i], r), hit(yy, b[i], r)
        dm.append(eb - ea); dh.append(ha - hb); bm.append(eb); bh.append(hb)
    q = lambda v: [round(float(x), 3) for x in np.quantile(v, [.025, .975])]
    res[name] = {'base_mae': round(float(np.abs(b - y).mean()), 3), 'base_mae_95': q(bm), 'base_top': round(hit(y, b, np.random.default_rng(SEED)), 3), 'base_top_95': q(bh),
                 'lgb_mae': round(float(np.abs(m - y).mean()), 3), 'lgb_top': round(hit(y, m, np.random.default_rng(SEED)), 3),
                 'gain_mae_95': q(dm), 'gain_top_95': q(dh)}
json.dump(res, open(OUT + '/demand_cv_gain.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False))
