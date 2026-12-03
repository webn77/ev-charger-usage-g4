#!/usr/bin/env python3
"""사업자 조건 점검 — 사업자 평균 베이스라인과, 사업자를 뺀 LightGBM. 시험 지역은 읽지 않는다.

  .venv/bin/python -I scripts/demand_cv_busi.py
"""
import json, os
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
SEED = 7
NUM = ['n', 'out_mean', 'out_max', 'h24', 'bldPark', 'f500', 's500', 'f2k', 's2k', 'pk500', 'pkSp500']
CAT = ['kind', 'kindDetail', 'zcode', 'parkFree', 'limit', 'floor', 'traffic', 'method', 'conn']
df = pd.read_json(OUT + '/demand_table.jsonl', lines=True, dtype={'zscode': str, 'zcode': str, 'conn': str})
df = df[~df['test']].reset_index(drop=True)
for c in NUM: df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
for c in CAT + ['busi']: df[c] = df[c].astype(str)

def hit(y, p, s=SEED):
    k = round(len(y) * .1); r = np.random.default_rng(s)
    return len(set(np.argsort(-y, kind='stable')[:k]) & set(np.lexsort((r.random(len(p)), -p))[:k])) / k

def lg(tr, te, cols):
    a, b = tr[cols].copy(), te[cols].copy()
    for c in cols:
        if c in CAT or c == 'busi':
            lv = sorted(a[c].unique()); a[c] = pd.Categorical(a[c], lv); b[c] = pd.Categorical(b[c], lv)
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=.03, num_leaves=31, min_child_samples=20, subsample=.8,
                          subsample_freq=1, colsample_bytree=.7, cat_smooth=30, random_state=SEED, verbose=-1, n_jobs=-1)
    m.fit(a, tr['y']); return np.clip(m.predict(b), 0, 100)

res = {}
for fast, name in ((True, '급속'), (False, '완속')):
    d = df[df.fast == fast].reset_index(drop=True); y = d.y.to_numpy(); g = d.zscode.to_numpy()
    folds = list(GroupKFold(5, shuffle=True, random_state=SEED).split(d, y, g))
    P = {k: np.zeros(len(d)) for k in ['사업자 평균', '사업자×시설 평균', 'LightGBM 사업자 뺌', 'LightGBM 사업자만 뺀 뒤 자리 조건만']}
    for tr, te in folds:
        T, E = d.iloc[tr], d.iloc[te]; m = y[tr].mean()
        P['사업자 평균'][te] = E.busi.map(T.groupby('busi').y.mean()).fillna(m)
        key = lambda x: x.busi + '|' + x.kind
        P['사업자×시설 평균'][te] = key(E).map(T.groupby(key(T)).y.mean()).fillna(E.busi.map(T.groupby('busi').y.mean())).fillna(m)
        P['LightGBM 사업자 뺌'][te] = lg(T, E, NUM + CAT)
        P['LightGBM 사업자만 뺀 뒤 자리 조건만'][te] = lg(T, E, [c for c in NUM + CAT if c not in ('method', 'conn')])
    res[name] = {k: {'mae': round(float(np.abs(p - y).mean()), 3), 'top10': round(hit(y, p), 3)} for k, p in P.items()}
    t = d.groupby('busi').y.agg(['size', 'mean', 'median']).sort_values('size', ascending=False).head(6).round(2)
    res[name]['상위 사업자 칸·가동률'] = t.to_dict('index')
json.dump(res, open(OUT + '/demand_cv_busi.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=0))
