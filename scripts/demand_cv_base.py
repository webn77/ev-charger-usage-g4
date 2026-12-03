#!/usr/bin/env python3
"""베이스라인 = 사업자 × 시도 평균. 전체 조건 모델, 자리 조건 모델과 비교. 시험 지역은 읽지 않는다.

  .venv/bin/python -I scripts/demand_cv_base.py

결과: out/demand_cv_base.json
"""
import json, os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
warnings.filterwarnings('ignore')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
SEED, BOOT = 7, 500
NUM = ['n', 'out_mean', 'out_max', 'h24', 'bldPark', 'f500', 's500', 'f2k', 's2k', 'pk500', 'pkSp500']
ALL = ['kind', 'kindDetail', 'zcode', 'busi', 'parkFree', 'limit', 'floor', 'traffic', 'method', 'conn']
SITE = ['kind', 'kindDetail', 'parkFree', 'limit', 'floor', 'traffic']
df = pd.read_json(OUT + '/demand_table.jsonl', lines=True, dtype={'zscode': str, 'zcode': str, 'conn': str})
df = df[~df['test']].reset_index(drop=True)
for c in NUM: df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
for c in ALL: df[c] = df[c].astype(str)
def hit(y, p, r):
    k = round(len(y) * .1)
    return len(set(np.argsort(-y, kind='stable')[:k]) & set(np.lexsort((r.random(len(p)), -p))[:k])) / k
def fit(T, E, cats):
    X = NUM + cats; A, B = T[X].copy(), E[X].copy()
    for c in cats:
        lv = sorted(A[c].unique()); A[c] = pd.Categorical(A[c], lv); B[c] = pd.Categorical(B[c].where(B[c].isin(lv)), lv)
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=.03, num_leaves=31, min_child_samples=20, subsample=.8, subsample_freq=1, colsample_bytree=.7, cat_smooth=30, random_state=SEED, verbose=-1, n_jobs=-1)
    m.fit(A, T.y); return np.clip(m.predict(B), 0, 100)
res = {}
for fast, name in ((True, '급속'), (False, '완속')):
    d = df[df.fast == fast].reset_index(drop=True); y = d.y.to_numpy(); g = d.zscode.to_numpy()
    P = {k: np.zeros(len(d)) for k in ['시도 평균', '사업자 평균', '사업자 × 시도 평균', '전체 조건 모델', '자리 조건 모델']}
    for tr, te in GroupKFold(5, shuffle=True, random_state=SEED).split(d, y, g):
        T, E = d.iloc[tr], d.iloc[te]; m = y[tr].mean()
        sd = E.zcode.map(T.groupby('zcode').y.mean()).fillna(m).to_numpy()
        bu = E.busi.map(T.groupby('busi').y.mean()).fillna(m).to_numpy()
        k = lambda x: x.busi + '|' + x.zcode
        bs = k(E).map(T.groupby(k(T)).y.mean()).to_numpy()
        P['시도 평균'][te] = sd; P['사업자 평균'][te] = bu; P['사업자 × 시도 평균'][te] = np.where(np.isnan(bs), bu, bs)
        P['전체 조건 모델'][te] = fit(T, E, ALL); P['자리 조건 모델'][te] = fit(T, E, SITE)
    groups = pd.Series(np.arange(len(d))).groupby(g).apply(lambda s: s.to_numpy()).to_numpy()
    mae = {k: round(float(np.abs(p - y).mean()), 3) for k, p in P.items()}
    top = {k: round(hit(y, p, np.random.default_rng(SEED)), 3) for k, p in P.items()}
    r = np.random.default_rng(SEED); B = '사업자 × 시도 평균'; out = {}
    S = {k: {'m': [], 'h': [], 'dm': [], 'dh': []} for k in P}
    for _ in range(BOOT):
        i = np.concatenate(r.choice(groups, len(groups))); yy = y[i]
        eb = np.abs(P[B][i] - yy).mean(); hb = hit(yy, P[B][i], r)
        for k in P:
            e = np.abs(P[k][i] - yy).mean(); h = hit(yy, P[k][i], r)
            S[k]['m'].append(e); S[k]['h'].append(h); S[k]['dm'].append(eb - e); S[k]['dh'].append(h - hb)
    q = lambda v: [round(float(x), 3) for x in np.quantile(v, [.025, .975])]
    res[name] = {'mae': mae, 'top10': top, 'ci': {k: {a: q(b) for a, b in v.items()} for k, v in S.items()}}
json.dump(res, open(OUT + '/demand_cv_base.json', 'w'), ensure_ascii=False, indent=1)
for n, v in res.items():
    print(n)
    for k in v['mae']:
        c = v['ci'][k]; print(f"  {k:12} MAE {v['mae'][k]} {c['m']} top {v['top10'][k]} {c['h']} 이득 MAE {c['dm']} top {c['dh']}")
s = json.load(open(OUT + '/demand_cv_site.json'))
print({n: (v['best_rule'], v['mae'][v['best_rule']], v['top10'][v['best_rule']], v['mae']['LightGBM 자리 조건'], v['top10']['LightGBM 자리 조건'], v['gain_top_95'], v['gain_mae_95']) for n, v in s.items()})
print(s['급속']['mae'], s['급속']['top10'])
