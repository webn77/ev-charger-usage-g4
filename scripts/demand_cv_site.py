#!/usr/bin/env python3
"""자리 조건만의 베이스라인과 모델 — 사업자 · 시도 · 커넥터 · 충전 방식을 뺀다. 시험 지역은 읽지 않는다.

  .venv/bin/python -I scripts/demand_cv_site.py

베이스라인 후보는 모두 학습 묶음 평균으로 만든 단순 규칙이고, 가장 오차가 낮은 규칙을 기준으로 삼는다.
구간은 학습 시군구 재표본 500번. 결과: out/demand_cv_site.json
"""
import json, os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
warnings.filterwarnings('ignore')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
SEED, BOOT = 7, 500
NUM = ['n', 'out_mean', 'out_max', 'h24', 'bldPark', 'f500', 's500', 'f2k', 's2k', 'pk500', 'pkSp500']
CAT = ['kind', 'kindDetail', 'parkFree', 'limit', 'floor', 'traffic']
df = pd.read_json(OUT + '/demand_table.jsonl', lines=True, dtype={'zscode': str, 'zcode': str, 'conn': str})
df = df[~df['test']].reset_index(drop=True)
for c in NUM: df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
for c in CAT: df[c] = df[c].astype(str)

def hit(y, p, r):
    k = round(len(y) * .1)
    return len(set(np.argsort(-y, kind='stable')[:k]) & set(np.lexsort((r.random(len(p)), -p))[:k])) / k

def qbin(tr, te, col, q=4):
    e = np.unique(np.nanquantile(tr[col], np.linspace(0, 1, q + 1)[1:-1]))
    f = lambda x: np.where(x[col].isna(), -1, np.searchsorted(e, x[col].to_numpy(), side='right')).astype(str)
    return f(tr), f(te)

res = {}
for fast, name in ((True, '급속'), (False, '완속')):
    d = df[df.fast == fast].reset_index(drop=True); y = d.y.to_numpy(); g = d.zscode.to_numpy()
    folds = list(GroupKFold(5, shuffle=True, random_state=SEED).split(d, y, g))
    near = 'f2k' if fast else 's2k'
    P = {k: np.zeros(len(d)) for k in ['시설 종류 평균', '세부 시설 평균', '세부 시설 × 주변 충전기', '세부 시설 × 출력 × 주변 충전기', 'LightGBM 자리 조건']}
    for tr, te in folds:
        T, E = d.iloc[tr], d.iloc[te]; m = y[tr].mean()
        def rate(kt, ke):
            s = pd.Series(y[tr]).groupby(np.asarray(kt)).mean()
            return pd.Series(ke).map(s).to_numpy()
        kd = E.kindDetail.map(T.groupby('kindDetail').y.mean()).to_numpy()
        P['시설 종류 평균'][te] = np.nan_to_num(E.kind.map(T.groupby('kind').y.mean()).to_numpy(), nan=m)
        P['세부 시설 평균'][te] = np.nan_to_num(kd, nan=m)
        bt, be = qbin(T, E, near); ot, oe = qbin(T, E, 'out_max', 3)
        a = rate(T.kindDetail.to_numpy() + '|' + bt, E.kindDetail.to_numpy() + '|' + be)
        P['세부 시설 × 주변 충전기'][te] = np.where(np.isnan(a), np.nan_to_num(kd, nan=m), a)
        a2 = rate(T.kindDetail.to_numpy() + '|' + bt + '|' + ot, E.kindDetail.to_numpy() + '|' + be + '|' + oe)
        P['세부 시설 × 출력 × 주변 충전기'][te] = np.where(np.isnan(a2), P['세부 시설 × 주변 충전기'][te], a2)
        X = NUM + CAT; A, B = T[X].copy(), E[X].copy()
        for c in CAT:
            lv = sorted(A[c].unique()); A[c] = pd.Categorical(A[c], lv); B[c] = B[c].where(B[c].isin(lv)); B[c] = pd.Categorical(B[c], lv)
        mdl = lgb.LGBMRegressor(n_estimators=400, learning_rate=.03, num_leaves=31, min_child_samples=20, subsample=.8,
                                subsample_freq=1, colsample_bytree=.7, cat_smooth=30, random_state=SEED, verbose=-1, n_jobs=-1)
        mdl.fit(A, T.y); P['LightGBM 자리 조건'][te] = np.clip(mdl.predict(B), 0, 100)
    mae = {k: round(float(np.abs(p - y).mean()), 3) for k, p in P.items()}
    top = {k: round(hit(y, p, np.random.default_rng(SEED)), 3) for k, p in P.items()}
    rules = [k for k in P if k != 'LightGBM 자리 조건']
    best = min(rules, key=lambda k: mae[k])
    groups = pd.Series(np.arange(len(d))).groupby(g).apply(lambda s: s.to_numpy()).to_numpy()
    r = np.random.default_rng(SEED); dm, dh, ma, ha, mb, hb = [], [], [], [], [], []
    m_, b_ = P['LightGBM 자리 조건'], P[best]
    for _ in range(BOOT):
        i = np.concatenate(r.choice(groups, len(groups))); yy = y[i]
        ea, eb = np.abs(m_[i] - yy).mean(), np.abs(b_[i] - yy).mean(); h1, h2 = hit(yy, m_[i], r), hit(yy, b_[i], r)
        ma.append(ea); mb.append(eb); ha.append(h1); hb.append(h2); dm.append(eb - ea); dh.append(h1 - h2)
    q = lambda v: [round(float(x), 3) for x in np.quantile(v, [.025, .975])]
    res[name] = {'mae': mae, 'top10': top, 'best_rule': best, 'model_mae_95': q(ma), 'model_top_95': q(ha), 'rule_mae_95': q(mb), 'rule_top_95': q(hb), 'gain_mae_95': q(dm), 'gain_top_95': q(dh)}
json.dump(res, open(OUT + '/demand_cv_site.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=0))
