#!/usr/bin/env python3
"""특수한 곳(아파트 · 휴게소)을 같이 돌리는 게 맞나 — 학습 지역 교차검증만 (2026-11-29 · 분석용, 최종 모델은 바꾸지 않는다).

  .venv/bin/python -I scripts/demand_cv_segment.py

같은 5묶음(시군구)에서 같은 칸을 두 방법으로 맞혀 비교한다.
  함께: 급속(또는 완속) 전체로 학습한 최종 모델 설정(+ 음식점 · λ=100)
  따로: 그 집단만으로 학습 / 나머지만으로 학습
집단: 완속 공동주택(H0) vs 완속 그 밖 · 급속 휴게소(C0) vs 급속 그 밖.
결과: out/demand_cv_segment.json
"""
import json, os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
warnings.filterwarnings('ignore')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
MEAL = os.path.expanduser('~/projects/chargesuccess/data/meal.json')
SEED = 7
NUM = ['n', 'out_mean', 'out_max', 'h24', 'bldPark', 'f500', 's500', 'f2k', 's2k', 'pk500', 'pkSp500',
       'meal_n', 'meal_bld', 'cafe', 'cvs']
CAT = ['kind', 'kindDetail', 'zcode', 'busi', 'parkFree', 'limit', 'floor', 'traffic', 'method', 'conn']
df = pd.read_json(OUT + '/demand_table.jsonl', lines=True, dtype={'zscode': str, 'zcode': str, 'conn': str})
df = df[~df['test']].reset_index(drop=True)
assert not df['test'].any()
st = json.load(open(MEAL))['st']
M = np.array([(v[0], v[1], v[2].get('카페', 0), v[2].get('편의점', 0)) if (v := st.get(s)) else (0, 0, 0, 0)
              for s in df.sid], dtype=float)
for i, c in enumerate(['meal_n', 'meal_bld', 'cafe', 'cvs']): df[c] = M[:, i]
for c in NUM: df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
df.loc[df.f500.isna(), ['meal_n', 'meal_bld', 'cafe', 'cvs']] = np.nan
for c in CAT: df[c] = df[c].astype(str)


def fit(T, E):
    X = NUM + CAT; A, B = T[X].copy(), E[X].copy()
    for c in CAT:
        lv = sorted(A[c].unique()); A[c] = pd.Categorical(A[c], lv); B[c] = pd.Categorical(B[c].where(B[c].isin(lv)), lv)
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=.03, num_leaves=31, min_child_samples=20, subsample=.8,
                          subsample_freq=1, colsample_bytree=.7, cat_smooth=30, reg_lambda=100,
                          random_state=SEED, verbose=-1, n_jobs=4)
    m.fit(A, T.y); return np.clip(m.predict(B), 0, 100)


def hit(y, p):
    k = max(1, round(len(y) * .1))
    return len(set(np.argsort(-y, kind='stable')[:k]) & set(np.argsort(-p, kind='stable')[:k])) / k


res = {}
for fast, name, seg_kind, seg_name in ((False, '완속', 'H0', '공동주택'), (True, '급속', 'C0', '휴게소')):
    d = df[df.fast == fast].reset_index(drop=True); y = d.y.to_numpy(); g = d.zscode.to_numpy()
    seg = (d.kind == seg_kind).to_numpy()
    pj, ps = np.zeros(len(d)), np.zeros(len(d))
    for tr, te in GroupKFold(5, shuffle=True, random_state=SEED).split(d, y, g):
        T, E = d.iloc[tr], d.iloc[te]
        pj[te] = fit(T, E)
        ts, es = seg[tr], seg[te]
        p = np.zeros(len(te))
        if es.any(): p[es] = fit(T[ts], E[es])
        if (~es).any(): p[~es] = fit(T[~ts], E[~es])
        ps[te] = p
    out = {}
    for lab, mask in ((seg_name, seg), ('그 밖', ~seg), ('전체', np.ones(len(d), bool))):
        yy = y[mask]
        out[lab] = {'칸': int(mask.sum()), '함께 MAE': round(float(np.abs(pj[mask] - yy).mean()), 3),
                    '따로 MAE': round(float(np.abs(ps[mask] - yy).mean()), 3),
                    '함께 top10': round(hit(yy, pj[mask]), 3), '따로 top10': round(hit(yy, ps[mask]), 3)}
    res[name] = out
    print(name, json.dumps(out, ensure_ascii=False), flush=True)
json.dump(res, open(OUT + '/demand_cv_segment.json', 'w'), ensure_ascii=False, indent=1)
