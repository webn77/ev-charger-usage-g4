#!/usr/bin/env python3
"""주변 음식점 수를 넣으면 나아지나 — 학습 지역 교차검증만. 시험 지역은 읽지 않는다 (2026-11-29).

  .venv/bin/python -I scripts/demand_cv_meal.py

■ 음식점 입력: 충전성공 data/meal.json (상가정보 판 · 직선 150m · 좌표 보정 반영)
  meal_n 밥집 업소 수 · meal_bld 밥집 있는 건물 수 · cafe 카페 수 · cvs 편의점 수.
  meal.json 에 없는 충전소는 0 (셋 다 없으면 안 적는 파일). 단 학습 표에서 좌표 문제로
  주변 조건(f500)을 비운 칸은 음식점도 비운다(NaN) — 0 으로 채우면 「좌표 틀림 = 가게 없음」이 된다.
■ 비교: 베이스라인(사업자 × 시도 평균) · 전체 조건 LightGBM(기존) · + 음식점 LightGBM.
  나누기 · 하이퍼파라미터 · 재표본은 demand_cv_base.py 와 같다.
결과: out/demand_cv_meal.json
"""
import json, os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
warnings.filterwarnings('ignore')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
MEAL = os.path.expanduser('~/projects/chargesuccess/data/meal.json')
SEED, BOOT = 7, 500
NUM = ['n', 'out_mean', 'out_max', 'h24', 'bldPark', 'f500', 's500', 'f2k', 's2k', 'pk500', 'pkSp500']
MEALC = ['meal_n', 'meal_bld', 'cafe', 'cvs']
CAT = ['kind', 'kindDetail', 'zcode', 'busi', 'parkFree', 'limit', 'floor', 'traffic', 'method', 'conn']

df = pd.read_json(OUT + '/demand_table.jsonl', lines=True, dtype={'zscode': str, 'zcode': str, 'conn': str})
df = df[~df['test']].reset_index(drop=True)
assert not df['test'].any()
for c in NUM: df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
for c in CAT: df[c] = df[c].astype(str)

meal = json.load(open(MEAL))
st = meal['st']
def mf(sid):
    v = st.get(sid)
    if v is None: return (0, 0, 0, 0)
    return (v[0], v[1], v[2].get('카페', 0), v[2].get('편의점', 0))
M = np.array([mf(s) for s in df.sid], dtype=float)
for i, c in enumerate(MEALC): df[c] = M[:, i]
df.loc[df.f500.isna(), MEALC] = np.nan
cover = {'src': meal['src'], 'walk_m': meal['walk_m'], 'cells': len(df),
         'in_meal_json': int(df.sid.isin(st.keys()).sum()), 'blanked_coord': int(df.f500.isna().sum()),
         'meal_n_zero_share': round(float((df.meal_n == 0).mean()), 3)}

def hit(y, p, r):
    k = round(len(y) * .1)
    return len(set(np.argsort(-y, kind='stable')[:k]) & set(np.lexsort((r.random(len(p)), -p))[:k])) / k

def fit(T, E, nums):
    X = nums + CAT; A, B = T[X].copy(), E[X].copy()
    for c in CAT:
        lv = sorted(A[c].unique()); A[c] = pd.Categorical(A[c], lv); B[c] = pd.Categorical(B[c].where(B[c].isin(lv)), lv)
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=.03, num_leaves=31, min_child_samples=20, subsample=.8,
                          subsample_freq=1, colsample_bytree=.7, cat_smooth=30, random_state=SEED, verbose=-1, n_jobs=4)
    m.fit(A, T.y)
    return np.clip(m.predict(B), 0, 100), dict(zip(X, m.booster_.feature_importance('gain')))

res = {'coverage': cover}
for fast, name in ((True, '급속'), (False, '완속')):
    d = df[df.fast == fast].reset_index(drop=True); y = d.y.to_numpy(); g = d.zscode.to_numpy()
    P = {k: np.zeros(len(d)) for k in ['사업자 × 시도 평균', '전체 조건 모델', '+ 음식점 모델']}
    imp = {}
    for tr, te in GroupKFold(5, shuffle=True, random_state=SEED).split(d, y, g):
        T, E = d.iloc[tr], d.iloc[te]; m = y[tr].mean()
        bu = E.busi.map(T.groupby('busi').y.mean()).fillna(m).to_numpy()
        k = lambda x: x.busi + '|' + x.zcode
        bs = k(E).map(T.groupby(k(T)).y.mean()).to_numpy()
        P['사업자 × 시도 평균'][te] = np.where(np.isnan(bs), bu, bs)
        P['전체 조건 모델'][te], _ = fit(T, E, NUM)
        P['+ 음식점 모델'][te], fi = fit(T, E, NUM + MEALC)
        for a, b in fi.items(): imp[a] = imp.get(a, 0) + float(b)
    groups = pd.Series(np.arange(len(d))).groupby(g).apply(lambda s: s.to_numpy()).to_numpy()
    mae = {k: round(float(np.abs(p - y).mean()), 3) for k, p in P.items()}
    top = {k: round(hit(y, p, np.random.default_rng(SEED)), 3) for k, p in P.items()}
    r = np.random.default_rng(SEED)
    S = {k: {'m': [], 'h': []} for k in P}
    D = {'음식점 이득 MAE': [], '음식점 이득 top': [], '베이스라인 대비 MAE': [], '베이스라인 대비 top': []}
    for _ in range(BOOT):
        i = np.concatenate(r.choice(groups, len(groups))); yy = y[i]
        e = {k: np.abs(P[k][i] - yy).mean() for k in P}; h = {k: hit(yy, P[k][i], r) for k in P}
        for k in P: S[k]['m'].append(e[k]); S[k]['h'].append(h[k])
        D['음식점 이득 MAE'].append(e['전체 조건 모델'] - e['+ 음식점 모델'])
        D['음식점 이득 top'].append(h['+ 음식점 모델'] - h['전체 조건 모델'])
        D['베이스라인 대비 MAE'].append(e['사업자 × 시도 평균'] - e['+ 음식점 모델'])
        D['베이스라인 대비 top'].append(h['+ 음식점 모델'] - h['사업자 × 시도 평균'])
    q = lambda v: [round(float(x), 3) for x in np.quantile(v, [.025, .975])]
    tot = sum(imp.values())
    res[name] = {'cells': len(d), 'sigungu': int(len(set(g))), 'mae': mae, 'top10': top,
                 'ci': {k: {a: q(b) for a, b in v.items()} for k, v in S.items()},
                 'diff_95': {k: q(v) for k, v in D.items()},
                 'importance': {a: round(b / tot, 3) for a, b in sorted(imp.items(), key=lambda x: -x[1])[:15]},
                 'meal_rank': {c: sorted(imp, key=lambda x: -imp[x]).index(c) + 1 for c in MEALC}}
json.dump(res, open(OUT + '/demand_cv_meal.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
