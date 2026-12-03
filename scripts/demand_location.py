#!/usr/bin/env python3
"""입지 모델(충전사업자 뺀 최종 모델) 시험 지역 채점 + 95% 구간 — 2026-12-03, 이동원 「대표를 변경」.

  .venv/bin/python -I scripts/demand_location.py

■ 왜: 충전사업자는 브랜드 효과지 입지 요인이 아니다. 대표 결과를 사업자 없는 모델로 바꾼다.
■ 공개할 점: 시험 지역은 11/29 demand_test.py 로 이미 한 번 열렸다. 이 모델의 설정(λ=100·400그루·변수)은
  최종 모델과 같고 시험 점수로 고른 것이 아니지만, 채점 시점은 시험을 연 뒤다.
■ 모델: demand_test.py 최종 모델과 같은 설정에서 범주 변수 busi 만 뺀다.
■ 비교: 시설 종류 평균(사업자 없음) · 사업자 × 시도 평균 · 사업자 포함 최종 모델. 시험 시군구 재표본 500번.
결과: out/demand_location.json
"""
import json, os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import mean_absolute_error, r2_score
warnings.filterwarnings('ignore')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
MEAL = os.path.expanduser('~/projects/chargesuccess/data/meal.json')
SEED, BOOT = 7, 500
NUM = ['n', 'out_mean', 'out_max', 'h24', 'bldPark', 'f500', 's500', 'f2k', 's2k', 'pk500', 'pkSp500',
       'meal_n', 'meal_bld', 'cafe', 'cvs']
CAT = ['kind', 'kindDetail', 'zcode', 'busi', 'parkFree', 'limit', 'floor', 'traffic', 'method', 'conn']
NOBUSI = [c for c in CAT if c != 'busi']

df = pd.read_json(OUT + '/demand_table.jsonl', lines=True, dtype={'zscode': str, 'zcode': str, 'conn': str})
st = json.load(open(MEAL))['st']
M = np.array([(v[0], v[1], v[2].get('카페', 0), v[2].get('편의점', 0)) if (v := st.get(s)) else (0, 0, 0, 0)
              for s in df.sid], dtype=float)
for i, c in enumerate(['meal_n', 'meal_bld', 'cafe', 'cvs']): df[c] = M[:, i]
for c in NUM: df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
df.loc[df.f500.isna(), ['meal_n', 'meal_bld', 'cafe', 'cvs']] = np.nan
for c in CAT: df[c] = df[c].astype(str)


def hit(y, p, r=None):
    k = max(1, round(len(y) * .1)); tie = r.random(len(p)) if r is not None else np.zeros(len(p))
    return len(set(np.argsort(-y, kind='stable')[:k]) & set(np.lexsort((tie, -p))[:k])) / k


def fit(T, E, cats):
    X = NUM + cats; A, B = T[X].copy(), E[X].copy()
    for c in cats:
        lv = sorted(A[c].unique()); A[c] = pd.Categorical(A[c], lv); B[c] = pd.Categorical(B[c].where(B[c].isin(lv)), lv)
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=.03, num_leaves=31, min_child_samples=20, subsample=.8,
                          subsample_freq=1, colsample_bytree=.7, cat_smooth=30, reg_lambda=100,
                          random_state=SEED, verbose=-1, n_jobs=4)
    m.fit(A, T.y); g = m.booster_.feature_importance('gain')
    return np.clip(m.predict(B), 0, 100), dict(zip(X, (g / g.sum()).round(3)))


LOC, KINDB, BUSIB, FULL = '입지 모델(사업자 없음)', '시설 종류 평균', '사업자 × 시도 평균', '사업자 포함 모델'
res = {}
for fast, name in ((True, '급속'), (False, '완속')):
    T = df[(df.fast == fast) & ~df.test].reset_index(drop=True)
    E = df[(df.fast == fast) & df.test].reset_index(drop=True)
    y = E.y.to_numpy(); m = T.y.mean()
    bu = E.busi.map(T.groupby('busi').y.mean()).fillna(m).to_numpy()
    k = lambda x: x.busi + '|' + x.zcode
    bs = k(E).map(T.groupby(k(T)).y.mean()).to_numpy()
    P = {KINDB: E.kind.map(T.groupby('kind').y.mean()).fillna(m).to_numpy(),
         BUSIB: np.where(np.isnan(bs), bu, bs)}
    P[LOC], imp = fit(T, E, NOBUSI)
    P[FULL], _ = fit(T, E, CAT)
    pts = {kk: {'MAE': round(mean_absolute_error(y, p), 3), 'R2': round(r2_score(y, p), 3),
                'top10': round(hit(y, p, np.random.default_rng(SEED)), 3)} for kk, p in P.items()}
    groups = pd.Series(np.arange(len(E))).groupby(E.zscode.to_numpy()).apply(lambda s: s.to_numpy()).to_numpy()
    r = np.random.default_rng(SEED)
    S = {kk: {'MAE': [], 'R2': [], 'top10': []} for kk in P}
    D = {f'{b} − 입지: MAE': [] for b in (KINDB, BUSIB, FULL)} | {f'입지 − {b}: top10': [] for b in (KINDB, BUSIB, FULL)}
    for _ in range(BOOT):
        i = np.concatenate(r.choice(groups, len(groups))); yy = y[i]
        for kk, p in P.items():
            S[kk]['MAE'].append(np.abs(p[i] - yy).mean()); S[kk]['R2'].append(r2_score(yy, p[i])); S[kk]['top10'].append(hit(yy, p[i], r))
        for b in (KINDB, BUSIB, FULL):
            D[f'{b} − 입지: MAE'].append(S[b]['MAE'][-1] - S[LOC]['MAE'][-1])
            D[f'입지 − {b}: top10'].append(S[LOC]['top10'][-1] - S[b]['top10'][-1])
    q = lambda v: [round(float(x), 3) for x in np.quantile(v, [.025, .975])]
    res[name] = {'test_cells': len(E), 'test_sigungu': int(E.zscode.nunique()), 'scores': pts,
                 'ci': {kk: {a: q(b) for a, b in v.items()} for kk, v in S.items()},
                 'diff_95': {a: q(b) for a, b in D.items()},
                 'importance': dict(sorted(imp.items(), key=lambda x: -x[1])[:10])}
json.dump(res, open(OUT + '/demand_location.json', 'w'), ensure_ascii=False, indent=1)
for n, v in res.items():
    print('##', n, v['test_cells'], v['test_sigungu'])
    for kk, s in v['scores'].items(): print(f'  {kk:18} {s}  {v["ci"][kk]}')
    for a, b in v['diff_95'].items(): print('  ', a, b)
    print('  중요도', v['importance'])
