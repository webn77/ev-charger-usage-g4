#!/usr/bin/env python3
"""베이스라인 대비 MAE 차이의 부트스트랩 분포 저장 + 그림 (2026-12-03, 발표 덱 통계 검증 장).

demand_location.py 와 같은 코드 · 같은 seed 로 다시 돌려 500번의 차이 값을 그대로 남긴다.
기존 out/demand_location.json 의 95% 구간과 같은지 확인한 뒤(다르면 멈춤) 저장한다 — 기존 결과 파일은 건드리지 않는다.
결과: out/demand_location_boot.json · ../assignments/g4_deck/assets/img/boot_mae_diff.png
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
                 'importance': dict(sorted(imp.items(), key=lambda x: -x[1])[:10]),
                 'boot_busi': [round(float(x), 4) for x in D[f'{BUSIB} − 입지: MAE']]}
old = json.load(open(OUT + '/demand_location.json'))
for n in res:
    assert res[n]['diff_95'] == old[n]['diff_95'], (n, res[n]['diff_95'], old[n]['diff_95'])
    assert res[n]['scores'] == old[n]['scores'], n
json.dump({n: {'boot_busi': v['boot_busi'], 'diff_95': v['diff_95'][f'{BUSIB} − 입지: MAE'],
               'mae_busi': v['scores'][BUSIB]['MAE'], 'mae_loc': v['scores'][LOC]['MAE'], 'test_sigungu': v['test_sigungu']}
           for n, v in res.items()}, open(OUT + '/demand_location_boot.json', 'w'), ensure_ascii=False)
print('재현 일치 · 저장 out/demand_location_boot.json')
