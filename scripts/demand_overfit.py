#!/usr/bin/env python3
"""과적합 점검 + L2 규제 세기 + 점수 3종 — 학습 지역만. 시험 지역은 읽지 않는다 (2026-11-29).

  .venv/bin/python -I scripts/demand_overfit.py

■ 과적합: 같은 5묶음(시군구 GroupKFold)에서 「학습 묶음 점수」와 「검증 묶음 점수」 차이를 본다.
  차이가 크면 외운 것. 묶음끼리 점수가 얼마나 흔들리는지(표준편차)도 본다.
■ L2: LightGBM reg_lambda 0 · 1 · 10 · 100 과 Ridge alpha 0.1 · 10 · 1000 (5주차 규제).
  나무 수 학습 곡선: 100 · 400 · 1000 그루에서 학습/검증 오차.
■ 점수: MAE · RMSE · R² (+ 상위 10% 적중). 입력은 demand_cv_meal.py 와 같다(+ 음식점).
결과: out/demand_overfit.json
"""
import json, os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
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


def hit(y, p):
    k = round(len(y) * .1)
    return len(set(np.argsort(-y, kind='stable')[:k]) & set(np.argsort(-p, kind='stable')[:k])) / k


def score(y, p):
    return {'MAE': mean_absolute_error(y, p), 'RMSE': float(np.sqrt(mean_squared_error(y, p))),
            'R2': r2_score(y, p), 'top10': hit(y, p)}


def lgb_model(lam, n_est):
    return lgb.LGBMRegressor(n_estimators=n_est, learning_rate=.03, num_leaves=31, min_child_samples=20,
                             subsample=.8, subsample_freq=1, colsample_bytree=.7, cat_smooth=30,
                             reg_lambda=lam, random_state=SEED, verbose=-1, n_jobs=4)


def prep_cat(A, B):
    A, B = A.copy(), B.copy()
    for c in CAT:
        lv = sorted(A[c].unique()); A[c] = pd.Categorical(A[c], lv); B[c] = pd.Categorical(B[c].where(B[c].isin(lv)), lv)
    return A, B


def ridge(alpha):
    num = Pipeline([('imp', SimpleImputer(strategy='median', add_indicator=True)),
                    ('log', FunctionTransformer(lambda x: np.log1p(np.clip(x, 0, None)))), ('sc', StandardScaler())])
    return Pipeline([('p', ColumnTransformer([('n', num, NUM), ('c', OneHotEncoder(handle_unknown='ignore', min_frequency=20), CAT)])),
                     ('m', Ridge(alpha=alpha))])


CONF = [('LightGBM λ=0', 'lgb', 0, 400), ('LightGBM λ=1', 'lgb', 1, 400), ('LightGBM λ=10', 'lgb', 10, 400),
        ('LightGBM λ=100', 'lgb', 100, 400),
        ('LightGBM 나무 100', 'lgb', 0, 100), ('LightGBM 나무 1000', 'lgb', 0, 1000),
        ('Ridge α=0.1', 'ridge', .1, 0), ('Ridge α=10', 'ridge', 10, 0), ('Ridge α=1000', 'ridge', 1000, 0)]
res = {}
for fast, name in ((True, '급속'), (False, '완속')):
    d = df[df.fast == fast].reset_index(drop=True); y = d.y.to_numpy(); g = d.zscode.to_numpy()
    folds = list(GroupKFold(5, shuffle=True, random_state=SEED).split(d, y, g))
    out = {}
    for label, kind, a, n_est in CONF:
        tr_s, va_s = [], []
        for tr, te in folds:
            T, E = d.iloc[tr], d.iloc[te]
            if kind == 'lgb':
                A, B = prep_cat(T[NUM + CAT], E[NUM + CAT]); m = lgb_model(a, n_est).fit(A, T.y)
                pt, pv = m.predict(A), m.predict(B)
            else:
                m = ridge(a).fit(T[NUM + CAT], T.y); pt, pv = m.predict(T[NUM + CAT]), m.predict(E[NUM + CAT])
            tr_s.append(score(T.y.to_numpy(), np.clip(pt, 0, 100))); va_s.append(score(E.y.to_numpy(), np.clip(pv, 0, 100)))
        agg = lambda L, k: (round(float(np.mean([s[k] for s in L])), 3), round(float(np.std([s[k] for s in L])), 3))
        out[label] = {k: {'train': agg(tr_s, k)[0], 'valid': agg(va_s, k)[0], 'valid_sd': agg(va_s, k)[1],
                          'gap': round(agg(va_s, k)[0] - agg(tr_s, k)[0], 3)} for k in ['MAE', 'RMSE', 'R2', 'top10']}
        print(name, label, {k: (v['train'], v['valid'], v['valid_sd']) for k, v in out[label].items()}, flush=True)
    res[name] = {'cells': len(d), 'y_mean': round(float(y.mean()), 2), 'y_sd': round(float(y.std()), 2), 'conf': out}
json.dump(res, open(OUT + '/demand_overfit.json', 'w'), ensure_ascii=False, indent=1)
