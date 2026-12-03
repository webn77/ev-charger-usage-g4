#!/usr/bin/env python3
"""학습 지역 안에서만 베이스라인과 모델 비교 — 시험 지역은 읽지 않는다.

  .venv/bin/python -I scripts/demand_cv.py

■ 나누기: 시군구 단위 GroupKFold 5묶음, 급속 · 완속 따로.
■ 결측: 숫자는 학습 묶음의 중앙값 + 「비어 있음」 표시, 글자는 '?' 범주. 묶음마다 다시 계산한다.
■ 이상치: 긴 꼬리 숫자는 log1p, 선형 계열은 학습 묶음의 99.5% 지점에서 자른다.
■ 지표: MAE · 상위 10% 적중률 · 학습 시군구 재표본 95% (베이스라인과의 차이 포함).
결과: out/demand_cv.json
"""
import json, os, warnings

import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings('ignore')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
SEED, BOOT = 7, 500
NUM = ['n', 'out_mean', 'out_max', 'h24', 'bldPark', 'f500', 's500', 'f2k', 's2k', 'pk500', 'pkSp500']
CAT = ['kind', 'kindDetail', 'zcode', 'busi', 'parkFree', 'limit', 'floor', 'traffic', 'method', 'conn']

df = pd.read_json(OUT + '/demand_table.jsonl', lines=True, dtype={'zscode': str, 'zcode': str, 'conn': str})
df = df[~df['test']].reset_index(drop=True)            # 시험 지역은 여기서 버린다
assert not df['test'].any()
for c in NUM:
    df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
for c in CAT:
    df[c] = df[c].astype(str)


class Clip(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.hi_ = np.nanquantile(X, .995, axis=0); return self
    def transform(self, X):
        return np.minimum(X, self.hi_)


def linear_prep(cat=True):
    num = Pipeline([('imp', SimpleImputer(strategy='median', add_indicator=True)), ('clip', Clip()),
                    ('log', FunctionTransformer(np.log1p)), ('sc', StandardScaler())])
    tr = [('n', num, NUM)]
    if cat:
        tr.append(('c', OneHotEncoder(handle_unknown='ignore', min_frequency=20), CAT))
    return ColumnTransformer(tr)


def tree_prep():
    return ColumnTransformer([('n', SimpleImputer(strategy='median', add_indicator=True), NUM),
                              ('c', OneHotEncoder(handle_unknown='ignore', min_frequency=20), CAT)])


MODELS = {
    '선형회귀': lambda: Pipeline([('p', linear_prep()), ('m', LinearRegression())]),
    'Ridge': lambda: Pipeline([('p', linear_prep()), ('m', Ridge(alpha=10))]),
    'Lasso': lambda: Pipeline([('p', linear_prep()), ('m', Lasso(alpha=.02, max_iter=3000))]),
    '결정나무(리프10)': lambda: Pipeline([('p', tree_prep()), ('m', DecisionTreeRegressor(max_leaf_nodes=10, random_state=SEED))]),
    '랜덤 포레스트': lambda: Pipeline([('p', tree_prep()), ('m', RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_features=.3, n_jobs=-1, random_state=SEED))]),
    'LightGBM': 'lgb', 'LightGBM(대수 뺌)': 'lgb_non',
}


def fit_lgb(tr, te, cols):
    cats = [c for c in cols if c in CAT]
    a, b = tr[cols].copy(), te[cols].copy()
    for c in cats:
        lv = sorted(a[c].unique())
        a[c] = pd.Categorical(a[c], lv); b[c] = pd.Categorical(b[c], lv)
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=.03, num_leaves=31, min_child_samples=20,
                          subsample=.8, subsample_freq=1, colsample_bytree=.7, cat_smooth=30,
                          random_state=SEED, verbose=-1, n_jobs=-1)
    m.fit(a, tr['y'])
    return m.predict(b), dict(zip(cols, m.booster_.feature_importance('gain')))


def top_hit(y, p, rng):
    k = max(1, round(len(y) * .1))
    actual = np.argsort(-y, kind='stable')[:k]
    picked = np.lexsort((rng.random(len(p)), -p))[:k]
    return len(set(actual) & set(picked)) / k


result = {}
for fast, name in ((True, '급속'), (False, '완속')):
    d = df[df['fast'] == fast].reset_index(drop=True)
    y, g = d['y'].to_numpy(), d['zscode'].to_numpy()
    folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(d, y, g))
    oof, imp = {}, {}
    for key, kc in (('무작위 기준 평균', None), ('시도 평균', 'zcode'), ('시설 종류 평균', 'kind')):
        p = np.zeros(len(d))
        for tr, te in folds:
            m = y[tr].mean()
            p[te] = m if kc is None else d.iloc[te][kc].map(d.iloc[tr].groupby(kc)['y'].mean()).fillna(m)
        oof[key] = p
    X = NUM + CAT
    for key, mk in MODELS.items():
        p = np.zeros(len(d))
        for tr, te in folds:
            if mk == 'lgb' or mk == 'lgb_non':
                cols = X if mk == 'lgb' else [c for c in X if c != 'n']
                p[te], fi = fit_lgb(d.iloc[tr], d.iloc[te], cols)
                if mk == 'lgb':
                    for k2, v in fi.items():
                        imp[k2] = imp.get(k2, 0) + float(v)
            else:
                mdl = mk(); mdl.fit(d.iloc[tr][X], y[tr]); p[te] = mdl.predict(d.iloc[te][X])
        oof[key] = np.clip(p, 0, 100)
        print(name, key, round(float(np.abs(p - y).mean()), 3), flush=True)
    by_g = pd.Series(np.arange(len(d))).groupby(g).apply(lambda s: s.to_numpy())
    base = oof['시설 종류 평균']
    rng = np.random.default_rng(SEED)
    res = {}
    for key, p in oof.items():
        ma, hi, dm, dh = [], [], [], []
        for _ in range(BOOT):
            idx = np.concatenate(rng.choice(by_g.to_numpy(), len(by_g)))
            yy = y[idx]
            ma.append(np.abs(p[idx] - yy).mean())
            hi.append(top_hit(yy, p[idx], rng))
            dm.append(np.abs(base[idx] - yy).mean() - ma[-1])
            dh.append(hi[-1] - top_hit(yy, base[idx], rng))
        q = lambda v: [round(float(x), 3) for x in np.quantile(v, [.025, .975])]
        res[key] = {'mae': round(float(np.abs(p - y).mean()), 3), 'mae_95': q(ma),
                    'top10': round(top_hit(y, p, np.random.default_rng(SEED)), 3), 'top10_95': q(hi),
                    'mae_gain_vs_kind_95': q(dm), 'top10_gain_vs_kind_95': q(dh)}
    tot = sum(imp.values())
    result[name] = {'cells': len(d), 'sigungu': int(len(set(g))), 'y_median': round(float(np.median(y)), 2),
                    'models': res,
                    'importance': {k: round(v / tot, 3) for k, v in sorted(imp.items(), key=lambda x: -x[1])[:10]}}
json.dump(result, open(OUT + '/demand_cv.json', 'w'), ensure_ascii=False, indent=1)
for name, r in result.items():
    print('##', name, r['cells'], r['sigungu'], r['y_median'])
    for k, v in r['models'].items():
        print(f"{k:14} MAE {v['mae']} {v['mae_95']} top {v['top10']} {v['top10_95']} gain {v['top10_gain_vs_kind_95']}")
    print(r['importance'])
