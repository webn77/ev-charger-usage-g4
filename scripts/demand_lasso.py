#!/usr/bin/env python3
"""Lasso 측정 — 벌점 세기별 점수와 남는 변수. 학습 지역만 쓰고 시험 지역은 읽지 않는다.

  .venv/bin/python -I scripts/demand_lasso.py

벌점 세기는 시군구 단위 5묶음 교차검증 오차로 고른다. 남는 변수는 고른 세기로 학습 지역 전체에 맞춘 결과다.
결과: out/demand_lasso.json
"""
import json, os, warnings
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
warnings.filterwarnings('ignore')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
SEED = 7
ALPHAS = [.001, .003, .01, .02, .05, .1, .3, 1.0]
NUM = ['n', 'out_mean', 'out_max', 'h24', 'bldPark', 'f500', 's500', 'f2k', 's2k', 'pk500', 'pkSp500']
CAT = ['kind', 'kindDetail', 'zcode', 'busi', 'parkFree', 'limit', 'floor', 'traffic', 'method', 'conn']
df = pd.read_json(OUT + '/demand_table.jsonl', lines=True, dtype={'zscode': str, 'zcode': str, 'conn': str})
df = df[~df['test']].reset_index(drop=True)
for c in NUM: df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
for c in CAT: df[c] = df[c].astype(str)

class Clip(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.hi_ = np.nanquantile(X, .995, axis=0); return self
    def transform(self, X):
        return np.minimum(X, self.hi_)

def prep():
    num = Pipeline([('imp', SimpleImputer(strategy='median', add_indicator=True)), ('clip', Clip()),
                    ('log', FunctionTransformer(np.log1p)), ('sc', StandardScaler())])
    return ColumnTransformer([('n', num, NUM), ('c', OneHotEncoder(handle_unknown='ignore', min_frequency=20), CAT)])

def hit(y, p):
    k = round(len(y) * .1); r = np.random.default_rng(SEED)
    return len(set(np.argsort(-y, kind='stable')[:k]) & set(np.lexsort((r.random(len(p)), -p))[:k])) / k

def names(ct):
    imp = ct.named_transformers_['n'].named_steps['imp']
    nn = list(NUM) + ['결측:' + NUM[i] for i in imp.indicator_.features_]
    return nn + list(ct.named_transformers_['c'].get_feature_names_out(CAT))

def var_of(name):
    if name.startswith('결측:'): return name[3:]
    if name in NUM: return name
    return max((c for c in CAT if name.startswith(c + '_')), key=len)

res = {}
for fast, label in ((True, '급속'), (False, '완속')):
    d = df[df.fast == fast].reset_index(drop=True); y = d.y.to_numpy(); g = d.zscode.to_numpy()
    folds = list(GroupKFold(5, shuffle=True, random_state=SEED).split(d, y, g))
    X = NUM + CAT; path = []
    for a in ALPHAS:
        p = np.zeros(len(d))
        for tr, te in folds:
            m = Pipeline([('p', prep()), ('m', Lasso(alpha=a, max_iter=4000))]).fit(d.iloc[tr][X], y[tr])
            p[te] = m.predict(d.iloc[te][X])
        p = np.clip(p, 0, 100)
        full = Pipeline([('p', prep()), ('m', Lasso(alpha=a, max_iter=4000))]).fit(d[X], y)
        co = full.named_steps['m'].coef_; nm = names(full.named_steps['p'])
        keep = sorted({var_of(n) for n, c in zip(nm, co) if abs(c) > 1e-9})
        path.append({'alpha': a, 'mae': round(float(np.abs(p - y).mean()), 3), 'top10': round(hit(y, p), 3),
                     'kept_cols': int((np.abs(co) > 1e-9).sum()), 'all_cols': len(co), 'kept_vars': keep, 'n_vars': len(keep)})
        print(label, path[-1]['alpha'], path[-1]['mae'], path[-1]['top10'], path[-1]['kept_cols'], len(keep), flush=True)
    best = min(path, key=lambda x: x['mae'])
    full = Pipeline([('p', prep()), ('m', Lasso(alpha=best['alpha'], max_iter=4000))]).fit(d[X], y)
    co = full.named_steps['m'].coef_; nm = names(full.named_steps['p'])
    top = sorted(zip(nm, co), key=lambda x: -abs(x[1]))[:14]
    res[label] = {'path': path, 'best_alpha': best['alpha'], 'dropped_vars': sorted(set(NUM + CAT) - set(best['kept_vars'])),
                  'top_coef': [[n, round(float(c), 2)] for n, c in top]}
json.dump(res, open(OUT + '/demand_lasso.json', 'w'), ensure_ascii=False, indent=1)
for k, v in res.items():
    print('##', k, v['best_alpha'], '빠진 변수', v['dropped_vars']); print(v['top_coef'])
    print('강한 벌점', [(p['alpha'], p['kept_vars']) for p in v['path'] if p['alpha'] >= .3])
