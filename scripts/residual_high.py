#!/usr/bin/env python3
"""이용률 높은 곳을 왜 낮게 예측하나 — 학습 지역만으로 본 잔차 분석 (2026-12-03, 이동원 질문).

  .venv/bin/python -I scripts/residual_high.py

■ 시험 지역은 쓰지 않는다. 학습 지역 안에서 시군구 단위 5겹(GroupKFold)으로 입지 모델을 다시 돌려
  「처음 보는 지역」 예측값(OOF)을 만들고, 실제 − 예측 잔차를 본다.
■ 질문 1: 실제 상위 10% 충전소는 얼마나 낮게 예측되나, 어떤 공통점이 있나(시설 종류 · 충전기 수 · 사업자 등).
■ 질문 2: 사업자 말고 군집(KMeans) 번호를 새 변수로 넣으면 학습 지역 OOF 오차가 줄어드나.
결과: out/residual_high.json
"""
import json, os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
warnings.filterwarnings('ignore')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
MEAL = os.path.expanduser('~/projects/chargesuccess/data/meal.json')
SEED = 7
NUM = ['n', 'out_mean', 'out_max', 'h24', 'bldPark', 'f500', 's500', 'f2k', 's2k', 'pk500', 'pkSp500',
       'meal_n', 'meal_bld', 'cafe', 'cvs']
CAT = ['kind', 'kindDetail', 'zcode', 'parkFree', 'limit', 'floor', 'traffic', 'method', 'conn']   # 사업자 없음

df = pd.read_json(OUT + '/demand_table.jsonl', lines=True, dtype={'zscode': str, 'zcode': str, 'conn': str})
st = json.load(open(MEAL))['st']
M = np.array([(v[0], v[1], v[2].get('카페', 0), v[2].get('편의점', 0)) if (v := st.get(s)) else (0, 0, 0, 0)
              for s in df.sid], dtype=float)
for i, c in enumerate(['meal_n', 'meal_bld', 'cafe', 'cvs']): df[c] = M[:, i]
for c in NUM: df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
df.loc[df.f500.isna(), ['meal_n', 'meal_bld', 'cafe', 'cvs']] = np.nan
for c in CAT + ['busi']: df[c] = df[c].astype(str)


def oof(T, cats, extra=None):
    X = NUM + cats + ([extra] if extra else [])
    p = np.zeros(len(T))
    for tr, va in GroupKFold(5).split(T, groups=T.zscode):
        A, B = T.iloc[tr][X].copy(), T.iloc[va][X].copy()
        for c in cats + ([extra] if extra else []):
            lv = sorted(A[c].astype(str).unique())
            A[c] = pd.Categorical(A[c].astype(str), lv); B[c] = pd.Categorical(B[c].astype(str).where(B[c].astype(str).isin(lv)), lv)
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=.03, num_leaves=31, min_child_samples=20, subsample=.8,
                              subsample_freq=1, colsample_bytree=.7, cat_smooth=30, reg_lambda=100,
                              random_state=SEED, verbose=-1, n_jobs=4)
        m.fit(A, T.y.iloc[tr]); p[va] = np.clip(m.predict(B), 0, 100)
    return p


def share(s, top):  # 상위 그룹 비율 vs 나머지 비율 (상위 5개)
    a = s[top].value_counts(normalize=True); b = s[~top].value_counts(normalize=True)
    t = pd.DataFrame({'상위10%': a, '나머지': b}).fillna(0)
    t['배수'] = (t['상위10%'] / t['나머지'].replace(0, np.nan)).round(2)
    return t.sort_values('상위10%', ascending=False).head(6).round(3)


res = {}
for fast, name in ((True, '급속'), (False, '완속')):
    T = df[(df.fast == fast) & ~df.test].reset_index(drop=True)
    T['pred'] = oof(T, CAT); T['res'] = T.y - T.pred
    top = T.y >= T.y.quantile(.9)
    r = {'n': len(T), 'MAE_oof': round(mean_absolute_error(T.y, T.pred), 3),
         '상위10%': {'실제평균': round(T.y[top].mean(), 2), '예측평균': round(T.pred[top].mean(), 2),
                   '과소예측비율': round(float((T.res[top] > 0).mean()), 3)},
         '나머지': {'실제평균': round(T.y[~top].mean(), 2), '예측평균': round(T.pred[~top].mean(), 2)}}
    # 숫자 변수: 상위 10% 중앙값 vs 나머지 중앙값
    r['숫자변수_중앙값'] = {c: [round(float(T[c][top].median()), 2), round(float(T[c][~top].median()), 2)] for c in NUM}
    r['범주'] = {c: share(T[c], top).to_dict('index') for c in ('kind', 'kindDetail', 'busi', 'late', 'method')}
    # 군집 변수: 학습 지역 숫자 변수로 KMeans(8) → 번호를 범주로 추가했을 때 OOF MAE
    Z = StandardScaler().fit_transform(T[NUM].fillna(T[NUM].median()))
    T['clu'] = KMeans(8, n_init=10, random_state=SEED).fit_predict(Z).astype(str)
    r['군집추가_MAE_oof'] = round(mean_absolute_error(T.y, oof(T, CAT, 'clu')), 3)
    r['사업자추가_MAE_oof'] = round(mean_absolute_error(T.y, oof(T, CAT, 'busi')), 3)
    cl = T.groupby('clu').agg(n=('y', 'size'), 실제=('y', 'mean'), 잔차=('res', 'mean'), 상위비율=('y', lambda s: float((s >= T.y.quantile(.9)).mean())))
    r['군집별'] = cl.round(3).to_dict('index')
    res[name] = r
json.dump(res, open(OUT + '/residual_high.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
