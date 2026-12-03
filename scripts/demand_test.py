#!/usr/bin/env python3
"""시험 지역 46곳 최종 채점 — 한 번만 연다 (2026-11-29, 이동원 「진행 하자」).

  .venv/bin/python -I scripts/demand_test.py

■ 최종 모델(시험 전에 확정): + 음식점 LightGBM, L2 λ=100, 400그루. 학습 지역 전체로 한 번 학습.
■ 비교: 전국 평균 · 시설 종류 평균 · 사업자 × 시도 평균(가장 센 베이스라인) · 전체 조건 LightGBM(λ=0, 음식점 없음).
■ 점수: MAE · RMSE · R² · 상위 10% 적중. 95% 구간은 시험 시군구 재표본(500번), 베이스라인과의 차이도.
■ 카테고리별 성적표: 시설 종류 · 지상/지하 · 출력 구간별 MAE · 상위 10% 적중(최종 모델 vs 사업자 × 시도).
⚠️ 이 파일을 돌린 뒤에는 모델을 고치지 않는다. 고치면 시험 점수가 아니라 튜닝 점수가 된다.
결과: out/demand_test.json
"""
import json, os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
warnings.filterwarnings('ignore')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
MEAL = os.path.expanduser('~/projects/chargesuccess/data/meal.json')
SEED, BOOT = 7, 500
BASE_NUM = ['n', 'out_mean', 'out_max', 'h24', 'bldPark', 'f500', 's500', 'f2k', 's2k', 'pk500', 'pkSp500']
MEALC = ['meal_n', 'meal_bld', 'cafe', 'cvs']
CAT = ['kind', 'kindDetail', 'zcode', 'busi', 'parkFree', 'limit', 'floor', 'traffic', 'method', 'conn']
KIND = {'A0': '공공시설', 'B0': '주차시설', 'C0': '휴게소', 'D0': '관광시설', 'E0': '상업시설', 'F0': '차량정비',
        'G0': '기타시설', 'H0': '공동주택', 'I0': '근린생활', 'J0': '교육문화'}

df = pd.read_json(OUT + '/demand_table.jsonl', lines=True, dtype={'zscode': str, 'zcode': str, 'conn': str})
st = json.load(open(MEAL))['st']
M = np.array([(v[0], v[1], v[2].get('카페', 0), v[2].get('편의점', 0)) if (v := st.get(s)) else (0, 0, 0, 0)
              for s in df.sid], dtype=float)
for i, c in enumerate(MEALC): df[c] = M[:, i]
for c in BASE_NUM + MEALC: df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
df.loc[df.f500.isna(), MEALC] = np.nan
for c in CAT: df[c] = df[c].astype(str)


def hit(y, p, r=None):
    k = max(1, round(len(y) * .1))
    tie = r.random(len(p)) if r is not None else np.zeros(len(p))
    return len(set(np.argsort(-y, kind='stable')[:k]) & set(np.lexsort((tie, -p))[:k])) / k


def fit_pred(T, E, nums, lam):
    X = nums + CAT; A, B = T[X].copy(), E[X].copy()
    for c in CAT:
        lv = sorted(A[c].unique()); A[c] = pd.Categorical(A[c], lv); B[c] = pd.Categorical(B[c].where(B[c].isin(lv)), lv)
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=.03, num_leaves=31, min_child_samples=20, subsample=.8,
                          subsample_freq=1, colsample_bytree=.7, cat_smooth=30, reg_lambda=lam,
                          random_state=SEED, verbose=-1, n_jobs=4)
    m.fit(A, T.y)
    gain = m.booster_.feature_importance('gain')
    return np.clip(m.predict(B), 0, 100), dict(zip(X, (gain / gain.sum()).round(3)))


def obin(o):
    if np.isnan(o): return '?'
    for hi, n in ((8, '~7kW'), (12, '~11kW'), (50, '12~49kW'), (100, '50~99kW'), (200, '100~199kW')):
        if o < hi: return n
    return '200kW+'


res = {}
for fast, name in ((True, '급속'), (False, '완속')):
    T = df[(df.fast == fast) & ~df.test].reset_index(drop=True)
    E = df[(df.fast == fast) & df.test].reset_index(drop=True)
    y = E.y.to_numpy(); m = T.y.mean()
    bu = E.busi.map(T.groupby('busi').y.mean()).fillna(m).to_numpy()
    k = lambda x: x.busi + '|' + x.zcode
    bs = k(E).map(T.groupby(k(T)).y.mean()).to_numpy()
    P = {'전국 평균': np.full(len(E), m),
         '시설 종류 평균': E.kind.map(T.groupby('kind').y.mean()).fillna(m).to_numpy(),
         '사업자 × 시도 평균': np.where(np.isnan(bs), bu, bs)}
    P['전체 조건 LightGBM'], _ = fit_pred(T, E, BASE_NUM, 0)
    P['최종: + 음식점 LightGBM λ=100'], imp = fit_pred(T, E, BASE_NUM + MEALC, 100)
    FIN, BASE = '최종: + 음식점 LightGBM λ=100', '사업자 × 시도 평균'
    pts = {kk: {'MAE': round(mean_absolute_error(y, p), 3), 'RMSE': round(float(np.sqrt(mean_squared_error(y, p))), 3),
                'R2': round(r2_score(y, p), 3), 'top10': round(hit(y, p, np.random.default_rng(SEED)), 3)} for kk, p in P.items()}
    groups = pd.Series(np.arange(len(E))).groupby(E.zscode.to_numpy()).apply(lambda s: s.to_numpy()).to_numpy()
    r = np.random.default_rng(SEED)
    S = {kk: {'MAE': [], 'R2': [], 'top10': []} for kk in P}; D = {'MAE 줄어듦': [], 'top10 늘어남': []}
    for _ in range(BOOT):
        i = np.concatenate(r.choice(groups, len(groups))); yy = y[i]
        for kk, p in P.items():
            S[kk]['MAE'].append(np.abs(p[i] - yy).mean()); S[kk]['R2'].append(r2_score(yy, p[i])); S[kk]['top10'].append(hit(yy, p[i], r))
        D['MAE 줄어듦'].append(S[BASE]['MAE'][-1] - S[FIN]['MAE'][-1]); D['top10 늘어남'].append(S[FIN]['top10'][-1] - S[BASE]['top10'][-1])
    q = lambda v: [round(float(x), 3) for x in np.quantile(v, [.025, .975])]
    seg = {}
    E2 = E.assign(_fin=P[FIN], _base=P[BASE], kindN=E.kind.map(KIND).fillna(E.kind), obin=E.out_mean.map(obin))
    for col, lab in (('kindN', '시설 종류'), ('floor', '지상(F)/지하(B)'), ('obin', '출력')):
        rows = []
        for v, gdf in E2.groupby(col):
            if len(gdf) < 50: continue
            yy = gdf.y.to_numpy()
            rows.append({'값': v, '칸': len(gdf), '가동률 중앙값': round(float(np.median(yy)), 2),
                         '최종 MAE': round(float(np.abs(gdf._fin - yy).mean()), 2), '베이스 MAE': round(float(np.abs(gdf._base - yy).mean()), 2),
                         '최종 top10': round(hit(yy, gdf._fin.to_numpy()), 3), '베이스 top10': round(hit(yy, gdf._base.to_numpy()), 3)})
        seg[lab] = sorted(rows, key=lambda x: -x['칸'])
    res[name] = {'train_cells': len(T), 'test_cells': len(E), 'test_sigungu': int(E.zscode.nunique()),
                 'scores': pts, 'ci': {kk: {a: q(b) for a, b in v.items()} for kk, v in S.items()},
                 'final_vs_base_95': {a: q(b) for a, b in D.items()},
                 'importance': dict(sorted(imp.items(), key=lambda x: -x[1])[:12]), 'segments': seg}
json.dump(res, open(OUT + '/demand_test.json', 'w'), ensure_ascii=False, indent=1)
for n, v in res.items():
    print('##', n, v['train_cells'], v['test_cells'], v['test_sigungu'])
    for kk, s in v['scores'].items(): print(f"  {kk:24} {s}  {v['ci'][kk]}")
    print('  최종 vs 베이스', v['final_vs_base_95'])
    print('  중요도', v['importance'])
    for lab, rows in v['segments'].items():
        print('  [' + lab + ']')
        for rr in rows: print('   ', rr)
