#!/usr/bin/env python3
"""사업자별 고장 · 통신이상 · 상태미확인 비율을 넣으면 나아지나 — 「개선판」 (2026-11-29).

  .venv/bin/python -I scripts/demand_fault.py            (처음엔 10~15분 · 충전기별 집계는 out/charger_fault.json 에 캐시)

■ 원천: 충전성공 5분 수집의 상태 변화 기록 data/events/*.jsonl.gz (id · stat · prev · ts)
  환경공단 상태 코드: 1 통신이상 · 2 충전대기 · 3 충전중 · 4 운영중지 · 5 점검중 · 9 상태미확인
■ 충전기마다 정답 기간(2026-08-24 ~ 11-01)에 각 상태로 있던 초를 더한다.
  첫 기록 전 구간은 그 기록의 prev 상태로 본다. 기간 끝은 마지막 상태로 채운다.
■ 입력(사업자 × 급속/완속 단위, **학습 지역 충전기로만** 계산 — 시험 지역 정보가 새지 않게)
  op_fault   (1 + 4 + 5) 시간 비율 — 고장 · 운영중지 · 점검
  op_unknown 9 시간 비율 — 상태를 안 보내는 정도(「기록 방식」 쪽 설명)
  각 사업자의 충전기가 30대 미만이면 비운다(NaN).
  ⚠️ 정답과 같은 기간의 값이다. 실제로 쓸 때는 앞선 기간 값으로 바꿔야 한다 — 한계로 적는다.
⚠️ 시험 지역은 최종 모델로 이미 열었다. 시험 점수는 「개선판」이다.
결과: out/demand_fault.json
"""
import collections, datetime as dt, glob, gzip, json, os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = HERE + '/out'
EV = os.path.expanduser('~/projects/chargesuccess/data/events')
CACHE = OUT + '/charger_fault.json'
START, END = dt.datetime(2026, 8, 24), dt.datetime(2026, 11, 1)
SEED, BOOT = 7, 500


def scan():
    if os.path.exists(CACHE):
        return json.load(open(CACHE))
    cur, t_last = {}, {}
    sec = collections.defaultdict(lambda: collections.Counter())
    t0 = START.timestamp(); t1 = END.timestamp()
    for p in sorted(glob.glob(EV + '/*.jsonl.gz')):
        d = dt.date.fromisoformat(os.path.basename(p)[:10])
        if d < START.date() - dt.timedelta(days=1) or d > END.date() + dt.timedelta(days=1):
            continue
        with gzip.open(p, 'rt') as f:
            for line in f:
                r = json.loads(line)
                t = dt.datetime.fromisoformat(r['ts']).replace(tzinfo=None).timestamp()
                if t < t0 or t > t1:
                    cur[r['id']] = r['stat']; t_last[r['id']] = max(t0, min(t, t1)); continue
                i = r['id']
                if i not in cur:
                    cur[i] = r.get('prev') or r['stat']; t_last[i] = t0
                sec[i][cur[i]] += t - t_last[i]
                cur[i] = r['stat']; t_last[i] = t
        print(d, len(cur), flush=True)
    for i in cur:
        sec[i][cur[i]] += max(0.0, t1 - t_last[i])
    out = {i: dict(c) for i, c in sec.items()}
    json.dump(out, open(CACHE, 'w'))
    return out


cs = scan()
df = pd.read_json(OUT + '/demand_table.jsonl', lines=True, dtype={'zscode': str, 'zcode': str, 'conn': str})
train_sid = set(df.sid[~df.test]); fast_of = dict(zip(df.sid, df.fast))
agg = collections.defaultdict(lambda: collections.Counter()); ncha = collections.Counter()
for i, c in cs.items():
    sid = i[:8]
    if sid not in train_sid: continue          # 학습 지역 충전기로만
    key = (i[:2], bool(fast_of[sid]))
    tot = sum(c.values())
    if tot <= 0: continue
    for s, v in c.items(): agg[key][s] += v
    agg[key]['_tot'] += tot; ncha[key] += 1
rate = {}
for k, c in agg.items():
    if ncha[k] < 30: continue
    T = c['_tot']
    rate[k] = ((c['1'] + c['4'] + c['5']) / T, c['9'] / T)
df['op_fault'] = [rate.get((b, bool(f)), (np.nan, np.nan))[0] for b, f in zip(df.busi, df.fast)]
df['op_unknown'] = [rate.get((b, bool(f)), (np.nan, np.nan))[1] for b, f in zip(df.busi, df.fast)]
# 위약(placebo): 사업자마다 의미 없는 난수 두 개 — 숫자 두 개가 「사업자 이름표」 노릇만 해도 같은 효과가 나는지 본다
_rp = np.random.default_rng(11); PLA = {k: (_rp.random(), _rp.random()) for k in rate}
df['pl_a'] = [PLA.get((b, bool(f)), (np.nan, np.nan))[0] for b, f in zip(df.busi, df.fast)]
df['pl_b'] = [PLA.get((b, bool(f)), (np.nan, np.nan))[1] for b, f in zip(df.busi, df.fast)]

MEAL = os.path.expanduser('~/projects/chargesuccess/data/meal.json')
ms = json.load(open(MEAL))['st']
M = np.array([(v[0], v[1], v[2].get('카페', 0), v[2].get('편의점', 0)) if (v := ms.get(s)) else (0, 0, 0, 0) for s in df.sid], float)
for i, c in enumerate(['meal_n', 'meal_bld', 'cafe', 'cvs']): df[c] = M[:, i]
BASE = ['n', 'out_mean', 'out_max', 'h24', 'bldPark', 'f500', 's500', 'f2k', 's2k', 'pk500', 'pkSp500', 'meal_n', 'meal_bld', 'cafe', 'cvs']
FC = ['op_fault', 'op_unknown']; PL = ['pl_a', 'pl_b']
CAT = ['kind', 'kindDetail', 'zcode', 'busi', 'parkFree', 'limit', 'floor', 'traffic', 'method', 'conn']
for c in BASE + FC + PL: df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
df.loc[df.f500.isna(), ['meal_n', 'meal_bld', 'cafe', 'cvs']] = np.nan
for c in CAT: df[c] = df[c].astype(str)


def fit(T, E, nums, cats=CAT):
    X = nums + cats; A, B = T[X].copy(), E[X].copy()
    for c in cats:
        lv = sorted(A[c].unique()); A[c] = pd.Categorical(A[c], lv); B[c] = pd.Categorical(B[c].where(B[c].isin(lv)), lv)
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=.03, num_leaves=31, min_child_samples=20, subsample=.8,
                          subsample_freq=1, colsample_bytree=.7, cat_smooth=30, reg_lambda=100, random_state=SEED, verbose=-1, n_jobs=4)
    m.fit(A, T.y); g = m.booster_.feature_importance('gain')
    return np.clip(m.predict(B), 0, 100), dict(zip(X, (g / g.sum()).round(3)))


def hit(y, p, r=None):
    k = max(1, round(len(y) * .1)); tie = r.random(len(p)) if r is not None else np.zeros(len(p))
    return len(set(np.argsort(-y, kind='stable')[:k]) & set(np.lexsort((tie, -p))[:k])) / k


NOBUSI = [c for c in CAT if c != 'busi']
res = {'operators': {f'{b}|{"급속" if f else "완속"}': {'chargers': ncha[(b, f)], 'fault': round(v[0], 4), 'unknown': round(v[1], 4)}
                     for (b, f), v in sorted(rate.items(), key=lambda x: -ncha[x[0]])[:40]}}
for fast, name in ((True, '급속'), (False, '완속')):
    tr_all = df[(df.fast == fast) & ~df.test].reset_index(drop=True); te_all = df[(df.fast == fast) & df.test].reset_index(drop=True)
    y, g = tr_all.y.to_numpy(), tr_all.zscode.to_numpy()
    V = {'최종(기존)': (BASE, CAT), '+ 고장률': (BASE + FC, CAT), '사업자 빼고': (BASE, NOBUSI), '사업자 빼고 + 고장률': (BASE + FC, NOBUSI), '사업자 빼고 + 위약 난수': (BASE + PL, NOBUSI)}
    cv = {k: np.zeros(len(tr_all)) for k in V}; imp = collections.Counter()
    for tr, te in GroupKFold(5, shuffle=True, random_state=SEED).split(tr_all, y, g):
        T, E = tr_all.iloc[tr], tr_all.iloc[te]
        for k, (n, c) in V.items():
            cv[k][te], fi = fit(T, E, n, c)
            if k == '+ 고장률': imp.update(fi)
    groups = pd.Series(np.arange(len(tr_all))).groupby(g).apply(lambda s: s.to_numpy()).to_numpy()
    r = np.random.default_rng(SEED); D = collections.defaultdict(list)
    for _ in range(BOOT):
        i = np.concatenate(r.choice(groups, len(groups))); yy = y[i]
        e = {k: np.abs(p[i] - yy).mean() for k, p in cv.items()}
        D['고장률 이득 MAE'].append(e['최종(기존)'] - e['+ 고장률'])
        D['사업자 빼고: 고장률 이득 MAE'].append(e['사업자 빼고'] - e['사업자 빼고 + 고장률'])
        D['사업자 빼고: 위약 이득 MAE'].append(e['사업자 빼고'] - e['사업자 빼고 + 위약 난수'])
        D['고장률 − 위약 MAE'].append(e['사업자 빼고 + 위약 난수'] - e['사업자 빼고 + 고장률'])
    q = lambda v: [round(float(x), 3) for x in np.quantile(v, [.025, .975])]
    sc = lambda yy, p: {'MAE': round(mean_absolute_error(yy, p), 3), 'R2': round(r2_score(yy, p), 3), 'top10': round(hit(yy, p, np.random.default_rng(SEED)), 3)}
    yt = te_all.y.to_numpy()
    tst = {k: sc(yt, fit(tr_all, te_all, n, c)[0]) for k, (n, c) in V.items()}
    tot = sum(imp.values())
    res[name] = {'cv': {k: sc(y, p) for k, p in cv.items()}, 'cv_diff_95': {k: q(v) for k, v in D.items()},
                 'test_개선판': tst, 'importance': {c: round(imp[c] / tot, 3) for c in FC + ['busi']},
                 'rank': {c: sorted(imp, key=lambda x: -imp[x]).index(c) + 1 for c in FC + ['busi']},
                 'corr_with_y': {c: round(float(tr_all[[c, 'y']].corr(method='spearman').iloc[0, 1]), 3) for c in FC}}
    print(name, json.dumps(res[name], ensure_ascii=False), flush=True)
json.dump(res, open(OUT + '/demand_fault.json', 'w'), ensure_ascii=False, indent=1)
