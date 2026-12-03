#!/usr/bin/env python3
"""[입지 모델판 2026-12-03] 대표 모델을 사업자 제외 입지 모델로 바꿔 시간 검증을 다시 한다 + SK일렉링크(ST, 11월 기록 방식 변화 의심) 제외 민감도.
원본: demand_temporal.py (사업자 포함 모델). 결과: out/demand_temporal_location.json

시간 홀드아웃 — 11/1까지 데이터로 배운 모델이 11월에 새로 생긴 충전소(완속)를 맞히나 (2026-11-29).

  .venv/bin/python -I scripts/demand_temporal.py

■ 학습: 최종 모델 그대로 — demand_table.jsonl 의 학습 지역 184곳 완속 칸(2026-08-24 ~ 11-01), 음식점 포함 · λ=100 · 400그루.
■ 새 칸: 11/2 ~ 11/14 에 처음 관측된 충전기 중
    2026년 설치 · 제외 사업자(33곳) 아님 · 시험용 이름/좌표 밖/출력 0 아님 · 학습 표에 없는 충전소(기존 충전소 증설 제외) · 완속(50kW 미만).
  14일 이상 운영되도록 11/14 까지 처음 관측된 것만. 기간 끝 = 11/29 00:00 (11/28 까지 기록).
■ 정답: demand_table.py 와 같은 식 — 처음 관측된 날부터 11/28 까지의 충전 시간 합 ÷ (운영 일수 × 86,400) × 100.
  충전 한 건 = 같은 (충전기, 시작 시각) 중 가장 긴 값, 30초 ~ 24시간, 기간 밖은 잘라냄.
■ 입력: demand_table.py 와 같은 정의. 주변 충전기 · 공영주차장은 같은 원천, 음식점 · 카페 · 편의점은 시연 화면 캐시(같은 상가정보 2026-09, 도보 150m).
■ 비교: 충전사업자 × 시도 평균(학습 칸으로 계산) · 시설 유형 평균 · 전국 평균.
■ 점수: MAE · R² · 상위 10% 적중 · Spearman. 95% 구간은 새 칸의 시군구 재표본 500번.
⚠️ 새 칸은 운영 15 ~ 27일이라 정답 자체가 짧은 기간 값이다. 개장 초기라 이용률이 낮게 나올 수 있다(한계로 적는다).
결과: out/demand_temporal.json
"""
import collections, datetime as dt, glob, gzip, json, os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neighbors import BallTree
warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = HERE + '/out'
ROOT = os.path.expanduser('~/projects/chargesuccess/data')
DEMO = os.path.join(HERE, '..', 'demo', 'cache')
EARTH_M = 6371000
END = dt.date(2026, 11, 29); FIRST_MAX = '2026-11-14'
SEED, BOOT = 7, 500

# ── 1. 새 충전기 찾기
first_old = set(json.load(open(OUT + '/charger_scan.json'))['first']); import gc; gc.collect()
drop = set(json.load(open(OUT + '/demand_baseline.json'))['busi_dropped'])
iss = json.load(open(ROOT + '/station_issues.json'))['stations']
bad = {'이름이 시험용', '좌표가 한국 밖', '출력 0'}
geo = {'좌표가 주소와 어긋남', '좌표 정밀도 3자리 이하', '한 충전소에 좌표가 여럿'}
rules = lambda s: {i['rule'] for i in iss.get(s, {}).get('issues', [])}
df = pd.read_json(OUT + '/demand_table.jsonl', lines=True, dtype={'zscode': str, 'zcode': str, 'conn': str})
known_sid = set(df.sid)
split = {}
for l in open(OUT + '/demand_cells.jsonl'):
    r = json.loads(l); split[r['zscode']] = r['test']

files = [p for p in sorted(glob.glob(ROOT + '/events/2026-11-*.jsonl.gz')) if '2026-11-02' <= os.path.basename(p)[:10] < str(END)]
first_new, pend = {}, {}
for p in files:
    d = os.path.basename(p)[:10]
    with gzip.open(p, 'rt') as f:
        for line in f:
            r = json.loads(line); i = r['id']
            if i in first_old: continue
            first_new.setdefault(i, d)
            x = r.get('sess')
            if x and x['sec'] > pend.get((i, x['s']), -1):
                pend[(i, x['s'])] = x['sec']
del first_old; gc.collect()


def num(x):
    try: return float(x)
    except (TypeError, ValueError): return None


# 충전소 정보 원본은 크다 — 필요한 것만 남기고 바로 버린다 (메모리 2GB 아래로)
st = json.load(open(ROOT + '/stations.json'))
info = {i: st[i] for i in first_new if i in st}
pts = collections.defaultdict(lambda: [None, None, 0, 0])
for c, v in st.items():
    if v.get('delYn') == 'Y': continue
    la, lo = num(v.get('lat')), num(v.get('lng'))
    if la is None or lo is None or not (33 <= la <= 39 and 124 <= lo <= 132): continue
    p = pts[c.split(':')[0]]; p[0], p[1] = la, lo
    p[2 if float(v.get('output') or 0) >= 50 else 3] += 1
del st; gc.collect()
log = collections.Counter(); cells = collections.defaultdict(list)
for i, d in first_new.items():
    v = info.get(i)
    if not v or v.get('delYn') == 'Y': log['정보 없음 · 삭제'] += 1; continue
    if str(v.get('year')) != '2026': log['2026 설치 아님'] += 1; continue
    if v.get('busiId') in drop: log['제외 사업자'] += 1; continue
    sid = i.split(':')[0]
    if rules(sid) & bad: log['명백한 오류'] += 1; continue
    if sid in known_sid: log['기존 충전소 증설'] += 1; continue
    fast = float(v.get('output') or 0) >= 50
    cells[(sid, fast)].append(i)
cells = {k: v for k, v in cells.items() if min(first_new[c] for c in v) <= FIRST_MAX}
print('새 칸', len(cells), '급속', sum(k[1] for k in cells), '완속', sum(not k[1] for k in cells), dict(log), flush=True)

# ── 2. 정답
secs = collections.Counter()
t_end = dt.datetime.combine(END, dt.time())
want = {c for cs in cells.values() for c in cs}
for (i, s), sec in pend.items():
    if i not in want or not (30 <= sec <= 86400): continue
    t0 = dt.datetime.strptime(s, '%Y%m%d%H%M%S')
    t_lo = dt.datetime.combine(dt.date.fromisoformat(first_new[i]), dt.time())
    t1 = min(t0 + dt.timedelta(seconds=sec), t_end)
    secs[i] += max(0.0, (t1 - max(t0, t_lo)).total_seconds())

# ── 3. 입력 (demand_table.py 와 같은 정의)
alive = info
sids = list(pts); xy = np.radians([[pts[s][0], pts[s][1]] for s in sids])
nf = np.array([pts[s][2] for s in sids]); ns = np.array([pts[s][3] for s in sids])
tree = BallTree(xy, metric='haversine'); idx = {s: i for i, s in enumerate(sids)}
pk = [p for p in json.load(open(ROOT + '/parking/prkplce.json')) if num(p.get('latitude')) and num(p.get('longitude'))]
pk_tree = BallTree(np.radians([[float(p['latitude']), float(p['longitude'])] for p in pk]), metric='haversine')
pk_sp = np.array([num(p.get('prkcmprt')) or 0 for p in pk])
po = dict(np.load(DEMO + '/pois.npz'))
po_tree = BallTree(np.radians(np.c_[po['lat'], po['lon']]), metric='haversine')
bld = json.load(open(ROOT + '/bldreg.json'))

rows = []
for (sid, fast), cs in cells.items():
    v0 = alive[cs[0]]; z = v0.get('zscode') or '?'
    days = sum((END - dt.date.fromisoformat(first_new[c])).days for c in cs)
    y = 100 * sum(secs[c] for c in cs) / (days * 86400)
    if y > 100: log['가동률 100% 초과'] += 1; continue
    outs = [num(alive[c].get('output')) or 0 for c in cs]
    b = bld.get(sid, {}); bp = max(b.get('tot') or 0, (b.get('indr') or 0) + (b.get('oudr') or 0)) if b.get('status') == 'ok' else None
    r = {'sid': sid, 'fast': fast, 'zscode': z, 'region_test': split.get(z), 'y': y, 'days': days / len(cs), 'n': len(cs),
         'out_mean': sum(outs) / len(cs), 'out_max': max(outs), 'kind': v0.get('kind') or '?', 'kindDetail': v0.get('kindDetail') or '?',
         'zcode': v0.get('zcode') or '?', 'busi': v0['busiId'], 'parkFree': v0.get('parkingFree') or '?', 'limit': v0.get('limitYn') or '?',
         'floor': v0.get('floorType') or '?', 'traffic': v0.get('trafficYn') or '?', 'method': v0.get('method') or '?',
         'conn': collections.Counter(str(alive[c].get('chgerType')) for c in cs).most_common(1)[0][0],
         'h24': int('24시간' in str(v0.get('useTime'))), 'bldPark': bp}
    for k in ('f500', 's500', 'f2k', 's2k', 'pk500', 'pkSp500', 'meal_n', 'meal_bld', 'cafe', 'cvs'): r[k] = None
    if sid in idx and not (rules(sid) & geo):
        q = xy[idx[sid]].reshape(1, -1)
        for rad, tag in ((500, '500'), (2000, '2k')):
            ii = tree.query_radius(q, rad / EARTH_M)[0]; ii = ii[ii != idx[sid]]
            r['f' + tag], r['s' + tag] = int(nf[ii].sum()), int(ns[ii].sum())
        jj = pk_tree.query_radius(q, 500 / EARTH_M)[0]; r['pk500'], r['pkSp500'] = int(len(jj)), float(pk_sp[jj].sum())
        kk = po_tree.query_radius(q, 150 / EARTH_M)[0]; kinds = po['kind'][kk]
        meal = kk[(kinds != '카페') & (kinds != '편의점')]
        r['meal_n'], r['meal_bld'] = int(len(meal)), int(len(set(po['bld'][meal])))
        r['cafe'], r['cvs'] = int((kinds == '카페').sum()), int((kinds == '편의점').sum())
    rows.append(r)
N = pd.DataFrame(rows)

# ── 4. 학습 (최종 모델 그대로) · 예측
ms = json.load(open(ROOT + '/meal.json'))['st']
M = np.array([(v[0], v[1], v[2].get('카페', 0), v[2].get('편의점', 0)) if (v := ms.get(s)) else (0, 0, 0, 0) for s in df.sid], float)
for i, c in enumerate(['meal_n', 'meal_bld', 'cafe', 'cvs']): df[c] = M[:, i]
NUM = ['n', 'out_mean', 'out_max', 'h24', 'bldPark', 'f500', 's500', 'f2k', 's2k', 'pk500', 'pkSp500', 'meal_n', 'meal_bld', 'cafe', 'cvs']
CAT = ['kind', 'kindDetail', 'zcode', 'busi', 'parkFree', 'limit', 'floor', 'traffic', 'method', 'conn']
for D in (df, N):
    for c in NUM: D[c] = pd.to_numeric(D[c], errors='coerce').astype(float)
    for c in CAT: D[c] = D[c].astype(str)
df.loc[df.f500.isna(), ['meal_n', 'meal_bld', 'cafe', 'cvs']] = np.nan


def hit(y, p, r=None):
    k = max(1, round(len(y) * .1)); tie = r.random(len(p)) if r is not None else np.zeros(len(p))
    return len(set(np.argsort(-y, kind='stable')[:k]) & set(np.lexsort((tie, -p))[:k])) / k


res = {'log': dict(log), 'end': str(END), 'first_max': FIRST_MAX}
for fast, name in ((False, '완속'), (True, '급속')):
    T = df[(df.fast == fast) & ~df.test].reset_index(drop=True); E = N[N.fast == fast].reset_index(drop=True)
    if len(E) < 50:
        res[name] = {'cells': len(E), 'note': '50칸 미만이라 채점하지 않음'}; continue
    A, B = T[NUM + CAT].copy(), E[NUM + CAT].copy()
    for c in CAT:
        lv = sorted(A[c].unique()); A[c] = pd.Categorical(A[c], lv); B[c] = pd.Categorical(B[c].where(B[c].isin(lv)), lv)
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=.03, num_leaves=31, min_child_samples=20, subsample=.8, subsample_freq=1,
                          colsample_bytree=.7, cat_smooth=30, reg_lambda=100, random_state=SEED, verbose=-1, n_jobs=4).fit(A, T.y)
    CL = [c for c in CAT if c != 'busi']; A2, B2 = T[NUM + CL].copy(), E[NUM + CL].copy()
    for c in CL:
        lv = sorted(A2[c].unique()); A2[c] = pd.Categorical(A2[c], lv); B2[c] = pd.Categorical(B2[c].where(B2[c].isin(lv)), lv)
    m2 = lgb.LGBMRegressor(n_estimators=400, learning_rate=.03, num_leaves=31, min_child_samples=20, subsample=.8, subsample_freq=1,
                           colsample_bytree=.7, cat_smooth=30, reg_lambda=100, random_state=SEED, verbose=-1, n_jobs=4).fit(A2, T.y)
    mu = T.y.mean(); kb = lambda x: x.busi + '|' + x.zcode
    bs = kb(E).map(T.groupby(kb(T)).y.mean()); bu = E.busi.map(T.groupby('busi').y.mean())
    P = {'전국 평균': np.full(len(E), mu), '시설 유형 평균': E.kind.map(T.groupby('kind').y.mean()).fillna(mu).to_numpy(),
         '충전사업자 × 시도 평균': bs.fillna(bu).fillna(mu).to_numpy(), '사업자 포함 모델': np.clip(m.predict(B), 0, 100), '입지 모델': np.clip(m2.predict(B2), 0, 100)}
    y = E.y.to_numpy()
    sc = lambda yy, p: {'MAE': round(mean_absolute_error(yy, p), 3), 'R2': round(r2_score(yy, p), 3),
                        'top10': round(hit(yy, p, np.random.default_rng(SEED)), 3), 'spearman': round(float(spearmanr(yy, p)[0]), 3)}
    groups = pd.Series(np.arange(len(E))).groupby(E.zscode.to_numpy()).apply(lambda s: s.to_numpy()).to_numpy()
    rg = np.random.default_rng(SEED); Dm, Dt = [], []
    for _ in range(BOOT):
        i = np.concatenate(rg.choice(groups, len(groups))); yy = y[i]
        Dm.append(np.abs(P['시설 유형 평균'][i] - yy).mean() - np.abs(P['입지 모델'][i] - yy).mean())
        Dt.append(hit(yy, P['입지 모델'][i], rg) - hit(yy, P['시설 유형 평균'][i], rg))
    q = lambda v: [round(float(x), 3) for x in np.quantile(v, [.025, .975])]
    sub = {}
    for lab, msk in (('학습 지역의 새 칸', E.region_test == False), ('평가 지역의 새 칸', E.region_test == True)):
        if msk.sum() >= 30:
            sub[lab] = {'cells': int(msk.sum()), **sc(y[msk.to_numpy()], P['입지 모델'][msk.to_numpy()]),
                        'base_top10': round(hit(y[msk.to_numpy()], P['충전사업자 × 시도 평균'][msk.to_numpy()], np.random.default_rng(SEED)), 3)}
    res[name] = {'cells': len(E), 'sigungu': int(E.zscode.nunique()), 'days_median': float(np.median(E.days)),
                 'y_median_new': round(float(np.median(y)), 2), 'y_median_train': round(float(T.y.median()), 2),
                 'busi_unseen': int((~E.busi.isin(set(T.busi))).sum()),
                 'bldPark_missing': round(float(E.bldPark.isna().mean()), 3), 'bldPark_missing_train': round(float(T.bldPark.isna().mean()), 3),
                 'top_busi_share': E.busi.value_counts(normalize=True).head(3).round(3).to_dict(),
                 'scores': {k: sc(y, p) for k, p in P.items()},
                 'loc_vs_kind_95': {'MAE 줄어듦(시설 유형 평균 − 입지)': q(Dm), 'top10 늘어남': q(Dt)}, 'by_region': sub,
                 'ST 제외': (lambda k: {'cells': int(k.sum()), **{kk: sc(y[k], p[k]) for kk, p in P.items()}})((E.busi != 'ST').to_numpy())}
    print(name, json.dumps(res[name], ensure_ascii=False), flush=True)
json.dump(res, open(OUT + '/demand_temporal_location.json', 'w'), ensure_ascii=False, indent=1)
