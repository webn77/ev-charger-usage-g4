#!/usr/bin/env python3
"""지역 전기차 보급(보조금 출고) 입력을 넣으면 나아지나 — 「개선판」 (2026-11-29).

  .venv/bin/python -I scripts/demand_ev_subsidy.py

⚠️ 시험 지역은 최종 모델(demand_test.py)로 이미 한 번 열었다. 이 파일의 시험 점수는
   「시험을 본 뒤 입력을 하나 더한 개선판」이다 — 튜닝은 하지 않고 미리 정한 입력 4개만 더한다.

■ 출처: 무공해차 통합누리집 「지자체별 보조금 현황」 Excel (전기승용, 2024 · 2025 · 2026, 2026-11-29 받음)
  data/ev_subsidy/무공해차_보조금현황_YYYY_2026-11-29.xlsx · 시트 「요약」 「모델별_지방비」
  지역 단위: 도는 시·군, 특별·광역시와 세종 · 제주는 시도 전체 한 줄.
■ 입력 (지역 단위 값을 그 지역 충전소에 붙인다)
  ev_out3   2024~2026 보조금 출고 대수 합(전기승용) — 최근 보급 규모
  ev_cum    2020~2026 출고 누적(2020~2023은 화면에서 읽은 값) — 그 지역에 굴러다니는 보조금 전기차 대리값
  ev_cum_per_ch ev_cum ÷ 그 지역 공용 충전기 수(stations.json, 설치 전에도 아는 값) — 충전기 1대당 전기차
  sub_local 2026 지방비 평균(만원, 지원 모델 평균) — 지자체 보조금 크기
  apply_rt  2026 접수대수 ÷ 공고대수 — 보조금 경쟁(수요 압력)
■ 짝 맞추기: 시군구 이름(주소 둘째 단어)과 「지역구분」 이름. 광역시 등은 시도 이름으로.
결과: out/demand_ev_subsidy.json (v2 · 누적 포함)
"""
import collections, glob, json, os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = HERE + '/out'
SUB = os.path.join(os.path.dirname(HERE), 'data', 'ev_subsidy')
CS = os.path.expanduser('~/projects/chargesuccess/data')
SEED, BOOT = 7, 500
BASE_NUM = ['n', 'out_mean', 'out_max', 'h24', 'bldPark', 'f500', 's500', 'f2k', 's2k', 'pk500', 'pkSp500',
            'meal_n', 'meal_bld', 'cafe', 'cvs']
EVC = ['ev_out3', 'ev_cum', 'ev_cum_per_ch', 'sub_local', 'apply_rt']
CAT = ['kind', 'kindDetail', 'zcode', 'busi', 'parkFree', 'limit', 'floor', 'traffic', 'method', 'conn']
METRO = {'서울': '서울', '부산': '부산', '대구': '대구', '인천': '인천', '광주': '광주', '대전': '대전', '울산': '울산',
         '세종': '세종', '제주': '제주'}

# 1) 보조금 표 → 지역 이름별 값
rows = {}
for f in sorted(glob.glob(SUB + '/무공해차_보조금현황_*.xlsx')):
    y = int(os.path.basename(f).split('_')[2])
    s = pd.read_excel(f, sheet_name='요약')
    s = s[s['시도'] != '공단']
    for _, r in s.iterrows():
        key = r['시도'] if r['시도'] in METRO else (r['시도'], r['지역구분'])
        d = rows.setdefault(key, {})
        d[f'out{y}'] = r['출고대수(전체)']
        if y == 2026:
            d['apply_rt'] = r['접수대수(전체)'] / r['공고대수(전체)'] if r['공고대수(전체)'] else np.nan
    if y == 2026:
        m = pd.read_excel(f, sheet_name='모델별_지방비')
        m = m[m['지원여부'] == '지원']
        for (sd, rg), v in m.groupby(['시도', '지역구분'])['지방비(만원)'].mean().items():
            key = sd if sd in METRO else (sd, rg)
            rows.setdefault(key, {})['sub_local'] = float(v)
# 2020~2023: 누리집 Excel 연속 받기가 막혀 화면을 페이지별로 읽어 저장한 값 (2026-11-29). -1 = 그해 목록에 없음 → 0
sc = json.load(open(SUB + '/ev_out_2020_2023_scraped.json'))
for y, d in sc['years'].items():
    for k, v in d.items():
        sd, rg = k.split(' ', 1)
        if sd == '공단': continue
        key = sd if sd in METRO else (sd, rg)
        if k == '경북 군위군': key = '대구'          # 2023-07 대구 편입 — 지금 주소는 대구
        rows.setdefault(key, {})
        rows[key][f'out{y}'] = rows[key].get(f'out{y}', 0) + max(v, 0)
years = sorted({k for d in rows.values() for k in d if k.startswith('out')})
RECENT = ['out2024', 'out2025', 'out2026']

# 2) 충전소 → 지역 이름
SIDO = {'서울특별시': '서울', '부산광역시': '부산', '대구광역시': '대구', '인천광역시': '인천', '광주광역시': '광주',
        '대전광역시': '대전', '울산광역시': '울산', '세종특별자치시': '세종', '경기도': '경기', '강원특별자치도': '강원',
        '강원도': '강원', '충청북도': '충북', '충청남도': '충남', '전북특별자치도': '전북', '전라북도': '전북',
        '전라남도': '전남', '경상북도': '경북', '경상남도': '경남', '제주특별자치도': '제주'}
st = json.load(open(CS + '/stations.json'))
z2name, region_ch = collections.defaultdict(collections.Counter), collections.Counter()
for v in st.values():
    if v.get('delYn') == 'Y' or v.get('limitYn') == 'Y': continue
    a = (v.get('addr') or '').split()
    if len(a) < 2: continue
    sd = SIDO.get(a[0])
    if a[0] in ('전남광주통합특별시', '전남', '광주'):   # 2026 통합 — 광주 5개 구는 광주 한 줄, 나머지는 전남 시·군
        sd = '광주' if a[1] in ('동구', '서구', '남구', '북구', '광산구') else '전남'
    if sd is None: continue
    key = sd if sd in METRO else (sd, a[1])
    z2name[v['zscode']][key] += 1; region_ch[key] += 1
zkey = {z: c.most_common(1)[0][0] for z, c in z2name.items()}

def feat(z):
    k = zkey.get(z); d = rows.get(k)
    if d is None: return (np.nan,) * 5
    o = sum(d.get(y, 0) for y in RECENT); cum = sum(d.get(y, 0) for y in years)
    ch = region_ch[k] or np.nan
    return (o, cum, cum / ch, d.get('sub_local', np.nan), d.get('apply_rt', np.nan))

df = pd.read_json(OUT + '/demand_table.jsonl', lines=True, dtype={'zscode': str, 'zcode': str, 'conn': str})
ms = json.load(open(CS + '/meal.json'))['st']
M = np.array([(v[0], v[1], v[2].get('카페', 0), v[2].get('편의점', 0)) if (v := ms.get(s)) else (0, 0, 0, 0) for s in df.sid], float)
for i, c in enumerate(['meal_n', 'meal_bld', 'cafe', 'cvs']): df[c] = M[:, i]
F = np.array([feat(z) for z in df.zscode], float)
for i, c in enumerate(EVC): df[c] = F[:, i]
for c in BASE_NUM + EVC: df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
df.loc[df.f500.isna(), ['meal_n', 'meal_bld', 'cafe', 'cvs']] = np.nan
for c in CAT: df[c] = df[c].astype(str)
cover = {'years': years, 'regions_in_subsidy': len(rows), 'cells': len(df),
         'cells_matched': int(df.ev_out3.notna().sum()), 'zscode_unmatched': sorted({z for z in df.zscode if np.isnan(feat(z)[0])})[:30]}
print(cover, flush=True)


def fit(T, E, nums):
    X = nums + CAT; A, B = T[X].copy(), E[X].copy()
    for c in CAT:
        lv = sorted(A[c].unique()); A[c] = pd.Categorical(A[c], lv); B[c] = pd.Categorical(B[c].where(B[c].isin(lv)), lv)
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=.03, num_leaves=31, min_child_samples=20, subsample=.8,
                          subsample_freq=1, colsample_bytree=.7, cat_smooth=30, reg_lambda=100,
                          random_state=SEED, verbose=-1, n_jobs=4)
    m.fit(A, T.y); g = m.booster_.feature_importance('gain')
    return np.clip(m.predict(B), 0, 100), dict(zip(X, (g / g.sum()).round(3)))


def hit(y, p, r=None):
    k = max(1, round(len(y) * .1)); tie = r.random(len(p)) if r is not None else np.zeros(len(p))
    return len(set(np.argsort(-y, kind='stable')[:k]) & set(np.lexsort((tie, -p))[:k])) / k


res = {'coverage': cover}
for fast, name in ((True, '급속'), (False, '완속')):
    tr_all = df[(df.fast == fast) & ~df.test].reset_index(drop=True)
    te_all = df[(df.fast == fast) & df.test].reset_index(drop=True)
    y, g = tr_all.y.to_numpy(), tr_all.zscode.to_numpy()
    cv = {'최종(기존)': np.zeros(len(tr_all)), '+ 전기차 보급': np.zeros(len(tr_all))}
    imp = collections.Counter()
    for tr, te in GroupKFold(5, shuffle=True, random_state=SEED).split(tr_all, y, g):
        T, E = tr_all.iloc[tr], tr_all.iloc[te]
        cv['최종(기존)'][te], _ = fit(T, E, BASE_NUM)
        cv['+ 전기차 보급'][te], fi = fit(T, E, BASE_NUM + EVC); imp.update(fi)
    groups = pd.Series(np.arange(len(tr_all))).groupby(g).apply(lambda s: s.to_numpy()).to_numpy()
    r = np.random.default_rng(SEED); dm, dh = [], []
    for _ in range(BOOT):
        i = np.concatenate(r.choice(groups, len(groups))); yy = y[i]
        dm.append(np.abs(cv['최종(기존)'][i] - yy).mean() - np.abs(cv['+ 전기차 보급'][i] - yy).mean())
        dh.append(hit(yy, cv['+ 전기차 보급'][i], r) - hit(yy, cv['최종(기존)'][i], r))
    q = lambda v: [round(float(x), 3) for x in np.quantile(v, [.025, .975])]
    yt = te_all.y.to_numpy()
    pt0, _ = fit(tr_all, te_all, BASE_NUM); pt1, _ = fit(tr_all, te_all, BASE_NUM + EVC)
    sc = lambda yy, p: {'MAE': round(mean_absolute_error(yy, p), 3), 'R2': round(r2_score(yy, p), 3), 'top10': round(hit(yy, p, np.random.default_rng(SEED)), 3)}
    tot = sum(imp.values())
    res[name] = {'cv': {k: sc(y, p) for k, p in cv.items()}, 'cv_gain_95': {'MAE 줄어듦': q(dm), 'top10 늘어남': q(dh)},
                 'test_개선판': {'최종(기존)': sc(yt, pt0), '+ 전기차 보급': sc(yt, pt1)},
                 'ev_importance': {c: round(imp[c] / tot, 3) for c in EVC},
                 'ev_rank': {c: sorted(imp, key=lambda x: -imp[x]).index(c) + 1 for c in EVC}}
    print(name, json.dumps(res[name], ensure_ascii=False), flush=True)
json.dump(res, open(OUT + '/demand_ev_subsidy.json', 'w'), ensure_ascii=False, indent=1)
