#!/usr/bin/env python3
"""충전기 설치 후보 자리 이용 예측 — 시연용 화면 서버 (2026-11-29).

  cd demo && ../.venv/bin/python -I app.py          → http://127.0.0.1:8790

■ 모델: 입지 모델(2026-12-03 교체) — 최종 설정(+ 음식점 · L2 λ=100 · 400그루 · seed 7)에서 충전사업자만 뺀 것.
  사업자는 입지 요인이 아니라 브랜드 효과라 예측에 쓰지 않는다. 사업자 선택은 판매 단가(회원가)에만 쓴다.
  학습 지역 칸으로만 학습한다(시험 점수를 낸 모델과 같다). 급속 · 완속 따로.
■ 후보 자리 입력은 학습 표(demand_table)와 같은 기준으로 계산한다.
  주변 충전기 500m · 2km · 공영주차장 500m · 걸어서 150m(직선) 안 밥집 · 카페 · 편의점.
  건물 주차 대수는 실시간으로 못 구해 비워 둔다(모델은 빈칸을 처리한다).
■ 주소 찾기: 카카오 로컬 키워드 검색(REST 키는 충전성공 .env 에서 읽고 출력하지 않는다). 응답은 저장하지 않는다.
표준 라이브러리 서버(http.server) — 시연용이라 한 번에 한 사람 기준.
"""
import json, math, os, sys, threading, urllib.parse, urllib.request
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.neighbors import BallTree

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), 'scripts', 'out')
CS = os.path.expanduser('~/projects/chargesuccess')
C = HERE + '/cache'
EARTH = 6371000.0
SEED = 7
NUM = ['n', 'out_mean', 'out_max', 'h24', 'bldPark', 'f500', 's500', 'f2k', 's2k', 'pk500', 'pkSp500', 'meal_n', 'meal_bld', 'cafe', 'cvs']
CAT = ['kind', 'kindDetail', 'zcode', 'busi', 'parkFree', 'limit', 'floor', 'traffic', 'method', 'conn']
MCAT = [c for c in CAT if c != 'busi']  # 모델 입력(사업자 제외)
KIND = {'B0': '주차장', 'H0': '아파트', 'E0': '마트 · 상가', 'A0': '관공서 · 공공시설', 'C0': '고속도로 휴게소',
        'D0': '관광지', 'J0': '학교 · 문화시설', 'I0': '동네 상가(근린생활)', 'F0': '차량 정비소', 'G0': '기타'}
FEAT_KO = {'n': '충전기 대수', 'out_mean': '출력', 'out_max': '최대 출력', 'h24': '24시간 운영', 'bldPark': '건물 주차 대수',
           'f500': '500m 안 급속 충전기', 's500': '500m 안 완속 충전기', 'f2k': '2km 안 급속 충전기', 's2k': '2km 안 완속 충전기',
           'pk500': '500m 안 공영주차장', 'pkSp500': '500m 안 공영주차 면수', 'meal_n': '도보 3분 내 음식점', 'meal_bld': '음식점 입점 건물',
           'cafe': '도보 3분 내 카페', 'cvs': '도보 3분 내 편의점', 'kind': '시설 유형', 'kindDetail': '시설 세부 유형', 'zcode': '지역(시도)',
           'busi': '충전사업자', 'parkFree': '주차 무료 여부', 'limit': '이용 제한', 'floor': '지상 / 지하', 'traffic': '편의제공 표시',
           'method': '설치 방식', 'conn': '커넥터'}


def env_key(name):
    for line in open(CS + '/.env'):
        if line.startswith(name + '='):
            return line.split('=', 1)[1].strip().strip('"\'')
    return None


KAKAO = env_key('KAKAO_MOBILITY_KEY')

# 사업자별 회원 단가(원/kWh) — 충전성공이 무공해차 누리집에서 매주 받는 요금표. 출력 구간별 중앙값 · 사분위
_TF = json.load(open(CS + '/data/tariff/cpo_price.json'))
PRICE = {}
for _b in ('완속', '중속', '급속', '급속2'):
    _v = sorted(x[_b] for x in _TF['tariff'].values() if isinstance(x.get(_b), (int, float)))
    PRICE[_b] = (_v[len(_v) // 4], _v[len(_v) // 2], _v[3 * len(_v) // 4])
PRICE_SRC = f"무공해차 통합누리집 사업자별 회원가 · {_TF['fetched']}"


def band(kw):
    return '완속' if kw < 30 else '중속' if kw < 50 else '급속' if kw < 100 else '급속2'

# ── 캐시 ────────────────────────────────────────────────
ch = dict(np.load(C + '/chargers.npz')); pk = dict(np.load(C + '/parking.npz')); po = dict(np.load(C + '/pois.npz'))  # 한 번만 풀어 둔다(NpzFile 은 꺼낼 때마다 다시 푼다)
meta = json.load(open(C + '/meta.json'))
ZNAME = {}
for _n, _z in meta['sido'].items(): ZNAME.setdefault(_z, _n)
rad = lambda la, lo: np.radians(np.c_[la, lo])
CH_T, PK_T, PO_T = BallTree(rad(ch['lat'], ch['lon']), metric='haversine'), BallTree(rad(pk['lat'], pk['lon']), metric='haversine'), BallTree(rad(po['lat'], po['lon']), metric='haversine')
CH_ZC = None  # 아래에서 채움

# ── 학습 표 + 모델 ──────────────────────────────────────
df = pd.read_json(OUT + '/demand_table.jsonl', lines=True, dtype={'zscode': str, 'zcode': str, 'conn': str})
ms = json.load(open(CS + '/data/meal.json'))['st']
M = np.array([(v[0], v[1], v[2].get('카페', 0), v[2].get('편의점', 0)) if (v := ms.get(s)) else (0, 0, 0, 0) for s in df.sid], float)
for i, c in enumerate(['meal_n', 'meal_bld', 'cafe', 'cvs']): df[c] = M[:, i]
for c in NUM: df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
df.loc[df.f500.isna(), ['meal_n', 'meal_bld', 'cafe', 'cvs']] = np.nan
for c in CAT: df[c] = df[c].astype(str)
sid_zc = dict(zip(df.sid, df.zcode)); sid_y = {}
for r in df[['sid', 'fast', 'y']].itertuples(index=False): sid_y[(r.sid, bool(r.fast))] = float(r.y)

busi_nm = {}
st = json.load(open(CS + '/data/stations.json'))
for v in st.values():
    b = v.get('busiId')
    if b and b not in busi_nm: busi_nm[b] = v.get('busiNm') or b
del st

MODELS = {}
for fast in (True, False):
    T = df[(df.fast == fast) & ~df.test].reset_index(drop=True)
    A = T[NUM + MCAT].copy(); levels = {}
    for c in MCAT:
        levels[c] = sorted(A[c].unique()); A[c] = pd.Categorical(A[c], levels[c])
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=.03, num_leaves=31, min_child_samples=20, subsample=.8, subsample_freq=1,
                          colsample_bytree=.7, cat_smooth=30, reg_lambda=100, random_state=SEED, verbose=-1, n_jobs=4).fit(A, T.y)
    ops = T.busi.value_counts()
    ops = ops[ops >= 100].head(12)
    MODELS[fast] = {'m': m, 'levels': levels, 'y': np.sort(T.y.to_numpy()), 'ops': ops,
                    'mode': {c: T[c].mode()[0] for c in ['method', 'traffic']}}
print('모델 준비 완료', {('급속' if f else '완속'): len(v['ops']) for f, v in MODELS.items()}, flush=True)


def within(tree, la, lo, meters):
    return tree.query_radius(np.radians([[la, lo]]), meters / EARTH)[0]


def features(la, lo, fast):
    i5, i2 = within(CH_T, la, lo, 500), within(CH_T, la, lo, 2000)
    pub5 = i5[~ch['limit'][i5]] if len(i5) else i5
    pub2 = i2[~ch['limit'][i2]] if len(i2) else i2
    f = {'f500': int(ch['fast'][i5].sum()), 's500': int((~ch['fast'][i5]).sum()),
         'f2k': int(ch['fast'][i2].sum()), 's2k': int((~ch['fast'][i2]).sum())}
    j = within(PK_T, la, lo, 500)
    f['pk500'], f['pkSp500'] = int(len(j)), float(pk['spaces'][j].sum())
    k = within(PO_T, la, lo, 150)
    kinds = po['kind'][k]
    meal = k[(kinds != '카페') & (kinds != '편의점')]
    f['meal_n'], f['meal_bld'] = int(len(meal)), int(len(set(po['bld'][meal])))
    f['cafe'], f['cvs'] = int((kinds == '카페').sum()), int((kinds == '편의점').sum())
    # 지역(시도): 가장 가까운 기존 충전소의 시도 코드
    d, ii = CH_T.query(np.radians([[la, lo]]), k=20)
    zc = next((sid_zc[s] for s in ch['sid'][ii[0]] if s in sid_zc), '41')
    return f, zc, i5, k


HOUSE = ('단독주택', '다가구', '다세대', '연립', '빌라', '전원주택', '주택 >', '> 주택')


def scope(la, lo, cat='', name=''):
    """모델이 배운 범위 밖이면 block, 믿기 어려우면 warn."""
    if not (33.0 <= la <= 38.7 and 124.5 <= lo <= 131.0):
        return {'block': '대한민국 밖이거나 지도 바깥 지점입니다. 국내 공용 충전기 기록으로만 학습했습니다.'}
    c = (cat or '') + ' ' + (name or '')
    if any(w in c for w in HOUSE) and '아파트' not in c:
        return {'block': '단독주택 · 빌라 같은 개인 주거지는 예측하지 않습니다. 이 모델은 누구나 쓰는 공용 충전기만 배웠고, 집 차고 충전기는 기록에 없습니다.'}
    d, _ = CH_T.query(np.radians([[la, lo]]), k=5)
    km = float(d[0].mean() * EARTH / 1000)
    i2 = within(CH_T, la, lo, 2000)
    if km > 5:
        return {'warn': f'가장 가까운 충전소 5곳이 평균 {km:.0f}km 떨어져 있습니다. 섬 · 산간처럼 학습한 자리와 많이 다른 곳이라 예측을 믿기 어렵습니다.'}
    if len(i2) == 0:
        return {'warn': '2km 안에 충전기가 하나도 없습니다. 학습한 자리와 조건이 달라 예측이 크게 틀릴 수 있습니다.'}
    return {}


def predict(q):
    la, lo, fast = float(q['lat']), float(q['lng']), bool(q['fast'])
    sc = scope(la, lo, q.get('cat', ''), q.get('name', ''))
    if sc.get('block'):
        return {'blocked': sc['block']}
    md = MODELS[fast]
    f, zc, i5, k = features(la, lo, fast)
    kind = q.get('kind') or 'G0'
    row = dict(f, n=float(q.get('n') or 1), out_mean=float(q.get('kw') or (100 if fast else 7)), h24=1 if q.get('h24', True) else 0, bldPark=np.nan,
               kind=kind, kindDetail=meta['kind_detail'].get(kind, '?'), zcode=zc, parkFree=q.get('parkFree') or '?',
               limit='N', floor=q.get('floor') or 'F', traffic=md['mode']['traffic'], method=md['mode']['method'],
               conn=meta['conn']['fast' if fast else 'slow'])
    row['out_max'] = row['out_mean']
    busi = q.get('busi') or ''
    ops = md['ops']
    cand = [(busi, 1.0)]  # 입지 모델 — 사업자와 무관하게 한 번만 예측
    X = pd.DataFrame([row])[NUM + MCAT]
    for c in MCAT: X[c] = pd.Categorical(X[c].astype(str), md['levels'][c])
    p = np.clip(md['m'].predict(X), 0, 100); w = np.array([x[1] for x in cand]); w = w / w.sum()
    sh = md['m'].predict(X, pred_contrib=True)
    contrib = (sh[:, :-1] * w[:, None]).sum(0); base = float((sh[:, -1] * w).sum())
    pred = float((p * w).sum())
    lo_, hi_ = (float(np.percentile(p, 10)), float(np.percentile(p, 90))) if len(p) > 1 else (pred, pred)
    pct = float((md['y'] < pred).mean() * 100)
    names = NUM + MCAT
    items = []
    for nme, v in zip(names, contrib):
        if nme in ('busi',) and len(cand) > 1: continue
        if nme in ('traffic', 'method', 'conn', 'limit', 'kindDetail', 'bldPark', 'out_max'): continue
        items.append((nme, float(v)))
    items.sort(key=lambda x: -abs(x[1]))
    def val(nme):
        v = row.get(nme)
        if nme == 'kind': return KIND.get(v, v)
        if nme == 'parkFree': return {'Y': '무료', 'N': '유료'}.get(v, '모름')
        if nme == 'floor': return {'F': '지상', 'B': '지하'}.get(v, '모름')
        if nme == 'zcode': return ZNAME.get(v, v)
        if nme == 'out_mean': return f'{v:.0f}kW'
        if nme in ('n',): return f'{v:.0f}대'
        if nme == 'pkSp500': return f'{v:.0f}면'
        if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)): return f'{v:.0f}곳' if nme.startswith(('meal', 'cafe', 'cvs', 'pk')) else f'{v:.0f}대'
        return str(v)
    up = [{'name': FEAT_KO[n], 'value': val(n), 'pt': round(v, 2)} for n, v in items if v > 0][:4]
    down = [{'name': FEAT_KO[n], 'value': val(n), 'pt': round(v, 2)} for n, v in items if v < 0][:4]
    # 주변 실제 충전소 (같은 급속/완속, 학습 표에 있는 곳)
    near = []
    d, ii = CH_T.query(np.radians([[la, lo]]), k=60)
    seen = set()
    for dist, i in zip(d[0], ii[0]):
        s = ch['sid'][i]
        if s in seen or (s, fast) not in sid_y or bool(ch['fast'][i]) != fast: continue
        seen.add(s); near.append({'name': str(ch['name'][i]), 'm': int(dist * EARTH), 'y': round(sid_y[(s, fast)], 1),
                                  'kind': KIND.get(str(ch['kind'][i]), str(ch['kind'][i])), 'busi': busi_nm.get(str(ch['busi'][i]), str(ch['busi'][i]))})
        if len(near) >= 5: break
    by_op = sorted([{'busi': busi_nm.get(b, b), 'y': round(float(x), 1)} for (b, _), x in zip(cand, p)], key=lambda r: -r['y']) if len(cand) > 1 else []
    pb = PRICE[band(row['out_mean'])]
    busi_price = None
    if busi and busi in busi_nm:
        busi_price = (_TF['tariff'].get(busi_nm[busi]) or {}).get(band(row['out_mean']))
    return {'price': {'p25': pb[0], 'med': pb[1], 'p75': pb[2], 'busi': busi_price, 'src': PRICE_SRC},
            'pred': round(pred, 2), 'range': [round(lo_, 2), round(hi_, 2)], 'pct_rank': round(100 - pct, 1),
            'minutes_per_day': round(pred / 100 * 1440), 'base': round(base, 2), 'features': {k2: row[k2] for k2 in f},
            'up': up, 'down': down, 'near': near, 'by_op': by_op, 'fast': fast,
            'ops_used': len(cand), 'warn': sc.get('warn')}


CONFIGS = {True: [(50, 1), (50, 2), (100, 1), (100, 2), (100, 4), (200, 1), (200, 2)],
           False: [(7, 2), (7, 5), (7, 10), (11, 5), (11, 10)]}


def recommend(q):
    """같은 자리 · 같은 시설로 급속 · 완속 여러 구성을 예측해 비교한다(가동률 · 대당 · 합계 월 충전 시간)."""
    out = []
    for fast in (True, False):
        for kw, n in CONFIGS[fast]:
            r = predict(dict(q, fast=fast, kw=kw, n=n))
            if r.get('blocked'):
                return {'blocked': r['blocked']}
            b = band(kw); out.append({'fast': fast, 'kw': kw, 'n': n, 'util': r['pred'], 'range': r['range'],
                                      'price': PRICE[b][1], 'pct_rank': r['pct_rank']})
    return {'configs': out}


def layer(la, lo):
    i2 = within(CH_T, la, lo, 2000)
    i2 = i2[np.argsort(((ch['lat'][i2] - la) ** 2 + (ch['lon'][i2] - lo) ** 2))][:400]
    chs = [{'lat': float(ch['lat'][i]), 'lng': float(ch['lon'][i]), 'fast': bool(ch['fast'][i]), 'name': str(ch['name'][i]),
            'kind': KIND.get(str(ch['kind'][i]), str(ch['kind'][i]))} for i in i2]
    j = within(PK_T, la, lo, 500)
    pks = [{'lat': float(pk['lat'][i]), 'lng': float(pk['lon'][i]), 'name': str(pk['name'][i]), 'spaces': int(pk['spaces'][i])} for i in j]
    k = within(PO_T, la, lo, 150)
    pos = [{'lat': float(po['lat'][i]), 'lng': float(po['lon'][i]), 'kind': str(po['kind'][i]), 'name': str(po['name'][i])} for i in k[:200]]
    return {'chargers': chs, 'parking': pks, 'pois': pos}


GUESS = [('휴게소', 'C0'), ('주차장', 'B0'), ('아파트', 'H0'), ('공동주택', 'H0'), ('마트', 'E0'), ('백화점', 'E0'), ('쇼핑', 'E0'),
         ('관공서', 'A0'), ('행정', 'A0'), ('공공기관', 'A0'), ('주민센터', 'A0'), ('관광', 'D0'), ('명소', 'D0'), ('학교', 'J0'),
         ('대학', 'J0'), ('문화', 'J0'), ('도서관', 'J0'), ('정비', 'F0'), ('음식점', 'I0'), ('카페', 'I0'), ('편의점', 'I0')]


def geocode(q):
    if not KAKAO: return {'error': '카카오 키 없음'}
    url = 'https://dapi.kakao.com/v2/local/search/keyword.json?' + urllib.parse.urlencode({'query': q, 'size': 8})
    req = urllib.request.Request(url, headers={'Authorization': 'KakaoAK ' + KAKAO})
    try:
        docs = json.load(urllib.request.urlopen(req, timeout=8)).get('documents', [])
    except Exception as e:  # noqa: BLE001
        return {'error': f'검색 실패: {type(e).__name__}'}
    if not docs:
        url = 'https://dapi.kakao.com/v2/local/search/address.json?' + urllib.parse.urlencode({'query': q})
        try:
            docs = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={'Authorization': 'KakaoAK ' + KAKAO}), timeout=8)).get('documents', [])
        except Exception:  # noqa: BLE001
            docs = []
    out = []
    for d in docs:
        cat = d.get('category_name') or ''
        guess = next((k for w, k in GUESS if w in cat or w in (d.get('place_name') or '')), None)
        la_, lo_ = float(d['y']), float(d['x'])
        s_ = scope(la_, lo_, cat, d.get('place_name') or '')
        out.append({'name': d.get('place_name') or d.get('address_name'), 'addr': d.get('road_address_name') or d.get('address_name'),
                    'cat': cat, 'lat': la_, 'lng': lo_, 'guess': guess, 'block': s_.get('block'), 'warn': s_.get('warn')})
    return {'results': out}


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype='application/json; charset=utf-8'):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def log_message(self, *a):
        pass

    def do_GET(self):
        u = urllib.parse.urlparse(self.path); q = dict(urllib.parse.parse_qsl(u.query))
        try:
            if u.path in ('/', '/index.html'):
                return self._send(200, open(HERE + '/index.html', 'rb').read(), 'text/html; charset=utf-8')
            if u.path == '/api/geocode':
                return self._send(200, geocode(q.get('q', '')))
            if u.path == '/api/layer':
                return self._send(200, layer(float(q['lat']), float(q['lng'])))
            if u.path == '/api/ops':
                f = q.get('fast') == '1'
                return self._send(200, [{'id': b, 'name': busi_nm.get(b, b)} for b in MODELS[f]['ops'].index])
            if u.path == '/api/scope':
                return self._send(200, scope(float(q['lat']), float(q['lng'])))
            if u.path == '/api/health':
                return self._send(200, {'ok': True})
            self._send(404, {'error': 'not found'})
        except Exception as e:  # noqa: BLE001
            self._send(500, {'error': f'{type(e).__name__}: {e}'})

    def do_POST(self):
        try:
            n = int(self.headers.get('Content-Length') or 0)
            q = json.loads(self.rfile.read(n) or b'{}')
            if self.path == '/api/predict':
                return self._send(200, predict(q))
            if self.path == '/api/recommend':
                return self._send(200, recommend(q))
            self._send(404, {'error': 'not found'})
        except Exception as e:  # noqa: BLE001
            self._send(500, {'error': f'{type(e).__name__}: {e}'})


if __name__ == '__main__':
    port = int(os.environ.get('PORT', '8790'))
    print(f'http://127.0.0.1:{port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()
