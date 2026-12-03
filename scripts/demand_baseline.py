#!/usr/bin/env python3
"""충전소 이용 예측 — 정답 표와 기준선 3개 (G4 계획서 4절 0단계).

  .venv/bin/python -I scripts/demand_baseline.py

■ 정답
  칸 = 충전소 × 급속/완속 (급속 = 출력 50kW 이상).
  값 = **가동률(%)** = 10주(8/24 월 ~ 11/1 일) 동안 충전 중이었던 시간 합 ÷ (칸의 충전기 대수 × 10주 시간).
        이용 시간 × 출력 ≈ 충전량(kWh) ≈ 매출이라 횟수보다 설치 판단에 가깝다 (2026-11-06 변경).
        충전기 1대당 주간 충전 수도 함께 남긴다 (y_cnt).
  충전 세는 법은 chargesuccess `analysis/sessions.py` 와 같다 —
  30초 미만 · 24시간 초과 버림, 같은 (충전기, 시작 시각)은 가장 긴 기록 하나.

■ 대상
  상태 기록에 한 번이라도 나온 충전기만. 충전이 잡히는 비율이 80% 미만인 사업자는 뺀다
  (이용이 적어서인지 시각을 안 보내서인지 모르기 때문).

■ 나누기
  시군구(zscode) 단위로 20%를 시험으로 잠근다 (시드 고정). 같은 시군구는 한쪽에만.

■ 기준선 (학습 시군구로만 계산)
  B1 전국 평균 · B2 시설 종류 × 급속/완속 평균 · B3 시도 × 급속/완속 평균
  (계획서의 「같은 시군구 평균」은 시험 시군구가 학습에 없어서 쓸 수 없다 → 시도로 바꿈)

■ 지표
  MAE (충전기 1대당 주간 충전 수) · 상위 10% 적중률 · 시험 시군구 재표본 95%
"""

import collections
import datetime as dt
import gzip
import json
import os
import random
import statistics

ROOT = os.path.expanduser('~/projects/chargesuccess/data')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
START = dt.date(2026, 8, 24)
WEEKS = 10
END = START + dt.timedelta(days=7 * WEEKS)          # 11/2 (미포함)
SEED = 7
TEST_SHARE = 0.2
BUSI_MIN = 0.80
BOOT = 1000


def day_files():
    d = START - dt.timedelta(days=1)                 # 시작 전날 파일에도 시작 직후 기록이 일부 있다
    while d <= END + dt.timedelta(days=1):
        p = os.path.join(ROOT, 'events', f'{d}.jsonl.gz')
        if os.path.exists(p):
            yield d, p
        d += dt.timedelta(days=1)


def load_sessions():
    lo, hi = START.strftime('%Y%m%d'), END.strftime('%Y%m%d')
    pending = {}                                     # (id, s) -> 가장 긴 sec
    count = collections.Counter()                    # 충전기 -> 충전 수
    secs = collections.Counter()                     # 충전기 -> 기간 안 충전 시간(초)
    t_lo = dt.datetime.combine(START, dt.time())
    t_hi = dt.datetime.combine(END, dt.time())
    seen = set()

    def flush(before):
        for k in [k for k in pending if k[1][:8] < before]:
            sec = pending.pop(k)
            if 30 <= sec <= 86400 and lo <= k[1][:8] < hi:
                count[k[0]] += 1
                t0 = dt.datetime.strptime(k[1], '%Y%m%d%H%M%S')
                t1 = min(t0 + dt.timedelta(seconds=sec), t_hi)   # 기간 끝을 넘으면 자른다
                secs[k[0]] += max(0.0, (t1 - max(t0, t_lo)).total_seconds())

    for d, p in day_files():
        with gzip.open(p, 'rt') as f:
            for line in f:
                r = json.loads(line)
                seen.add(r['id'])
                x = r.get('sess')
                if not x:
                    continue
                k = (r['id'], x['s'])
                if x['sec'] > pending.get(k, -1):
                    pending[k] = x['sec']
        flush((d - dt.timedelta(days=2)).strftime('%Y%m%d'))   # 이틀 지난 시작 시각은 더 안 길어진다
    flush('99999999')
    return count, secs, seen


def main():
    st = json.load(open(os.path.join(ROOT, 'stations.json')))
    count, secs, seen = load_sessions()

    alive = {c: v for c, v in st.items() if v.get('delYn') != 'Y' and c in seen}
    by_busi = collections.Counter(v['busiId'] for v in alive.values())
    hit_busi = collections.Counter(v['busiId'] for c, v in alive.items() if count[c] > 0)
    busi_rate = {b: hit_busi[b] / n for b, n in by_busi.items()}
    keep_busi = {b for b, r in busi_rate.items() if r >= BUSI_MIN}

    cells = {}                                       # (충전소, 급속) -> dict
    for c, v in alive.items():
        if v['busiId'] not in keep_busi:
            continue
        fast = float(v.get('output') or 0) >= 50
        key = (c.split(':')[0], fast)
        e = cells.setdefault(key, {'n': 0, 'sess': 0, 'sec': 0.0, 'kind': v.get('kind') or '?',
                                    'zcode': v.get('zcode') or '?', 'zscode': v.get('zscode') or '?'})
        e['n'] += 1
        e['sess'] += count[c]
        e['sec'] += secs[c]
    rows = []
    for (sid, fast), e in cells.items():
        rows.append({'sid': sid, 'fast': fast, 'kind': e['kind'], 'zcode': e['zcode'],
                     'zscode': e['zscode'], 'n': e['n'],
                     'y': 100 * e['sec'] / (e['n'] * WEEKS * 7 * 86400),
                     'y_cnt': e['sess'] / (e['n'] * WEEKS)})

    groups = sorted({r['zscode'] for r in rows})
    rnd = random.Random(SEED)
    test_g = set(rnd.sample(groups, round(len(groups) * TEST_SHARE)))
    train = [r for r in rows if r['zscode'] not in test_g]
    test = [r for r in rows if r['zscode'] in test_g]

    def group_mean(keyf):
        s, n = collections.defaultdict(float), collections.Counter()
        for r in train:
            s[keyf(r)] += r['y']
            n[keyf(r)] += 1
        return {k: s[k] / n[k] for k in n}

    gmean = statistics.fmean(r['y'] for r in train)
    fast_mean = group_mean(lambda r: r['fast'])
    b2 = group_mean(lambda r: (r['kind'], r['fast']))
    b3 = group_mean(lambda r: (r['zcode'], r['fast']))
    preds = {
        'B1 전국 평균': lambda r: gmean,
        'B2 시설 종류 × 급속/완속': lambda r: b2.get((r['kind'], r['fast']), fast_mean[r['fast']]),
        'B3 시도 × 급속/완속': lambda r: b3.get((r['zcode'], r['fast']), fast_mean[r['fast']]),
    }

    def mae(rs, f):
        return statistics.fmean(abs(f(r) - r['y']) for r in rs)

    def top_hit(rs, f, tie_seed):
        k = max(1, round(len(rs) * 0.1))
        tr = random.Random(tie_seed)
        noise = {id(r): tr.random() for r in rs}     # 같은 값끼리는 무작위로 줄 세움
        actual = {id(r) for r in sorted(rs, key=lambda r: -r['y'])[:k]}
        picked = sorted(rs, key=lambda r: (-f(r), noise[id(r)]))[:k]
        return sum(id(r) in actual for r in picked) / k

    by_g = collections.defaultdict(list)
    for r in test:
        by_g[r['zscode']].append(r)
    tg = sorted(by_g)
    result = {}
    for name, f in preds.items():
        boots_m, boots_h = [], []
        br = random.Random(SEED)
        for b in range(BOOT):
            rs = [r for g in (br.choice(tg) for _ in tg) for r in by_g[g]]
            boots_m.append(mae(rs, f))
            if b < 200:                              # 순위 지표는 무거워서 200번만
                boots_h.append(top_hit(rs, f, b))
        boots_m.sort()
        boots_h.sort()
        result[name] = {
            'mae': mae(test, f),
            'mae_95': [boots_m[int(BOOT * .025)], boots_m[int(BOOT * .975) - 1]],
            'top10_hit': top_hit(test, f, SEED),
            'top10_hit_95': [boots_h[int(200 * .025)], boots_h[int(200 * .975) - 1]],
        }

    ys = sorted(r['y'] for r in rows)
    summary = {
        'period': [str(START), str(END - dt.timedelta(days=1))],
        'busi_rate': {b: round(r, 3) for b, r in sorted(busi_rate.items(), key=lambda x: -by_busi[x[0]])[:20]},
        'busi_kept': sorted(keep_busi),
        'busi_dropped': sorted(set(by_busi) - keep_busi),
        'cells': len(rows), 'cells_fast': sum(r['fast'] for r in rows),
        'chargers': sum(r['n'] for r in rows),
        'sigungu': len(groups), 'sigungu_test': len(test_g),
        'train_cells': len(train), 'test_cells': len(test),
        'y_median': statistics.median(ys), 'y_p90': ys[int(len(ys) * .9)],
        'y_mean_fast': statistics.fmean(r['y'] for r in rows if r['fast']),
        'y_mean_slow': statistics.fmean(r['y'] for r in rows if not r['fast']),
        'y_zero_share': sum(r['y'] == 0 for r in rows) / len(rows),
        'baselines': result,
    }
    os.makedirs(OUT, exist_ok=True)
    json.dump(summary, open(os.path.join(OUT, 'demand_baseline.json'), 'w'), ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, 'demand_cells.jsonl'), 'w') as f:
        for r in rows:
            f.write(json.dumps({**r, 'test': r['zscode'] in test_g}, ensure_ascii=False) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
