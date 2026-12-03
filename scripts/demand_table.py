#!/usr/bin/env python3
"""학습 표 만들기 — 정답 보정 + 이상치 점검 + 조건 합치기.

  .venv/bin/python -I scripts/demand_table.py

■ 정답 보정: 2026년 설치이고 2주차 이후 처음 나타난 충전기는 처음 나타난 날부터의 시간으로 나눈다.
■ 제외: 시험용 이름 · 좌표가 한국 밖 · 출력 0 · 가동률 100% 초과 · 운영 14일 미만 칸.
■ 조건: 설치 전에 알 수 있는 값만. 이용 기록 · 설치 연도 · 시군구 이름은 넣지 않는다.
■ 시험 지역은 demand_cells.jsonl 의 나누기를 그대로 쓴다 (test 열).
결과: out/demand_table.jsonl · out/demand_table_check.json
"""
import collections, datetime as dt, glob, gzip, json, os

import numpy as np
from sklearn.neighbors import BallTree

ROOT = os.path.expanduser('~/projects/chargesuccess/data')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
CACHE = os.path.join(OUT, 'charger_scan.json')
START, WEEKS = dt.date(2026, 8, 24), 10
END = START + dt.timedelta(days=7 * WEEKS)
TOTAL_DAYS = 7 * WEEKS
LATE = str(START + dt.timedelta(days=7))
MIN_DAYS = 14
EARTH_M = 6371000


def scan():
    if os.path.exists(CACHE):
        return json.load(open(CACHE))
    lo, hi = START.strftime('%Y%m%d'), END.strftime('%Y%m%d')
    t_lo, t_hi = dt.datetime.combine(START, dt.time()), dt.datetime.combine(END, dt.time())
    pending, secs, count, first = {}, collections.Counter(), collections.Counter(), {}

    def flush(before):
        for k in [k for k in pending if k[1][:8] < before]:
            sec = pending.pop(k)
            if 30 <= sec <= 86400 and lo <= k[1][:8] < hi:
                count[k[0]] += 1
                t0 = dt.datetime.strptime(k[1], '%Y%m%d%H%M%S')
                t1 = min(t0 + dt.timedelta(seconds=sec), t_hi)
                secs[k[0]] += max(0.0, (t1 - max(t0, t_lo)).total_seconds())

    for p in sorted(glob.glob(ROOT + '/events/*.jsonl.gz')):
        d = dt.date.fromisoformat(os.path.basename(p)[:10])
        if d > END + dt.timedelta(days=1):
            break
        with gzip.open(p, 'rt') as f:
            for line in f:
                r = json.loads(line)
                first.setdefault(r['id'], str(d))
                x = r.get('sess')
                if x:
                    k = (r['id'], x['s'])
                    if x['sec'] > pending.get(k, -1):
                        pending[k] = x['sec']
        flush((d - dt.timedelta(days=2)).strftime('%Y%m%d'))
    flush('99999999')
    out = {'secs': secs, 'count': count, 'first': first}
    json.dump(out, open(CACHE, 'w'))
    return json.loads(json.dumps(out))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    sc = scan()
    secs, count, first = sc['secs'], sc['count'], sc['first']
    st = json.load(open(ROOT + '/stations.json'))
    base = json.load(open(OUT + '/demand_baseline.json'))
    drop_busi = set(base['busi_dropped'])
    split = {}
    for l in open(OUT + '/demand_cells.jsonl'):
        r = json.loads(l)
        split[r['zscode']] = r['test']
    issues = json.load(open(ROOT + '/station_issues.json'))['stations']
    bld = json.load(open(ROOT + '/bldreg.json'))

    bad_rule = {'이름이 시험용', '좌표가 한국 밖', '출력 0'}
    geo_rule = {'좌표가 주소와 어긋남', '좌표 정밀도 3자리 이하', '한 충전소에 좌표가 여럿'}
    rules = lambda s: {i['rule'] for i in issues.get(s, {}).get('issues', [])}

    alive = {c: v for c, v in st.items() if v.get('delYn') != 'Y'}
    cells = collections.defaultdict(list)
    for c, v in alive.items():
        if c in first and v['busiId'] not in drop_busi:
            cells[(c.split(':')[0], float(v.get('output') or 0) >= 50)].append(c)

    # 주변 충전기: 충전소 중심점 기준, 자기 충전소는 뺀다
    pts = collections.defaultdict(lambda: [None, None, 0, 0])
    for c, v in alive.items():
        la, lo = num(v.get('lat')), num(v.get('lng'))
        if la is None or lo is None or not (33 <= la <= 39 and 124 <= lo <= 132):
            continue
        p = pts[c.split(':')[0]]
        p[0], p[1] = la, lo
        p[2 if float(v.get('output') or 0) >= 50 else 3] += 1
    sids = list(pts)
    xy = np.radians([[pts[s][0], pts[s][1]] for s in sids])
    nf = np.array([pts[s][2] for s in sids]); ns = np.array([pts[s][3] for s in sids])
    tree = BallTree(xy, metric='haversine')
    idx = {s: i for i, s in enumerate(sids)}

    pk = [p for p in json.load(open(ROOT + '/parking/prkplce.json'))
          if num(p.get('latitude')) and num(p.get('longitude'))]
    pk_xy = np.radians([[float(p['latitude']), float(p['longitude'])] for p in pk])
    pk_sp = np.array([num(p.get('prkcmprt')) or 0 for p in pk])
    pk_tree = BallTree(pk_xy, metric='haversine')

    rows, log = [], collections.Counter()
    for (sid, fast), cs in cells.items():
        v0 = alive[cs[0]]
        z = v0.get('zscode') or '?'
        rs = rules(sid)
        if rs & bad_rule:
            log['제외: 시험용 이름 · 좌표 밖 · 출력 0'] += 1; continue
        if z not in split:
            log['제외: 나누기에 없는 시군구'] += 1; continue
        days, sec, sess, late = 0.0, 0.0, 0, 0
        for c in cs:
            f = first[c]; y = str(alive[c].get('year'))
            if y == '2026' and f > LATE:
                d = max(0, (END - dt.date.fromisoformat(f)).days); late += 1
            else:
                d = TOTAL_DAYS
            days += d; sec += secs.get(c, 0); sess += count.get(c, 0)
        n = len(cs)
        if days / n < MIN_DAYS:
            log['제외: 운영 14일 미만'] += 1; continue
        y = 100 * sec / (days * 86400)
        y_old = 100 * sec / (n * TOTAL_DAYS * 86400)
        if y > 100:
            log['제외: 가동률 100% 초과'] += 1; continue
        if late:
            log['보정: 운영 기간으로 나눈 칸'] += 1
        if sess == 0:
            log['참고: 충전 0건 칸'] += 1
        outs = [num(alive[c].get('output')) or 0 for c in cs]
        conn = collections.Counter(str(alive[c].get('chgerType')) for c in cs).most_common(1)[0][0]
        b = bld.get(sid, {})
        bp = None
        if b.get('status') == 'ok':
            bp = max(b.get('tot') or 0, (b.get('indr') or 0) + (b.get('oudr') or 0))
        r = {'sid': sid, 'fast': fast, 'zscode': z, 'test': split[z], 'y': y, 'y_old': y_old,
             'late': bool(late), 'n': n, 'out_mean': sum(outs) / n, 'out_max': max(outs),
             'kind': v0.get('kind') or '?', 'kindDetail': v0.get('kindDetail') or '?',
             'zcode': v0.get('zcode') or '?', 'busi': v0['busiId'],
             'parkFree': v0.get('parkingFree') or '?', 'limit': v0.get('limitYn') or '?',
             'floor': v0.get('floorType') or '?', 'traffic': v0.get('trafficYn') or '?',
             'method': v0.get('method') or '?', 'conn': conn,
             'h24': int('24시간' in str(v0.get('useTime'))), 'bldPark': bp}
        for name in ('f500', 's500', 'f2k', 's2k', 'pk500', 'pkSp500'):
            r[name] = None
        if sid in idx and not (rs & geo_rule):
            q = xy[idx[sid]].reshape(1, -1)
            for rad, tag in ((500, '500'), (2000, '2k')):
                ii = tree.query_radius(q, rad / EARTH_M)[0]
                ii = ii[ii != idx[sid]]
                r['f' + tag], r['s' + tag] = int(nf[ii].sum()), int(ns[ii].sum())
            jj = pk_tree.query_radius(q, 500 / EARTH_M)[0]
            r['pk500'], r['pkSp500'] = int(len(jj)), float(pk_sp[jj].sum())
        else:
            log['결측: 좌표 문제로 주변 조건 비움'] += 1
        rows.append(r)

    with open(OUT + '/demand_table.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    def miss(k):
        return round(sum(r[k] is None for r in rows) / len(rows), 3)
    chk = {'cells': len(rows), 'fast': sum(r['fast'] for r in rows),
           'train': sum(not r['test'] for r in rows), 'test': sum(r['test'] for r in rows),
           'log': dict(log), 'missing': {k: miss(k) for k in ('bldPark', 'f500', 'pk500')},
           'unknown': {k: round(sum(r[k] == '?' for r in rows) / len(rows), 4)
                       for k in ('kind', 'parkFree', 'limit', 'floor', 'method')},
           'y_change_late_mean': [round(float(np.mean([r['y_old'] for r in rows if r['late']])), 2),
                                  round(float(np.mean([r['y'] for r in rows if r['late']])), 2)]}
    json.dump(chk, open(OUT + '/demand_table_check.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(chk, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
