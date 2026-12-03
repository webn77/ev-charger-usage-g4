#!/usr/bin/env python3
"""베이스라인을 급속 · 완속 따로 채점 (정답 y = 가동률 %, 2026-11-06부터) — demand_baseline.py 가 만든 out/demand_cells.jsonl 을 읽는다.

  .venv/bin/python -I scripts/demand_baseline_split.py
"""
import collections, json, os, random, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
SEED, BOOT = 7, 1000
rows = [json.loads(l) for l in open(os.path.join(HERE, 'out', 'demand_cells.jsonl'))]


def top_hit(rs, f, seed):
    k = max(1, round(len(rs) * 0.1))
    tr = random.Random(seed)
    noise = {id(r): tr.random() for r in rs}
    actual = {id(r) for r in sorted(rs, key=lambda r: -r['y'])[:k]}
    picked = sorted(rs, key=lambda r: (-f(r), noise[id(r)]))[:k]
    return sum(id(r) in actual for r in picked) / k


out = {}
for fast in (True, False):
    sub = [r for r in rows if r['fast'] == fast]
    train = [r for r in sub if not r['test']]
    test = [r for r in sub if r['test']]

    def gm(keyf):
        s, n = collections.defaultdict(float), collections.Counter()
        for r in train:
            s[keyf(r)] += r['y']; n[keyf(r)] += 1
        return {k: s[k] / n[k] for k in n}

    m = statistics.fmean(r['y'] for r in train)
    kind, sido = gm(lambda r: r['kind']), gm(lambda r: r['zcode'])
    preds = {'B1 전국 평균': lambda r: m,
             'B2 시설 종류 평균': lambda r: kind.get(r['kind'], m),
             'B3 시도 평균': lambda r: sido.get(r['zcode'], m)}
    by_g = collections.defaultdict(list)
    for r in test:
        by_g[r['zscode']].append(r)
    tg = sorted(by_g)
    ys = sorted(r['y'] for r in sub)
    res = {'cells': len(sub), 'train': len(train), 'test': len(test),
           'y_median': statistics.median(ys), 'y_p90': ys[int(len(ys) * .9)]}
    for name, f in preds.items():
        br = random.Random(SEED); bm, bh = [], []
        for b in range(BOOT):
            rs = [r for g in (br.choice(tg) for _ in tg) for r in by_g[g]]
            bm.append(statistics.fmean(abs(f(r) - r['y']) for r in rs))
            if b < 200:
                bh.append(top_hit(rs, f, b))
        bm.sort(); bh.sort()
        res[name] = {'mae': round(statistics.fmean(abs(f(r) - r['y']) for r in test), 3),
                     'mae_95': [round(bm[25], 3), round(bm[974], 3)],
                     'top10': round(top_hit(test, f, SEED), 3),
                     'top10_95': [round(bh[5], 3), round(bh[194], 3)]}
    out['급속' if fast else '완속'] = res
json.dump(out, open(os.path.join(HERE, 'out', 'demand_baseline_split.json'), 'w'), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
