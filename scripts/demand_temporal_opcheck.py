#!/usr/bin/env python3
"""시간 홀드아웃 점검 — 기존 칸의 11월(11/2~11/28) 이용률이 기간(8/24~11/1)과 같은 수준인가. 사업자별 완속 최대 400칸 표본(seed 7).
  .venv/bin/python -I scripts/demand_temporal_opcheck.py   (메모리 절약: 사업자 5곳 표본만)
결과: 화면 출력 · 2026-11-29 실행 — ST 3.67 → 9.90, EV 14.50 → 15.66, LU 9.64 → 10.73, PI 8.64 → 9.04
"""
import json,gzip,glob,os,collections,datetime as dt,gc, numpy as np, pandas as pd
R=os.path.expanduser('~/projects/chargesuccess/data'); OUT='scripts/out'
df=pd.read_json(OUT+'/demand_table.jsonl',lines=True,dtype={'zscode':str,'zcode':str})
OPS=['ST','ME','EV','PI','LU']
S=df[(~df.fast)&df.busi.isin(OPS)].groupby('busi',group_keys=False).apply(lambda x:x.sample(min(len(x),400),random_state=7))
want={(r.sid,False):r.y for r in S[['sid','y']].itertuples(index=False)}
sids={k[0] for k in want}
st=json.load(open(R+'/stations.json'))
cellid={c:(c.split(':')[0],False) for c,v in st.items() if c.split(':')[0] in sids and v.get('delYn')!='Y' and float(v.get('output') or 0)<50}
busi={c:st[c]['busiId'] for c in cellid}
del st; gc.collect()
pend={}
for p in sorted(glob.glob(R+'/events/2026-11-*.jsonl.gz')):
    d=os.path.basename(p)[:10]
    if d<'2026-11-02' or d>'2026-11-28': continue
    with gzip.open(p,'rt') as f:
        for l in f:
            if '"sess"' not in l: continue
            r=json.loads(l); i=r['id']
            if i not in cellid: continue
            x=r['sess']
            if x['sec']>pend.get((i,x['s']),-1): pend[(i,x['s'])]=x['sec']
t0,t1=dt.datetime(2026,11,2),dt.datetime(2026,11,29)
sec=collections.Counter()
for (i,s),v in pend.items():
    if not 30<=v<=86400: continue
    a=dt.datetime.strptime(s,'%Y%m%d%H%M%S'); b=min(a+dt.timedelta(seconds=v),t1)
    sec[i]+=max(0,(b-max(a,t0)).total_seconds())
cells=collections.defaultdict(list)
for c,k in cellid.items(): cells[k].append(c)
rows=[(busi[cs[0]],want[k],100*sum(sec[c] for c in cs)/(len(cs)*27*86400)) for k,cs in cells.items() if k in want]
D=pd.DataFrame(rows,columns=['busi','period','nov'])
print('기존 완속 칸(사업자별 최대 400칸 표본): 기간 vs 11월 이용률 중앙값')
print(D.groupby('busi').agg(n=('nov','size'),period=('period','median'),nov=('nov','median')).round(2))
