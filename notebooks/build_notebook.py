#!/usr/bin/env python3
"""G4 시각화 노트북 만들기 + 실행 (2026-11-29).

  .venv/bin/python -I notebooks/build_notebook.py

G4_시각화.ipynb 를 새로 쓰고 위에서부터 끝까지 실행해 그래프 출력까지 저장한다.
그래프 PNG 는 notebooks/fig/ 와 덱 이미지 폴더(assignments/g4_deck/assets/img/)에 같이 저장된다.
"""
import os
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = os.path.dirname(os.path.abspath(__file__))
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
py = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 충전기 이용 예측 — 데이터와 검증 그래프 (G4 최종 발표)
이동원 · 기계학습과 모형평가 · 2026-11-29

- 정답: 충전소 × 급속/완속 표본의 **이용률(%)** = 충전 초 합 ÷ (운영 일수 × 86,400) × 100
- 표본: 94,058개 (급속 22,576 · 완속 71,482) · 기간 2026-08-24 ~ 11-01
- 나누기: 시군구 단위 공간 홀드아웃 — 학습 184곳 / 시험 46곳
- 최종 모델: LightGBM 400그루 · lr 0.03 · num_leaves 31 · L2 λ=100 · seed 7 (+ 주변 밥집·카페·편의점)

이 노트북은 `scripts/out/demand_table.jsonl` 을 읽어 **모델을 다시 학습하고** 그래프를 그린다.
모델 비교의 95% 구간(시군구 재표본 500번)만 `scripts/out/demand_test.json` 값을 읽는다.
""")

py(r"""
import json, os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
import matplotlib as mpl, matplotlib.pyplot as plt, seaborn as sns
from matplotlib import font_manager as fm
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
warnings.filterwarnings('ignore')

ROOT = os.path.abspath('..')
OUT = ROOT + '/scripts/out'
FIG = [ROOT + '/notebooks/fig', ROOT + '/assignments/g4_deck/assets/img']
for d in FIG: os.makedirs(d, exist_ok=True)

fm.fontManager.addfont('/System/Library/Fonts/AppleSDGothicNeo.ttc')
NV, NV2, GD, GR = '#1d3557', '#7f9cc4', '#c9a227', '#9aa3ad'
sns.set_theme(style='whitegrid', font='Apple SD Gothic Neo', rc={
    'axes.unicode_minus': False, 'axes.edgecolor': '#333', 'axes.titleweight': 'bold',
    'axes.titlesize': 18, 'axes.labelsize': 16, 'xtick.labelsize': 15, 'ytick.labelsize': 15,
    'legend.fontsize': 15, 'grid.color': '#e3e7ec', 'figure.dpi': 110})
PAL = {'급속': NV, '완속': GD}

def save(fig, name):
    fig.tight_layout()
    for d in FIG: fig.savefig(f'{d}/{name}.png', dpi=200, bbox_inches='tight', facecolor='white')
    plt.show()
""")

md("## 1. 데이터 읽기 · 입력 만들기")
py(r"""
df = pd.read_json(OUT + '/demand_table.jsonl', lines=True, dtype={'zscode': str, 'zcode': str, 'conn': str})
st = json.load(open(os.path.expanduser('~/projects/chargesuccess/data/meal.json')))['st']
MEALC = ['meal_n', 'meal_bld', 'cafe', 'cvs']
M = np.array([(v[0], v[1], v[2].get('카페', 0), v[2].get('편의점', 0)) if (v := st.get(s)) else (0, 0, 0, 0) for s in df.sid], float)
for i, c in enumerate(MEALC): df[c] = M[:, i]
BASE_NUM = ['n', 'out_mean', 'out_max', 'h24', 'bldPark', 'f500', 's500', 'f2k', 's2k', 'pk500', 'pkSp500']
CAT = ['kind', 'kindDetail', 'zcode', 'busi', 'parkFree', 'limit', 'floor', 'traffic', 'method', 'conn']
for c in BASE_NUM + MEALC: df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
df.loc[df.f500.isna(), MEALC] = np.nan          # 좌표가 의심스러운 표본은 주변 가게도 빈칸
for c in CAT: df[c] = df[c].astype(str)
KIND = {'A0': '공공시설', 'B0': '주차시설', 'C0': '휴게소', 'D0': '관광시설', 'E0': '상업시설', 'F0': '차량정비',
        'G0': '기타시설', 'H0': '공동주택', 'I0': '근린생활', 'J0': '교육문화'}
df['속도'] = np.where(df.fast, '급속', '완속')
df['시설'] = df.kind.map(KIND).fillna('코드 미상')   # 'BO'(오타 143개) · '?'(74개)
print(df.shape, '| 급속', int(df.fast.sum()), '| 완속', int((~df.fast).sum()))
print('시군구 학습', df[~df.test].zscode.nunique(), '/ 시험', df[df.test].zscode.nunique())
df.groupby('속도').y.describe().round(2)
""")

md("## 2. 정답(이용률) 분포 — 급속과 완속은 모양이 다르다")
md("""> **사용** 데이터: demand_table.jsonl 전체 94,058개 표본(정답 y) · 방법: 60구간 히스토그램, 60% 이상은 60에 모음, 빨간 선 = 중앙값 · 도구: seaborn `histplot`""")
py(r"""
fig, ax = plt.subplots(1, 2, figsize=(16, 3.6))
for a, s in zip(ax, ['급속', '완속']):
    d = df[df.속도 == s].y.clip(upper=60)
    sns.histplot(d, bins=60, color=PAL[s], edgecolor='white', linewidth=.4, ax=a)
    med = df[df.속도 == s].y.median()
    a.axvline(med, color='#c0392b', ls='--', lw=1.6)
    a.text(med, a.get_ylim()[1] * .92, f'  중앙값 {med:.2f}%', color='#c0392b', fontsize=12)
    a.set_title(f'{s} ({len(d):,}개)'); a.set_xlabel('이용률 (%) · 60% 이상은 60에 모음'); a.set_ylabel('표본 수')
save(fig, 'nb_01_target_dist')
print('0건 표본 비율(%)', df.groupby('속도').y.apply(lambda s: round((s == 0).mean() * 100, 2)).to_dict())
""")

md("## 3. 시설 종류별 이용률 — 같은 급속이라도 자리에 따라 다르다")
md("""> **사용** 데이터: 전체 표본 중 시설 코드가 정상인 93,841개(코드 오류 BO·? 217개 제외) · 방법: 시설 유형 × 급속/완속 상자그림(25~75%), 이상치 생략, 급속 중앙값 순 정렬 · 도구: seaborn `boxplot`""")
py(r"""
order = df[df.fast & (df.시설 != '코드 미상')].groupby('시설').y.median().sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(14, 4.8))
sns.boxplot(data=df[df.시설 != '코드 미상'], x='시설', y='y', hue='속도', order=order, palette=PAL, showfliers=False,
            width=.7, linewidth=1, ax=ax)
ax.set_xlabel(''); ax.set_ylabel('이용률 (%)'); ax.set_title('시설 유형별 이용률 (상자 = 25~75%, 이상치 생략)')
ax.legend(title='', loc='upper right')
save(fig, 'nb_02_kind_box')
df.pivot_table(index='시설', columns='속도', values='y', aggfunc='median').round(2).loc[order]
""")

md("## 4. 출력 구간별 · 지상/지하별")
md("""> **사용** 데이터: 전체 표본(평균 출력 out_mean, 지상/지하 floor) · 방법: 출력 6구간별 중앙값과 25~75% 막대, 지상/지하 중앙값 막대 · 도구: seaborn `pointplot` · `barplot`""")
py(r"""
def obin(o):
    if np.isnan(o): return '?'
    for hi, n in ((8, '~7kW'), (12, '~11kW'), (50, '12~49kW'), (100, '50~99kW'), (200, '100~199kW')):
        if o < hi: return n
    return '200kW+'
df['출력'] = df.out_mean.map(obin)
oo = ['~7kW', '~11kW', '12~49kW', '50~99kW', '100~199kW', '200kW+']
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={'width_ratios': [2, 1]})
sns.pointplot(data=df[df.출력 != '?'], x='출력', y='y', order=oo, estimator=np.median, errorbar=('pi', 50),
              color=NV, capsize=.15, ax=ax[0])
ax[0].set_title('출력 구간별 이용률 중앙값 (막대 = 25~75%)'); ax[0].set_xlabel(''); ax[0].set_ylabel('이용률 (%)')
fl = df[df.floor.isin(['F', 'B'])].assign(층=lambda x: x.floor.map({'F': '지상', 'B': '지하'}))
sns.barplot(data=fl, x='층', y='y', hue='속도', estimator=np.median, errorbar=None, palette=PAL, ax=ax[1])
ax[1].set_title('지상 vs 지하 (중앙값)'); ax[1].set_xlabel(''); ax[1].set_ylabel(''); ax[1].legend(title='')
save(fig, 'nb_03_output_floor')
df.groupby('출력').y.agg(['count', 'median']).round(2).reindex(oo + ['?'])
""")

md("## 5. 입력끼리의 상관 (Spearman) — 겹치는 입력 확인")
md("""> **사용** 데이터: 전체 표본의 수치형 입력 13개 + 정답 · 방법: Spearman 순위상관(긴 꼬리에 강함), 아래 삼각형만 표시 · 도구: pandas `corr` + seaborn `heatmap`""")
py(r"""
LAB = {'n': '충전기 대수', 'out_mean': '평균 출력', 'bldPark': '건물 주차', 'f500': '500m 급속', 's500': '500m 완속',
       'f2k': '2km 급속', 's2k': '2km 완속', 'pk500': '500m 공영주차장', 'pkSp500': '500m 주차 면수',
       'meal_n': '밥집 수', 'meal_bld': '밥집 건물', 'cafe': '카페', 'cvs': '편의점', 'y': '이용률'}
cc = df[list(LAB)].rename(columns=LAB).corr(method='spearman')
fig, ax = plt.subplots(figsize=(10, 8.4))
sns.heatmap(cc, mask=np.triu(np.ones_like(cc, bool), 1), cmap='RdBu_r', center=0, vmin=-1, vmax=1,
            annot=True, fmt='.2f', annot_kws={'size': 9}, linewidths=.5, cbar_kws={'shrink': .7}, ax=ax)
ax.set_title('입력 간 Spearman 상관 (전체 94,058개)')
save(fig, 'nb_04_corr')
""")

md("""
## 6. 모델 학습 — 학습 지역만으로, 시험 지역 46곳에 적용
`demand_test.py` 와 같은 설정이다. 다시 돌려서 같은 점수가 나오는지 본다(재현성).
""")
py(r"""
def prep(T, E, X, cats):
    A, B = T[X].copy(), E[X].copy()
    for c in cats:
        lv = sorted(A[c].unique()); A[c] = pd.Categorical(A[c], lv); B[c] = pd.Categorical(B[c].where(B[c].isin(lv)), lv)
    return A, B

def model(lam=100, n=400):
    return lgb.LGBMRegressor(n_estimators=n, learning_rate=.03, num_leaves=31, min_child_samples=20, subsample=.8,
                             subsample_freq=1, colsample_bytree=.7, cat_smooth=30, reg_lambda=lam,
                             random_state=7, verbose=-1, n_jobs=4)

def hit(y, p, r=None):
    k = max(1, round(len(y) * .1)); tie = r.random(len(p)) if r is not None else np.zeros(len(p))
    return len(set(np.argsort(-y, kind='stable')[:k]) & set(np.lexsort((tie, -p))[:k])) / k

X = BASE_NUM + MEALC + CAT
PRED, MODELS = {}, {}
for s in ['급속', '완속']:
    T = df[(df.속도 == s) & ~df.test].reset_index(drop=True); E = df[(df.속도 == s) & df.test].reset_index(drop=True)
    A, B = prep(T, E, X, CAT)
    m = model().fit(A, T.y); p = np.clip(m.predict(B), 0, 100)
    PRED[s] = E.assign(pred=p); MODELS[s] = (m, B)
    print(f'{s}: 학습 {len(T):,}개 → 시험 {len(E):,}개 | MAE {mean_absolute_error(E.y, p):.3f} | '
          f'R² {r2_score(E.y, p):.3f} | 상위10% 적중 {hit(E.y.to_numpy(), p, np.random.default_rng(7)):.3f}')
ref = json.load(open(OUT + '/demand_test.json'))
print('저장된 시험 점수:', {s: ref[s]['scores']['최종: + 음식점 LightGBM λ=100'] for s in ref})
""")

md("## 7. 실제 vs 예측 (시험 지역 46곳 · 처음 보는 지역)")
md("""> **사용** 데이터: 6번에서 다시 학습한 최종 모델의 시험 지역 예측(급속 4,565 · 완속 16,566개) · 방법: 6각형 밀도(로그 색), 실제값 20구간별 예측 중앙값 선, 99.5% 지점에서 축 자름 · 도구: matplotlib `hexbin` + seaborn `lineplot`""")
py(r"""
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
for a, s in zip(ax, ['급속', '완속']):
    d = PRED[s]; lim = np.quantile(d.y, .995)
    a.hexbin(d.y.clip(upper=lim), d.pred.clip(upper=lim), gridsize=45, cmap='Blues', bins='log', mincnt=1)
    a.plot([0, lim], [0, lim], color='#c0392b', ls='--', lw=1.4, label='예측 = 실제')
    b = pd.qcut(d.y.rank(method='first'), 20, labels=False).rename('구간')   # 실제값 20구간마다 예측 중앙값
    tr = d.groupby(b.to_numpy()).agg(x=('y', 'median'), p=('pred', 'median'))
    sns.lineplot(data=tr, x='x', y='p', color=GD, lw=2.4, marker='o', label='구간별 예측 중앙값', ax=a)
    a.set_xlim(0, lim); a.set_ylim(0, lim)
    a.set_title(f'{s} · {len(d):,}개 · R² {r2_score(d.y, d.pred):.2f}')
    a.set_xlabel('실제 이용률 (%)'); a.set_ylabel('예측 이용률 (%)'); a.legend(loc='upper left')
save(fig, 'nb_05_actual_pred')
""")

md("""
**읽는 법**: 점이 빨간 대각선 아래에 몰리면 과소 예측이다. 높은 이용률 표본을 낮게 부르는 경향(평균으로 끌려감)이 있어,
절대값보다 **순위(상위 10% 적중)** 를 주 지표로 쓴 이유가 여기 있다.
""")

md("## 8. 모델 비교 — 시험 지역 점수와 95% 구간 (시군구 재표본 500번)")
md("""> **사용** 데이터: `scripts/out/demand_test.json`(demand_test.py가 계산한 점수와 시군구 부트스트랩 500회 95% 구간) · 방법: 모델 5개 × MAE·상위 10% 적중, 오차 막대 = 95% 구간 · 도구: matplotlib `barh` + `errorbar` (seaborn 테마)""")
py(r"""
NAMES = {'전국 평균': '전국 평균', '시설 종류 평균': '시설 종류 평균', '사업자 × 시도 평균': '사업자 × 시도 평균\n(베이스라인)',
         '전체 조건 LightGBM': 'LightGBM λ=0', '최종: + 음식점 LightGBM λ=100': '최종 LightGBM\n+ 음식점 · λ=100'}
rows = []
for s in ['급속', '완속']:
    for k, lab in NAMES.items():
        sc, ci = ref[s]['scores'][k], ref[s]['ci'][k]
        rows += [dict(속도=s, 모델=lab, 지표='MAE (낮을수록 좋음)', 값=sc['MAE'], lo=ci['MAE'][0], hi=ci['MAE'][1]),
                 dict(속도=s, 모델=lab, 지표='상위 10% 적중 (높을수록 좋음)', 값=sc['top10'] * 100, lo=ci['top10'][0] * 100, hi=ci['top10'][1] * 100)]
R = pd.DataFrame(rows)
fig, ax = plt.subplots(2, 2, figsize=(13, 7.2), sharey=True)
for i, s in enumerate(['급속', '완속']):
    for j, met in enumerate(R.지표.unique()):
        d = R[(R.속도 == s) & (R.지표 == met)].reset_index(drop=True); a = ax[i, j]
        col = [NV if '최종' in m else (GD if '베이스' in m else GR) for m in d.모델]
        a.barh(d.모델, d.값, color=col, height=.62)
        a.errorbar(d.값, d.모델, xerr=[d.값 - d.lo, d.hi - d.값], fmt='none', ecolor='#222', capsize=4, lw=1.2)
        for y_, v in enumerate(d.값): a.text(d.hi[y_] + d.hi.max() * .015, y_, f'{v:.2f}' if 'MAE' in met else f'{v:.0f}%', va='center', fontsize=11)
        a.set_xlim(0, d.hi.max() * 1.16); a.invert_yaxis(); a.set_title(f'{s} — {met}'); a.set_xlabel('')
save(fig, 'nb_06_model_compare')
R[R.모델.str.contains('최종|베이스')].round(2)
""")

md("## 9. 과적합 확인 — 나무 수에 따른 학습/검증 오차 (λ=0 vs λ=100)")
md("""> **사용** 데이터: 급속 학습 지역 18,011개 표본 · 방법: 시군구 GroupKFold 5겹, 폴드마다 LightGBM 1000그루를 λ=0·100으로 학습하며 매 그루 학습/검증 MAE 기록(`eval_set`), 5겹 평균 · 도구: LightGBM `evals_result_` + seaborn `lineplot`""")
py(r"""
s = '급속'; Tr = df[(df.속도 == s) & ~df.test].reset_index(drop=True)
gkf = GroupKFold(5, shuffle=True, random_state=7)
curves = []
for f, (a_, b_) in enumerate(gkf.split(Tr, Tr.y, Tr.zscode)):
    T, E = Tr.iloc[a_], Tr.iloc[b_]; A, B = prep(T, E, X, CAT)
    for lam in (0, 100):
        m = model(lam, 1000).fit(A, T.y, eval_set=[(A, T.y), (B, E.y)], eval_names=['학습', '검증'], eval_metric='l1')
        for nm, v in m.evals_result_.items():
            curves.append(pd.DataFrame({'나무 수': np.arange(1, 1001), 'MAE': v['l1'], '구분': nm, 'λ': f'λ={lam}', 'fold': f}))
CV = pd.concat(curves)
fig, ax = plt.subplots(figsize=(9, 5.4))
sns.lineplot(data=CV, x='나무 수', y='MAE', hue='λ', style='구분', palette={'λ=0': GR, 'λ=100': NV},
             errorbar=None, lw=2.2, ax=ax)
ax.axvline(400, color='#c0392b', ls=':', lw=1.5); ax.text(410, ax.get_ylim()[1] * .97, '채택 400그루', color='#c0392b', fontsize=12, va='top')
ax.set_title('급속 · 학습 지역 5겹 교차검증(시군구 단위) 평균'); ax.legend(title='', ncol=2)
save(fig, 'nb_07_learning_curve')
g = CV[CV['나무 수'] == 400].groupby(['λ', '구분']).MAE.mean().unstack().round(3)
g['차이(검증-학습)'] = (g['검증'] - g['학습']).round(3); g
""")

md("""
**읽는 법**: 실선(학습)은 나무를 늘릴수록 계속 내려가지만 점선(검증)은 400그루 근처부터 평평하다.
λ=100은 학습 오차를 덜 내려가게 붙잡아 **학습-검증 차이를 줄인다** — 검증 오차는 그대로거나 조금 낫다.
""")

md("## 10. 무엇이 예측을 움직이나 — SHAP (사업자를 뺀 모델)")
md("""> **사용** 데이터: 학습 지역으로 학습, 시험 지역(급속 4,565 · 완속 16,566개)에서 계산 · 방법: 충전사업자(busi)를 뺀 LightGBM의 SHAP 값(`pred_contrib=True`) 절대값 평균을 합 100%로 환산, 상위 10개 · 도구: LightGBM + seaborn `barplot`""")
py(r"""
LAB2 = {**LAB, 'out_max': '최대 출력', 'h24': '24시간', 'kind': '시설 유형', 'kindDetail': '시설 세부 유형', 'zcode': '시도',
        'parkFree': '주차 무료', 'limit': '이용 제한', 'floor': '지상/지하', 'traffic': '편의제공 여부*', 'method': '설치 방식', 'conn': '커넥터'}
NOB = [c for c in CAT if c != 'busi']; X2 = BASE_NUM + MEALC + NOB
rows = []
for s in ['급속', '완속']:
    T = df[(df.속도 == s) & ~df.test].reset_index(drop=True); E = df[(df.속도 == s) & df.test].reset_index(drop=True)
    A, B = prep(T, E, X2, NOB); m = model().fit(A, T.y)
    sv = np.abs(m.booster_.predict(B, pred_contrib=True)[:, :-1]).mean(0)
    for c, v in zip(X2, sv / sv.sum() * 100): rows.append(dict(속도=s, 입력=LAB2.get(c, c), 비중=v))
S = pd.DataFrame(rows)
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for a, s in zip(ax, ['급속', '완속']):
    d = S[S.속도 == s].nlargest(10, '비중')
    sns.barplot(data=d, y='입력', x='비중', hue='입력', legend=False,
                palette=[GR if '*' in v else PAL[s] for v in d.입력], ax=a)
    for i_, v in enumerate(d.비중): a.text(v + .3, i_, f'{v:.1f}', va='center', fontsize=11)
    a.set_title(f'{s} — 평균 |SHAP| 비중 (%) 상위 10'); a.set_ylabel(''); a.set_xlabel('')
fig.text(.01, -.02, '* 편의제공 여부: 충전사업자마다 입력 관행이 달라 사업자 대리변수로 보고 해석에서 제외', fontsize=13, color='#555')
save(fig, 'nb_08_shap')
S.pivot(index='입력', columns='속도', values='비중').round(1).sort_values('급속', ascending=False).head(12)
""")

md("""
## 정리
- 이용률은 급속 중앙값 3.35% · 완속 10.99%로 분포 모양이 달라 **급속/완속 따로 학습**했다.
- 시험 지역(처음 보는 46개 시군구)에서 최종 모델의 상위 10% 적중은 베이스라인보다 높고, 95% 구간도 겹치지 않는다(급속).
- 나무 수·L2 곡선에서 400그루 · λ=100 은 검증 오차를 해치지 않으면서 학습-검증 차이를 줄였다.
- 사업자를 빼면(편의제공 여부는 사업자 대리변수라 제외) 시설 세부 유형 · 시도 · 주변 완속 수 순으로 예측을 움직인다.
""")

nb = nbf.v4.new_notebook(); nb.cells = C
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
path = os.path.join(HERE, 'G4_시각화.ipynb')
ExecutePreprocessor(timeout=1800, kernel_name='python3').preprocess(nb, {'metadata': {'path': HERE}})
nbf.write(nb, path)
print('저장', path)
