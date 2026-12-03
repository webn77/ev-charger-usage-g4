# 충전기 설치 전 이용률 예측 — 실행 안내

> v1.2 · 2026-12-03 · 기계학습과 모형평가 최종 과제(G4) · REFORMS 2b · 2d

## 준비
- Python 3.14.4 · `../.venv` (LightGBM 4.7.0 · scikit-learn 1.9.1 · pandas 3.1.1)
- 원천 데이터: `~/projects/chargesuccess/data` — 환경공단 충전소 상태를 5분마다 모은 `events/*.jsonl.gz`, 충전소 정보 `stations.json`, 건축물대장 `bldreg.json`, 공영주차장 `parking/prkplce.json`, 음식점 `meal.json`
- 직접 수집한 데이터라 공개 저장소에는 없습니다.

## 순서
모든 명령은 `ml_evaluation/` 에서 `.venv/bin/python -I scripts/<파일>` 로 실행합니다. 난수는 seed 7 고정입니다.

| 순서 | 스크립트 | 하는 일 | 결과 |
|---|---|---|---|
| 1 | `demand_baseline.py` | 충전 기록 80% 미만 사업자 제외 · 시군구 20% 평가용 잠금 | `out/demand_baseline.json` · `out/demand_cells.jsonl` |
| 2 | `demand_table.py` | 정답(이용률)과 설치 전 입력 25개로 학습 표 | `out/demand_table.jsonl` · `out/demand_table_check.json` |
| 3 | `demand_cv.py` | 학습 지역 시군구 5겹 교차검증 · 모델 비교 | `out/demand_cv.json` |
| 4 | `demand_overfit.py` · `demand_cv_meal.py` | 과적합 점검 · 음식점 입력 채택 | `out/demand_overfit.json` · `out/demand_cv_meal.json` |
| 5 | `demand_test.py` | 평가용 시군구 46곳 최종 채점(한 번만) | `out/demand_test.json` |
| 6 | `demand_ev_subsidy.py` · `demand_fault.py` · `demand_temporal.py` | 기각 변수 · 시간 검증(개선판) | 각 `out/*.json` |
| 7 | `demand_location.py` | 대표 결과 — 충전사업자를 제외한 입지 모델 채점 · 95% 구간(12/3, 채점 시점은 테스트를 연 뒤) | `out/demand_location.json` |
| 9 | `demand_temporal_location.py` | 시간 검증을 대표 입지 모델로 다시 채점(12/3, 11/29와 같은 새 칸 · 같은 설정 · 이 칸으로 조정 안 함) + SK일렉링크 제외 민감도 | `out/demand_temporal_location.json` |
| 8 | `residual_high.py` | 이용률 높은 곳 과소예측 잔차 분석 — 학습 지역 교차검증만 사용 | `out/residual_high.json` |
| 10 | `demand_location_boot.py` · `plot_boot_mae_diff.py` | 베이스라인 − 입지 모델 MAE 차이의 부트스트랩 500회 분포 저장(demand_location.py와 같은 seed · 95% CI 재현 일치 확인) · 덱 통계 검증 그림 | `out/demand_location_boot.json` · `boot_mae_diff.png` |

그래프는 `notebooks/G4_시각화.ipynb` 가 모델을 다시 학습해 그립니다.

## 재현 확인
`demand_test.py` 를 다시 돌려 `out/demand_test.json` 의 점수 · 95% 구간이 같은지 봅니다(2026-11-29 확인: 완전히 같음).

## 이 묶음(제출용 zip)
- 코드 · 결과 json · 시각화 노트북 · 시연 앱만 넣었습니다. 원천 데이터 · 학습 표(`out/*.jsonl`) · 충전기별 원자료(`out/charger_*.json`)는 직접 수집한 데이터라 넣지 않았습니다.
- 시연 앱의 주소 검색 키는 파일에 없고 실행할 때 `.env`에서 읽습니다.
