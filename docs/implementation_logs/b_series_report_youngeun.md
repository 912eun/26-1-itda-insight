# 🅑 사기 비율 균형 구간 서브그래프 실험 결과

> **담당**: 영은  
> **브랜치**: `jiyun`  
> **날짜**: 2026-05-14  
> **노트북**: `notebooks/experiments/exp_b_series_youngeun.ipynb`  
> **데이터**: `data/graph_data_new.pt` (34,080 nodes, 16.5% fraud)

---

**서브그래프 특성**  
사기 비율 4구간(40%+/20–40%/10–20%/10%미만)에서 균형 선택한 식당 다양성 서브그래프.  
노드 34,080개, 사기 비율 16.5%(5,613명), 테스트셋 6,816개(fraud 1,123명).  
R-U-R edge 13,768개(0.40 edges/node, 희소), TextSim 3,826 / Burst 1,190,472 / Deviation 243,232.

**핵심 가설**  
식당 수준 다양성 덕분에 **Deviation(상대 편차)이 절대 극단 평점보다 더 정확한 신호**가 될 것이다.  
전체 4종 엣지 조합 + Temperature Scaling이 최고 성능 예상.

---

## 피처 구성 (139d)

| 그룹 | 차원 | 내용 |
|------|------|------|
| TF-IDF + SVD | 128d | 텍스트 피처, train fit (`stop_words='english'`) |
| 기본 메타 | 4d | rating, review_length, word_count, month |
| 집계/의심행동 | 7d | prod_avg_rating, prod_unique_users, prod_review_count, user_review_count, rating_deviation, same_day_prod_count, suspicion_score |

> **제거 피처**  
> - `user_idx`: GBM 단독 PR-AUC=0.9907. test 유저 중 19.2%가 train에 등장 → per-user fraud 패턴을 암기하는 identity 누수  
> - `prod_idx`: 14개 식당 전부 train에 존재(100% 중복), 식당별 사기율 9.3%~69.4% → 식당 identity 직접 암기  
> **원칙**: 모든 집계 통계는 train mask 기준 산출 후 전체 노드에 적용

---

## 3-1. 실험별 성능 비교 표

| 실험 ID | 모델 | Feature | Edge 구성 | PR-AUC | Macro F1 | ROC-AUC | Precision | Recall | Best Epoch | 학습 시간 |
|---|---|---|---|---|---|---|---|---|---|---|
| B-0 | GraphSAGE | 139d | RUR | 0.4677 | 0.6815 | 0.8072 | 0.4250 | 0.5654 | 113 | 13.5s |
| B-1 | GraphSAGE | 139d | RUR | 0.4677 | 0.6815 | 0.8072 | 0.4250 | 0.5654 | 113 | 17.5s |
| B-2 | GraphSAGE | 139d | RUR+TextSim | **0.4706** | 0.6754 | 0.8057 | 0.4751 | 0.4328 | 114 | 20.5s |
| B-3 | GraphSAGE | 139d | RUR+Burst | 0.4568 | 0.6768 | 0.7941 | 0.4557 | 0.4675 | 78 | 122.6s |
| B-4 | GraphSAGE | 139d | RUR+Deviation | 0.4695 | 0.6782 | 0.8062 | 0.4180 | 0.5672 | 113 | 50.6s |
| B-5 | GraphSAGE | 139d | 4종 all | 0.4624 | 0.6761 | 0.7962 | 0.4527 | 0.4693 | 69 | 138.9s |
| B-5+TS | GraphSAGE | 139d | 4종 all (T=1.5) | 0.4624 | **0.6765** | 0.7962 | 0.4512 | 0.4737 | 69 | — |
| **GBM baseline** | **GBM** | **139d (no graph)** | — | **0.4475** | — | **0.7810** | — | — | — | — |

> Threshold: B-0/B-1/B-4=0.60, B-2=0.70, B-3/B-5=0.65, B-5+TS=0.60  
> B-0과 B-1은 동일한 피처(139d) + 동일한 엣지(RUR) → 결과 완전 일치 (재현성 확인)

---

## 3-2. 최고 성능 조합

**PR-AUC 기준 채택**: GraphSAGE + 139d + R-U-R + TextSim (B-2)  
**PR-AUC**: 0.4706 / **Macro F1**: 0.6754

```
             예측: 정상(0)  예측: 사기(1)
실제: 정상(0)     5,156           537
실제: 사기(1)       637           486
```

**Macro F1 기준 채택**: GraphSAGE + 139d + R-U-R only (B-0/B-1)  
**PR-AUC**: 0.4677 / **Macro F1**: 0.6815

```
             예측: 정상(0)  예측: 사기(1)
실제: 정상(0)     4,834           859
실제: 사기(1)       488           635
```

> 두 지표 모두에서 전 실험이 매우 좁은 범위(PR-AUC 0.457~0.471, Macro F1 0.675~0.682)에 수렴. 실질적 차이는 없음.

---

## 3-3. 실험별 해석

### B-0/B-1 — 139d, RUR only (Baseline)
- **검증 포인트**: identity 피처 제거 후 순수 피처+그래프 구조의 기준 성능
- **결과**: PR-AUC=0.4677, Macro F1=0.6815
- **해석**: GBM (no graph, 139d) PR-AUC=0.4475 대비 소폭 개선. RUR 그래프가 아주 미미하게 기여하나 통계적으로 유의한 수준은 아님. 139d 피처 자체의 표현력 한계가 드러남.

### B-2 — 139d, RUR+TextSim
- **검증 포인트**: 식당 다양성 구조에서 텍스트 반복 패턴 기여도
- **결과**: PR-AUC=0.4706 (+0.0029 vs B-1), Macro F1=0.6754 (−0.0061 vs B-1)
- **해석**: PR-AUC는 전 실험 중 최고이나 Macro F1은 소폭 하락. TextSim edge 3,826개가 순위화 능력을 미세하게 개선하지만 분류 균형에는 기여하지 못함. 다양한 식당 간 텍스트 유사도 패턴이 약해 B-2도 실질적 개선은 미미.

### B-3 — 139d, RUR+Burst
- **검증 포인트**: 균형 구간에서 Burst 패턴 효과
- **결과**: PR-AUC=0.4568 (−0.0109 vs B-1), Macro F1=0.6768 (−0.0047 vs B-1), 학습 122.6s
- **해석**: Burst edge 1,190,472개(전체의 82%)가 메시지 패싱을 지배. 성능은 소폭 하락하고 학습 시간은 7배 증가. 본 서브그래프에서 Burst edge는 비용 대비 효과가 전혀 없음.

### B-4 — 139d, RUR+Deviation
- **검증 포인트**: 상대 편차 평점 신호 기여도 (핵심 가설 검증)
- **결과**: PR-AUC=0.4695 (−0.0018 vs B-1 기준 custom edge 중 최소 하락), Recall=0.5672 (전 실험 중 최고)
- **해석**: custom edge 중 성능 하락폭이 가장 작음. Recall 0.567로 전 실험 최고 — fraud 탐지율 면에서 Deviation이 가장 유효. 그러나 Precision 하락(0.425→0.418)으로 FP 증가 동반. 절대적 개선은 미미.

### B-5 — 139d, 4종 All
- **검증 포인트**: 전체 조합 성능
- **결과**: PR-AUC=0.4624 (−0.0053 vs B-1), Macro F1=0.6761, 학습 138.9s
- **해석**: Burst edge 지배로 B-1 대비 성능 하락. 추가 edge가 전반적으로 noise로 작용. RUR only가 이 서브그래프의 최적 구성.

### B-5 + Temperature Scaling
- **결과**: T=1.5 최적 → PR-AUC 동일(0.4624), Macro F1 미세 개선(0.6761→0.6765)
- **해석**: 139d 피처로 calibration이 이미 개선된 상태라 Temperature Scaling 효과 거의 없음.

---

## 3-4. 가설 검증 결과

### 가설 1: "Deviation이 가장 정확한 신호"
**→ 부분적으로 맞음, 단 효과 매우 미미**

B-4(RUR+Deviation)가 custom edge 중 PR-AUC 하락폭 최소(-0.0018)이고 Recall 최고(0.567). 방향성은 맞으나 B-1(RUR only) 대비 절대 개선은 없음. 139d 피처에 `rating_deviation`이 이미 포함되어 edge로 중복 제공해도 추가 정보가 거의 없음.

### 가설 2: "전체 4종 + Temperature Scaling이 최고 성능"
**→ 틀림**

최고 성능은 B-1 또는 B-2. B-5(ALL)는 B-1보다 낮음. Temperature Scaling 효과 없음.

### 추가 발견: Identity 피처가 성능의 핵심 동인

실험 과정에서 발견된 핵심 사실:

| 피처 구성 | GBM PR-AUC | 비고 |
|---|---|---|
| 140d (user_idx 포함) | 0.9923 | identity 암기 |
| user_idx 1개만 | **0.9907** | 거의 동일 |
| 139d (user_idx 제거) | 0.4475 | 대폭 하락 |
| TF-IDF+SVD 128d만 | 0.3876 | 하한선 |

- `user_idx` 단 1개 피처로 GBM PR-AUC=0.9907 달성 → 나머지 피처의 기여는 미미
- test 유저 중 19.2%가 train에 등장 → GBM이 per-user fraud 여부를 외움
- identity 피처 제거 후 공정한 비교에서 GraphSAGE vs GBM 차이는 ~0.02 수준

---

## 3-5. 중단/변경된 실험이 있다면

### user_idx 제거 결정 (140d → 139d)

- **상황**: 초기 140d 실험(user_idx 포함) B-1 PR-AUC=0.8119가 너무 높아 누수 점검 실시
- **발견**: user_idx 단독으로 GBM PR-AUC=0.9907 → identity 암기 확인
- **결정**: user_idx, prod_idx 모두 제거 → 139d로 재실험
- **근거**: "식당 identity 없이 그래프 구조와 리뷰 내용만으로 학습"하는 것이 실험 의도에 부합

### B-0 피처 재구성 (75d → 139d)

- **상황**: B-0(75d, data_full)은 user_idx/prod_idx 포함 피처 사용 → 다른 실험과 비교 불공정
- **결정**: B-0도 139d(identity-free)로 통일 → 모든 실험에서 동일 피처 사용
- **결과**: B-0=B-1 (동일 데이터+엣지 → 완전 동일 결과 = 재현성 확인)

---

## 3-6. 본 서브그래프에서의 인사이트

### 최적 조합
**PR-AUC 기준**: GraphSAGE + **139d** + **R-U-R + TextSim** (B-2, PR-AUC=0.4706)  
**Macro F1 기준**: GraphSAGE + **139d** + **R-U-R only** (B-1, Macro F1=0.6815)

### 핵심 인사이트 3가지

**① Identity 피처 없이는 어떤 edge 구성도 유의한 개선을 만들지 못함**  
GBM(no graph) 0.4475 대비 최고 GraphSAGE PR-AUC=0.4706 — 차이 0.023에 불과. 그래프 구조가 순수 피처 모델 대비 추가하는 신호가 매우 제한적. 현재 feature 공간에서는 노드 표현력 자체가 한계.

**② Burst edge는 이 서브그래프에서 일관되게 해로움**  
B-3(RUR+Burst)과 B-5(ALL)에서 성능 하락 + 학습 시간 7~10배 증가. Burst edge 1.19M개(82%)가 메시지 패싱을 지배해 RUR 신호를 희석시킴. **이 서브그래프에서 Burst edge 사용 불필요**.

**③ Edge 희소도(0.40/node)가 GNN 구조 기여를 제한**  
R-U-R edge 수가 매우 적어 대부분의 노드가 이웃 정보를 충분히 받지 못함. GNN의 구조적 이점보다 노드 자체 피처에 의존하는 결과. 더 조밀한 의미 있는 edge를 설계하거나, 완전한 MLP baseline과의 비교가 필요.

### 다른 서브그래프와의 비교 관점
- 본 서브그래프는 edge가 가장 희소한 편(0.40/node) → GNN 구조 신호 약함
- 사기 비율 16.5%로 중간 수준 → class imbalance 보통
- **결론**: 이 서브그래프에서는 edge 구성보다 identity-free 피처 품질 향상이 성능을 결정하는 핵심 변수

---

## 산출물

| 파일 | 경로 |
|------|------|
| 실험 노트북 | `notebooks/experiments/exp_b_series_youngeun.ipynb` |
| 139d 그래프 데이터 | `data/graph_data_139d.pt` |
| B-0/B-1 모델 | `outputs/models/b0_139d_rur_best.pt`, `b1_140d_rur_best.pt` |
| B-2 모델 | `outputs/models/b2_140d_rur_ts_best.pt` |
| B-3 모델 | `outputs/models/b3_140d_rur_burst_best.pt` |
| B-4 모델 | `outputs/models/b4_140d_rur_dev_best.pt` |
| B-5 모델 | `outputs/models/b5_140d_all_best.pt` |
| 통합 메트릭 | `outputs/metrics/b_series_summary_metrics.json` |

## Checklist

- [x] `random_state=42` 고정
- [x] test set은 최종 평가에만 사용
- [x] class weight 적용 (train_mask 기준)
- [x] 139d 피처 모든 통계 train mask 기준 산출 (data leakage 방지)
- [x] TF-IDF vocabulary / SVD 컴포넌트 train only fit
- [x] user_idx, prod_idx 제거 (identity 누수 제거)
- [x] 모델·메트릭·예측값 `outputs/` 저장 완료
- [x] Temperature Scaling — valid set만으로 T 선택
- [x] B-0~B-5+TS 전 실험 비교표 작성
- [x] GBM baseline (no graph) 비교 수행
