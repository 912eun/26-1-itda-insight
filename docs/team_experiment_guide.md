# 팀원 실험 가이드 — 서브그래프별 실험 계획

작성일: 2026-05-14
대상: 전체 팀원 (4명)
마감: 5/15 오후 1시 (예선 제출)

---

## 0. 이 문서의 목적

각 팀원은 본인이 만든 서브그래프 샘플링 방식에 대해, 아래 정해진 실험 조합을 수행하고 그 결과를 **보고서에 그대로 들어갈 양식**으로 정리해서 제출한다.

핵심 메시지는 다음과 같다.

> **서브그래프 샘플링 전략마다 담고 있는 사기 패턴의 종류와 밀도가 다르기 때문에, 단일 피처·엣지·모델 조합이 모든 서브그래프에 최적일 수 없다.**

각자의 실험 결과를 모아 "서브그래프별로 어떤 조합이 최적인가"를 비교하는 것이 본 보고서의 핵심이다.

---

## 1. 전체 팀원이 반드시 지켜야 할 원칙

### 1.1 공통 실험 규칙

다음 항목은 **모든 실험에서 동일하게 고정**한다.

| 항목 | 값 | 비고 |
|---|---|---|
| Train / Valid / Test 비율 | 64% / 16% / 20% | 가이드라인 80/20 규정 준수 |
| Stratified Split | 적용 (label 비율 유지) | minority class 보호 |
| random_state | 42 | 재현성 (보고서 명시 필수) |
| 기본 Relation | **R-U-R 고정** | 모든 서브그래프의 baseline edge |
| Train 기준 통계 산출 | 필수 | data leakage 방지 |
| Class weight | sklearn 'balanced' 공식 | train mask 기준만 사용 |
| Test 평가 | **단 1회만 사용** | 학습·튜닝 중 test 접근 금지 |

### 1.2 산출물 의무사항

각 실험마다 다음을 **반드시** 저장한다.

- `outputs/metrics/{exp_name}_metrics.json` — 모든 지표
- `outputs/models/{exp_name}_best.pt` — 학습된 모델 state
- `outputs/predictions/{exp_name}_test_preds.npz` — test 예측 확률 + 라벨
- `outputs/figures/training_curves_{exp_name}.png` — 학습 곡선

### 1.3 평가 지표 (필수)

| 지표 | 용도 |
|---|---|
| **PR-AUC** | 대회 필수 — 순위화 품질 (threshold 무관) |
| **Macro F1** | 대회 필수 — 분류 균형 (optimal threshold 적용) |
| ROC-AUC, Precision, Recall | 보조 — 분류 특성 분석 |
| Confusion Matrix | 보조 — FP/FN 패턴 분석 |
| Best epoch, Training time | 학습 효율성 비교 |

### 1.4 실험 진행 자유도 (중요)

위 큰 틀 안에서 다음과 같은 자유도가 있다.

**✅ 허용되는 것**
- 실험 진행 중 더 좋은 방향이 보이면 그쪽으로 이어가도 됨
- 예: TextSim threshold가 0.85에서 좋지 않으면 0.7로 시도해보는 것
- 예: 학습률 0.01에서 수렴이 빠르게 끝나면 0.005로 낮춰서 재실험
- 단, **이 경우 변경 사유와 결과를 PR 로그에 명시**할 것

**✅ 실험 중단도 허용**
- 어떤 실험에서 결과가 더 나아지지 않을 것으로 판단되면, **논리적 근거와 함께** 그 파생 실험을 중단하고 다른 실험에 시간을 투입해도 됨
- 예: "RUR + Burst에서 PR-AUC가 -0.3 급락 → Burst가 메시지 패싱 지배. 더 많은 epoch을 돌려도 회복 어려울 것으로 판단. 본 ablation은 본 결과를 마지막 수치로 기록하고 종료."
- **중단 자체가 실험 결과의 일부**이므로 보고서에 그대로 활용 가능

**❌ 허용되지 않는 것**
- random_state 변경 (재현성 깨짐)
- test set을 학습·튜닝에 사용
- R-U-R 외 다른 relation을 baseline으로 사용
- 위 산출물 4종 누락

---

## 2. 서브그래프별 담당 및 실험 목록

### 🅐 상위 13개 식당 서브그래프 — 담당: 가은 (메인)

**서브그래프 특성**
- 대형 식당 내부 혼재 구조, prod 다양성 없음(13개)
- 같은 식당 안에서 사기/정상 구분이 목표
- 노드 48,599개, 사기 11.32%, R-U-R 연결률 41.5%

**핵심 가설**
이 서브그래프에서는 같은 식당 내 **텍스트 반복 패턴(TextSim)과 극단 평점 패턴(Deviation)**이 가장 유효할 것이다. Burst는 단독으로는 노이즈로 작용할 가능성.

**피처 구성**: 75d
- TF-IDF + SVD 64d
- 기본 메타 6d: rating, review_length, word_count, month, dow, is_extreme_rating
- 집계 5d (train 기준): user_review_count, prod_review_count, prod_avg_rating, rating_deviation, review_burst_score

**실험 목록**

| 실험 ID | 모델 | Feature | Edge | 검증 포인트 |
|---|---|---|---|---|
| A-0 | GraphSAGE | 75d | R-U-R only | Baseline (이미 완료, PR-AUC 0.3307) |
| A-1 | GraphSAGE | 75d | R-U-R + TextSim | 같은 식당 내 템플릿 리뷰 포착 |
| A-2 | GraphSAGE | 75d | R-U-R + Deviation | 극단 편차 평점 포착 |
| A-3 | GraphSAGE | 75d | R-U-R + TextSim + Deviation | 두 custom edge 시너지 |
| A-4 | GraphSAGE | 75d | 4종 all | Burst 지배 문제 확인 |
| A-5 | RGCN | 75d | 4종 dict | Deviation 지배 억제 — W_r norm 분석 |

→ A-0~A-5 일부는 이미 완료. 미완료분 우선 진행.

---

### 🅑 사기 비율 균형 구간 서브그래프 — 담당: 영은

**서브그래프 특성**
- 사기 비율 4구간(40%+/20-40%/10-20%/10%미만)에서 균형 선택
- 식당 다양성과 식당 간 비교 의미 있음
- 노드 34,080개, 사기 16.5%

**핵심 가설**
식당 수준 다양성 덕분에 **Deviation(상대 편차)이 절대 극단 평점보다 더 정확한 신호**가 될 것이다. 전체 4종 엣지 조합 + Temperature Scaling이 최고 성능 예상.

**피처 구성**: 141d
- TF-IDF + SVD 128d
- 기본 메타 6d: rating, review_length, word_count, month, dow, is_extreme_rating
- 집계/의심행동 7d (train 기준): prod_avg_rating, prod_unique_users, prod_review_count, user_review_count, rating_deviation, same_day_prod_count, suspicion_score

**실험 목록**

| 실험 ID | 모델 | Feature | Edge | 검증 포인트 |
|---|---|---|---|---|
| B-0 | GraphSAGE | 75d | R-U-R only | Baseline |
| B-1 | GraphSAGE | 141d | R-U-R only | Feature 강화 단독 효과 |
| B-2 | GraphSAGE | 141d | R-U-R + TextSim | TextSim 기여 |
| B-3 | GraphSAGE | 141d | R-U-R + Burst (w=7d) | 균형 구간 Burst 효과 |
| B-4 | GraphSAGE | 141d | R-U-R + Deviation | Deviation 기여 |
| B-5 | GraphSAGE | 141d | 4종 all | 전체 조합 + Temperature Scaling 전후 |
| B-6 (선택) | RGCN | 141d | 4종 dict | Relation W_r norm 분석 |

→ B-5까지는 필수. B-6은 시간 여유 시.

---

### 🅒 의심행동 기반 Ego-Product 서브그래프 — 담당: 가은 (내 역할)

**서브그래프 특성**
- user ego 확장 + product seed 결합
- prod 1,724개, 사기 11.3%, R-U-R 연결률 55.1%
- suspicion_score 행동 신호 보유

**핵심 가설**
**user 행동 기반 피처(suspicion_score)가 edge 추가보다 큰 기여**를 할 것이다. user 중심 구조에서 R-U-R이 다른 custom edge보다 강한 신호 전달.

**피처 구성**: 141d (suspicion_score 포함)

**실험 목록**

| 실험 ID | 모델 | Feature | Edge | 검증 포인트 |
|---|---|---|---|---|
| C-0 | GraphSAGE | 141d | R-U-R only | Baseline (이미 완료, PR-AUC 0.4925) |
| C-1 | GraphSAGE | 141d (suspicion 제외) | R-U-R only | suspicion_score 단독 기여 분리 |
| C-2 | GraphSAGE | 141d | R-U-R + TextSim | TextSim 기여 |
| C-3 | GraphSAGE | 141d | R-U-R + Deviation | Deviation 기여 |
| C-4 | GraphSAGE | 141d | 4종 all | 전체 조합 |

**[내 역할 전용 추가 실험]**

| 실험 ID | 모델 | Feature | Edge | 검증 포인트 |
|---|---|---|---|---|
| **C-5 (자체 설계)** | GraphSAGE | 141d + sentiment | R-U-R + TextSim + Deviation + **R-Contradiction-R** | 평점-감성 불일치 신규 relation 효과 |
| **C-6 (이종 그래프 시도)** | HAN | 141d (이종) | Review–User–Product 이종 그래프 | 이종 그래프 효과 탐색적 시도 |

#### C-5 R-Contradiction-R 설계 세부

**정의**: 평점과 텍스트 감성 점수가 크게 어긋나는 리뷰끼리 연결 (예: 5점인데 부정적 감성, 1점인데 긍정적 감성)

**구현 절차**:
1. VADER 또는 다른 감성 분석 모델로 각 리뷰의 sentiment_score 산출 (-1 ~ +1)
2. `contradiction_score = |normalized_rating - sentiment_score|` 계산
   - normalized_rating = (rating - 3) / 2 (즉 1점=-1, 5점=+1로 정규화)
3. 전체 데이터에서 contradiction_score 분포 확인 → threshold 결정 (예: 상위 10%)
4. **검증**: 평점과 감성 점수 간 상관관계 분석
   - 정상 리뷰는 양의 상관 (높은 평점 = 긍정 감성) 기대
   - 사기 리뷰는 상관관계 약화 가능성 기대
   - Pearson/Spearman 상관계수로 정상/사기 그룹 간 차이 검증
5. **edge 생성 기준**: 같은 prod_id + 둘 다 contradiction_score ≥ threshold
6. **검증 지표** (다른 relation과 동일):
   - Edge 수, Homophily ratio, FF ratio
   - 베이스라인(11.3% 사기 비율의 제곱 ≈ 1.28%)보다 FF 비율이 유의하게 높아야 채택

**채택 결정 흐름**:
- FF ratio ≥ 5% AND Homophily ≥ 60% → 채택 → C-5 실험 진행
- 위 기준 미달 → R-Contradiction-R 제외, C-5 실험 생략 후 보고서에 "검증 결과 신호 약함으로 제외"로 정직하게 서술

#### C-6 HAN 이종 그래프 시도

**목적**: 이종 그래프(Heterogeneous Graph) 도입 효과의 탐색적 검증. 성능 향상이 목적이 아니라 **시도 자체가 창의성 점수에 기여**.

**노드 타입**: Review, User, Product (3개)

**엣지 타입**:
- Review → User (작성자 관계)
- Review → Product (대상 관계)
- User → Product (User가 Product에 리뷰한 관계)

**모델**: HAN (Heterogeneous Attention Network) — meta-path 기반

**Meta-path 후보**:
- Review-User-Review (R-U-R와 동일하지만 이종 표현)
- Review-Product-Review (같은 식당 리뷰 연결)

**진행 자유도**: 시간 부족하면 모델 구축까지만 하고 "기본 학습 결과" 단계에서 멈춰도 됨. 학습 곡선과 1차 평가 결과만 보고서에 첨부.

---

### 🅓 Co-review Biclique 서브그래프 — 담당: 영현

**서브그래프 특성**
- Jaccard 유사도 기반 공동 리뷰 클러스터 + 캠페인 윈도우
- 조직적 리뷰어 10,193명, prod 409개, 사기 17.17%
- R-U-R 연결률 92.0%, isolated 7.97%

**핵심 가설**
R-U-R 연결성이 92%로 매우 높아 **R-U-R만으로도 강한 신호**. Custom edge 추가의 한계 수익(marginal gain)이 다른 서브그래프보다 작을 것. 단, TextSim은 캠페인 내 템플릿 공유 패턴을 추가로 포착할 수 있음.

**피처 구성**: 141d

**실험 목록**

| 실험 ID | 모델 | Feature | Edge | 검증 포인트 |
|---|---|---|---|---|
| D-0 | GraphSAGE | 141d | R-U-R only | Baseline (이미 완료, PR-AUC 0.7458) |
| D-1 | GraphSAGE | 141d | R-U-R + TextSim | 캠페인 내 템플릿 공유 |
| D-2 | GraphSAGE | 141d | R-U-R + Burst (w=7d) | 캠페인 윈도우와 Burst 중복 여부 |
| D-3 | GraphSAGE | 141d | R-U-R + Deviation | 캠페인 내 극단 평점 |
| D-4 | GraphSAGE | 141d | 4종 all | R-U-R 우위 유지 여부 |
| D-5 (선택) | RGCN | 141d | 4종 dict | R-U-R W_r가 가장 강한지 확인 |

→ D-4까지는 필수. D-5는 시간 여유 시.

---

### 🅔 Fraud-aware Ego 서브그래프 — 담당: 지윤

**서브그래프 특성**
- 사기 seed + 동일 user/prod/시간 확장 + matched normal
- 노드 49,366개, 사기 27.91% (가장 높음)
- isolated 7.97%로 매우 낮음

**핵심 가설**
높은 사기 비율로 baseline 성능 자체가 높으나, **matched normal의 hard negative 구분이 핵심 과제**. Feature 정교화가 edge 추가보다 큰 기여를 할 것.

**피처 구성**: 141d (seed 거리 피처 가능 시 추가)

**실험 목록**

| 실험 ID | 모델 | Feature | Edge | 검증 포인트 |
|---|---|---|---|---|
| E-0 | GraphSAGE | 141d | R-U-R only | Baseline (이미 완료, PR-AUC 0.8003) |
| E-1 | GraphSAGE | 141d (suspicion 제거) | R-U-R only | suspicion_score 없이 성능 — leakage 검증 |
| E-2 | GraphSAGE | 141d | R-U-R + TextSim | matched normal vs 진짜 사기 텍스트 차이 |
| E-3 | GraphSAGE | 141d | R-U-R + Deviation | matched normal 구분에 Deviation 유효한지 |
| E-4 | GraphSAGE | 141d | 4종 all | 전체 조합 (과적합 주의) |

→ **E-1은 반드시 진행**. suspicion_score가 label 기반 정보를 우회적으로 담고 있을 가능성이 있어, 이를 검증하는 것이 보고서 신뢰성에 핵심.

---

## 3. 결과 정리 양식 (보고서 그대로 들어감)

각 팀원은 본인 서브그래프 실험을 마친 후, 아래 양식을 그대로 채워서 제출한다.

### 양식 시작 ───────────────────────────────────

## [서브그래프 이름] 실험 결과

**담당**: [이름]
**서브그래프 특성**: 노드 수, 사기 비율, R-U-R 연결률 등 핵심 수치
**핵심 가설**: 사전에 세운 가설 1~2줄

### 3-1. 실험별 성능 비교 표

| 실험 ID | 모델 | Feature | Edge 구성 | PR-AUC | Macro F1 | ROC-AUC | Precision | Recall | Best Epoch | 학습 시간 |
|---|---|---|---|---|---|---|---|---|---|---|
| (각 실험 결과를 한 행씩 채움) | | | | | | | | | | |

### 3-2. 최고 성능 조합

**채택 조합**: [모델] + [Feature] + [Edge 구성]
**PR-AUC**: 0.XXXX / **Macro F1**: 0.XXXX

Confusion Matrix:
```
             예측: 정상(0)  예측: 사기(1)
실제: 정상(0)    XXX           XXX
실제: 사기(1)    XXX           XXX
```

### 3-3. 실험별 해석

각 실험에 대해 다음 형식으로 1~2 문단씩 작성:

- **실험 ID**: 어떤 가설을 검증한 실험인가
- **결과 수치**: PR-AUC와 Macro F1 변화량
- **해석**: 왜 이런 결과가 나왔는가 (서브그래프 특성과 연결)

### 3-4. 가설 검증 결과

사전 가설이 맞았는지 / 틀렸는지 / 부분적으로 맞았는지 정직하게 서술.
- 맞았다면: 왜 맞았는지 (서브그래프 특성과 일치하는 부분)
- 틀렸다면: 왜 예상과 달랐는지, 다른 원인은 무엇이었는지

### 3-5. 중단/변경된 실험이 있다면

- 어떤 실험을 어떤 근거로 중단했는지
- 어떤 실험을 어떤 방향으로 변경했는지
- 그 의사결정의 결과

### 3-6. 본 서브그래프에서의 인사이트

- 이 서브그래프 특성에 맞는 최적 조합은 무엇인가
- 다른 서브그래프와의 차별점은 무엇인가
- 실무적으로 이 결과가 의미하는 바

### 양식 끝 ───────────────────────────────────

---

## 4. 최종 통합 (보고서 작성용)

각자 위 양식대로 제출하면, 메인 담당자(가은)가 다음을 통합한다.

1. **서브그래프 간 비교표** — 각 서브그래프의 최고 성능 조합을 한 표로
2. **메타 인사이트** — "어떤 서브그래프 특성이 어떤 모델·엣지 조합과 잘 맞는가"의 패턴 도출
3. **최종 채택 모델** — 5개 서브그래프 중 가장 우수한 조합을 본 보고서의 메인 모델로 선정

---

## 5. 진행 자유도 재강조

> **이 큰 틀 안에서 실험을 진행하다가 더 좋은 방향이 보이면 그 방향으로 이어가도 된다.**
>
> 예: hidden_dim 128에서 결과가 좋지 않으면 64나 256으로 시도, learning rate 조정, dropout 0.3에서 0.5로 변경 등.

> **반대로, 어떤 실험에서 더 이상 결과가 나아지지 않을 것 같다는 판단이 들면, 그 논리적 근거와 함께 파생된 실험은 중단하고 다른 실험을 시도해도 된다.**
>
> 예: "RUR+Burst 단독 추가 시 PR-AUC -0.3 급락 → Burst가 메시지 패싱 지배. epoch을 늘려도 회복 어려울 것으로 판단하여 본 단일 ablation은 종료하고 4종 all 조합으로 이동."

**중단도 결과의 일부**이며, 그 논리적 근거가 보고서 점수에 직접 기여한다.

---

## 6. 마감 및 제출

- **각자 실험 결과 양식 제출**: 5/15 오전 9시까지
- **메인 담당자 통합 및 보고서 작성**: 5/15 오전 9시 ~ 오후 1시
- **최종 예선 제출**: 5/15 오후 1시

문제 발생 시 즉시 공유. 막히는 실험이 있으면 30분 이상 붙잡지 말고 다른 실험으로 이동.
