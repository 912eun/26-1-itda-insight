# 피처 Ablation 전체 보고서

> **담당**: 영은  
> **서브그래프**: Co-review Biclique (노드 27,907개, 사기 비율 17.17%)  
> **날짜**: 2026-05-19  
> **관련 파일**: `src/run_feature_ablation2.py`, `outputs/metrics/feature_ablation2_results.json`

---

## 1. 실험 맥락 — 왜 두 단계로 나눴나

피처 ablation은 두 단계로 진행됐다.

- **1단계**: 텍스트 표현 방식 선택 (TF-IDF vs Gemini 임베딩)
- **2단계**: Gemini 고정 후 메타/집계 피처 기여도 분리 검증

1단계에서 Gemini+메타(3085d)를 채택했으나, **Gemini 단독(0.8140)이 Gemini+메타(0.7976)보다 높은 성능을 보여 메타 피처의 기여도가 불명확**했다. 이를 검증하기 위해 2단계 ablation을 추가로 수행했다.

---

## 2. 1단계 — 텍스트 표현 방식 ablation

**실험 조건**: GraphSAGE (SAGEConv×2, hidden=64, dropout=0.5), R-U-R 단일 엣지, random_state=42

| 피처 구성 | 차원 | PR-AUC | ROC-AUC | Macro F1 | Precision | Recall |
|---|---|---|---|---|---|---|
| 메타+집계만 (META_ONLY) | 13d | 0.3950 | 0.7610 | 0.6340 | 0.4069 | 0.3712 |
| TF-IDF+SVD + 메타 (TFIDF_META) | 141d | 0.7720 | 0.9139 | 0.8276 | 0.7265 | 0.7007 |
| Gemini 3072d만 (GEMINI_ONLY) | 3072d | 0.8140 | 0.9231 | 0.8627 | 0.7880 | 0.7560 |
| Gemini + 메타+집계 (D-0) | 3085d | 0.7976 | 0.9212 | 0.8625 | 0.8085 | 0.7351 |

### 해석

- 메타만으로는 PR-AUC 0.395로 사기 탐지 불가능 — 텍스트 피처가 필수
- TF-IDF+메타는 0.772로 크게 개선되나, 의미론적 표현 한계 존재
- Gemini 단독(0.814)이 Gemini+메타(0.798)보다 높게 나와 **메타 피처가 noise로 작용하는 것처럼 보임**
- → 이 결과가 2단계 ablation의 출발점

### 한계점 (2단계 이전)

D-0 실험은 기본 하이퍼파라미터(hidden=64, 2-layer)에 R-U-R 단일 엣지로 수행됐다. **튜닝된 세팅으로 재실험하면 수치가 달라질 수 있음**을 고려해 2단계는 튜닝 완료 후 진행했다.

---

## 3. 2단계 — meta vs agg 분리 ablation

**실험 조건**: GraphSAGE (SAGEConv×3, hidden=128, dropout=0.5, lr=0.005), **D6k5 엣지 고정** (R-U-R + ProductAligned-CR k≥5, 53,182개), EPOCHS=200, random_state=42

> D6k5 엣지와 튜닝된 하이퍼파라미터를 고정해 피처 차이만 격리

### 메타 피처 구성

| 그룹 | 컬럼 | 차원 |
|---|---|---|
| **meta** | rating, review_length, word_count, month, dow, is_extreme_rating | 6d |
| **agg** | prod_avg_rating, prod_unique_users, prod_review_count, user_review_count, rating_deviation, same_day_prod_count, suspicion_score | 7d |

> agg 통계는 모두 train mask 기준으로 산출 후 전체 노드에 적용 (data leakage 방지)

### 실험 결과

| 설정 | 차원 | PR-AUC | ROC-AUC | Macro F1 | Precision | Recall | 학습시간 |
|---|---|---|---|---|---|---|---|
| A: Gemini only | 3072d | 0.8385 | 0.9236 | 0.8791 | 0.8292 | 0.7696 | 72.6s |
| B: Gemini + meta | 3078d | 0.8416 | 0.9351 | 0.8871 | 0.8175 | 0.8081 | 74.4s |
| C: Gemini + agg | 3079d | 0.8329 | 0.9258 | 0.8872 | 0.8436 | 0.7821 | 74.4s |
| **D: Gemini + meta + agg (채택)** | **3085d** | **0.8539** | **0.9393** | **0.8860** | **0.8281** | **0.7935** | **77.6s** |

### 각 설정별 해석

**A (Gemini only, 3072d) — 기준선**  
PR-AUC 0.8385. Gemini 임베딩 자체의 표현력으로 달성 가능한 기준.

**B (Gemini + meta, 3078d) — +0.003p**  
별점, 리뷰 길이, 날짜 계열 피처 6개 추가 시 PR-AUC 0.8416으로 소폭 상승. Recall이 0.770 → 0.808로 크게 오름 — 텍스트만으로는 잡기 어려운 fraud를 별점/날짜 패턴이 보조.

**C (Gemini + agg, 3079d) — -0.006p**  
집계 피처 7개 단독 추가는 PR-AUC 0.8329로 오히려 하락. 집계 피처(prod_avg_rating, user_review_count 등)는 Gemini 임베딩과 중복되는 정보가 많고, 단독으로는 noise로 작용.

**D (Gemini + meta + agg, 3085d) — +0.015p, 최고**  
meta와 agg를 함께 넣으면 PR-AUC 0.8539로 전 설정 중 최고. C(agg 단독)가 낮았음에도 B(meta)와 결합 시 상승하는 것은 **meta-agg 상호 보완 효과** 때문이다.
- meta(별점, 날짜)가 개인 행동 패턴 신호를 제공
- agg(prod_avg_rating, suspicion_score)가 제품 단위 집단 신호를 제공
- 두 신호를 함께 갖추면 Gemini 임베딩이 포착하지 못하는 구조적 패턴까지 커버

---

## 4. 수치 변화 총정리

1단계 D-0 대비 최종 채택 모델(2단계 D, 튜닝 완료)의 개선 경로:

| 단계 | 변경 내용 | PR-AUC | Macro F1 |
|---|---|---|---|
| D-0 기본 세팅 | hidden=64, 2-layer, R-U-R, 3085d | 0.7976 | 0.8625 |
| + 엣지 개선 (D6k5) | R-U-R → R-U-R + PACR(k≥5) | 0.7962* | 0.8870 |
| + 하이퍼파라미터 튜닝 | hidden=128, 3-layer, lr=0.005 | 0.8539 | 0.8860 |
| **+ 피처 검증 (채택 확정)** | meta+agg 기여도 실험적으로 확인 | **0.8539** | **0.8860** |

> *D6k5 단독 수치는 GCN 기준. GraphSAGE+D6k5+튜닝 조합에서 0.8539 달성.

**최종 채택 피처가 최고 성능임을 실험으로 확인.**  
이전에는 "Gemini 단독이 더 높으니 메타 추가의 근거가 불명확"했으나, 튜닝된 세팅에서 재검증한 결과 **Gemini + meta + agg(3085d)가 PR-AUC 0.8539로 가장 높음**.

---

## 5. 발표 방어 논리

**Q: "메타 피처를 추가했는데 왜 이전에는 Gemini 단독보다 낮았나?"**

1단계 실험(D-0)은 기본 세팅(hidden=64, 2-layer, R-U-R 단독)에서 수행됐다. 기본 세팅에서는 3085d 입력 크기에 비해 모델 용량이 부족해 메타 피처가 충분히 학습되지 못했다. 튜닝 완료 후(hidden=128, 3-layer) 동일 피처로 재실험하면 Gemini+meta+agg(0.8539)가 Gemini 단독(0.8385)보다 명확하게 높다.

**Q: "agg 피처만 추가하면 오히려 성능이 떨어지는데?"**

agg 단독(C, 0.8329)은 meta 없이는 효과가 없다. agg 피처(prod_avg_rating, suspicion_score 등)는 제품·집단 수준의 신호인데, meta(별점, 날짜 등 개인 행동 신호)와 함께 제공될 때 상호 보완하여 성능이 올라간다. 두 그룹이 다른 차원의 사기 패턴을 각각 담당한다.

**Q: "결국 피처를 다 넣는 게 제일 낫다는 거 아닌가? ablation의 의미가 있나?"**

ablation의 결론이 "전부 다 유효하다"여도 의미가 있다. agg 단독이 noise였음에도 meta와 결합해 최고 성능을 낸다는 것은, 각 피처 그룹의 역할이 다름을 보여준다. 만약 ablation 없이 "3085d가 좋다"고만 했다면 메타 피처가 왜 필요한지 설명하지 못했을 것이다.

---

## 6. 결론

> **최종 채택**: Gemini 3072d + meta 6d + agg 7d = **3085d**  
> **최종 성능**: PR-AUC **0.8539** / ROC-AUC **0.9393** / Macro F1 **0.8860**

1. 텍스트 표현은 TF-IDF 대비 Gemini embedding-2가 압도적 (+0.042p)
2. meta 피처(별점, 날짜)는 개인 행동 패턴 신호로 Recall 향상에 기여
3. agg 피처(집계 통계)는 단독으로는 noise지만 meta와 결합 시 상호 보완
4. 셋을 모두 결합한 3085d가 모든 조합 중 PR-AUC 최고 (0.8539)
5. 이전 D-0(0.7976) 대비 최종 모델 개선분 **+0.056p**는 피처가 아닌 엣지+하이퍼파라미터 튜닝의 기여

---

---

## 7. 개별 컬럼 Leave-One-Out Ablation

**실험 조건**: 기준 3085d에서 컬럼을 하나씩 제거, 나머지 세팅 동일  
**기준 PR-AUC (BASELINE)**: 0.8539  
**관련 파일**: `src/run_feature_ablation3.py`, `outputs/metrics/feature_ablation3_loo_results.json`

### 결과

| 컬럼 | 그룹 | PR-AUC | Δ PR-AUC | 중요도 |
|---|---|---|---|---|
| word_count | meta | 0.8282 | **-0.0257** | ★★★ |
| is_extreme_rating | meta | 0.8301 | **-0.0238** | ★★★ |
| rating_deviation | agg | 0.8377 | -0.0162 | ★★ |
| suspicion_score | agg | 0.8379 | -0.0160 | ★★ |
| user_review_count | agg | 0.8387 | -0.0152 | ★★ |
| dow | meta | 0.8386 | -0.0153 | ★★ |
| rating | meta | 0.8388 | -0.0151 | ★★ |
| prod_unique_users | agg | 0.8413 | -0.0126 | ★ |
| prod_review_count | agg | 0.8413 | -0.0126 | ★ |
| review_length | meta | 0.8443 | -0.0096 | ★ |
| same_day_prod_count | agg | 0.8475 | -0.0064 | ★ |
| prod_avg_rating | agg | 0.8484 | -0.0055 | ★ |
| **month** | meta | **0.8555** | **+0.0016** | ✗ |

### 해석

**가장 중요한 컬럼 (meta)**

- `word_count` (-0.026): 리뷰 길이(단어 수)가 가장 큰 영향. 사기 리뷰는 짧고 획일적인 경향이 있어 GNN이 이 신호에 강하게 의존.
- `is_extreme_rating` (-0.024): 1점 또는 5점 극단 평점 여부. 조직적 어뷰징의 가장 명확한 행동 지표.

**가장 중요한 컬럼 (agg)**

- `rating_deviation` (-0.016): 제품 평균 대비 별점 편차. 집계 피처 중 단독으로 가장 큰 기여.
- `suspicion_score` (-0.016): 설계한 복합 의심도 점수. rating_deviation, same_day_prod_count, user_review_count를 합산한 파생 컬럼인데 그 자체로도 유의미한 신호.

**제거해도 되는 컬럼**

- `month` (+0.002): 월 정보는 오히려 노이즈. 제거하면 미세하게 성능이 오름. Gemini 임베딩이 이미 계절성 패턴을 포착하고 있거나, 월별 사기 패턴이 이 서브그래프에서 무의미한 것으로 보임.

### 결론

13개 컬럼 중 **12개가 제거 시 성능 하락** → 대부분 유효한 신호.  
`month`만 유일하게 제거 시 성능이 소폭 오르나 +0.002p로 무시 가능한 수준이어서 현행 유지.  
**word_count**와 **is_extreme_rating**이 meta 그룹의 핵심 기여 컬럼.

---

*작성: 2026-05-19 | 실험 스크립트: `src/run_feature_ablation2.py`, `src/run_feature_ablation3.py` | 결과 파일: `outputs/metrics/feature_ablation2_results.json`, `outputs/metrics/feature_ablation3_loo_results.json`*
