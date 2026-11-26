# PR Summary: Relation Ablation 실험 및 성능 개선 실험 정리

## 목적

각 Custom Relation이 GraphSAGE 모델 성능에 얼마나 기여하는지를 정량적으로 측정하기 위해 Ablation 실험을 수행했다.
RUR(기본 Relation) 대비 TextSim, Burst, Deviation 각각을 추가했을 때의 성능 변화를 비교하고,
Ablation 결과를 바탕으로 최고 조합에서 아키텍처 개선(max aggregation + Focal Loss)을 추가 시도했다.

최종 선택 기준은 **PR-AUC 우선**으로 둔다.

---

## 실험 설정

| 항목 | 값 |
|------|-----|
| 노트북 | `notebooks/experiments/exp_ablation_relations.ipynb` |
| 모델 | GraphSAGE (homogeneous) |
| Hidden dim | 128 |
| Dropout | 0.3 |
| Layers | 2 |
| Aggregation | `mean` (Ablation) / `max` (개선 실험) |
| Optimizer | Adam (lr=0.005, weight_decay=5e-4) |
| Max epoch | 300 |
| Early stopping patience | 30 (Δ=0.001) |
| Loss | CrossEntropyLoss (Ablation) / Focal Loss α=class_weight (개선) |
| LR 스케줄러 | ReduceLROnPlateau (개선 실험만 적용) |
| Random seed | 42 |
| 평가 지표 | PR-AUC, Macro F1 (optimal threshold 적용) |

### Edge Type 매핑 (`graph_data.pt` 기준)

| edge_type | Relation | Edge 수 (directed) | 비율 |
|-----------|----------|--------------------|------|
| 0 | RUR (같은 유저가 같은 식당에 리뷰) | 45,286 | 9.8% |
| 1 | TextSim (리뷰 텍스트 코사인 유사도 ≥ 0.85) | 3,084 | 0.7% |
| 2 | Burst (같은 날 같은 식당 리뷰) | 106,680 | 23.1% |
| 3 | Deviation (평점 편차 기반 Custom Relation) | 306,474 | 66.4% |

---

## 섹션 19 – Ablation 실험 결과

5가지 Edge 조합에 대해 GraphSAGE를 순차 학습·평가했다.

| 실험 | Edge 조합 | Edges | PR-AUC | Δ PR-AUC | Macro F1 | Δ F1 | Threshold | 학습 시간 |
|------|-----------|------:|-------:|:--------:|--------:|:----:|:---------:|--------:|
| RUR | RUR only | 45,286 | 0.3307 | baseline | 0.6330 | baseline | 0.70 | 4.8s |
| RUR+TextSim | RUR + TextSim | 48,370 | 0.3247 | −0.0060 | 0.6340 | +0.0010 | 0.70 | 4.3s |
| RUR+Burst | RUR + Burst | 151,966 | 0.3111 | −0.0196 | 0.6301 | −0.0029 | 0.75 | 5.3s |
| RUR+Deviation | RUR + Deviation | 351,760 | **0.3375** | **+0.0068** | 0.6332 | +0.0002 | 0.75 | 8.5s |
| ALL (메인) | RUR + TextSim + Burst + Deviation | 461,524 | 0.3123 | −0.0184 | 0.6262 | −0.0068 | 0.70 | 10.8s |

### Custom Relation 기여도 순위 (RUR only 대비, PR-AUC 기준)

| 순위 | Relation | Δ PR-AUC | Δ Macro F1 |
|:----:|----------|:--------:|:----------:|
| 1위 | **Deviation** | **+0.0068** | +0.0002 |
| 2위 | TextSim | −0.0060 | +0.0010 |
| 3위 | Burst | −0.0196 | −0.0029 |

---

## 섹션 23 – Ablation 결론 요약

- **Best PR-AUC**: `RUR+Deviation` → **0.3375**
- **Best Macro F1**: `RUR+TextSim` → **0.6340**
- Deviation은 edge 수 비율(66.4%)의 지배에도 불구하고 PR-AUC를 유일하게 끌어올린 Custom Relation이다.
- Burst는 노이즈 성격이 강하고 Macro F1도 하락시켜 단독 추가 효과가 가장 낮았다.
- ALL(4종 전체) 조합은 RUR 단독보다 성능이 낮았다 → Burst/TextSim이 오히려 신호를 희석시키는 것으로 판단.
- **Deviation 지배 해석**: Ablation 결과 Deviation이 유용한 신호임을 확인 → 이후 RGCN 실험에서 relation별 가중치 분리 설계의 근거로 활용.

---

## 섹션 24 – 성능 개선 실험

Ablation 최고 조합(RUR+Deviation)을 유지하면서 아키텍처·학습 설정을 개선했다.

| 항목 | 변경 내용 |
|------|----------|
| Aggregation | `mean` → `max` (Burst 노이즈 환경에서 outlier 신호 포착 목적) |
| Loss | CrossEntropyLoss → **Focal Loss** (α=class_weight, γ=2) |
| LR 스케줄러 | ReduceLROnPlateau (factor=0.5, patience=10) 추가 |

### 개선 실험 학습 경과

| Epoch | val loss | PR-AUC | Macro F1 | lr |
|------:|--------:|-------:|--------:|---:|
| 0 | 0.4273 | 0.1092 | 0.1961 | 0.00500 |
| 20 | 0.2079 | 0.2646 | 0.3337 | 0.00500 |
| 40 | 0.1932 | 0.2867 | 0.3636 | 0.00500 |
| 60 | 0.1829 | 0.2961 | 0.3958 | 0.00500 |
| 80 | 0.1754 | 0.2964 | 0.4070 | 0.00250 |
| 91 | — | — | — | Early Stop (best: epoch 61) |

### 최종 성능 비교 (test set)

| 모델 | PR-AUC | Macro F1 |
|------|-------:|--------:|
| Baseline LR | 0.3164 | 0.4111 |
| Baseline RF | 0.2986 | 0.5826 |
| GraphSAGE mean / ALL (메인) | 0.3124 | 0.6262 |
| GraphSAGE mean / RUR | 0.3307 | 0.6330 |
| GraphSAGE mean / RUR+Dev | **0.3375** | **0.6332** |
| **GraphSAGE max+Focal / RUR+Dev** | 0.3195 | 0.6286 |

### 개선 실험 해석

- `max` aggregation + Focal Loss 조합은 `mean` 대비 PR-AUC −0.0179, Macro F1 −0.0046으로 **오히려 하락**했다.
- Focal Loss의 어려운 샘플 집중이 이 데이터 분포에서는 과적합을 유도한 것으로 추정.
- 현재 **PR-AUC 기준 best는 `GraphSAGE mean / RUR+Deviation` (0.3375)** 로 확정.

---

## 결론 및 후속 과제

### 결론

Ablation 결과, Deviation이 Custom Relation 중 가장 유의미한 기여를 보였으며 `RUR+Deviation` 조합이 전체 실험 중 PR-AUC 최고(0.3375)를 기록했다. max+Focal 개선 실험은 기대치보다 낮아 mean aggregation 유지가 현재로서는 최선이다.

### 후속 과제

1. `docs/experiments_plan.md` 결과 비교 표의 Ablation 1~4 행 수기 업데이트
2. RGCN 실험에서 Deviation relation에 별도 가중치를 부여하는 설계 검토
3. Burst edge 노이즈 완화 방안 (downsample 또는 edge weight 적용) 추가 실험 고려

---

## 변경 / 추가 파일

- `notebooks/experiments/exp_ablation_relations.ipynb` — Ablation + 성능 개선 실험 노트북
- `docs/implementation_logs/exp_ablation_relations_pr.md` — 본 문서

## 주요 산출물

| 파일 | 설명 |
|------|------|
| `outputs/models/abl_1_rur_sage_best.pt` | Ablation 1: RUR only 모델 |
| `outputs/models/abl_2_rur_textsim_sage_best.pt` | Ablation 2: RUR+TextSim 모델 |
| `outputs/models/abl_3_rur_burst_sage_best.pt` | Ablation 3: RUR+Burst 모델 |
| `outputs/models/abl_4_rur_deviation_sage_best.pt` | Ablation 4: RUR+Deviation 모델 (PR-AUC best) |
| `outputs/models/abl_5_all_sage_best.pt` | Ablation 5: ALL 모델 |
| `outputs/models/improved_max_focal_sage_best.pt` | 개선 실험: max+Focal 모델 |
| `outputs/metrics/ablation_metrics.json` | Ablation 5개 실험 수치 저장 |
| `outputs/metrics/improved_metrics.json` | 개선 실험 수치 저장 |
| `outputs/figures/ablation_relations_bar.png` | Ablation 결과 막대 그래프 |
| `outputs/figures/ablation_learning_curves.png` | Ablation 5개 학습 곡선 비교 |
| `outputs/figures/improved_learning_curve.png` | 개선 실험 학습 곡선 |

---

## PR 체크리스트

- [x] RUR only baseline 실험 완료
- [x] TextSim 추가 실험 완료
- [x] Burst 추가 실험 완료
- [x] Deviation 추가 실험 완료 (PR-AUC best 확인)
- [x] ALL(4종) 실험 완료
- [x] Ablation 기여도 순위 산출 및 결론 정리
- [x] max aggregation + Focal Loss 개선 실험 완료
- [x] 모델 및 지표 파일 저장
- [x] 시각화 (막대 그래프, 학습 곡선) 저장
- [x] 결과 문서 및 implementation log 작성
- [ ] `docs/experiments_plan.md` Ablation 결과 표 업데이트
