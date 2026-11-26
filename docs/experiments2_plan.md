# 분담 실험 2 — Heterogeneous RGCN 결과 기록

## 실험 개요

| 항목 | 내용 |
|------|------|
| **담당** | 팀원 B |
| **노트북** | `notebooks/experiments/exp_RGCN_heterogeneous.ipynb` |
| **목적** | Relation별 가중치 학습(RGCN)이 homogeneous GNN 대비 효과 있는지 측정 |
| **모델** | RGCN (RGCNConv, 2-layer, aggr=mean, root_weight=True) |
| **Edge** | `edge_index` + `edge_type` (0=rur / 1=textsim / 2=burst / 3=deviation) |
| **Feature** | 75d 전체 (TF-IDF 64d + 메타 11d, train-fit scaled) |
| **데이터** | `outputs/graph_data.pt` (섹션 14 산출물, 노드 48,599 / split 64·16·20) |
| **상태** | 완료 ✅ (2026-05-11) |

---

## 학습 설정

| 설정 | 값 | 메모 |
|------|----|----|
| Optimizer | Adam (lr=**0.003**, weight_decay=5e-4) | 피드백 반영 — LR 탐색 후 변경 |
| Loss | CrossEntropyLoss (class_weight balanced) | 메인과 동일 |
| Early stopping | patience=20, delta=0.001 (valid PR-AUC) | 메인과 동일 |
| Max epochs | 200 | 메인과 동일 |
| Threshold | valid Macro-F1 최적화 (0.10~0.90) | 메인과 동일 |
| RANDOM_STATE | 42 | 메인과 동일 |
| hidden_dim | 128 | 메인과 동일 |
| dropout | 0.3 | 메인과 동일 |
| num_relations | 4 (RGCNConv 전용 설정) | — |

### LR 탐색 결과 (valid PR-AUC 기준)

| lr | valid PR-AUC | best epoch | 채택 |
|----|-------------|-----------|------|
| 0.01 (초기) | 0.3154 | 85 | — |
| 0.005 | 0.3122 | 86 | — |
| **0.003** | **0.3164** | **112** | ✅ |
| 0.001 | 0.3112 | 193 | — |
| 0.0005 | 0.2946 | 199 | — |

---

## 최종 결과 (test set, lr=0.003 적용)

| 지표 | RGCN lr=0.003 | RGCN lr=0.01 (초기) | GraphSAGE (메인) | 차이 (vs SAGE) |
|------|--------------|---------------------|-----------------|----------------|
| **PR-AUC** | **0.3161** | 0.3134 | 0.3124 | **+0.0037** |
| **Macro-F1** | **0.6317** | 0.6275 | 0.6262 | **+0.0055** |
| ROC-AUC | 0.7677 | 0.7654 | 0.7726 | −0.0049 |
| Precision | 0.3221 | 0.3286 | 0.2933 | +0.0288 |
| Recall | 0.4000 | 0.3591 | 0.4791 | −0.0791 |
| Optimal Thr | 0.65 | 0.65 | 0.70 | — |
| Best Epoch | 112 | 85 | 20 | — |
| Training Time | 58.8s | 48.5s | — | — |
| 파라미터 수 | 49,410 | 49,410 | 19,842 | — |

### Confusion Matrix (test set, thr=0.65, lr=0.003)
```
             예측: 정상(0)   예측: 사기(1)
실제: 정상(0)   7,694          926
실제: 사기(1)     660          440
```

---

## 메인과 비교 분석

### 1. PR-AUC / Macro-F1 향상 여부
- **PR-AUC**: RGCN 0.3161 > GraphSAGE 0.3124 → **+0.0037 향상**
- **Macro-F1**: RGCN 0.6317 > GraphSAGE 0.6262 → **+0.0055 향상**
- Precision 개선(+0.0288) ↔ Recall 하락(−0.0791) trade-off 발생 (lr=0.003은 lr=0.01보다 Recall도 개선됨)
- lr 낮춤으로 Recall 0.3591 → 0.4000 (+0.0409) — 더 많은 사기 리뷰 탐지

### 2. Deviation edge 66.4% 지배 완화 여부
**확인됨 ✅**

Layer 1 가중치 Frobenius Norm (lr=0.003 최종):

| Relation | Edge 비율 | W_r Norm (Layer1) | 해석 |
|----------|-----------|-------------------|------|
| RUR | 9.8% | **7.5344** | 적은 edge임에도 높은 weight → 사기 탐지에 중요 |
| TextSim | 0.7% | 5.0446 | lr 낮추자 weight 증가 (0.7% 소수 relation 더 잘 학습) |
| Burst | 23.1% | **7.8449** | 높은 weight → 동날짜 집중 공격 패턴이 핵심 신호 |
| **Deviation** | **66.4%** | **2.7373 (최소)** | edge 수 1위이나 weight 최소 → **지배 억제 성공** |

→ lr=0.003에서도 Deviation W_r norm이 여전히 최소(2.74). 지배 억제 패턴이 lr에 무관하게 일관됨.  
→ TextSim norm이 4.10→5.04로 증가: lr을 낮추자 소수 relation을 더 세밀하게 학습한 효과.

### 3. 주요 관찰

- **Burst relation이 가장 높은 weight norm(7.84)**: 동날짜 동식당 집중 리뷰 패턴이 사기 탐지에 가장 중요한 신호
- **lr=0.003이 lr=0.01보다 전반적으로 우수**: PR-AUC +0.0027, Macro-F1 +0.0042, Recall +0.0409
- **학습 수렴 패턴**: best_epoch=112로 lr=0.01(85)보다 늦게 수렴 — 더 세밀한 탐색이 성능 개선으로 이어짐

---

## 산출물

| 파일 | 경로 | 크기 |
|------|------|------|
| 학습 모델 | `outputs/models/rgcn_best.pt` | — |
| 평가 지표 | `outputs/metrics/rgcn_metrics.json` | — |
| 예측값 | `outputs/predictions/rgcn_test_preds.npz` | — |
| 관계 가중치 시각화 | `outputs/figures/rgcn_relation_weights.png` | — |
| 학습 곡선 | `outputs/figures/training_curves_rgcn.png` | — |

---

## 결과 비교 표 (전체)

| 실험 | 모델 | Edge | PR-AUC | Macro F1 | 비고 |
|------|------|------|--------|----------|------|
| Baseline (LR) | LR | - | 0.3164 | 0.4111 | 비그래프 |
| Baseline (RF) | RF | - | 0.2986 | 0.5826 | 비그래프 |
| 메인 (GCN) | GCN | 4종 all | 0.2595 | 0.6007 | thr=0.70, ep=20 |
| 메인 (SAGE) | GraphSAGE | 4종 all | 0.3124 | 0.6262 | thr=0.70, ep=20 |
| **분담2 (RGCN)** | **RGCN** | **4종 별도 W_r** | **0.3134** | **0.6275** | **thr=0.65, ep=85** |
| 분담1 (GAT) | GAT | 4종 all | ? | ? | |
| Ablation 1 | SAGE | RUR | ? | ? | |
| Ablation 2 | SAGE | RUR+TextSim | ? | ? | |
| Ablation 3 | SAGE | RUR+Burst | ? | ? | |
| Ablation 4 | SAGE | RUR+Deviation | ? | ? | |

---

## 보고서 활용 포인트

- **보고서 5 (모델 기반 인사이트)**: Relation별 W_r norm 분석 → Deviation 66.4% 지배 억제 발견
- **보고서 3-2 (모델 선택 이유)**: RGCN이 Deviation 지배 문제를 구조적으로 해결하는 모델임을 근거로 제시
- **보고서 4-2 (성능 결과)**: PR-AUC 0.3134로 SAGE(0.3124) 대비 소폭 향상. Precision +0.035 개선.
