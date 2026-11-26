# 분담 실험 2 — Heterogeneous RGCN 결과 기록 v2 (LR 튜닝 반영)

> **이전 버전**: `docs/experiments2_plan.md` (lr=0.01)  
> **변경 사항**: 피드백 반영 — LR 탐색 후 lr=0.003으로 재학습

---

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
| **상태** | 완료 ✅ (2026-05-11, LR 튜닝 반영) |

---

## 학습 설정 (v2)

| 설정 | v1 (초기) | **v2 (LR 튜닝)** | 변경 이유 |
|------|-----------|-----------------|---------|
| **lr** | 0.01 | **0.003** | LR 탐색 결과 valid PR-AUC 최고 |
| weight_decay | 5e-4 | 5e-4 | 동일 |
| Loss | CrossEntropyLoss (class_weight) | 동일 | — |
| Early stopping | patience=20, delta=0.001 | 동일 | — |
| Max epochs | 200 | 동일 | — |
| Threshold | valid Macro-F1 최적화 | 동일 | — |
| RANDOM_STATE | 42 | 동일 | — |
| hidden_dim | 128 | 동일 | — |
| dropout | 0.3 | 동일 | — |

### LR 탐색 결과 (valid PR-AUC 기준, test set 미사용)

| lr | valid PR-AUC | best epoch | time | 채택 |
|----|-------------|-----------|------|------|
| 0.01 (v1) | 0.3154 | 85 | 48.5s | — |
| 0.005 | 0.3122 | 86 | 47.2s | — |
| **0.003** | **0.3164** | **112** | **61.9s** | ✅ |
| 0.001 | 0.3112 | 193 | 90.6s | — |
| 0.0005 | 0.2946 | 199 | 91.3s | — |

→ lr을 낮출수록 수렴 epoch 증가. 0.003이 valid 기준 최고이며, 0.001 이하는 오히려 하락.

---

## 최종 결과 (test set, lr=0.003)

| 지표 | **RGCN v2 (lr=0.003)** | RGCN v1 (lr=0.01) | GraphSAGE (메인) | v2 vs SAGE |
|------|----------------------|--------------------|-----------------|-----------|
| **PR-AUC** | **0.3161** | 0.3134 | 0.3124 | **+0.0037** |
| **Macro-F1** | **0.6317** | 0.6275 | 0.6262 | **+0.0055** |
| ROC-AUC | 0.7677 | 0.7654 | 0.7726 | −0.0049 |
| Precision | 0.3221 | 0.3286 | 0.2933 | +0.0288 |
| Recall | **0.4000** | 0.3591 | 0.4791 | −0.0791 |
| Optimal Thr | 0.65 | 0.65 | 0.70 | — |
| Best Epoch | 112 | 85 | 20 | — |
| Training Time | 58.8s | 48.5s | — | — |
| 파라미터 수 | 49,410 | 49,410 | 19,842 | — |

### v2 vs v1 성능 개선

| 지표 | v1 | v2 | 개선 |
|------|----|----|------|
| PR-AUC | 0.3134 | **0.3161** | **+0.0027** |
| Macro-F1 | 0.6275 | **0.6317** | **+0.0042** |
| Recall | 0.3591 | **0.4000** | **+0.0409** ← 가장 큰 개선 |
| Precision | 0.3286 | 0.3221 | −0.0065 (trade-off) |

### Confusion Matrix (test set, thr=0.65, lr=0.003)
```
             예측: 정상(0)   예측: 사기(1)
실제: 정상(0)   7,694          926
실제: 사기(1)     660          440
```
(v1 대비: TP 395→440 +45, FN 705→660 −45)

---

## 메인과 비교 분석

### 1. PR-AUC / Macro-F1 향상 여부
- **PR-AUC**: RGCN v2 **0.3161** > GraphSAGE 0.3124 → **+0.0037 향상**
- **Macro-F1**: RGCN v2 **0.6317** > GraphSAGE 0.6262 → **+0.0055 향상**
- lr=0.003으로 Recall도 0.3591→0.4000으로 회복 (+0.0409)
- 전반적으로 v1보다 균형 잡힌 성능

### 2. Deviation edge 66.4% 지배 완화 여부
**확인됨 ✅ (lr에 무관하게 일관된 패턴)**

Layer 1 W_r Frobenius Norm:

| Relation | Edge 비율 | v1 norm | **v2 norm** | 변화 |
|----------|-----------|---------|------------|------|
| RUR | 9.8% | 7.7327 | 7.5344 | −0.20 |
| TextSim | 0.7% | 4.1000 | **5.0446** | **+0.94** ← 소수 relation 더 잘 학습 |
| Burst | 23.1% | 8.3069 | 7.8449 | −0.46 |
| **Deviation** | **66.4%** | **2.4736** | **2.7373 (최소)** | +0.26 |

→ lr=0.003에서도 Deviation이 여전히 최소 norm(2.74). **지배 억제 패턴은 lr에 무관하게 일관됨.**  
→ TextSim norm이 4.10→5.04 상승: lr 낮춤으로 소수 relation(0.7%)을 더 세밀하게 학습.

### 3. 주요 관찰

- **lr=0.003이 모든 주요 지표에서 lr=0.01보다 우수**: PR-AUC +0.0027, Macro-F1 +0.0042, Recall +0.0409
- **수렴 epoch 증가(85→112)는 성능 향상으로 이어짐**: 더 느린 학습이 더 세밀한 가중치 탐색 가능
- **피드백 타당성 입증**: RGCN(49K 파라미터)은 SAGE(19K)보다 학습 자원이 더 필요하며, lr을 낮춰야 최적 수렴 달성

---

## 산출물

| 파일 | 경로 |
|------|------|
| 학습 모델 (v2) | `outputs/models/rgcn_best.pt` (덮어쓰기) |
| 평가 지표 (v2) | `outputs/metrics/rgcn_metrics.json` (덮어쓰기) |
| 예측값 (v2) | `outputs/predictions/rgcn_test_preds.npz` (덮어쓰기) |

---

## 결과 비교 표 (전체, v2 기준)

| 실험 | 모델 | Edge | PR-AUC | Macro F1 | 비고 |
|------|------|------|--------|----------|------|
| Baseline (LR) | LR | - | 0.3164 | 0.4111 | 비그래프 |
| Baseline (RF) | RF | - | 0.2986 | 0.5826 | 비그래프 |
| 메인 (GCN) | GCN | 4종 all | 0.2595 | 0.6007 | thr=0.70, ep=20 |
| 메인 (SAGE) | GraphSAGE | 4종 all | 0.3124 | 0.6262 | thr=0.70, ep=20 |
| **분담2 (RGCN v2)** | **RGCN** | **4종 별도 W_r** | **0.3161** | **0.6317** | **thr=0.65, ep=112, lr=0.003** |
| 분담1 (GAT) | GAT | 4종 all | ? | ? | |
| Ablation 1 | SAGE | RUR | ? | ? | |
| Ablation 2 | SAGE | RUR+TextSim | ? | ? | |
| Ablation 3 | SAGE | RUR+Burst | ? | ? | |
| Ablation 4 | SAGE | RUR+Deviation | ? | ? | |

---

## 보고서 활용 포인트

| 보고서 절 | 활용 내용 |
|-----------|-----------|
| **3-2 모델 선택 이유** | RGCN이 Deviation 66.4% 지배를 구조적으로 해결 (lr에 무관하게 일관) |
| **4-2 모델 성능 결과** | PR-AUC 0.3161 / Macro-F1 0.6317 (SAGE 대비 +0.0037 / +0.0055) |
| **5 모델 기반 인사이트** | W_r norm 분포 + lr 튜닝으로 TextSim 소수 relation 학습 개선 |
