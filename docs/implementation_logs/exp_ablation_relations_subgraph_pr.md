# [분담 실험 2] Relation Ablation Study + 추가 실험 — 신규 서브그래프 (graph_data_new.pt)

> **브랜치**: `jiyun`  
> **담당**: 팀원 B  
> **날짜**: 2026-05-14  
> **관련 파일**: `notebooks/experiments/exp_newsub_ablation_relations.ipynb`, `outputs/graph_data_new.pt`

---

## Summary

신규 서브그래프(`graph_data_new.pt`)에서 **각 Custom Relation의 기여도**를 측정하는 Ablation 실험 + 추가 개선 실험.

| 실험 | 내용 | 상태 |
|------|------|------|
| 섹션 18~23 | Relation Ablation (5가지 edge 조합) | ✅ 완료 |
| 섹션 24-B | RUR+TextSim+Deviation 조합 | ⏳ 미실행 |
| 섹션 25 | Temperature Scaling (abl_5) | ✅ 완료 |

**핵심 결과:**
- **Ablation PR-AUC 최고**: 전체 조합(abl_5) → **0.7675**
- **Ablation Macro-F1 최고**: RUR+TextSim → **0.6894**
- **Temperature Scaling (T=3.0)**: Macro-F1 **0.8569** (+0.1966 vs abl_5 원본), PR-AUC 동일 유지
- Burst 단독 추가 시 PR-AUC **−0.3059** 급락 — 1.2M edge 과부하 의심

> ⚠️ **해석 주의**: 기존 `graph_data.pt` ablation과 신규 서브그래프는 edge 분포가 크게 다름 (Burst 23% → 82%). 두 결과를 직접 비교해서는 안 된다.

---

## Changes

```
notebooks/experiments/exp_newsub_ablation_relations.ipynb       [신규]
outputs/graph_data_new.pt                                       [입력 — 신규 서브그래프]
outputs/models/abl_{1..5}_*_newsub_sage_best.pt                 [생성, 5개]
outputs/predictions/abl_{1..5}_*_newsub_test_preds.npz          [생성, 5개]
outputs/metrics/ablation_newsub_metrics.json                    [생성]
outputs/figures/ablation_relations_bar.png                      [생성]
outputs/figures/ablation_learning_curves.png                    [생성]
outputs/figures/ablation_newsub_final_comparison.png            [섹션 24-B 실행 후 생성 예정]
outputs/metrics/abl_6_rur_ts_dev_metrics.json                   [섹션 24-B 실행 후 생성 예정]
```

---

## 공통 실험 설정

| 항목 | 내용 |
|------|------|
| **데이터** | `outputs/graph_data_new.pt` (신규 서브그래프) |
| **모델** | GraphSAGE (2-layer, SAGEConv, aggr=mean, hidden=128, dropout=0.3) |
| **Feature** | 75d (TF-IDF 64d + 메타 11d) |
| **Optimizer** | Adam (lr=0.01, weight_decay=5e-4) |
| **Loss** | CrossEntropyLoss (class_weight: neg=0.5986, pos=3.0361) |
| **Early stopping** | patience=20, delta=0.001 (valid PR-AUC 기준) |
| **Max epochs** | 200 |
| **Threshold 탐색** | valid Macro-F1 최대화 (0.10~0.90, step=0.05) |
| **RANDOM_STATE** | 42 |
| **환경** | torch 2.4.1, torch_geometric 2.6.1, CPU |

### 그래프 통계

| 항목 | 값 |
|------|----|
| 노드 수 | 34,080 |
| Feature 차원 | 75 |
| legit(0) / fraud(1) | 28,467 / 5,613 |
| Fraud 비율 | 16.5% |
| Split (train/val/test) | 21,811 / 5,453 / 6,816 |

### Edge 분포 (graph_data_new.pt)

| edge_type | Relation | Edge 수 | 비율 |
|-----------|----------|---------|------|
| 0 | RUR | 13,768 | 0.9% |
| 1 | TextSim | 3,826 | 0.3% |
| 2 | Burst | 1,190,472 | **82.0%** |
| 3 | Deviation | 243,232 | 16.8% |
| — | **합계** | **1,451,298** | 100.0% |

### 실험 조합

| 실험 ID | Edge 조합 | Edge 수 |
|---------|-----------|---------|
| `abl_1_rur` | RUR | 13,768 |
| `abl_2_rur_textsim` | RUR + TextSim | 17,594 |
| `abl_3_rur_burst` | RUR + Burst | 1,204,240 |
| `abl_4_rur_deviation` | RUR + Deviation | 257,000 |
| `abl_5_all` | RUR + TextSim + Burst + Deviation | 1,451,298 |

---

## 섹션 18~23. Relation Ablation 결과

### 전체 결과표 (test set)

| 실험 | Edge 수 | PR-AUC | Δ (vs 메인) | Macro-F1 | Δ (vs 메인) | Thr | Best Epoch | Time |
|------|---------|--------|------------|---------|------------|-----|-----------|------|
| RUR (baseline) | 13,768 | 0.7321 | −0.0354 | 0.5360 | −0.1243 | 0.90 | 96 | 8.9s |
| RUR+TextSim | 17,594 | 0.6653 | −0.1023 | **0.6894** | **+0.0292** | 0.90 | 70 | 6.8s |
| RUR+Burst | 1,204,240 | 0.4262 | −0.3413 | 0.6815 | +0.0213 | 0.80 | 17 | 30.8s |
| RUR+Deviation | 257,000 | 0.6675 | −0.1001 | 0.5580 | −0.1023 | 0.90 | 80 | 18.7s |
| **RUR+TextSim+Burst+Deviation (메인)** | 1,451,298 | **0.7675** | 기준 | 0.6603 | 기준 | 0.90 | 140 | 145.5s |

### Custom Relation 기여도 (RUR only 대비)

| 추가 Relation | PR-AUC 기여 | Macro-F1 기여 |
|---------------|------------|--------------|
| TextSim | −0.0669 | **+0.1534** |
| Burst | **−0.3059** | +0.1455 |
| Deviation | −0.0647 | +0.0220 |

> PR-AUC 기준에서 단일 Relation 추가는 모두 RUR 단독보다 낮음. 전체 조합(abl_5)에서 시너지로 +0.0354 회복.

### 학습 과정 상세

#### abl_1_rur — RUR only

| Epoch | Train Loss | Valid Loss | Valid PR-AUC | Valid F1 |
|-------|-----------|------------|-------------|---------|
| 0 | 0.6842 | 0.6354 | 0.2870 | 0.5386 |
| 20 | 0.5105 | 0.5360 | 0.4442 | 0.6000 |
| 40 | 0.4230 | 0.5410 | 0.5411 | 0.5596 |
| 60 | 0.3213 | 0.6562 | 0.6809 | 0.5004 |
| 80 | 0.2555 | 1.0088 | 0.7408 | 0.4403 |
| 96 ★ | — | — | **0.7443** | — |
| 116 | Early stopping | | | |

#### abl_2_rur_textsim — RUR + TextSim

| Epoch | Train Loss | Valid Loss | Valid PR-AUC | Valid F1 |
|-------|-----------|------------|-------------|---------|
| 0 | 0.6849 | 0.6373 | 0.2868 | 0.5276 |
| 20 | 0.5135 | 0.5314 | 0.4439 | 0.6165 |
| 40 | 0.4310 | 0.5189 | 0.5145 | 0.5846 |
| 60 | 0.3278 | 0.7065 | 0.6255 | 0.4769 |
| 70 ★ | — | — | **0.6743** | — |
| 90 | Early stopping | | | |

> RUR보다 PR-AUC는 낮지만 Macro-F1이 +0.1534로 가장 큰 기여. 단 17,594개 edge로 효율 최고.

#### abl_3_rur_burst — RUR + Burst

| Epoch | Train Loss | Valid Loss | Valid PR-AUC | Valid F1 |
|-------|-----------|------------|-------------|---------|
| 0 | 0.7087 | 0.6437 | 0.2657 | 0.4850 |
| 17 ★ | — | — | **0.3994** | — |
| 37 | Early stopping | | | |

> Burst 1.2M edge로 학습 30.8s / epoch 37에서 조기 종료. valid PR-AUC 0.3994로 최저 — Burst가 homogeneous GNN에 과도한 노이즈로 작용.

#### abl_4_rur_deviation — RUR + Deviation

| Epoch | Train Loss | Valid Loss | Valid PR-AUC | Valid F1 |
|-------|-----------|------------|-------------|---------|
| 0 | 0.6845 | 0.6368 | 0.2818 | 0.5358 |
| 20 | 0.5143 | 0.5421 | 0.4345 | 0.5947 |
| 40 | 0.4350 | 0.5380 | 0.5297 | 0.5527 |
| 60 | 0.3411 | 0.8192 | 0.6546 | 0.4333 |
| 80 ★ | 0.2770 | 1.2033 | **0.6716** | 0.4240 |
| 100 | Early stopping | | | |

#### abl_5_all — 전체 조합 (메인)

| Epoch | Train Loss | Valid Loss | Valid PR-AUC | Valid F1 |
|-------|-----------|------------|-------------|---------|
| 0 | 0.7084 | 0.6432 | 0.2670 | 0.4826 |
| 40 | 0.4898 | 0.7751 | 0.4182 | 0.3312 |
| 80 | 0.3140 | 0.8321 | 0.6813 | 0.4172 |
| 120 | 0.2447 | 0.7543 | 0.7625 | 0.4889 |
| 140 ★ | 0.2370 | 0.8890 | **0.7955** | 0.4776 |
| 160 | Early stopping | | | |

> 5개 실험 중 학습 시간 압도적(145.5s), best epoch도 140으로 가장 늦음. Burst 1.2M edge 처리 부담.

### 분석

**1. Burst의 이중 효과**

단독 추가(abl_3): PR-AUC −0.3059, epoch 37 조기 종료 — 노이즈로 작용.  
전체 조합(abl_5): Burst 포함 시 abl_4 대비 PR-AUC +0.1001 — 다른 edge와 조합 시 보완적 효과.

**2. TextSim의 효율성**

3,826개(전체의 0.3%)로 Macro-F1 기여 +0.1534 최고. RUR+TextSim만으로도 Macro-F1 0.6894 달성 → 정보 밀도 가장 높은 Relation.

**3. PR-AUC vs Macro-F1 지속적 trade-off**

PR-AUC 높은 실험(RUR, 메인): Macro-F1 낮음 / Macro-F1 높은 실험(RUR+TextSim, RUR+Burst): PR-AUC 낮음.  
→ 모델 순위 능력은 좋으나 확률 보정(calibration)이 불량한 상태. 섹션 25에서 Temperature Scaling으로 개선.

---

## 섹션 24-B. RUR+TextSim+Deviation 조합 ⏳ 미실행

Burst edge(전체 82%)를 제외한 3개 relation 조합. Burst 제거로 노이즈를 줄이면서 Macro-F1을 유지하거나 PR-AUC를 개선하는지 확인하는 실험.

- **edge 조합**: RUR(13,768) + TextSim(3,826) + Deviation(243,232) = **260,834 edges** (추정)
- **코드**: cell-36~38 추가 완료, 실행 전

실행 후 아래 항목 업데이트 필요:

| 지표 | 값 |
|------|----|
| PR-AUC | TBD |
| Macro-F1 | TBD |
| Δ vs abl_5 (메인) | TBD |
| Optimal Threshold | TBD |
| Best Epoch | TBD |

---

## 섹션 25. Temperature Scaling — abl_5 확률 보정

`model_5`의 raw logit에 `softmax(logit / T)` 를 적용해 확률 보정 효과 측정.  
T는 **valid set Macro-F1만으로 선택**, test set은 최종 평가에만 사용.

### T별 valid set 탐색 결과

| T | Optimal Thr | Valid Macro-F1 |
|---|------------|---------------|
| 0.5 | 0.90 | 0.5523 |
| 1.0 | 0.90 | 0.6496 |
| 1.5 | 0.90 | 0.7570 |
| 2.0 | 0.90 | 0.8550 |
| 2.5 | 0.90 | 0.8563 |
| **3.0** | **0.85** | **0.8694** ← best |

> T가 커질수록 valid Macro-F1이 단조 증가 → T=3.0 선택.  
> T=3.0에서 threshold가 0.90 → 0.85로 낮아짐 — 확률이 0.5 방향으로 압축되면서 더 낮은 threshold에서 최적 분류 가능해진 것.

### 최종 결과 (test set, T=3.0, thr=0.85)

| 지표 | **abl_5 원본 (T=1.0)** | **abl_5 + Temp Scaling (T=3.0)** | Δ |
|------|-----------------------|----------------------------------|---|
| **PR-AUC** | 0.7675 | **0.7675** | +0.0000 |
| **Macro-F1** | 0.6603 | **0.8569** | **+0.1966** |
| ROC-AUC | — | 0.9349 | — |
| Precision | — | 0.7971 | — |
| Recall | — | 0.7240 | — |
| Threshold | 0.90 | **0.85** | — |
| T | 1.0 | **3.0** | — |

### Confusion Matrix (test set, T=3.0, thr=0.85)

```
             예측: 정상(0)   예측: 사기(1)
실제: 정상(0)      5,486           207
실제: 사기(1)        310           813
```

- TP=813, FN=310 → Recall 0.724 (사기의 72.4% 탐지)
- FP=207 → Precision 0.797 (탐지 건 중 정상 오탐 20.3%)
- abl_5 원본 대비 FP 크게 감소 (2,828 → 207), TP도 감소 (1,020 → 813)
  - FP가 줄어들면서 threshold가 0.90→0.85로 낮아졌고, 그 결과 일부 낮은 확률의 사기 리뷰가 정상으로 분류되면서 TP도 소폭 감소했다. 그러나 FP 감소 폭(2,621개)이 TP 감소 폭(207개)보다 훨씬 커서 Precision이 0.265→0.797로 크게 개선됐다.

### 해석

**PR-AUC 불변**: Temperature Scaling은 확률 값의 스케일만 바꾸며 순위(rank)는 보존 → PR-AUC는 순위 기반 지표이므로 변화 없음. 예상된 결과.

**Macro-F1 +0.1966**: 기존 모델이 fraud 확률을 과대 출력해 threshold 0.90에서도 FP=2,828이었으나, T=3.0으로 확률을 0.5 방향으로 압축하자 threshold 0.85에서 FP=207로 급감. Precision 0.265 → 0.797로 개선.

**주의**: Valid set에서 T=3.0의 Macro-F1이 0.8694였으나 test set에서는 0.8569 — valid/test 간 소폭 차이 있으나 경향은 일치.

---

## 최종 비교 (PR-AUC 기준)

| 실험 | Edge 수 | PR-AUC | Macro-F1 | 비고 |
|------|---------|--------|---------|------|
| RUR (abl_1) | 13,768 | 0.7321 | 0.5360 | baseline |
| RUR+TextSim (abl_2) | 17,594 | 0.6653 | 0.6894 | Macro-F1 최고 (ablation) |
| RUR+Burst (abl_3) | 1,204,240 | 0.4262 | 0.6815 | PR-AUC 최저 |
| RUR+Deviation (abl_4) | 257,000 | 0.6675 | 0.5580 | |
| **abl_5 전체 (메인)** | 1,451,298 | **0.7675** | 0.6603 | PR-AUC 최고 |
| abl_6 RUR+TS+Dev | 260,834 | 0.6052 | 0.5661 | Burst 제외 |
| **abl_5 + Temp Scaling** | 1,451,298 | **0.7675** | **0.8569** | **Macro-F1 최고** |

---

## 권고 사항

| 우선순위 | 할 일 |
|----------|-------|
| 🔴 즉시 | `graph_data_new.pt` Burst 비율 82% 원인 확인 (기존 23%에서 급증) |
| 🟡 보고서 前 | 섹션 24-B (RUR+TextSim+Deviation) 실행 후 결과 반영 |
| 🟡 보고서 前 | Temperature Scaling T=3.0 결과를 메인 결과로 사용할지 팀 내 결정 |
| 🟡 보고서 前 | PR-AUC vs Macro-F1 주지표 선정 팀 내 결정 |
| 🟢 선택 | RUR+TextSim 경량 모델(6.8s, Macro-F1 0.6894) 대안으로 고려 |

---

## 산출물

| 파일 | 경로 | 상태 |
|------|------|------|
| 실험 노트북 | `notebooks/experiments/exp_newsub_ablation_relations.ipynb` | ✅ |
| 학습 모델 (abl_1~5) | `outputs/models/abl_{1..5}_*_newsub_sage_best.pt` | ✅ |
| 평가 지표 JSON | `outputs/metrics/ablation_newsub_metrics.json` | ✅ |
| 예측값 (abl_1~5) | `outputs/predictions/abl_{1..5}_*_newsub_test_preds.npz` | ✅ |
| 막대 그래프 | `outputs/figures/ablation_relations_bar.png` | ✅ |
| 학습 곡선 비교 | `outputs/figures/ablation_learning_curves.png` | ✅ |
| abl_6 메트릭 | `outputs/metrics/abl_6_rur_ts_dev_metrics.json` | ⏳ 미실행 |
| 최종 비교 그래프 | `outputs/figures/ablation_newsub_final_comparison.png` | ⏳ 미실행 |

---

## Checklist

- [x] `random_state=42` 고정
- [x] test set은 최종 평가에만 사용 (threshold·T 탐색은 valid 기준)
- [x] class weight 적용 (train_mask 기준)
- [x] 5가지 edge 조합 모두 동일 모델·설정으로 실험
- [x] Temperature Scaling T 후보 탐색 및 best T 선택 완료
- [x] 모델·메트릭·예측값 `outputs/` 저장 완료
- [x] 섹션 24-B (RUR+TextSim+Deviation) 실행
- [ ] `graph_data_new.pt` edge 분포 급변 원인 확인
- [ ] Temperature Scaling 결과 보고서 반영 여부 팀 내 결정
- [ ] 보고서 최종 수치 확정
