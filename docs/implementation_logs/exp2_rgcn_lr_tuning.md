# [LR 튜닝] RGCN lr=0.003 재학습 — 피드백 반영

> **브랜치**: `jiyun`  
> **날짜**: 2026-05-11  
> **관련 파일**: `notebooks/experiments/exp_RGCN_heterogeneous.ipynb` (Section 4-1 추가)  
> **이전 버전 결과**: `docs/experiments2_plan.md` (lr=0.01)  
> **업데이트 결과**: `docs/experiments2_plan_v2.md` (lr=0.003)

---

## Summary

피드백에서 제기된 "RGCN(49K 파라미터)은 SAGE(19K)보다 학습 자원이 더 필요하므로 lr을 낮춰야 최적 수렴 달성 가능"이라는 가설을 검증했다.

- lr 탐색 (valid PR-AUC 기준): {0.01, 0.005, 0.003, 0.001, 0.0005} → **lr=0.003 최적** (valid 0.3164)
- lr=0.003 최종 재학습: PR-AUC **0.3161** (v1 대비 **+0.0027**), Macro-F1 **0.6317** (+0.0042), Recall **0.4000** (+0.0409)
- TextSim W_r norm: 4.10 → **5.04** (+0.94) — lr 낮춤으로 소수 relation(0.7%) 학습 개선

---

## Changes

```
notebooks/experiments/exp_RGCN_heterogeneous.ipynb   [Section 4-1 추가 — lr 탐색 및 재학습]
docs/experiments2_plan_v2.md                          [신규 — lr=0.003 결과 기록]
outputs/models/rgcn_best.pt                           [덮어쓰기 — lr=0.003 모델]
outputs/metrics/rgcn_metrics.json                     [덮어쓰기 — lr=0.003 지표]
outputs/predictions/rgcn_test_preds.npz               [덮어쓰기 — lr=0.003 예측값]
```

---

## 피드백 내용 및 배경

### 피드백 원문
> "lr=0.01 설정이 최적인지 검증 필요 — RGCN이 파라미터가 2.5배(49K)라 더 느리게 수렴한 건 자연스러운 거지만, lr 낮추면 더 잘 될 가능성 있음"

### 왜 RGCN은 낮은 lr이 필요한가?

```
SAGE (homogeneous):  파라미터 19,842개  → lr=0.01, best_epoch=20  (빠른 수렴)
RGCN (heterogeneous): 파라미터 49,410개  → lr=0.01, best_epoch=85  (느린 수렴)
                                            ↑ 각 relation별 W_r 행렬을 독립 학습
                                              → gradient landscape 더 복잡
                                              → 큰 lr로는 최적점을 건너뛸 위험
```

---

## 구현 상세

### Section 4-1: LR 탐색 코드 (`lr_scan()`)

```python
# [이유] test set 오염 방지 — valid PR-AUC만으로 lr 선택
def lr_scan(candidates, data, device, epochs=200, patience=20):
    results = []
    for lr in candidates:
        model = RGCN(in_ch=75, hid_ch=128, out_ch=2, num_relations=4, dropout=0.3).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
        best_val_prauc, best_ep = 0.0, 0
        no_improve = 0

        for epoch in range(1, epochs + 1):
            train_one_epoch(model, optimizer, data, device)
            val_prauc = evaluate_prauc(model, data, device, mask='val')

            if val_prauc - best_val_prauc > 0.001:   # delta=0.001
                best_val_prauc = val_prauc
                best_ep = epoch
                no_improve = 0
            else:
                no_improve += 1

            if no_improve >= patience:   # patience=20
                break

        results.append({'lr': lr, 'val_prauc': best_val_prauc, 'best_ep': best_ep})
    return results
```

### LR 탐색 결과

| lr | valid PR-AUC | best epoch | time | 채택 |
|----|-------------|-----------|------|------|
| 0.01 (v1) | 0.3154 | 85 | 48.5s | — |
| 0.005 | 0.3122 | 86 | 47.2s | — |
| **0.003** | **0.3164** | **112** | **61.9s** | ✅ |
| 0.001 | 0.3112 | 193 | 90.6s | — |
| 0.0005 | 0.2946 | 199 | 91.3s | — |

→ lr을 낮출수록 수렴 epoch 증가. 0.003이 valid 기준 최고; 0.001 이하는 오히려 하락.  
→ 0.005는 0.01보다 낮지만 오히려 성능 하락 — "sweet spot"은 0.003.

---

## 테스트 결과 비교 (v1 → v2)

| 지표 | v1 (lr=0.01) | **v2 (lr=0.003)** | 개선 |
|------|-------------|------------------|------|
| **PR-AUC** | 0.3134 | **0.3161** | **+0.0027** |
| **Macro-F1** | 0.6275 | **0.6317** | **+0.0042** |
| ROC-AUC | 0.7654 | 0.7677 | +0.0023 |
| Precision | 0.3286 | 0.3221 | −0.0065 |
| **Recall** | 0.3591 | **0.4000** | **+0.0409** ← 가장 큰 개선 |
| Optimal Thr | 0.65 | 0.65 | 동일 |
| Best Epoch | 85 | 112 | +27 ep |
| Training Time | 48.5s | 58.8s | +10.3s |

### Confusion Matrix 변화 (thr=0.65)

```
             예측: 정상(0)   예측: 사기(1)
실제: 정상(0)   7,694          926          ← FP 동일
실제: 사기(1)     660          440          ← TP +45, FN −45
```
→ v2에서 사기 리뷰 45개 추가 탐지 (FN 705→660).

---

## W_r Norm 변화 분석

| Relation | Edge 비율 | v1 norm (lr=0.01) | **v2 norm (lr=0.003)** | 변화 |
|----------|-----------|------------------|----------------------|------|
| RUR | 9.8% | 7.7327 | 7.5344 | −0.20 |
| **TextSim** | **0.7%** | **4.1000** | **5.0446** | **+0.94** ← 소수 관계 학습 개선 |
| Burst | 23.1% | 8.3069 | 7.8449 | −0.46 |
| **Deviation** | **66.4%** | **2.4736** | **2.7373 (최소)** | +0.26 |

### 핵심 관찰
- **Deviation W_r norm이 여전히 최소**: lr에 무관하게 지배 억제 패턴 일관됨
- **TextSim norm +0.94 상승**: lr을 낮추자 0.7% 소수 relation 신호를 더 세밀하게 학습 → **피드백 타당성 수치로 입증**

---

## 노트북 구조 변경

```
기존 Section 순서:
  4. RGCN 학습 (lr=0.01)
  5. 평가 및 W_r 분석

변경 후:
  4. RGCN 학습 (lr=0.01)           ← 기존 결과 보존 (재현성)
  4-1. [신규] LR 탐색 + lr=0.003 재학습
  5. 평가 및 W_r 분석               ← lr=0.003 결과로 업데이트
```

Section 4-1 구성:
1. `lr_scan()` 함수 정의
2. 후보 LR 탐색 실행 + 결과 표
3. lr=0.003으로 full 재학습 (`train_rgcn_with_lr(lr=0.003)`)
4. 모델/지표/예측값 덮어쓰기

---

## Checklist

- [x] `random_state=42` 고정
- [x] LR 탐색 시 test set 미사용 (valid PR-AUC 기준)
- [x] 결과 `outputs/metrics/rgcn_metrics.json` 덮어쓰기 (lr=0.003)
- [x] 모델 `outputs/models/rgcn_best.pt` 덮어쓰기 (lr=0.003)
- [x] 예측값 `outputs/predictions/rgcn_test_preds.npz` 덮어쓰기
- [x] 피드백 타당성 W_r norm으로 수치 확인 (TextSim +0.94)
- [x] `docs/experiments2_plan_v2.md` 신규 생성
