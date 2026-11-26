# [분담 실험 2] RGCN Heterogeneous — Relation별 가중치 학습

> **브랜치**: `jiyun`  
> **담당**: 팀원 B  
> **날짜**: 2026-05-11  
> **관련 파일**: `notebooks/experiments/exp_RGCN_heterogeneous.ipynb`, `docs/experiments2_plan.md`

---

## Summary

Homogeneous GNN(GCN/GraphSAGE)에서 Deviation edge가 전체의 66.4%를 차지해 메시지 패싱을 지배하는 문제를 해결하기 위해, **Relation별 독립 가중치 행렬(W_r)을 학습하는 RGCN** 을 구현하고 메인 실험과 비교했다.

- PR-AUC **0.3134** (GraphSAGE 0.3124 대비 +0.0010 향상)
- Macro-F1 **0.6275** (GraphSAGE 0.6262 대비 +0.0013 향상)
- Deviation의 학습된 W_r norm이 4종 중 **최소(2.47)** → 지배 억제 확인

---

## Changes

```
notebooks/experiments/exp_RGCN_heterogeneous.ipynb  [신규]
docs/experiments2_plan.md                            [신규]
outputs/models/rgcn_best.pt                          [생성]
outputs/metrics/rgcn_metrics.json                    [생성]
outputs/predictions/rgcn_test_preds.npz              [생성]
outputs/figures/rgcn_relation_weights.png            [생성]
outputs/figures/training_curves_rgcn.png             [생성]
```

---

## 구현 상세

### 1. 모델 선택: `RGCNConv` (PyTorch Geometric)

```python
# [선택 이유]
# homogeneous GNN은 모든 relation에 동일한 W를 쓰기 때문에,
# edge 수가 많은 Deviation(66.4%)이 메시지 패싱을 압도한다.
# RGCNConv는 relation r마다 별도의 W_r을 학습해
# 각 relation의 신호를 독립적으로 처리한다.

class RGCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_relations=4, dropout=0.3):
        super().__init__()
        # aggr='mean': relation 내 이웃 메시지를 평균 → GraphSAGE와 동일 aggregator
        # root_weight=True: 자기 자신에 대한 별도 변환 W_0 추가 (self-loop 역할)
        self.conv1 = RGCNConv(in_channels, hidden_channels,
                              num_relations=num_relations, aggr='mean',
                              root_weight=True)
        self.conv2 = RGCNConv(hidden_channels, out_channels,
                              num_relations=num_relations, aggr='mean',
                              root_weight=True)
        self.dropout = dropout

    def forward(self, x, edge_index, edge_type):
        # [주의] homogeneous forward: model(x, edge_index)
        #        RGCN forward:        model(x, edge_index, edge_type)  ← 세 번째 인자 필수
        x = self.conv1(x, edge_index, edge_type)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index, edge_type)
        return x
```

### 2. 데이터 입력

```python
# [graph_data.pt 구조]
# data.edge_index: [2, 461524]  — 4종 edge 전체 concat (homogeneous 학습용)
# data.edge_type:  [461524]     — 각 edge의 relation ID (0=rur, 1=textsim, 2=burst, 3=deviation)
# data.edge_index_dict: {'rur': ..., 'textsim': ..., 'burst': ..., 'deviation': ...}
#
# [선택]
# RGCNConv는 (edge_index + edge_type) 형식을 사용.
# edge_index_dict 방식(HeteroConv)과 달리 단일 Data 객체를 그대로 활용 가능.
# → 메인 실험 코드와 데이터 로딩 방식을 최대한 동일하게 유지.

data = torch.load(os.path.join(OUTPUT_DIR, 'graph_data.pt'), weights_only=False)

# edge_type이 LongTensor인지 반드시 확인
# (RGCNConv 내부에서 인덱스로 사용하므로 dtype=torch.long 필요)
assert data.edge_type.dtype == torch.long
```

### 3. 학습 설정 — 메인 실험과 동일하게 고정

```python
# [공정 비교 원칙]
# 모델 구조 이외의 모든 설정을 메인 실험과 동일하게 맞춰야
# "RGCN vs GraphSAGE" 성능 차이가 순수하게 모델 구조의 차이임을 주장할 수 있다.

optimizer = Adam(model.parameters(), lr=0.01, weight_decay=5e-4)  # 메인과 동일
criterion = nn.CrossEntropyLoss(weight=class_weight)               # 메인과 동일
# patience=20, delta=0.001, max_epochs=200                         # 메인과 동일
# SEED=42, hidden_dim=128, dropout=0.3                             # 메인과 동일
```

### 4. Relation별 가중치 분석

```python
# [분석 아이디어]
# conv1.weight shape: [num_relations, in_channels, hidden_channels] = [4, 75, 128]
# Frobenius norm을 relation별로 구하면 "해당 relation에 얼마나 큰 변환을 학습했는가"를 나타낸다.
# norm이 크면 → 그 relation의 이웃 메시지가 최종 임베딩에 강하게 기여
# norm이 작으면 → 그 relation이 억제되고 있음을 의미

w1 = rgcn_model.conv1.weight.detach().cpu()  # [4, 75, 128]
norms1 = w1.norm(dim=(1, 2))                 # [4] — relation별 Frobenius norm

# 실효 기여도 = weight_norm × sqrt(edge_count)
# → 순수 가중치 크기뿐 아니라 실제 받는 메시지 수까지 고려한 기여 추정치
eff_contrib = norms1.numpy() * np.sqrt(edge_cnts)
eff_contrib  = eff_contrib / eff_contrib.sum()  # 정규화
```

---

## 실험 결과

### 성능 비교 (test set)

| 모델 | PR-AUC | Macro-F1 | Thr | Precision | Recall | Best Epoch |
|------|--------|----------|-----|-----------|--------|------------|
| Baseline LR | 0.3164 | 0.4111 | 0.50 | 0.1615 | 0.9373 | — |
| Baseline RF | 0.2986 | 0.5826 | 0.50 | 0.4416 | 0.1545 | — |
| GCN (homo) | 0.2595 | 0.6007 | 0.70 | 0.2663 | 0.3682 | 20 |
| GraphSAGE (homo) | 0.3124 | 0.6262 | 0.70 | 0.2933 | 0.4791 | 20 |
| **RGCN (hetero)** | **0.3134** | **0.6275** | **0.65** | **0.3286** | **0.3591** | **85** |

### Relation 가중치 분석 (Layer 1, Frobenius norm)

| Relation | Edge 비율 | W_r Norm | 해석 |
|----------|-----------|----------|------|
| Burst | 23.1% | **8.3069** (최대) | 동날짜 집중 공격 → 가장 강한 사기 신호 |
| RUR | 9.8% | 7.7327 | 동일 유저 다중 리뷰 → 여전히 강한 신호 |
| TextSim | 0.7% | 4.1000 | 복붙 템플릿 → 중간 |
| **Deviation** | **66.4%** | **2.4736** (최소) | **edge 1위이나 weight 최소 → 지배 억제** |

### Confusion Matrix (test set, thr=0.65)

```
             예측: 정상(0)   예측: 사기(1)
실제: 정상(0)   7,813          807
실제: 사기(1)     705          395
```

---

## 주요 발견 및 해석

### ✅ Deviation 지배 억제 확인

Homogeneous GNN에서 Deviation edge가 전체의 66.4%를 차지해 메시지 패싱을 지배하는 것이 우려됐다.  
RGCN은 Deviation의 `W_r norm = 2.47`로 **4종 중 최소**를 학습했다.  
모델이 "edge 수가 많다고 중요한 신호는 아니다"를 스스로 학습한 결과로, 설계 의도가 검증됐다.

### ✅ Burst relation이 핵심 사기 신호로 부상

`W_r norm = 8.31 (최대)`. 동날짜 동식당 집중 리뷰 패턴이 사기 탐지에 가장 강력한 신호임이 수치로 확인됐다.  
보고서 5절 "모델 기반 인사이트"에서 Burst relation의 중요성을 이 수치로 뒷받침할 수 있다.

### ⚠️ Recall 하락 (0.479 → 0.359)

Precision이 크게 개선(0.293 → 0.329)된 대신 Recall이 하락했다.  
RGCN은 더 확실한 사기 리뷰만 탐지하는 방향으로 학습됐다고 볼 수 있다.  
Threshold를 낮추면(0.65 → 0.50) Recall을 회복할 수 있으나 Precision이 떨어지므로 용도에 따라 선택 필요.

### ⚠️ 수렴 속도 — Best epoch 85 (SAGE 대비 4배)

Relation별 4개 가중치 행렬을 독립적으로 학습하기 때문에 수렴에 더 많은 epoch이 필요했다.  
파라미터 수도 49,410개로 GraphSAGE(19,842)의 약 2.5배.  
성능 개선폭이 작은 만큼 실시간 추론보다 분석 목적에 더 적합한 모델이다.

---

## 산출물 검증

```
outputs/models/rgcn_best.pt           ← torch.save(model.state_dict())
outputs/metrics/rgcn_metrics.json     ← PR-AUC, Macro-F1 등 + W_r norm 기록
outputs/predictions/rgcn_test_preds.npz  ← proba, pred 배열
outputs/figures/rgcn_relation_weights.png  ← 3-panel: edge분포 / W_r norm / 실효기여도
outputs/figures/training_curves_rgcn.png   ← loss curve + valid PR-AUC/F1 curve
```

---

## 보고서 활용 매핑

| 보고서 절 | 활용 내용 |
|-----------|-----------|
| **3-2 모델 선택 이유** | RGCN이 Deviation 66.4% 지배를 구조적으로 해결하는 모델임을 근거로 제시 |
| **4-2 모델 성능 결과** | PR-AUC 0.3134 / Macro-F1 0.6275 (SAGE 대비 소폭 향상) |
| **5 모델 기반 인사이트** | W_r norm 분포 → Burst가 핵심 신호, Deviation 억제 확인 (그래프 `rgcn_relation_weights.png` 삽입) |

---

## Checklist

- [x] `random_state=42` 고정
- [x] test set은 최종 평가에만 사용 (threshold 탐색은 valid 기준)
- [x] 메인 실험과 동일한 optimizer/loss/early_stopping 설정
- [x] 결과를 `outputs/metrics/rgcn_metrics.json`으로 저장
- [x] `docs/experiments2_plan.md`에 결과 기록
- [ ] `experiments_plan.md` 결과 비교 표 업데이트 (팀 합의 후)
