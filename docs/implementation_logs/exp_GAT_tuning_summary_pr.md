# PR Summary: GAT 성능 개선 실험 정리

## 목적

분담 실험 1의 GAT baseline 성능이 메인 GraphSAGE보다 낮게 나와, custom relation 구성을 조정하고 학습 조건을 메인 실험과 더 공정하게 맞춰 성능 개선 가능성을 확인했다.

최종 선택 기준은 **PR-AUC 우선**으로 둔다.

## 실험 버전 요약

| 버전 | 실험명 | 주요 변경 | Edge | PR-AUC | Macro F1 | 선택 여부 |
|------|--------|-----------|------|--------|----------|-----------|
| 초기 | `exp_GAT_homogeneous` | 2-layer GAT, input dropout 있음, `epoch=200`, `patience=20` | 4종 all | 0.2742 | 0.6178 | baseline |
| 수정 1 | `exp_GAT_relation_sweep` | GAT 구조는 유지하고 relation 조합 sweep | RUR + Deviation | 0.3227 | 0.6346 | Macro F1 best |
| 수정 2 | `exp_GAT_relation_sweep_v2` | input dropout 제거, `epoch=300`, `patience=30` | RUR + Deviation | 0.3294 | 0.6319 | **PR-AUC best** |

## 작업 내용

### 1. GAT baseline 작성

- `notebooks/experiments/exp_GAT_homogeneous.ipynb` 추가
- `outputs/graph_data.pt`를 로드해 homogeneous GAT 실험 수행
- 4개 relation 전체를 concat한 `data.edge_index` 사용
- 결과 저장:
  - `outputs/exp_GAT_homogeneous_metrics.json`
  - `outputs/models/gat_homogeneous_best.pt`
  - `outputs/predictions/gat_homogeneous_test_preds.npz`

### 2. Relation sweep 추가

- `notebooks/experiments/exp_GAT_relation_sweep.py` 추가
- 같은 GAT 구조에서 relation 조합만 바꿔 성능 비교
- 실험 후보:
  - `all`: RUR + TextSim + Burst + Deviation
  - `no_deviation`: RUR + TextSim + Burst
  - `rur_burst`: RUR + Burst
  - `rur_textsim_burst`: RUR + TextSim + Burst
  - `rur_deviation`: RUR + Deviation
  - `all_dev50`, `all_dev25`, `all_dev10`: Deviation downsample
- 수정 1 최고 조합은 `RUR + Deviation`

### 3. Fair comparison 조건 반영

메인 GCN/SAGE 실험과 비교 조건을 더 맞추기 위해 GAT 설정을 수정했다.

- `patience`: 20 -> 30
- `max_epoch`: 200 -> 300
- input dropout 제거
  - 기존 `forward()` 첫 줄의 `F.dropout(x, ...)` 제거
  - hidden representation dropout은 유지
- `lr=0.01`, `weight_decay=5e-4`는 유지

수정 2 결과는 `exp_GAT_relation_sweep_v2`로 저장했다.

## 최종 선택 결과

PR-AUC 기준 현재 best는 **수정 2: GAT tuned v2 (`RUR + Deviation`)**이다.

| 항목 | 값 |
|------|----|
| 모델 | GAT |
| Edge | RUR + Deviation |
| Feature | 75d 전체 |
| Input dropout | 제거 |
| Hidden dropout | 0.3 |
| Max epoch | 300 |
| Patience | 30 |
| Learning rate | 0.01 |
| Weight decay | 0.0005 |
| Best epoch | 111 |
| Threshold | 0.75 |
| Training time | 80.3s |

| Metric | Value |
|--------|-------|
| PR-AUC | 0.3294 |
| Macro F1 | 0.6319 |
| Accuracy | 0.8367 |
| Precision | 0.3221 |
| Recall | 0.4009 |
| ROC-AUC | 0.7878 |

Confusion matrix:

| | Pred 0 | Pred 1 |
|---|--------|--------|
| True 0 | 7,692 | 928 |
| True 1 | 659 | 441 |

## GraphSAGE 기준 비교

현재 `docs/experiments_plan.md`에 기록된 메인 GraphSAGE 기준값과 비교하면 다음과 같다.

| 모델 | Edge | PR-AUC | Macro F1 |
|------|------|--------|----------|
| GraphSAGE | 4종 all | 0.3124 | 0.6262 |
| GAT tuned v2 | RUR + Deviation | 0.3294 | 0.6319 |
| 차이 | - | +0.0170 | +0.0057 |

따라서 현재 문서 기준으로는 GAT tuned v2가 PR-AUC와 Macro F1 모두 더 높다.

단, 메인 실험의 GraphSAGE가 best lr/patience로 재실험될 예정이므로, 최종 모델 우열은 그 결과와 같은 조건으로 한 번 더 비교한 뒤 확정한다.

## 해석

- GAT는 4종 relation을 모두 합쳤을 때보다 `RUR + Deviation` 조합에서 성능이 크게 개선되었다.
- `TextSim`, `Burst`를 함께 넣은 all-edge 설정은 GAT의 PR-AUC를 낮췄다.
- Deviation edge를 단순 downsample하는 방식은 best로 이어지지 않았다.
- 현재 PR-AUC 기준 best는 input dropout을 제거하고 학습 patience/epoch를 늘린 v2 설정이다.

## 변경/추가 파일

- `notebooks/experiments/exp_GAT_homogeneous.ipynb`
- `notebooks/experiments/exp_GAT_relation_sweep.py`
- `docs/experiments_plan.md`
- `docs/implementation_logs/exp_GAT_homogeneous_pr.md`
- `docs/implementation_logs/exp_GAT_relation_sweep_pr.md`
- `docs/implementation_logs/exp_GAT_tuning_summary_pr.md`

## 주요 산출물

- `outputs/exp_GAT_homogeneous_metrics.json`
- `outputs/exp_GAT_relation_sweep_metrics.json`
- `outputs/exp_GAT_relation_sweep_v2_metrics.json`
- `outputs/models/gat_homogeneous_best.pt`
- `outputs/models/exp_GAT_relation_sweep_v2_best.pt`
- `outputs/models/exp_GAT_relation_sweep_v2_best_edge_index.pt`

## 재현 방법

```bash
conda run -n gnn_abuse_env python notebooks/experiments/exp_GAT_relation_sweep.py
```

현재 `exp_GAT_relation_sweep.py`의 기본 설정은 v2이다.

## PR 체크리스트

- [x] GAT homogeneous baseline 작성
- [x] Relation 조합 sweep 추가
- [x] PR-AUC 기준 best 조합 확인
- [x] Input dropout 제거 반영
- [x] `max_epoch=300`, `patience=30` 재실험
- [x] 결과 문서 및 implementation log 정리
