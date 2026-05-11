# 실험 분배 계획

## 공통 시작점 (모든 실험)
- 데이터: outputs/graph_data.pt 사용 (섹션 14에서 생성)
- Feature: 75d (TF-IDF 64d + 메타 11d), train fit scaled
- Split: 64/16/20, random_state=42
- 평가: test set의 PR-AUC, Macro F1 필수

## 메인 실험 (담당: [내 이름])

### exp_main_homogeneous.ipynb
- **목적**: 메인 baseline. 다른 모든 실험의 비교 기준
- **모델**: GCN + GraphSAGE 비교
- **Edge**: 4종 모두 (RUR + TextSim + Burst + Deviation), homogeneous
- **Feature**: 75d 전체
- **상태**: 진행 중

## 분담 실험 1 — GAT 검증 (담당: 팀원 A)

### exp_GAT_homogeneous.ipynb
- **목적**: Attention 기반 모델이 메인 대비 효과 있는지 측정
- **모델**: GAT
- **Edge**: 4종 모두, homogeneous (메인과 동일)
- **Feature**: 75d 전체 (메인과 동일)
- **메인과 비교 포인트**:
  - GAT가 GraphSAGE보다 PR-AUC 향상되는가?
  - 학습 시간 trade-off는 얼마나?
- **상태**: 대기

## 분담 실험 2 — Heterogeneous RGCN (담당: 팀원 B)

### exp_RGCN_heterogeneous.ipynb
- **목적**: Relation별 가중치 학습이 효과 있는지 측정
- **모델**: RGCN
- **Edge**: edge_index_dict 사용 (4종 별도)
- **Feature**: 75d 전체
- **메인과 비교 포인트**:
  - Heterogeneous가 homogeneous보다 PR-AUC 향상되는가?
  - Deviation edge 66.4% 지배 문제가 완화되는가?
  - Relation별 학습된 가중치 분포 분석
- **상태**: 대기

## 분담 실험 3 — Relation Ablation (담당: 팀원 C)

### exp_ablation_relations.ipynb
- **목적**: 각 Custom Relation의 기여도 측정
- **모델**: GraphSAGE (메인과 동일)
- **Edge 조합** (5가지):
  1. RUR only
  2. RUR + TextSim
  3. RUR + Burst
  4. RUR + Deviation
  5. RUR + TextSim + Burst + Deviation (= 메인)
- **Feature**: 75d 전체
- **메인과 비교 포인트**:
  - 어떤 Custom Relation이 가장 기여?
  - Deviation 빼면 성능 떨어지나? (66.4% 지배 효과 측정)
- **상태**: 대기

## 결과 통합

각 팀원은 실험 완료 후 다음을 docs/experiments_plan.md에 추가:
- test PR-AUC, Macro F1, training time
- 메인 대비 차이 (절대값 + %p)
- 주요 발견 1~2줄

### 결과 비교 표 (실험 종료 시 채울 것)

| 실험 | 모델 | Edge | PR-AUC | Macro F1 | 비고 |
|------|------|------|--------|----------|------|
| Baseline (LR) | LR | - | 0.3164 | 0.4111 | 비그래프 |
| Baseline (RF) | RF | - | 0.2986 | 0.5826 | 비그래프 |
| 메인 (GCN) | GCN | 4종 all | 0.2595 | 0.6007 | thr=0.70, ep=20 |
| 메인 (SAGE) | GraphSAGE | 4종 all | 0.3124 | 0.6262 | thr=0.70, ep=20 |
| GAT | GAT | 4종 all | ? | ? | |
| RGCN | RGCN | 4종 dict | ? | ? | |
| Ablation 1 | SAGE | RUR | ? | ? | |
| Ablation 2 | SAGE | RUR+TextSim | ? | ? | |
| Ablation 3 | SAGE | RUR+Burst | ? | ? | |
| Ablation 4 | SAGE | RUR+Deviation | ? | ? | |

## 실험 수행 규칙

1. 본인 실험 노트북은 `notebooks/experiments/` 안에
2. random_state=42 고정 (재현성)
3. test set은 학습/튜닝 중 사용 금지 (최종 평가만)
4. 결과는 outputs/{exp_name}_metrics.json 으로 저장
5. 완료 후 PR 올리고 experiments_plan.md 결과 표 업데이트

## 보고서 활용

- 메인 실험: 보고서 4-2 (모델 성능 결과) 핵심 수치
- GAT 비교: 보고서 3-2 (모델 선택 이유) 근거
- RGCN: 보고서 5 (모델 기반 인사이트) — Relation 가중치 분석
- Ablation: 보고서 4-3 (결과 해석) — Relation별 기여도
