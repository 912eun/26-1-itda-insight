# Track B — GNN 설명 가능성 + 시각화 CLAUDE.md

> **작업 기준 파일**: `track_B_workflow_v2.md`
> **데드라인**: 5/21(목) 자정
> **C 트랙 인계**: 5/18(일) 22시
> **스택**: Python · PyTorch Geometric · Dash · dash-cytoscape · Plotly

---

## 폴더 구조

```
gnn_explain/
├── data/                          # A 트랙 인계 pkl + 생성 pkl (gitignore 권장)
│   ├── predictions.pkl            # TASK-1 또는 A 트랙 인계
│   ├── subgraph.pkl               # TASK-1 또는 A 트랙 인계 (TASK-2 이후 importance 업데이트)
│   ├── neighbors.pkl              # TASK-1 또는 A 트랙 인계
│   ├── explainer_results.pkl      # TASK-2 생성
│   ├── campaign_clusters.pkl      # TASK-5 생성
│   └── action_queue_state.json    # TASK-8 런타임 생성 (담당자 조치 상태)
├── src/
│   ├── b_task1_inference_export.py
│   ├── b_task2_explainer.py
│   ├── b_task3_cytoscape_builder.py
│   ├── b_task4a_viz_tsne.py
│   ├── b_task4b_viz_curves.py
│   ├── b_task4c_viz_ablation.py
│   ├── b_task4d_viz_edge_contrib.py
│   ├── b_task5_campaign_clusters.py
│   ├── b_task6_evidence_card.py
│   ├── b_task7_network_tab.py
│   └── b_task8_action_queue.py
├── outputs/                       # HTML 시각화 파일 저장
│   ├── viz_tsne.html              # TASK-4a 생성
│   ├── viz_pr_curve.html          # TASK-4b 생성
│   ├── viz_roc_curve.html         # TASK-4b 생성
│   ├── viz_ablation_bar.html      # TASK-4c 생성
│   └── viz_edge_contribution.html # TASK-4d 생성
├── scripts/
│   └── b_rerun_on_explainer_change.py  # explainer 수정 시 의존 태스크 일괄 재실행
├── track_B_workflow_v2.md         # 원본 워크플로우 (참고용)
└── CLAUDE.md                      # 이 파일 (진행상황 추적)
```

---

## 전제 조건 (작업 시작 전 반드시 확인)

### A 트랙 인계 파일 (data/ 폴더에 있어야 함)
- [ ] `data/predictions.pkl` — {review_id: {prob, pred_label, true_label, embedding(128d), ...}}
- [ ] `data/subgraph.pkl` — {nodes: List[NodeDict], edges: List[EdgeDict]}
- [ ] `data/neighbors.pkl` — {review_id: [neighbor_id, ...]}

**A 트랙 미도착 시**: `TASK-1` (`src/b_task1_inference_export.py`) 자체 실행

### 환경 세팅
```bash
pip install dash dash-cytoscape plotly torch torch-geometric \
            scikit-learn pandas numpy umap-learn networkx
```

---

## EXPLAINER_DEPENDENT 규칙

`data/explainer_results.pkl` 수정 시 아래 태스크 **반드시 재실행** (또는 `scripts/b_rerun_on_explainer_change.py` 실행):

1. `src/b_task3_cytoscape_builder.py` — importance → cytoscape elements
2. `src/b_task4d_viz_edge_contrib.py` — importance → 엣지 기여도 bar chart
3. `src/b_task5_campaign_clusters.py` — importance → 클러스터 위험도
4. `src/b_task8_action_queue.py` — 클러스터 위험도 → 큐 순서

---

## 태스크별 진행 상황

### TASK-1 — 추론 결과 자체 생성
- **상태**: ✅ 완료 (2026-05-18)
- **파일**: `src/export_pkl.py` (b_task1 대신 직접 작성)
- **실행 조건**: A 트랙 pkl 미도착 → 자체 실행
- **INPUT**: `BEST_TUNED_best.pt`, `subgraph_coreview.csv`, `gemini_emb_coreview.npy`
- **OUTPUT**: `data/predictions.pkl`, `data/subgraph.pkl`, `data/neighbors.pkl`
- **작업 메모**: 노드 27,907개 / 엣지 53,182개 (R-U-R 50,602 + PACR 2,580) / 사기 예측 4,680개

---

### TASK-2 — GNNExplainer 적용
- **상태**: ✅ 완료 (2026-05-19, Google Colab GPU)
- **파일**: `src/b_task2_explainer.py`
- **EXPLAINER_DEPENDENT**: False (본인이 생성)
- **INPUT**: `data/predictions.pkl`, `data/subgraph.pkl`, 학습된 모델, PyG Data
- **OUTPUT**: `data/explainer_results.pkl`
- **실행 결과**:
  - EPOCHS=100, TOP_K_EXPLAIN=20, TOP_K_EDGES=10
  - GNNExplainer 성공: 20건 / fallback: 0건
  - subgraph.pkl importance 업데이트 완료 (비零 엣지: 62개)
- **주의**: 이 파일 수정 시 EXPLAINER_DEPENDENT 태스크 모두 재실행

---

### TASK-3 — Cytoscape 데이터 변환기
- **상태**: ✅ 완료 (2026-05-19)
- **파일**: `src/b_task3_cytoscape_builder.py`
- **EXPLAINER_DEPENDENT**: True
- **INPUT**: `data/subgraph.pkl`, `data/neighbors.pkl`
- **OUTPUT**: `build_cytoscape_elements()` 함수 (메모리, C 트랙 import용)
- **핵심 함수**:
  - `build_cytoscape_elements(center_id, show_edge_types, max_nodes, min_importance)`
  - `get_cytoscape_stylesheet()`
- **실행 결과**: 노드 150개 / 엣지 242개 (RUR 206 / PACR 36) / importance≥0.1 필터 시 62개 / stylesheet 10개 규칙

---

### TASK-4a — t-SNE hover 시각화
- **상태**: ⬜ 미완료
- **파일**: `src/b_task4a_viz_tsne.py`
- **EXPLAINER_DEPENDENT**: False
- **INPUT**: `data/predictions.pkl`
- **OUTPUT**: `outputs/viz_tsne.html`
- **핵심 파라미터**: `TSNE_SAMPLE_SIZE=3000`, `TSNE_PERPLEXITY=40`, `TSNE_N_ITER=1000`
- **완료 기준**: `outputs/viz_tsne.html` 생성, 브라우저에서 hover 동작 확인
- **작업 메모**: (완료 후 결과 기록)

---

### TASK-4b — PR / ROC 곡선
- **상태**: ⬜ 미완료
- **파일**: `src/b_task4b_viz_curves.py`
- **EXPLAINER_DEPENDENT**: False
- **INPUT**: `data/predictions.pkl`
- **OUTPUT**: `outputs/viz_pr_curve.html`, `outputs/viz_roc_curve.html`
- **완료 기준**: 2개 HTML 파일 생성, PR-AUC / ROC-AUC 수치 콘솔 출력
- **작업 메모**: (완료 후 결과 기록)

---

### TASK-4c — Ablation Bar Chart
- **상태**: ⬜ 미완료
- **파일**: `src/b_task4c_viz_ablation.py`
- **EXPLAINER_DEPENDENT**: False
- **INPUT**: 없음 (수동 입력)
- **OUTPUT**: `outputs/viz_ablation_bar.html`
- **수정 포인트**: 실제 실험 결과 나오면 `ABLATION_RESULTS` 리스트만 업데이트
- **현재 더미값**:
  - LR(텍스트만): 0.3504 / LR(메타만): 0.2800 / LR(텍스트+메타): 0.3900
  - GNN R-U-R only: 0.7976 / GNN R-U-R+PACR: 0.8539
- **완료 기준**: `outputs/viz_ablation_bar.html` 생성, 실제 실험값으로 업데이트
- **작업 메모**: (완료 후 결과 기록)

---

### TASK-4d — 엣지 기여도 시각화
- **상태**: ⬜ 미완료
- **파일**: `src/b_task4d_viz_edge_contrib.py`
- **EXPLAINER_DEPENDENT**: True (explainer_results.pkl 변경 시 재실행)
- **INPUT**: `data/explainer_results.pkl`, `data/subgraph.pkl`
- **OUTPUT**: `outputs/viz_edge_contribution.html`
- **완료 기준**: `outputs/viz_edge_contribution.html` 생성, R-U-R / PACR 기여도 % 출력
- **작업 메모**: (완료 후 결과 기록)

---

### TASK-5 — 캠페인 클러스터 집계 모듈 ★ 신규
- **상태**: ✅ 완료 (2026-05-19)
- **파일**: `src/b_task5_campaign_clusters.py`
- **EXPLAINER_DEPENDENT**: True
- **INPUT**: `data/subgraph.pkl`, `data/predictions.pkl`, `data/neighbors.pkl`
- **OUTPUT**: `data/campaign_clusters.pkl`
- **포지셔닝**: 신뢰·안전팀 담당자의 "오늘 어디부터 봐야 하나" 화면 데이터 소스
- **위험도 공식**: `fraud_pred_ratio × log(cluster_size + 1) × avg_fraud_prob`
- **파라미터**: `min_cluster_size=3` (PACR 엣지 기반 컴포넌트)
- **실행 결과**: 40개 캠페인 클러스터 생성 / 최고 위험도: 3.1346

---

### TASK-6 — 판정 근거 카드 컴포넌트
- **상태**: ✅ 완료 (2026-05-19)
- **파일**: `src/b_task6_evidence_card.py`
- **EXPLAINER_DEPENDENT**: True
- **INPUT**: 모든 pkl 파일 (explainer 없으면 fallback)
- **OUTPUT**: `build_evidence_card()` Dash 컴포넌트 함수 (C 트랙 import용)
- **포지셔닝**: 담당자가 리뷰 클릭 시 "왜 의심인가" 즉시 확인하는 패널
- **핵심 함수**:
  - `load_all_data(data_dir)` — 모든 pkl 한번에 로드
  - `build_evidence_card(review_id, ...)` — 사기 확률 게이지 + 근거 엣지 카드
- **임계값**: 0.71 (사기 의심) / 0.4 (검토 필요)
- **실행 결과**: predictions 27,907개 / clusters 40개 / explainer 20개 로드 / Dash Div 컴포넌트 생성 ✅ / 구문 오류 1건 수정 (`*edge_rows` 언패킹)

---

### TASK-7 — Dash Cytoscape 네트워크 탭
- **상태**: ✅ 완료 (2026-05-19)
- **파일**: `src/b_task7_network_tab.py`
- **EXPLAINER_DEPENDENT**: True
- **INPUT**: 모든 pkl, TASK-3 / TASK-5 / TASK-6 함수
- **OUTPUT**: Dash 탭 레이아웃 + 콜백 (C 트랙 app에 등록)
- **포지셔닝**: 담당자가 캠페인 클러스터 선택 후 내부 네트워크 탐색하는 화면
- **핵심 함수**:
  - `build_network_tab_layout()` — 탭 레이아웃
  - `register_network_callbacks(app)` — 필터/사이드패널/hop-expand 콜백
- **실행 결과**: 콜백 2개 등록 / Div 레이아웃 생성 ✅
- **수정 사항**: 중복 Output 버그 수정 (expand_hop을 update_network에 통합 / `ctx.triggered_id` 활용), 절대경로 처리

---

### TASK-8 — 조치 큐(Action Queue) 모듈 ★ 신규
- **상태**: ✅ 완료 (2026-05-19)
- **파일**: `src/b_task8_action_queue.py`
- **EXPLAINER_DEPENDENT**: True
- **INPUT**: `data/campaign_clusters.pkl`, `data/predictions.pkl`
- **OUTPUT**: `data/action_queue_state.json` (런타임 영속), Dash 탭 레이아웃 + 콜백
- **포지셔닝**: 담당자가 "오늘 조치할 클러스터"를 우선순위대로 처리하는 워크플로우
- **핵심 함수**:
  - `build_action_queue_layout()` — 상위 20개 클러스터 큐 UI
  - `register_queue_callbacks(app)` — 상태 변경 자동 저장
- **실행 결과**: Div 레이아웃 생성 ✅ / 콜백 1개 등록 ✅ / 상태 저장·로드 ✅
- **수정 사항**: 하드코딩 상대경로 → 절대경로로 변경

---

## C 트랙 인계 패키지 (5/18 일 22시)

### 인계 필요 파일 체크리스트
- [ ] `data/predictions.pkl`
- [ ] `data/subgraph.pkl` (importance 포함)
- [ ] `data/neighbors.pkl`
- [ ] `data/explainer_results.pkl`
- [ ] `data/campaign_clusters.pkl`
- [ ] `src/b_task3_cytoscape_builder.py`
- [ ] `src/b_task5_campaign_clusters.py`
- [ ] `src/b_task6_evidence_card.py`
- [ ] `src/b_task7_network_tab.py`
- [ ] `src/b_task8_action_queue.py`
- [ ] `outputs/viz_tsne.html`
- [ ] `outputs/viz_pr_curve.html`
- [ ] `outputs/viz_roc_curve.html`
- [ ] `outputs/viz_ablation_bar.html`
- [ ] `outputs/viz_edge_contribution.html`

### C 트랙 3줄 통합 가이드
```python
from b_task6_evidence_card   import load_all_data
from b_task7_network_tab     import build_network_tab_layout, register_network_callbacks
from b_task8_action_queue    import build_action_queue_layout, register_queue_callbacks

predictions, subgraph, neighbors, clusters, explainer = load_all_data("data/")

# 탭 추가
dcc.Tab(label="🕸 네트워크 탐색", children=build_network_tab_layout()),
dcc.Tab(label="📋 조치 큐",       children=build_action_queue_layout()),

# 콜백 등록
register_network_callbacks(app)
register_queue_callbacks(app)
```

---

## Plan B 리스크 대응

| 리스크 | 조건 | 대응 |
|--------|------|------|
| GNNExplainer NaN | epochs 200 수렴 실패 | `FALLBACK_ON_ERROR=True` → neighbor_stat 자동 전환 |
| A 트랙 pkl 미도착 | 5/17 토요일까지 미인계 | TASK-1 자체 실행 |
| Cytoscape 브라우저 느림 | 노드 150개 초과 | `max_nodes=100` + 클러스터 필터 강제 |
| t-SNE 시간 초과 | 전체 노드 수 과다 | `TSNE_SAMPLE_SIZE=3000` (기본값 유지) |
| explainer 결과 수정 | 파라미터 튜닝 후 재실행 | `python scripts/b_rerun_on_explainer_change.py` |

---

## 실행 순서 요약 (처음 시작할 때)

```
1. A 트랙 pkl 도착 확인 → 없으면 TASK-1 실행
2. TASK-2: GNNExplainer 실행 → explainer_results.pkl 생성
3. TASK-3: Cytoscape 변환기 테스트
4. TASK-4a~4c: 독립 시각화 (병렬 가능)
5. TASK-4d: explainer_results.pkl 필요 (TASK-2 이후)
6. TASK-5: campaign_clusters.pkl 생성 (TASK-2 이후)
7. TASK-6: 판정 근거 카드 (TASK-5 이후)
8. TASK-7: 네트워크 탭 (TASK-3, 5, 6 이후)
9. TASK-8: 조치 큐 (TASK-5 이후)
10. C 트랙 인계 패키지 준비
```

---

*Track B CLAUDE.md | 작성: 2026-05-18 | 다음 작업 시 이 파일을 먼저 확인하고 상태 업데이트 후 진행*
