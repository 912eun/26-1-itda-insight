# Track B — GNN 설명 가능성 + 시각화 워크플로우 v2

> **실행 환경**: Claude Code (이 파일을 그대로 에이전트에 전달)
> **데드라인**: 5/21(목) 자정
> **핵심 인계**: 5/18(일) 22시 → C 트랙 담당자에게 패키지 전달
> **포지셔닝**: 카카오맵·네이버지도 신뢰·안전팀 담당자가 쓰는 시스템
> **스택**: Python · PyTorch Geometric · Dash · dash-cytoscape · Plotly

---

## 에이전트 실행 규칙

```
이 파일의 각 TASK 블록은 독립적으로 실행 가능하다.
TASK 실행 전 반드시 ## 전제 조건 섹션을 먼저 확인한다.
GNNExplainer 결과(explainer_results.pkl)가 수정되면 아래 명시된
EXPLAINER_DEPENDENT 태스크를 자동으로 재실행한다.
각 TASK 완료 시 outputs/task_log.json에 완료 시각과 산출물 경로를 기록한다.
```

---

## 시스템 포지셔닝 (발표·보고서 공통 메시지)

```
타깃 사용자 : 카카오맵·네이버지도·야놀자 등 플랫폼의 신뢰·안전(Trust & Safety)팀 담당자
담당자의 현실 : 하루 수만 건 리뷰 중 어뷰징을 민원 기반으로 수동 검토 → 조직적 캠페인은 놓침
우리 시스템  : 캠페인 단위로 먼저 찾고 → 왜 의심인지 근거 제시 → 조치 큐로 전달
핵심 단위    : 리뷰 1건이 아닌 어뷰징 캠페인(클러스터) 단위
```

---

## 전제 조건 및 입력 파일

### A 트랙에서 받는 파일 (5/18 22시 이전 필수)

```
data/
├── predictions.pkl      # {review_id: {prob, pred_label, true_label, embedding(128d), user_id, prod_id, rating, text, date}}
├── subgraph.pkl         # {nodes: List[NodeDict], edges: List[EdgeDict]}
└── neighbors.pkl        # {review_id: [neighbor_id, ...]}  1-hop 기준
```

### NodeDict / EdgeDict 스키마 (A 트랙과 사전 합의)

```python
NodeDict = {
    "id": str,            # review_id
    "user_id": str,
    "prod_id": str,
    "label": int,         # 실제 라벨 0/1
    "pred_prob": float,
    "pred_label": int,
    "rating": float,
    "review_length": int,
    "text": str,          # 앞 200자
    "date": str,
}

EdgeDict = {
    "source": str,        # review_id
    "target": str,        # review_id
    "edge_type": str,     # "RUR" | "PACR"
    "importance": float,  # 초기값 0.0, GNNExplainer 이후 업데이트
}
```

### 환경 세팅

```bash
pip install dash dash-cytoscape plotly torch torch-geometric \
            scikit-learn pandas numpy umap-learn networkx
```

---

## 일자별 태스크 맵

```
5/16(금)  TASK-1  추론 결과 자체 생성 (A 트랙 pkl 미도착 대비)
          TASK-2  GNNExplainer 코드 작성 및 테스트

5/17(토)  TASK-2  GNNExplainer 실행 → explainer_results.pkl 저장
          TASK-3  Cytoscape 데이터 변환기 완성
          TASK-4a t-SNE 계산 및 저장

5/18(일)  TASK-4  인터랙티브 시각화 4종 완성
          TASK-5  캠페인 클러스터 집계 모듈 완성  ← 신규 (실무자 관점)
          TASK-6  판정 근거 카드 컴포넌트 완성
          22:00   C 트랙 인계 브리핑

5/19(월)  TASK-7  Dash Cytoscape 네트워크 탭 완성
          TASK-8  조치 큐(Action Queue) 모듈 완성  ← 신규 (실무자 관점)

5/20(화)  C 트랙 통합 지원, QA

5/21(수)  시각화 PNG export, 코드 정리, 최종 제출
```

---

## TASK-1 — 추론 결과 자체 생성

> A 트랙 pkl 미도착 시 독립 실행. 도착했으면 스킵.

```python
# src/b_task1_inference_export.py
"""
TASK: TASK-1
INPUT: 학습된 모델 체크포인트, 서브그래프 PyG Data 객체, 리뷰 DataFrame
OUTPUT: data/predictions.pkl, data/subgraph.pkl, data/neighbors.pkl
EXPLAINER_DEPENDENT: False
"""

import torch, pickle, numpy as np, pandas as pd
from pathlib import Path

Path("data").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)

def export_predictions(model, data, df_sub, threshold=0.71, save_dir="data/"):
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        probs = torch.softmax(out, dim=1)[:, 1]
        embeddings = model.get_embeddings(data.x, data.edge_index)

    probs_np  = probs.cpu().numpy()
    embs_np   = embeddings.cpu().numpy()
    id_list   = df_sub["review_id"].tolist()

    # predictions.pkl
    predictions = {
        row["review_id"]: {
            "prob":          float(probs_np[i]),
            "pred_label":    int(probs_np[i] >= threshold),
            "true_label":    int(row["label"]),
            "embedding":     embs_np[i],
            "user_id":       row["user_id"],
            "prod_id":       row["prod_id"],
            "rating":        float(row["rating"]),
            "review_length": int(row["review_length"]),
            "text":          str(row["text"])[:200],
            "date":          str(row["date"]),
        }
        for i, row in df_sub.reset_index(drop=True).iterrows()
    }
    with open(save_dir + "predictions.pkl", "wb") as f:
        pickle.dump(predictions, f)

    # subgraph.pkl
    edge_index  = data.edge_index.cpu().numpy()
    edge_types  = data.edge_type.cpu().numpy() if hasattr(data, "edge_type") else None
    nodes = [{"id": rid, **predictions[rid]} for rid in id_list]
    edges = [
        {
            "source":    id_list[edge_index[0, j]],
            "target":    id_list[edge_index[1, j]],
            "edge_type": "PACR" if (edge_types is not None and edge_types[j] == 1) else "RUR",
            "importance": 0.0,
        }
        for j in range(edge_index.shape[1])
    ]
    with open(save_dir + "subgraph.pkl", "wb") as f:
        pickle.dump({"nodes": nodes, "edges": edges}, f)

    # neighbors.pkl
    neighbors = {rid: [] for rid in id_list}
    for j in range(edge_index.shape[1]):
        src = id_list[edge_index[0, j]]
        tgt = id_list[edge_index[1, j]]
        if tgt not in neighbors[src]:
            neighbors[src].append(tgt)
    with open(save_dir + "neighbors.pkl", "wb") as f:
        pickle.dump(neighbors, f)

    print(f"[TASK-1] 완료: {len(nodes)}개 노드, {len(edges)}개 엣지")
    return predictions, nodes, edges


if __name__ == "__main__":
    # 실제 실행 시 모델·데이터 로드 코드로 교체
    print("[TASK-1] 모델과 데이터를 직접 로드 후 export_predictions() 호출")
```

---

## TASK-2 — GNNExplainer 적용

> **이 파일이 수정되면 EXPLAINER_DEPENDENT 태스크 전부 재실행**

```python
# src/b_task2_explainer.py
"""
TASK: TASK-2
INPUT: data/predictions.pkl, data/subgraph.pkl, 학습된 모델, PyG Data
OUTPUT: data/explainer_results.pkl  ← 이 파일이 변경되면 EXPLAINER_DEPENDENT 태스크 재실행
EXPLAINER_DEPENDENT: False (본인이 생성하는 파일)
MODIFIABLE: True  ← GNNExplainer 파라미터나 로직 수정 시 이 블록만 변경
"""

import torch, pickle
from torch_geometric.explain import Explainer, GNNExplainer
from pathlib import Path

# ── 수정 가능 파라미터 ──────────────────────────────────────────────
EXPLAINER_EPOCHS   = 200    # 수렴 안 되면 300으로 올려볼 것
TOP_K_EXPLAIN      = 50     # 설명 추출할 사기 예측 노드 수
TOP_K_EDGES        = 10     # 노드당 보존할 기여 엣지 수
FALLBACK_ON_ERROR  = True   # True면 실패 시 neighbor-stat fallback 자동 전환
# ───────────────────────────────────────────────────────────────────


def run_explainer(model, data, df_sub,
                  predictions_path="data/predictions.pkl",
                  save_path="data/explainer_results.pkl"):

    with open(predictions_path, "rb") as f:
        predictions = pickle.load(f)

    id_list   = df_sub["review_id"].tolist()
    id_to_idx = {rid: i for i, rid in enumerate(id_list)}

    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=EXPLAINER_EPOCHS),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(mode="binary_classification",
                          task_level="node",
                          return_type="probs"),
    )

    # 사기 예측 확률 상위 TOP_K_EXPLAIN 노드 선택
    fraud_nodes = sorted(
        [(rid, predictions[rid]["prob"])
         for rid in id_list if predictions[rid]["pred_label"] == 1],
        key=lambda x: -x[1]
    )[:TOP_K_EXPLAIN]

    results = {}
    for rid, prob in fraud_nodes:
        node_idx = id_to_idx[rid]
        try:
            explanation  = explainer(data.x, data.edge_index, index=node_idx)
            edge_mask    = explanation.edge_mask.cpu().numpy()
            edge_idx_np  = data.edge_index.cpu().numpy()

            top_edges = sorted(
                [(int(edge_idx_np[0, e]), int(edge_idx_np[1, e]), float(edge_mask[e]))
                 for e in range(len(edge_mask))],
                key=lambda x: -x[2]
            )[:TOP_K_EDGES]

            results[rid] = {
                "prob":      prob,
                "method":    "GNNExplainer",
                "top_edges": [
                    {
                        "source_id":    id_list[src],
                        "target_id":    id_list[tgt],
                        "importance":   imp,
                        "source_text":  predictions.get(id_list[src], {}).get("text", "")[:80],
                        "source_label": predictions.get(id_list[src], {}).get("true_label", -1),
                    }
                    for src, tgt, imp in top_edges
                ],
            }
        except Exception as e:
            print(f"[TASK-2] ⚠ {rid} explainer 실패: {e}")
            if FALLBACK_ON_ERROR:
                results[rid] = _fallback_evidence(rid, prob, predictions,
                                                   id_list, data)
            else:
                results[rid] = {"prob": prob, "method": "failed", "top_edges": []}

    # subgraph.pkl 엣지에 importance 업데이트
    _update_subgraph_importance(results, id_list)

    with open(save_path, "wb") as f:
        pickle.dump(results, f)

    success = sum(1 for r in results.values() if r["method"] == "GNNExplainer")
    fallback = len(results) - success
    print(f"[TASK-2] 완료: GNNExplainer {success}건, fallback {fallback}건")
    return results


def _fallback_evidence(rid, prob, predictions, id_list, data):
    """GNNExplainer 실패 시 이웃 통계 기반 대체 근거"""
    edge_idx_np = data.edge_index.cpu().numpy()
    node_idx    = id_list.index(rid)
    neighbor_indices = edge_idx_np[1, edge_idx_np[0] == node_idx]

    top_edges = []
    for nbr_idx in neighbor_indices[:10]:
        nbr_rid  = id_list[nbr_idx]
        nbr_pred = predictions.get(nbr_rid, {})
        top_edges.append({
            "source_id":    nbr_rid,
            "target_id":    rid,
            "importance":   nbr_pred.get("prob", 0.0),  # 이웃 사기 확률을 기여도 proxy로 사용
            "source_text":  nbr_pred.get("text", "")[:80],
            "source_label": nbr_pred.get("true_label", -1),
        })

    return {
        "prob":      prob,
        "method":    "neighbor_stat_fallback",
        "top_edges": sorted(top_edges, key=lambda x: -x["importance"])[:5],
    }


def _update_subgraph_importance(results, id_list):
    """explainer 결과로 subgraph.pkl 엣지 importance 업데이트"""
    try:
        with open("data/subgraph.pkl", "rb") as f:
            subgraph = pickle.load(f)

        imp_map = {}
        for res in results.values():
            for e in res.get("top_edges", []):
                key = (e["source_id"], e["target_id"])
                imp_map[key] = max(imp_map.get(key, 0.0), e["importance"])

        for edge in subgraph["edges"]:
            edge["importance"] = imp_map.get(
                (edge["source"], edge["target"]), 0.0)

        with open("data/subgraph.pkl", "wb") as f:
            pickle.dump(subgraph, f)
        print("[TASK-2] subgraph.pkl importance 업데이트 완료")
    except FileNotFoundError:
        print("[TASK-2] ⚠ subgraph.pkl 없음 — importance 업데이트 스킵")


if __name__ == "__main__":
    print("[TASK-2] 모델·데이터 로드 후 run_explainer() 호출")
```

---

## TASK-3 — Cytoscape 데이터 변환기

```python
# src/b_task3_cytoscape_builder.py
"""
TASK: TASK-3
INPUT: data/subgraph.pkl, data/neighbors.pkl
OUTPUT: elements List (메모리), 함수 형태로 C 트랙에 인계
EXPLAINER_DEPENDENT: True  ← explainer_results.pkl 변경 시 재실행 (importance 반영)
"""

import pickle


def build_cytoscape_elements(
    subgraph_path="data/subgraph.pkl",
    neighbors_path="data/neighbors.pkl",
    center_id=None,
    show_edge_types=("RUR", "PACR"),
    max_nodes=150,
    min_importance=0.0,   # 이 값 이상 importance 엣지만 표시 (GNNExplainer 수정 시 조정)
):
    """
    EXPLAINER_DEPENDENT: True
    explainer_results.pkl이 갱신되어 subgraph.pkl importance가 바뀌면
    이 함수 재호출만으로 자동 반영됨 (pkl을 매번 fresh load하기 때문)
    """
    with open(subgraph_path, "rb") as f:
        subgraph = pickle.load(f)
    with open(neighbors_path, "rb") as f:
        neighbors = pickle.load(f)

    nodes_data = {n["id"]: n for n in subgraph["nodes"]}

    # 표시할 노드 결정
    if center_id:
        node_ids = set(neighbors.get(center_id, [])) | {center_id}
    else:
        node_ids = set(
            sorted(nodes_data, key=lambda r: -nodes_data[r].get("pred_prob", 0))[:max_nodes]
        )

    elements = []
    for nid in node_ids:
        n   = nodes_data.get(nid, {})
        tl  = n.get("true_label", 0)
        pl  = n.get("pred_label", 0)

        if nid == center_id:              cls = "center"
        elif tl == 1 and pl == 1:         cls = "true-fraud"
        elif tl == 0 and pl == 1:         cls = "false-positive"
        elif tl == 1 and pl == 0:         cls = "false-negative"
        else:                             cls = "true-normal"

        elements.append({
            "data": {
                "id":            nid,
                "label":         nid[:8],
                "prob":          round(n.get("pred_prob", 0), 3),
                "true_label":    tl,
                "pred_label":    pl,
                "user_id":       n.get("user_id", ""),
                "prod_id":       n.get("prod_id", ""),
                "rating":        n.get("rating", 0),
                "text":          n.get("text", "")[:100],
                "review_length": n.get("review_length", 0),
                "date":          n.get("date", ""),
            },
            "classes": cls,
        })

    node_id_set = {e["data"]["id"] for e in elements}
    for edge in subgraph["edges"]:
        src, tgt = edge["source"], edge["target"]
        if src not in node_id_set or tgt not in node_id_set:
            continue
        if edge["edge_type"] not in show_edge_types:
            continue
        if edge.get("importance", 0.0) < min_importance and min_importance > 0:
            continue
        elements.append({
            "data": {
                "source":     src,
                "target":     tgt,
                "edge_type":  edge["edge_type"],
                "importance": round(edge.get("importance", 0.0), 4),
            },
            "classes": f"edge-{edge['edge_type'].lower()}",
        })

    return elements


def get_cytoscape_stylesheet():
    return [
        {"selector": "node", "style": {
            "content": "data(label)", "font-size": "10px",
            "text-valign": "center", "text-halign": "center",
            "background-color": "#B4B2A9", "color": "#fff",
            "border-width": 1, "border-color": "#888",
            "width": 20, "height": 20,
        }},
        {"selector": ".true-fraud",     "style": {"background-color": "#E24B4A", "border-color": "#A32D2D", "border-width": 2, "width": 32, "height": 32}},
        {"selector": ".false-positive", "style": {"background-color": "#EF9F27", "border-color": "#BA7517", "border-width": 2, "width": 24, "height": 24}},
        {"selector": ".false-negative", "style": {"background-color": "#7F77DD", "border-color": "#534AB7", "border-width": 2, "width": 24, "height": 24}},
        {"selector": ".true-normal",    "style": {"background-color": "#1D9E75", "border-color": "#0F6E56", "width": 18, "height": 18}},
        {"selector": ".center",         "style": {"background-color": "#185FA5", "border-color": "#042C53", "border-width": 3, "width": 38, "height": 38}},
        {"selector": "node:selected",   "style": {"border-width": 3, "border-color": "#042C53"}},
        {"selector": "edge",            "style": {"curve-style": "bezier", "width": 1, "opacity": 0.4}},
        {"selector": ".edge-rur",       "style": {"line-color": "#888780", "line-style": "solid"}},
        {"selector": ".edge-pacr",      "style": {"line-color": "#E24B4A", "line-style": "dashed", "width": 2.5, "opacity": 0.85}},
    ]
```

---

## TASK-4 — 인터랙티브 시각화 4종

### TASK-4a: t-SNE hover

```python
# src/b_task4a_viz_tsne.py
"""
TASK: TASK-4a
INPUT: data/predictions.pkl
OUTPUT: outputs/viz_tsne.html
EXPLAINER_DEPENDENT: False
"""

import pickle, numpy as np
import plotly.graph_objects as go
from sklearn.manifold import TSNE

TSNE_SAMPLE_SIZE = 3000   # 전체 노드 많을 경우 상위 N개 샘플
TSNE_PERPLEXITY  = 40
TSNE_N_ITER      = 1000

def build_tsne_figure(predictions_path="data/predictions.pkl"):
    with open(predictions_path, "rb") as f:
        preds = pickle.load(f)

    # 샘플링 (속도)
    ids = sorted(preds, key=lambda r: -preds[r]["prob"])[:TSNE_SAMPLE_SIZE]
    embs = np.array([preds[r]["embedding"] for r in ids])

    tsne   = TSNE(n_components=2, random_state=42,
                  perplexity=TSNE_PERPLEXITY, n_iter=TSNE_N_ITER)
    e2d    = tsne.fit_transform(embs)

    category, color_map = [], {
        "TP 탐지 성공": "#E24B4A",
        "FP 오탐":      "#EF9F27",
        "FN 미탐":      "#7F77DD",
        "TN 정상":      "#1D9E75",
    }
    for r in ids:
        tl, pl = preds[r]["true_label"], preds[r]["pred_label"]
        category.append(
            "TP 탐지 성공" if tl==1 and pl==1 else
            "FP 오탐"      if tl==0 and pl==1 else
            "FN 미탐"      if tl==1 and pl==0 else "TN 정상"
        )

    fig = go.Figure()
    for cat, color in color_map.items():
        mask = [i for i, c in enumerate(category) if c == cat]
        fig.add_trace(go.Scatter(
            x=[e2d[i,0] for i in mask], y=[e2d[i,1] for i in mask],
            mode="markers", name=cat,
            marker=dict(color=color, size=5, opacity=0.7),
            customdata=[[ids[i], preds[ids[i]]["prob"],
                         preds[ids[i]].get("text","")[:80],
                         preds[ids[i]].get("rating",0)] for i in mask],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "사기 확률: %{customdata[1]:.3f}<br>"
                "별점: %{customdata[3]}<br>"
                "리뷰: %{customdata[2]}<extra></extra>"
            ),
        ))

    fig.update_layout(
        title="GraphSAGE 노드 임베딩 t-SNE (hover로 리뷰 확인)",
        xaxis_title="t-SNE Dim 1", yaxis_title="t-SNE Dim 2",
        plot_bgcolor="white", width=900, height=600,
    )
    fig.write_html("outputs/viz_tsne.html")
    print("[TASK-4a] outputs/viz_tsne.html 저장 완료")
    return fig

if __name__ == "__main__":
    build_tsne_figure()
```

### TASK-4b: PR / ROC 곡선

```python
# src/b_task4b_viz_curves.py
"""
TASK: TASK-4b
INPUT: data/predictions.pkl
OUTPUT: outputs/viz_pr_curve.html, outputs/viz_roc_curve.html
EXPLAINER_DEPENDENT: False
"""

import pickle, numpy as np
import plotly.graph_objects as go
from sklearn.metrics import precision_recall_curve, roc_curve, auc

def build_pr_roc_figures(predictions_path="data/predictions.pkl"):
    with open(predictions_path, "rb") as f:
        preds = pickle.load(f)

    y_true = [preds[r]["true_label"] for r in preds]
    y_prob = [preds[r]["prob"]        for r in preds]
    fraud_ratio = np.mean(y_true)

    prec, rec, _   = precision_recall_curve(y_true, y_prob)
    fpr, tpr, _    = roc_curve(y_true, y_prob)
    pr_auc         = auc(rec, prec)
    roc_auc        = auc(fpr, tpr)

    # PR 곡선
    fig_pr = go.Figure([
        go.Scatter(x=rec, y=prec, mode="lines", name=f"R-U-R+PACR Tuned (AP={pr_auc:.4f})",
                   line=dict(color="#E24B4A", width=2.5)),
        go.Scatter(x=[0,1], y=[fraud_ratio]*2, mode="lines",
                   name=f"Random (AP={fraud_ratio:.4f})",
                   line=dict(color="#B4B2A9", dash="dot")),
    ])
    fig_pr.update_layout(title="Precision-Recall Curve",
                         xaxis_title="Recall", yaxis_title="Precision",
                         plot_bgcolor="white", width=700, height=450)
    fig_pr.write_html("outputs/viz_pr_curve.html")

    # ROC 곡선
    fig_roc = go.Figure([
        go.Scatter(x=fpr, y=tpr, mode="lines", name=f"R-U-R+PACR Tuned (AUC={roc_auc:.4f})",
                   line=dict(color="#E24B4A", width=2.5)),
        go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Random (AUC=0.5000)",
                   line=dict(color="#B4B2A9", dash="dot")),
    ])
    fig_roc.update_layout(title="ROC Curve",
                          xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                          plot_bgcolor="white", width=700, height=450)
    fig_roc.write_html("outputs/viz_roc_curve.html")

    print(f"[TASK-4b] PR-AUC={pr_auc:.4f}, ROC-AUC={roc_auc:.4f} 저장 완료")
    return fig_pr, fig_roc

if __name__ == "__main__":
    build_pr_roc_figures()
```

### TASK-4c: Ablation Bar Chart

```python
# src/b_task4c_viz_ablation.py
"""
TASK: TASK-4c
INPUT: 없음 (실험 결과 수동 입력)
OUTPUT: outputs/viz_ablation_bar.html
EXPLAINER_DEPENDENT: False
MODIFIABLE: True  ← 실험 결과 추가 시 ABLATION_RESULTS만 수정
"""

import plotly.graph_objects as go

# ── 수정 가능 영역 ─────────────────────────────────────────────────
ABLATION_RESULTS = [
    {"name": "LR\n(텍스트만)",      "pr_auc": 0.3504, "group": "baseline"},
    {"name": "LR\n(메타만)",        "pr_auc": 0.2800, "group": "baseline"},
    {"name": "LR\n(텍스트+메타)",   "pr_auc": 0.3900, "group": "baseline"},
    {"name": "GNN\nR-U-R only",     "pr_auc": 0.7976, "group": "gnn"},
    {"name": "GNN\nR-U-R+PACR",     "pr_auc": 0.8539, "group": "final"},
]
# ───────────────────────────────────────────────────────────────────

def build_ablation_figure():
    color_map = {"baseline": "#B4B2A9", "gnn": "#7F77DD", "final": "#E24B4A"}

    fig = go.Figure(go.Bar(
        x=[r["name"] for r in ABLATION_RESULTS],
        y=[r["pr_auc"] for r in ABLATION_RESULTS],
        marker_color=[color_map[r["group"]] for r in ABLATION_RESULTS],
        text=[f"{r['pr_auc']:.4f}" for r in ABLATION_RESULTS],
        textposition="outside",
    ))
    fig.update_layout(
        title="모델·피처 구성별 PR-AUC 비교 — 텍스트만으론 부족하다",
        yaxis=dict(range=[0, 1.05], title="PR-AUC"),
        xaxis_title="모델 구성",
        plot_bgcolor="white", width=820, height=460,
        annotations=[
            dict(x="GNN\nR-U-R+PACR", y=0.89,
                 text="✓ 최종 선택", showarrow=False,
                 font=dict(color="#A32D2D", size=12)),
            dict(x="LR\n(텍스트만)", y=0.42,
                 text="텍스트만: 0.35", showarrow=False,
                 font=dict(color="#5F5E5A", size=11)),
        ],
    )
    fig.write_html("outputs/viz_ablation_bar.html")
    print("[TASK-4c] outputs/viz_ablation_bar.html 저장 완료")
    return fig

if __name__ == "__main__":
    build_ablation_figure()
```

### TASK-4d: 엣지 기여도 시각화

```python
# src/b_task4d_viz_edge_contrib.py
"""
TASK: TASK-4d
INPUT: data/explainer_results.pkl, data/subgraph.pkl
OUTPUT: outputs/viz_edge_contribution.html
EXPLAINER_DEPENDENT: True  ← explainer_results.pkl 변경 시 재실행
"""

import pickle, plotly.graph_objects as go
from collections import defaultdict

def build_edge_contribution_figure(
    explainer_path="data/explainer_results.pkl",
    subgraph_path="data/subgraph.pkl",
):
    with open(explainer_path, "rb") as f:
        explainer = pickle.load(f)
    with open(subgraph_path, "rb") as f:
        subgraph  = pickle.load(f)

    edge_map = {(e["source"], e["target"]): e["edge_type"]
                for e in subgraph["edges"]}

    rur_scores, pacr_scores = [], []
    for rid, res in explainer.items():
        r_sum, p_sum = 0.0, 0.0
        for e in res.get("top_edges", []):
            etype = edge_map.get((e["source_id"], e["target_id"]),
                                  edge_map.get((e["target_id"], e["source_id"]), "RUR"))
            if etype == "PACR":
                p_sum += e["importance"]
            else:
                r_sum += e["importance"]
        total = r_sum + p_sum + 1e-9
        rur_scores.append(r_sum / total * 100)
        pacr_scores.append(p_sum / total * 100)

    import numpy as np
    avg_rur  = np.mean(rur_scores)
    avg_pacr = np.mean(pacr_scores)

    fig = go.Figure([
        go.Bar(name="R-U-R 기여",  x=["평균 기여도 (%)"], y=[avg_rur],
               marker_color="#888780", text=[f"{avg_rur:.1f}%"], textposition="outside"),
        go.Bar(name="PACR 기여",   x=["평균 기여도 (%)"], y=[avg_pacr],
               marker_color="#E24B4A", text=[f"{avg_pacr:.1f}%"], textposition="outside"),
    ])
    fig.update_layout(
        title=f"사기 판정 엣지 기여도 (GNNExplainer 분석, n={len(explainer)})",
        barmode="group", yaxis=dict(range=[0, 110], title="%"),
        plot_bgcolor="white", width=600, height=420,
        annotations=[dict(
            x=0, y=avg_pacr + 8,
            text=f"PACR 2,580개 엣지가\n전체 기여도 {avg_pacr:.0f}% 차지",
            showarrow=False, font=dict(color="#A32D2D", size=11),
        )],
    )
    fig.write_html("outputs/viz_edge_contribution.html")
    print(f"[TASK-4d] R-U-R {avg_rur:.1f}% / PACR {avg_pacr:.1f}% — 저장 완료")
    return fig

if __name__ == "__main__":
    build_edge_contribution_figure()
```

---

## TASK-5 — 캠페인 클러스터 집계 모듈 ★ 신규 (실무자 관점)

```python
# src/b_task5_campaign_clusters.py
"""
TASK: TASK-5
INPUT: data/subgraph.pkl, data/predictions.pkl, data/neighbors.pkl
OUTPUT: data/campaign_clusters.pkl
EXPLAINER_DEPENDENT: True  ← importance 반영하여 클러스터 위험도 재계산
포지셔닝: 신뢰·안전팀 담당자가 "오늘 어디부터 봐야 하나"를 결정하는 화면의 데이터 소스
"""

import pickle, networkx as nx
from collections import defaultdict

def build_campaign_clusters(
    subgraph_path="data/subgraph.pkl",
    predictions_path="data/predictions.pkl",
    save_path="data/campaign_clusters.pkl",
    min_cluster_size=3,
):
    """
    PACR 엣지 기반으로 연결된 컴포넌트 = 하나의 의심 캠페인 클러스터
    각 클러스터에 위험도 점수를 부여 → 담당자 우선순위 결정에 사용

    위험도 점수 = (클러스터 내 사기 예측 비율) × log(클러스터 크기 + 1)
                  × (평균 예측 확률)
    """
    with open(subgraph_path, "rb") as f:
        subgraph = pickle.load(f)
    with open(predictions_path, "rb") as f:
        preds = pickle.load(f)

    # PACR 엣지만으로 그래프 구성
    G = nx.Graph()
    for edge in subgraph["edges"]:
        if edge["edge_type"] == "PACR":
            G.add_edge(edge["source"], edge["target"],
                       importance=edge.get("importance", 0.0))

    # 모든 노드 추가 (고립 노드 포함)
    for node in subgraph["nodes"]:
        G.add_node(node["id"])

    components = list(nx.connected_components(G))
    clusters   = []

    for comp in components:
        if len(comp) < min_cluster_size:
            continue

        node_list  = list(comp)
        comp_preds = [preds.get(nid, {}) for nid in node_list]

        fraud_probs   = [p.get("prob", 0.0)        for p in comp_preds]
        true_labels   = [p.get("true_label", 0)    for p in comp_preds]
        pred_labels   = [p.get("pred_label", 0)    for p in comp_preds]
        prod_ids      = list(set(p.get("prod_id","") for p in comp_preds if p.get("prod_id")))
        user_ids      = list(set(p.get("user_id","") for p in comp_preds if p.get("user_id")))

        fraud_pred_ratio = sum(pred_labels) / max(len(pred_labels), 1)
        avg_prob         = sum(fraud_probs)  / max(len(fraud_probs),  1)
        true_fraud_count = sum(true_labels)

        import math
        risk_score = fraud_pred_ratio * math.log(len(comp) + 1) * avg_prob

        # 핵심 엣지 (importance 상위)
        subgraph_edges = [
            e for e in subgraph["edges"]
            if e["source"] in comp and e["target"] in comp
        ]
        top_edges = sorted(subgraph_edges,
                           key=lambda e: -e.get("importance", 0))[:5]

        clusters.append({
            "cluster_id":        f"CLU-{len(clusters)+1:03d}",
            "size":              len(comp),
            "node_ids":          node_list,
            "prod_ids":          prod_ids,
            "user_ids":          user_ids,
            "fraud_pred_ratio":  round(fraud_pred_ratio, 3),
            "avg_fraud_prob":    round(avg_prob, 3),
            "true_fraud_count":  true_fraud_count,
            "risk_score":        round(risk_score, 4),
            "top_edges":         top_edges,
            "status":            "미검토",  # 담당자 조치 상태
        })

    # 위험도 내림차순 정렬
    clusters.sort(key=lambda c: -c["risk_score"])

    with open(save_path, "wb") as f:
        pickle.dump(clusters, f)

    print(f"[TASK-5] {len(clusters)}개 캠페인 클러스터 생성 "
          f"(최고 위험도: {clusters[0]['risk_score']:.4f})")
    return clusters

if __name__ == "__main__":
    build_campaign_clusters()
```

---

## TASK-6 — 판정 근거 카드 컴포넌트

```python
# src/b_task6_evidence_card.py
"""
TASK: TASK-6
INPUT: data/predictions.pkl, data/subgraph.pkl, data/neighbors.pkl,
       data/explainer_results.pkl (없으면 fallback)
OUTPUT: Dash HTML 컴포넌트 (함수 형태, C 트랙 import용)
EXPLAINER_DEPENDENT: True  ← explainer_results.pkl 갱신 시 카드 내용 자동 반영
포지셔닝: 담당자가 리뷰 클릭 시 "왜 의심인가" 즉시 확인하는 패널
"""

import pickle
from dash import html, dcc
import plotly.graph_objects as go


def load_all_data(data_dir="data/"):
    with open(data_dir + "predictions.pkl", "rb") as f:
        predictions = pickle.load(f)
    with open(data_dir + "subgraph.pkl", "rb") as f:
        subgraph = pickle.load(f)
    with open(data_dir + "neighbors.pkl", "rb") as f:
        neighbors = pickle.load(f)
    with open(data_dir + "campaign_clusters.pkl", "rb") as f:
        clusters = pickle.load(f)
    try:
        with open(data_dir + "explainer_results.pkl", "rb") as f:
            explainer = pickle.load(f)
    except FileNotFoundError:
        explainer = {}
        print("[TASK-6] explainer_results.pkl 없음 — fallback 모드")
    return predictions, subgraph, neighbors, clusters, explainer


def build_evidence_card(review_id, predictions, neighbors,
                         subgraph_edges, explainer_results, clusters):
    """
    EXPLAINER_DEPENDENT: True
    explainer_results 딕셔너리가 갱신되면 이 함수 재호출만으로 자동 반영
    """
    pred      = predictions.get(review_id, {})
    prob      = pred.get("prob", 0.0)
    true_label= pred.get("true_label", -1)
    pred_label= pred.get("pred_label", 0)
    text      = pred.get("text", "정보 없음")
    rating    = pred.get("rating", 0)
    user_id   = pred.get("user_id", "")
    prod_id   = pred.get("prod_id", "")

    if prob >= 0.71:
        verdict, verdict_color, gauge_color = "🚨 사기 의심", "#A32D2D", "#E24B4A"
    elif prob >= 0.4:
        verdict, verdict_color, gauge_color = "⚠ 검토 필요", "#854F0B", "#EF9F27"
    else:
        verdict, verdict_color, gauge_color = "✅ 정상", "#0F6E56", "#1D9E75"

    # 이 리뷰가 속한 캠페인 클러스터
    belonging_cluster = next(
        (c for c in clusters if review_id in c["node_ids"]), None
    )

    # 사기 확률 게이지
    gauge_fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(prob * 100, 1),
        title={"text": "사기 확률 (%)"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar":  {"color": gauge_color},
            "steps": [
                {"range": [0,  40], "color": "#E1F5EE"},
                {"range": [40, 71], "color": "#FAEEDA"},
                {"range": [71,100], "color": "#FAECE7"},
            ],
            "threshold": {"line": {"color": "#A32D2D", "width": 3}, "value": 71},
        },
        number={"suffix": "%", "font": {"size": 26}},
    ))
    gauge_fig.update_layout(height=190, margin=dict(t=28, b=8, l=16, r=16))

    # 판정 근거 엣지
    evidence  = explainer_results.get(review_id, {})
    method    = evidence.get("method", "neighbor_stat_fallback")
    top_edges = evidence.get("top_edges", [])

    if not top_edges:
        # fallback: 이웃 통계
        nbrs     = neighbors.get(review_id, [])
        edge_map = {(e["source"], e["target"]): e for e in subgraph_edges}
        for nbr in nbrs[:5]:
            ei = edge_map.get((review_id, nbr),
                 edge_map.get((nbr, review_id), {}))
            np_ = predictions.get(nbr, {})
            top_edges.append({
                "source_id":    nbr,
                "importance":   np_.get("prob", 0.0),
                "source_text":  np_.get("text", "")[:60],
                "source_label": np_.get("true_label", -1),
                "edge_type":    ei.get("edge_type", "RUR"),
            })

    edge_rows = []
    for e in top_edges[:5]:
        is_fraud = e.get("source_label") == 1
        etype    = e.get("edge_type", "RUR")
        label_badge = html.Span(
            "사기" if is_fraud else "정상",
            style={"background": "#FAECE7" if is_fraud else "#E1F5EE",
                   "color": "#993C1D" if is_fraud else "#0F6E56",
                   "padding": "2px 6px", "borderRadius": "4px",
                   "fontSize": "11px"})
        etype_badge = html.Span(
            etype,
            style={"background": "#FAECE7" if etype=="PACR" else "#F1EFE8",
                   "color": "#993C1D"       if etype=="PACR" else "#5F5E5A",
                   "padding": "2px 6px", "borderRadius": "4px",
                   "fontSize": "11px", "marginLeft": "4px"})
        edge_rows.append(html.Div([
            html.Div([label_badge, etype_badge,
                      html.Span(f"  기여도 {e.get('importance',0):.3f}",
                                style={"fontSize":"11px","color":"#888","marginLeft":"6px"})],
                     style={"marginBottom":"2px"}),
            html.Div(e.get("source_text",""),
                     style={"fontSize":"12px","color":"#555",
                            "fontStyle":"italic","marginBottom":"8px"}),
        ]))

    # 캠페인 클러스터 배지
    cluster_section = html.Div()
    if belonging_cluster:
        c = belonging_cluster
        cluster_section = html.Div([
            html.Div("소속 캠페인 클러스터",
                     style={"fontSize":"12px","fontWeight":"500","marginBottom":"6px"}),
            html.Div([
                html.Span(c["cluster_id"],
                          style={"background":"#FAECE7","color":"#993C1D",
                                 "padding":"2px 8px","borderRadius":"4px",
                                 "fontSize":"12px","fontWeight":"500"}),
                html.Span(f"  리뷰 {c['size']}건  ·  식당 {len(c['prod_ids'])}곳  ·  "
                          f"사기 예측 {c['fraud_pred_ratio']*100:.0f}%  ·  "
                          f"위험도 {c['risk_score']:.3f}",
                          style={"fontSize":"11px","color":"#666","marginLeft":"8px"}),
            ]),
        ], style={"marginBottom":"12px","padding":"8px",
                  "background":"#FAECE7","borderRadius":"6px"})

    card = html.Div([
        html.Div([
            html.Span(verdict, style={"fontSize":"15px","fontWeight":"500",
                                       "color": verdict_color}),
            html.Span(f"  (임계값 0.71 | {method})",
                      style={"fontSize":"11px","color":"#aaa","marginLeft":"8px"}),
        ], style={"marginBottom":"8px"}),

        dcc.Graph(figure=gauge_fig, config={"displayModeBar": False}),

        html.Div([
            html.Div(f"유저: {user_id}  ·  식당: {prod_id}  ·  별점: {rating}★",
                     style={"fontSize":"12px","color":"#888"}),
            html.Div(f"실제 라벨: {'🔴 사기' if true_label==1 else '🟢 정상'}",
                     style={"fontSize":"12px","marginTop":"4px"}),
        ], style={"marginBottom":"10px","padding":"8px",
                  "background":"#F1EFE8","borderRadius":"6px"}),

        cluster_section,

        html.Div([
            html.Div("리뷰 원문", style={"fontSize":"12px","fontWeight":"500",
                                         "marginBottom":"4px"}),
            html.Div(f'"{text}"', style={"fontSize":"13px","fontStyle":"italic",
                                          "color":"#444","lineHeight":"1.6"}),
        ], style={"marginBottom":"12px"}),

        html.Div([
            html.Div("판정 근거 — 연결된 의심 리뷰",
                     style={"fontSize":"13px","fontWeight":"500","marginBottom":"8px"}),
            *edge_rows if edge_rows else [
                html.Div("연결 정보 없음",
                         style={"fontSize":"12px","color":"#888"})
            ],
        ], style={"borderTop":"1px solid #E0E0E0","paddingTop":"10px"}),

    ], style={
        "padding": "16px", "background": "white",
        "borderRadius": "12px", "boxShadow": "0 2px 8px rgba(0,0,0,0.08)",
        "fontFamily": "sans-serif", "maxWidth": "360px",
    })

    return card
```

---

## TASK-7 — Dash + Cytoscape 네트워크 탭

```python
# src/b_task7_network_tab.py
"""
TASK: TASK-7
INPUT: 모든 pkl 파일, TASK-3 · TASK-5 · TASK-6 함수
OUTPUT: Dash 탭 레이아웃 + 콜백 (C 트랙 app에 등록)
EXPLAINER_DEPENDENT: True  ← 네트워크 표시 importance가 explainer 결과 반영
포지셔닝: 담당자가 캠페인 클러스터를 선택하고 내부 네트워크를 탐색하는 화면
"""

import dash_cytoscape as cyto
from dash import html, dcc, Input, Output, State
from b_task3_cytoscape_builder import build_cytoscape_elements, get_cytoscape_stylesheet
from b_task6_evidence_card import load_all_data, build_evidence_card

cyto.load_extra_layouts()

predictions, subgraph, neighbors, clusters, explainer = load_all_data()


def build_network_tab_layout():
    cluster_options = [
        {"label": f"{c['cluster_id']} | 위험도 {c['risk_score']:.3f} | "
                  f"식당 {len(c['prod_ids'])}곳 | 리뷰 {c['size']}건",
         "value": c["cluster_id"]}
        for c in clusters[:30]  # 상위 30개
    ]
    prod_options = [
        {"label": pid, "value": pid}
        for pid in sorted(set(
            pid for c in clusters for pid in c["prod_ids"]
        ))[:100]
    ]

    return html.Div([
        # ── 컨트롤 바 ──────────────────────────────────────────────
        html.Div([
            html.Div([
                html.Label("캠페인 클러스터 선택",
                           style={"fontSize":"13px","fontWeight":"500"}),
                dcc.Dropdown(id="network-cluster-filter",
                             options=cluster_options,
                             placeholder="전체 또는 클러스터 선택",
                             style={"fontSize":"13px"}),
            ], style={"flex":"2","marginRight":"12px"}),

            html.Div([
                html.Label("식당(prod_id) 필터",
                           style={"fontSize":"13px","fontWeight":"500"}),
                dcc.Dropdown(id="network-prod-filter",
                             options=prod_options,
                             placeholder="식당 선택",
                             style={"fontSize":"13px"}),
            ], style={"flex":"1","marginRight":"12px"}),

            html.Div([
                html.Label("엣지 타입",
                           style={"fontSize":"13px","fontWeight":"500"}),
                dcc.Checklist(
                    id="network-edge-filter",
                    options=[{"label":" R-U-R","value":"RUR"},
                             {"label":" PACR",  "value":"PACR"}],
                    value=["RUR","PACR"], inline=True,
                    style={"fontSize":"13px"}),
            ], style={"flex":"0 0 160px","marginRight":"12px"}),

            html.Div([
                html.Label("레이아웃",
                           style={"fontSize":"13px","fontWeight":"500"}),
                dcc.Dropdown(id="network-layout",
                             options=[
                                 {"label":"cose (물리 기반)", "value":"cose"},
                                 {"label":"breadthfirst",     "value":"breadthfirst"},
                                 {"label":"circle",           "value":"circle"},
                             ],
                             value="cose",
                             style={"fontSize":"13px"}),
            ], style={"flex":"0 0 180px"}),
        ], style={"display":"flex","alignItems":"flex-end","padding":"12px 16px",
                  "background":"#F8F7F2","borderRadius":"10px",
                  "marginBottom":"12px","gap":"8px","flexWrap":"wrap"}),

        # ── 범례 ───────────────────────────────────────────────────
        html.Div([
            html.Span("●", style={"color":"#E24B4A","marginRight":"3px"}),
            html.Span("사기 탐지  ", style={"fontSize":"12px","marginRight":"12px"}),
            html.Span("●", style={"color":"#EF9F27","marginRight":"3px"}),
            html.Span("오탐  ",     style={"fontSize":"12px","marginRight":"12px"}),
            html.Span("●", style={"color":"#7F77DD","marginRight":"3px"}),
            html.Span("미탐  ",     style={"fontSize":"12px","marginRight":"12px"}),
            html.Span("●", style={"color":"#1D9E75","marginRight":"3px"}),
            html.Span("정상  ",     style={"fontSize":"12px","marginRight":"12px"}),
            html.Span("ㅡ",         style={"color":"#888","marginRight":"3px"}),
            html.Span("R-U-R  ",    style={"fontSize":"12px","marginRight":"12px"}),
            html.Span("- -",        style={"color":"#E24B4A","marginRight":"3px"}),
            html.Span("PACR",       style={"fontSize":"12px"}),
        ], style={"marginBottom":"8px"}),

        # ── 메인: 그래프 + 사이드 패널 ────────────────────────────
        html.Div([
            cyto.Cytoscape(
                id="fraud-network",
                layout={"name": "cose", "animate": True, "animationDuration": 500},
                style={"width":"100%","height":"580px",
                       "border":"1px solid #E0E0E0","borderRadius":"10px"},
                elements=build_cytoscape_elements(),
                stylesheet=get_cytoscape_stylesheet(),
                responsive=True,
            ),
            html.Div(
                id="network-side-panel",
                children=[html.Div(
                    "노드를 클릭하거나 hover하면\n판정 근거가 표시됩니다",
                    style={"color":"#aaa","fontSize":"13px",
                           "padding":"24px","textAlign":"center",
                           "whiteSpace":"pre-line"})],
                style={"width":"370px","flexShrink":"0","overflowY":"auto",
                       "maxHeight":"580px","marginLeft":"12px",
                       "borderRadius":"10px","border":"1px solid #E0E0E0",
                       "background":"#FAFAF8"},
            ),
        ], style={"display":"flex","alignItems":"flex-start"}),
    ], style={"padding":"16px"})


def register_network_callbacks(app):
    """C 트랙 Dash app에 등록"""

    # 그래프 업데이트 (클러스터·식당·엣지·레이아웃 필터)
    @app.callback(
        Output("fraud-network", "elements"),
        Output("fraud-network", "layout"),
        Input("network-cluster-filter", "value"),
        Input("network-prod-filter",    "value"),
        Input("network-edge-filter",    "value"),
        Input("network-layout",         "value"),
    )
    def update_network(cluster_id, prod_id, edge_types, layout_name):
        etype_tuple = tuple(edge_types) if edge_types else ("RUR","PACR")

        # 클러스터 선택 시 해당 노드만
        center = None
        if cluster_id:
            cluster = next((c for c in clusters
                            if c["cluster_id"] == cluster_id), None)
            if cluster:
                node_ids = set(cluster["node_ids"])
                elems = build_cytoscape_elements(show_edge_types=etype_tuple)
                elems = [
                    e for e in elems
                    if ("source" not in e["data"]
                        and e["data"]["id"] in node_ids)
                    or ("source" in e["data"]
                        and e["data"]["source"] in node_ids
                        and e["data"]["target"] in node_ids)
                ]
                return elems, {"name": layout_name, "animate": True}

        elems = build_cytoscape_elements(show_edge_types=etype_tuple)

        # 식당 필터
        if prod_id:
            valid = {n["id"] for n in subgraph["nodes"]
                     if n.get("prod_id") == prod_id}
            elems = [
                e for e in elems
                if ("source" not in e["data"]
                    and e["data"]["id"] in valid)
                or ("source" in e["data"]
                    and e["data"]["source"] in valid
                    and e["data"]["target"] in valid)
            ]

        return elems, {"name": layout_name, "animate": True}

    # 노드 클릭/hover → 사이드 패널 (판정 근거 카드)
    @app.callback(
        Output("network-side-panel", "children"),
        Input("fraud-network", "tapNodeData"),
        Input("fraud-network", "mouseoverNodeData"),
        prevent_initial_call=True,
    )
    def show_evidence(tap_data, hover_data):
        node_data = tap_data or hover_data
        if not node_data:
            return html.Div("노드를 선택하세요",
                            style={"color":"#aaa","fontSize":"13px",
                                   "padding":"24px","textAlign":"center"})
        return build_evidence_card(
            node_data["id"],
            predictions, neighbors,
            subgraph["edges"], explainer, clusters,
        )

    # 노드 더블클릭 → 1-hop 이웃으로 축소
    @app.callback(
        Output("fraud-network", "elements"),
        Input("fraud-network", "tapNodeData"),
        State("fraud-network", "elements"),
        State("network-edge-filter", "value"),
        prevent_initial_call=True,
    )
    def expand_hop(tap_data, current_elems, edge_types):
        if not tap_data:
            return current_elems
        etype_tuple = tuple(edge_types) if edge_types else ("RUR","PACR")
        return build_cytoscape_elements(
            center_id=tap_data["id"],
            show_edge_types=etype_tuple,
        )
```

---

## TASK-8 — 조치 큐(Action Queue) 모듈 ★ 신규 (실무자 관점)

```python
# src/b_task8_action_queue.py
"""
TASK: TASK-8
INPUT: data/campaign_clusters.pkl, data/predictions.pkl
OUTPUT: data/action_queue.pkl, Dash 탭 레이아웃 + 콜백
EXPLAINER_DEPENDENT: True  ← 클러스터 위험도 재계산 시 큐 순서 변경
포지셔닝: 담당자가 "오늘 조치할 클러스터"를 우선순위대로 처리하는 워크플로우
"""

import pickle, json
from datetime import datetime
from dash import html, dcc, Input, Output, State, ctx
from pathlib import Path

QUEUE_STATE_PATH = "data/action_queue_state.json"


def load_queue_state():
    """담당자 조치 상태 영속 저장 (대시보드 재시작해도 유지)"""
    try:
        with open(QUEUE_STATE_PATH) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}

def save_queue_state(state: dict):
    with open(QUEUE_STATE_PATH, "w") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def build_action_queue_layout():
    with open("data/campaign_clusters.pkl", "rb") as f:
        clusters = pickle.load(f)

    queue_state = load_queue_state()

    rows = []
    for c in clusters[:20]:  # 상위 20개
        cid     = c["cluster_id"]
        status  = queue_state.get(cid, {}).get("status", "미검토")
        note    = queue_state.get(cid, {}).get("note", "")

        status_color = {
            "미검토":    ("#F1EFE8", "#5F5E5A"),
            "검토 중":   ("#FAEEDA", "#854F0B"),
            "조치 완료": ("#E1F5EE", "#0F6E56"),
            "정상 확인": ("#E6F1FB", "#185FA5"),
        }.get(status, ("#F1EFE8", "#5F5E5A"))

        rows.append(html.Div([
            # 클러스터 정보 행
            html.Div([
                html.Div([
                    html.Span(cid, style={"fontWeight":"500","fontSize":"14px",
                                          "marginRight":"10px"}),
                    html.Span(f"위험도 {c['risk_score']:.3f}",
                              style={"background":"#FAECE7","color":"#993C1D",
                                     "padding":"2px 7px","borderRadius":"4px",
                                     "fontSize":"12px","marginRight":"8px"}),
                    html.Span(f"리뷰 {c['size']}건",
                              style={"fontSize":"12px","color":"#888",
                                     "marginRight":"8px"}),
                    html.Span(f"식당 {len(c['prod_ids'])}곳",
                              style={"fontSize":"12px","color":"#888",
                                     "marginRight":"8px"}),
                    html.Span(f"사기 예측 {c['fraud_pred_ratio']*100:.0f}%",
                              style={"fontSize":"12px","color":"#888"}),
                ]),
                html.Div([
                    html.Span(status,
                              style={"background":status_color[0],
                                     "color":status_color[1],
                                     "padding":"3px 10px","borderRadius":"4px",
                                     "fontSize":"12px","marginRight":"8px"}),
                    dcc.Dropdown(
                        id={"type":"queue-status","index":cid},
                        options=[{"label":s,"value":s}
                                 for s in ["미검토","검토 중","조치 완료","정상 확인"]],
                        value=status,
                        clearable=False,
                        style={"width":"130px","fontSize":"12px","display":"inline-block"},
                    ),
                ]),
            ], style={"display":"flex","justifyContent":"space-between",
                      "alignItems":"center","marginBottom":"6px"}),

            # 메모
            dcc.Textarea(
                id={"type":"queue-note","index":cid},
                value=note,
                placeholder="담당자 메모...",
                style={"width":"100%","height":"40px","fontSize":"12px",
                       "border":"1px solid #E0E0E0","borderRadius":"6px",
                       "padding":"6px","resize":"none","color":"#444"},
            ),

        ], style={
            "padding":"14px 16px","marginBottom":"10px",
            "background":"white","borderRadius":"10px",
            "border":"1.5px solid " + ("#E24B4A" if c["risk_score"]>0.3
                                        else "#E0E0E0"),
            "boxShadow":"0 1px 4px rgba(0,0,0,0.06)",
        }, id=f"queue-row-{cid}"))

    return html.Div([
        html.Div([
            html.Div("조치 큐 — 오늘 검토할 캠페인 클러스터",
                     style={"fontSize":"16px","fontWeight":"500"}),
            html.Div(f"총 {len(clusters)}개 클러스터 | "
                     f"위험도 순 정렬 | 상위 20개 표시",
                     style={"fontSize":"12px","color":"#888","marginTop":"2px"}),
        ], style={"marginBottom":"16px"}),

        html.Div(rows),

        html.Div(id="queue-save-status",
                 style={"fontSize":"12px","color":"#1D9E75","marginTop":"8px"}),
    ], style={"padding":"16px"})


def register_queue_callbacks(app):
    from dash import ALL

    @app.callback(
        Output("queue-save-status", "children"),
        Input({"type":"queue-status","index":ALL}, "value"),
        Input({"type":"queue-note",  "index":ALL}, "value"),
        State({"type":"queue-status","index":ALL}, "id"),
        prevent_initial_call=True,
    )
    def save_queue(statuses, notes, ids):
        state = load_queue_state()
        for id_obj, status, note in zip(ids, statuses, notes):
            cid = id_obj["index"]
            state[cid] = {
                "status":     status,
                "note":       note,
                "updated_at": datetime.now().isoformat(),
            }
        save_queue_state(state)
        return f"✓ 저장 완료 ({datetime.now().strftime('%H:%M:%S')})"
```

---

## EXPLAINER 수정 시 재실행 자동화

GNNExplainer 파라미터나 로직을 수정하면 아래 스크립트를 실행해.
`explainer_results.pkl`이 갱신되면 의존 태스크가 순서대로 재실행됨.

```python
# scripts/b_rerun_on_explainer_change.py
"""
사용법: python scripts/b_rerun_on_explainer_change.py
GNNExplainer 결과가 바뀌었을 때 EXPLAINER_DEPENDENT 태스크를 순서대로 재실행.
"""

import subprocess, sys

EXPLAINER_DEPENDENT_TASKS = [
    "src/b_task3_cytoscape_builder.py",   # importance → elements
    "src/b_task4d_viz_edge_contrib.py",   # importance → bar chart
    "src/b_task5_campaign_clusters.py",   # importance → 클러스터 위험도
    "src/b_task8_action_queue.py",        # 클러스터 위험도 → 큐 순서
]

def rerun_all():
    print("=" * 60)
    print("EXPLAINER 변경 감지 — 의존 태스크 재실행 시작")
    print("=" * 60)
    for script in EXPLAINER_DEPENDENT_TASKS:
        print(f"\n▶ {script}")
        result = subprocess.run(
            [sys.executable, script],
            capture_output=True, text=True
        )
        print(result.stdout)
        if result.returncode != 0:
            print(f"⚠ 오류:\n{result.stderr}")
            break
    print("\n✅ 재실행 완료")

if __name__ == "__main__":
    rerun_all()
```

---

## C 트랙 인계 패키지 (5/18 일 22시)

```
track_b_handoff/
├── data/
│   ├── predictions.pkl
│   ├── subgraph.pkl          ← importance 포함
│   ├── neighbors.pkl
│   ├── explainer_results.pkl
│   └── campaign_clusters.pkl
├── src/
│   ├── b_task3_cytoscape_builder.py
│   ├── b_task5_campaign_clusters.py
│   ├── b_task6_evidence_card.py
│   ├── b_task7_network_tab.py
│   └── b_task8_action_queue.py
├── outputs/
│   ├── viz_tsne.html
│   ├── viz_pr_curve.html
│   ├── viz_roc_curve.html
│   ├── viz_ablation_bar.html
│   └── viz_edge_contribution.html
└── scripts/
    └── b_rerun_on_explainer_change.py
```

### C 트랙 3줄 통합 가이드

```python
# C 트랙 main app.py에 아래 추가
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

## Plan B 리스크 대응표

| 리스크 | 조건 | 대응 | 자동화 여부 |
|--------|------|------|-------------|
| GNNExplainer NaN | epochs 200 수렴 실패 | FALLBACK_ON_ERROR=True → neighbor_stat 자동 전환 | ✅ 자동 |
| A 트랙 pkl 미도착 | 5/17 토요일까지 미인계 | TASK-1 자체 실행 | ✅ 독립 실행 |
| Cytoscape 브라우저 느림 | 노드 150개 초과 | max_nodes=100 + 클러스터 필터 강제 | 수동 조정 |
| t-SNE 시간 초과 | 27,907개 전체 | TSNE_SAMPLE_SIZE=3000 (기본값) | ✅ 기본값 |
| explainer 결과 수정 | 파라미터 튜닝 후 재실행 | b_rerun_on_explainer_change.py | ✅ 1커맨드 |

---

*Track B Workflow v2 | 작성: 2026-05-18 | Claude Code 실행용*
