"""
TASK: TASK-3
INPUT: data/subgraph.pkl, data/neighbors.pkl
OUTPUT: elements List (메모리), 함수 형태로 C 트랙에 인계
EXPLAINER_DEPENDENT: True  ← explainer_results.pkl 변경 시 재실행 (importance 반영)
"""

import os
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


if __name__ == "__main__":
    import sys
    DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

    subgraph_path  = os.path.join(DATA_DIR, "subgraph.pkl")
    neighbors_path = os.path.join(DATA_DIR, "neighbors.pkl")

    print("=" * 50)
    print("TASK-3 — Cytoscape 빌더 검증")
    print("=" * 50)

    # 1. 전체 top-150 노드 기본 테스트
    elems = build_cytoscape_elements(subgraph_path, neighbors_path, max_nodes=150)
    nodes = [e for e in elems if "source" not in e["data"]]
    edges = [e for e in elems if "source" in e["data"]]
    print(f"\n[기본] 노드 {len(nodes)}개 / 엣지 {len(edges)}개")

    # 2. importance 필터 테스트
    elems_imp = build_cytoscape_elements(
        subgraph_path, neighbors_path, max_nodes=150, min_importance=0.1
    )
    edges_imp = [e for e in elems_imp if "source" in e["data"]]
    print(f"[importance≥0.1 필터] 엣지 {len(edges_imp)}개")

    # 3. 클래스 분포
    class_counts = {}
    for e in nodes:
        cls = e.get("classes", "unknown")
        class_counts[cls] = class_counts.get(cls, 0) + 1
    print(f"[노드 클래스] {class_counts}")

    # 4. 엣지 타입 분포
    edge_type_counts = {}
    for e in edges:
        et = e["data"].get("edge_type", "unknown")
        edge_type_counts[et] = edge_type_counts.get(et, 0) + 1
    print(f"[엣지 타입] {edge_type_counts}")

    # 5. stylesheet 검증
    ss = get_cytoscape_stylesheet()
    print(f"[stylesheet] {len(ss)}개 규칙")

    print("\n✅ TASK-3 완료 — C 트랙 import 준비됨")
