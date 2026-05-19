"""
TASK: TASK-5
INPUT: data/subgraph.pkl, data/predictions.pkl, data/neighbors.pkl
OUTPUT: data/campaign_clusters.pkl
EXPLAINER_DEPENDENT: True  ← importance 반영하여 클러스터 위험도 재계산
포지셔닝: 신뢰·안전팀 담당자가 "오늘 어디부터 봐야 하나"를 결정하는 화면의 데이터 소스
"""

import pickle, networkx as nx, math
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
