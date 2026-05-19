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
            *(edge_rows if edge_rows else [
                html.Div("연결 정보 없음",
                         style={"fontSize":"12px","color":"#888"})
            ]),
        ], style={"borderTop":"1px solid #E0E0E0","paddingTop":"10px"}),

    ], style={
        "padding": "16px", "background": "white",
        "borderRadius": "12px", "boxShadow": "0 2px 8px rgba(0,0,0,0.08)",
        "fontFamily": "sans-serif", "maxWidth": "360px",
    })

    return card


if __name__ == "__main__":
    import os
    DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "")

    print("=" * 50)
    print("TASK-6 — 판정 근거 카드 검증")
    print("=" * 50)

    predictions, subgraph, neighbors, clusters, explainer = load_all_data(DATA_DIR)
    print(f"\n[로드] predictions {len(predictions)}개 / clusters {len(clusters)}개 "
          f"/ explainer {len(explainer)}개")

    # explainer 결과가 있는 사기 노드 우선, 없으면 사기 예측 노드
    target_id = next(
        (rid for rid in explainer if predictions.get(rid, {}).get("pred_label") == 1),
        next((rid for rid, p in predictions.items() if p.get("pred_label") == 1), None)
    )

    subgraph_edges = subgraph["edges"]
    card = build_evidence_card(target_id, predictions, neighbors,
                               subgraph_edges, explainer, clusters)

    pred = predictions.get(target_id, {})
    print(f"[테스트 노드] review_id={target_id} / prob={pred.get('prob', 0):.4f} "
          f"/ true_label={pred.get('true_label')} / pred_label={pred.get('pred_label')}")
    print(f"[explainer] method={explainer.get(target_id, {}).get('method', 'fallback')} "
          f"/ top_edges={len(explainer.get(target_id, {}).get('top_edges', []))}")
    print(f"[Dash 컴포넌트] type={type(card).__name__} ✅")
    print("\n✅ TASK-6 완료 — C 트랙 import 준비됨")
