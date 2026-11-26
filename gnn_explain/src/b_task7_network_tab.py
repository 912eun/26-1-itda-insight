"""
TASK: TASK-7
INPUT: 모든 pkl 파일, TASK-3 · TASK-5 · TASK-6 함수
OUTPUT: Dash 탭 레이아웃 + 콜백 (C 트랙 app에 등록)
EXPLAINER_DEPENDENT: True  ← 네트워크 표시 importance가 explainer 결과 반영
포지셔닝: 담당자가 캠페인 클러스터를 선택하고 내부 네트워크를 탐색하는 화면
"""

import os
import dash_cytoscape as cyto
from dash import html, dcc, Input, Output, State
from b_task3_cytoscape_builder import build_cytoscape_elements, get_cytoscape_stylesheet
from b_task6_evidence_card import load_all_data, build_evidence_card

cyto.load_extra_layouts()

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "")
predictions, subgraph, neighbors, clusters, explainer = load_all_data(_DATA_DIR)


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
        Input("fraud-network",          "tapNodeData"),
    )
    def update_network(cluster_id, prod_id, edge_types, layout_name, tap_data):
        from dash import ctx
        etype_tuple = tuple(edge_types) if edge_types else ("RUR", "PACR")

        # 노드 클릭 → 1-hop 이웃 중심으로 전환
        if ctx.triggered_id == "fraud-network" and tap_data:
            return (
                build_cytoscape_elements(
                    subgraph_path=os.path.join(_DATA_DIR, "subgraph.pkl"),
                    neighbors_path=os.path.join(_DATA_DIR, "neighbors.pkl"),
                    center_id=tap_data["id"],
                    show_edge_types=etype_tuple,
                ),
                {"name": layout_name, "animate": True},
            )

        # 클러스터 선택 시 해당 노드만
        if cluster_id:
            cluster = next((c for c in clusters
                            if c["cluster_id"] == cluster_id), None)
            if cluster:
                node_ids = set(cluster["node_ids"])
                elems = build_cytoscape_elements(
                    subgraph_path=os.path.join(_DATA_DIR, "subgraph.pkl"),
                    neighbors_path=os.path.join(_DATA_DIR, "neighbors.pkl"),
                    show_edge_types=etype_tuple,
                )
                elems = [
                    e for e in elems
                    if ("source" not in e["data"]
                        and e["data"]["id"] in node_ids)
                    or ("source" in e["data"]
                        and e["data"]["source"] in node_ids
                        and e["data"]["target"] in node_ids)
                ]
                return elems, {"name": layout_name, "animate": True}

        elems = build_cytoscape_elements(
            subgraph_path=os.path.join(_DATA_DIR, "subgraph.pkl"),
            neighbors_path=os.path.join(_DATA_DIR, "neighbors.pkl"),
            show_edge_types=etype_tuple,
        )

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


if __name__ == "__main__":
    print("=" * 50)
    print("TASK-7 — 네트워크 탭 검증")
    print("=" * 50)

    print(f"\n[로드] predictions {len(predictions)}개 / "
          f"clusters {len(clusters)}개 / explainer {len(explainer)}개")

    layout = build_network_tab_layout()
    print(f"[레이아웃] type={type(layout).__name__} ✅")

    from dash import Dash
    app = Dash(__name__)
    register_network_callbacks(app)
    print(f"[콜백] {len(app.callback_map)}개 콜백 등록 ✅")

    print("\n✅ TASK-7 완료 — C 트랙 import 준비됨")
