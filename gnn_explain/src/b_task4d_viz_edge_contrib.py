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
