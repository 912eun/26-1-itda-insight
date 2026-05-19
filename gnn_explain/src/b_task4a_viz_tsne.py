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
