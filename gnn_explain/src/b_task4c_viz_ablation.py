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
