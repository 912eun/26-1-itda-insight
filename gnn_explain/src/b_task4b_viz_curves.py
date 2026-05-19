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
