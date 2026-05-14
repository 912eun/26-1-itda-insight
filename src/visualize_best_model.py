"""
최적 모델 시각화 — GraphSAGE (h=128, d=0.5, lr=0.005, layers=3) + D6k5 엣지
---------------------------------------------------------------------------
outputs/figures/
  viz_01_fraud_subgraph.png   — 사기 클러스터 서브그래프 (NetworkX)
  viz_02_tsne_embeddings.png  — 노드 임베딩 t-SNE
  viz_03_pr_roc_curves.png    — PR curve + ROC curve
"""

import os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    average_precision_score, roc_auc_score, f1_score,
    precision_recall_curve, roc_curve,
)
from sklearn.manifold import TSNE
from torch_geometric.nn import SAGEConv
from torch_geometric.data import Data as PyGData

sys.path.insert(0, os.path.dirname(__file__))
from run_d_experiments import load_data, build_features, build_rur, DATA_PATH, EMB_PATH, SEED

# ── 경로 설정 ────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_FIGS   = os.path.join(PROJECT_ROOT, "outputs", "figures")
OUT_MODELS = os.path.join(PROJECT_ROOT, "outputs", "models")
BEST_MODEL_PATH = os.path.join(OUT_MODELS, "BEST_TUNED_best.pt")

# ── 색상 팔레트 ──────────────────────────────────────────────────
C_FRAUD  = "#e74c3c"   # 빨강  — 사기 리뷰
C_NORMAL = "#3498db"   # 파랑  — 정상 리뷰
C_RUR    = "#bdc3c7"   # 회색  — R-U-R 엣지
C_PACR   = "#e67e22"   # 주황  — ProductAligned-CR 엣지
BEST_CFG = {"hidden": 128, "dropout": 0.5, "lr": 0.005, "n_layers": 3, "epochs": 200}


# ── 모델 ─────────────────────────────────────────────────────────
class GraphSAGE(nn.Module):
    def __init__(self, in_ch, hidden, out_ch, n_layers, dropout):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList([SAGEConv(in_ch, hidden)])
        for _ in range(n_layers - 2):
            self.convs.append(SAGEConv(hidden, hidden))
        self.convs.append(SAGEConv(hidden, hidden))
        self.lin = nn.Linear(hidden, out_ch)

    def forward(self, x, edge_index):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin(x)

    def embed(self, x, edge_index):
        """선형 헤드 이전의 128차원 임베딩 반환 (eval 모드에서 호출)."""
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
        return x


# ── PACR 엣지 빌더 ───────────────────────────────────────────────
def build_pacr(df, k_min=5):
    prod_users = df.groupby("prod_id")["user_id"].apply(list).to_dict()
    co_count = {}
    for ulist in prod_users.values():
        ulist = list(set(ulist))
        for i in range(len(ulist)):
            for j in range(i + 1, len(ulist)):
                key = (min(ulist[i], ulist[j]), max(ulist[i], ulist[j]))
                co_count[key] = co_count.get(key, 0) + 1
    valid_pairs = [(u1, u2) for (u1, u2), cnt in co_count.items() if cnt >= k_min]
    upr = {}
    for idx_r, row in df.iterrows():
        upr[(row["user_id"], row["prod_id"])] = idx_r
    uprods = df.groupby("user_id")["prod_id"].apply(set).to_dict()
    sl, dl = [], []
    for u1, u2 in valid_pairs:
        for p in uprods.get(u1, set()) & uprods.get(u2, set()):
            r1, r2 = upr.get((u1, p)), upr.get((u2, p))
            if r1 is not None and r2 is not None:
                sl.extend([r1, r2]); dl.extend([r2, r1])
    if not sl:
        return torch.empty((2, 0), dtype=torch.long)
    src = np.array(sl); dst = np.array(dl)
    return torch.unique(torch.tensor(np.stack([src, dst]), dtype=torch.long), dim=1)


def find_opt_threshold(y_true, probs):
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.05, 0.95, 0.01):
        f1 = f1_score(y_true, (probs >= t).astype(int), average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t


# ── 학습 ─────────────────────────────────────────────────────────
def train_best_model(data, y_train, device, cfg=BEST_CFG):
    torch.manual_seed(SEED); np.random.seed(SEED)
    model = GraphSAGE(data.x.shape[1], cfg["hidden"], 2,
                      cfg["n_layers"], cfg["dropout"]).to(device)
    data_d = data.to(device)
    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(cw, dtype=torch.float, device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=5e-4)
    y_np = data.y.numpy()
    vm   = data.val_mask.numpy()
    best = {"val_prauc": 0.0, "epoch": 0, "state": None}
    t0   = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train(); optimizer.zero_grad()
        out  = model(data_d.x, data_d.edge_index)
        loss = criterion(out[data_d.train_mask], data_d.y[data_d.train_mask])
        loss.backward(); optimizer.step()
        if epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                probs = F.softmax(model(data_d.x, data_d.edge_index), dim=1)[:, 1].cpu().numpy()
            vp = average_precision_score(y_np[vm], probs[vm])
            if vp > best["val_prauc"]:
                best = {"val_prauc": vp, "epoch": epoch,
                        "state": {k: v.cpu().clone() for k, v in model.state_dict().items()}}
        if epoch % 50 == 0:
            print(f"  Epoch {epoch:03d} | Val PR-AUC: {best['val_prauc']:.4f}")
    model.load_state_dict(best["state"])
    torch.save(best["state"], BEST_MODEL_PATH)
    print(f"  ✅ Best epoch: {best['epoch']} | 학습 시간: {time.time()-t0:.1f}s")
    return model


# ── Figure 1: 사기 클러스터 서브그래프 ──────────────────────────────
def draw_fraud_subgraph(df, edge_rur_np, edge_pacr_np, out_path):
    """
    소규모 사기 링을 유저별로 묶어서 보여주는 서브그래프.
    - 사기 유저 4~5명 + 정상 유저 2명, 총 ~40노드
    - 유저별로 노드를 원형 클러스터로 배치
    - R-U-R(동일 유저 리뷰 연결)은 클러스터 내부, PACR은 클러스터 간 연결
    """
    print("  서브그래프 샘플링 중...")
    from collections import Counter

    idx2user = df["user_id"].to_dict()

    # 유저별 사기 비율 계산
    user_stats = df.groupby("user_id").agg(
        total=("label", "count"), fraud=("label", "sum")
    )
    user_stats["fraud_ratio"] = user_stats["fraud"] / user_stats["total"]

    # PACR 유저-유저 엣지 빌드
    pacr_user_edges = {}
    for s, d in zip(edge_pacr_np[0], edge_pacr_np[1]):
        u1, u2 = idx2user[s], idx2user[d]
        if u1 != u2:
            key = (min(u1, u2), max(u1, u2))
            pacr_user_edges[key] = pacr_user_edges.get(key, 0) + 1

    # 사기 유저 중 PACR 이웃이 가장 많은 4명 선택
    fraud_users = set(user_stats[(user_stats["total"] >= 3) & (user_stats["fraud_ratio"] >= 0.7)].index)
    pacr_neighbor = Counter()
    for (u1, u2) in pacr_user_edges:
        if u1 in fraud_users: pacr_neighbor[u1] += 1
        if u2 in fraud_users: pacr_neighbor[u2] += 1

    seed_fraud = [u for u, _ in pacr_neighbor.most_common(4)]
    if len(seed_fraud) < 4:
        seed_fraud = list(fraud_users)[:4]

    # seed 사기 유저와 PACR로 연결된 정상 유저 2명 추가
    normal_users = set(user_stats[user_stats["fraud_ratio"] < 0.3].index)
    connected_normals = []
    for (u1, u2) in pacr_user_edges:
        if u1 in set(seed_fraud) and u2 in normal_users:
            connected_normals.append(u2)
        elif u2 in set(seed_fraud) and u1 in normal_users:
            connected_normals.append(u1)
    seed_normal = list(dict.fromkeys(connected_normals))[:2]

    selected_users = seed_fraud + seed_normal
    user_type = {u: "fraud" for u in seed_fraud}
    user_type.update({u: "normal" for u in seed_normal})

    # 각 유저의 리뷰 노드 수집 (유저당 최대 6개)
    user_reviews = {}
    for u in selected_users:
        reviews = df[df["user_id"] == u].index.tolist()
        user_reviews[u] = reviews[:6]

    all_nodes = []
    node_user = {}
    for u in selected_users:
        for r in user_reviews[u]:
            node_user[r] = u
            all_nodes.append(r)

    node_idx = {n: i for i, n in enumerate(all_nodes)}

    # 엣지 수집 (선택된 노드 내에서만)
    rur_edges, pacr_edges = [], []
    node_set = set(all_nodes)
    for s, d in zip(edge_rur_np[0], edge_rur_np[1]):
        if s in node_set and d in node_set and s < d:
            rur_edges.append((node_idx[s], node_idx[d]))
    for s, d in zip(edge_pacr_np[0], edge_pacr_np[1]):
        if s in node_set and d in node_set and s < d:
            # 다른 유저 간 엣지만 (cross-user)
            if node_user[s] != node_user[d]:
                pacr_edges.append((node_idx[s], node_idx[d]))

    print(f"  서브그래프: {len(all_nodes)}개 노드 ({len(selected_users)}명 유저), "
          f"{len(rur_edges)} R-U-R + {len(pacr_edges)} PACR 엣지")

    # ── 유저별 클러스터 레이아웃 ──────────────────────────────────
    # 유저를 큰 원 위에 배치, 각 유저의 리뷰는 그 주변 작은 원에 배치
    n_users = len(selected_users)
    user_angle = {u: 2 * np.pi * i / n_users for i, u in enumerate(selected_users)}
    RADIUS_BIG   = 2.5   # 유저 중심 간 거리
    RADIUS_SMALL = 0.45  # 리뷰 노드가 유저 중심에서 떨어지는 거리

    pos = {}
    for u in selected_users:
        cx = RADIUS_BIG * np.cos(user_angle[u])
        cy = RADIUS_BIG * np.sin(user_angle[u])
        reviews = user_reviews[u]
        n_rev = len(reviews)
        for j, r in enumerate(reviews):
            if n_rev == 1:
                pos[node_idx[r]] = np.array([cx, cy])
            else:
                a = user_angle[u] + 2 * np.pi * j / n_rev
                pos[node_idx[r]] = np.array([
                    cx + RADIUS_SMALL * np.cos(a),
                    cy + RADIUS_SMALL * np.sin(a),
                ])

    # ── 그리기 ────────────────────────────────────────────────────
    labels_arr  = np.array([df.loc[n, "label"] for n in all_nodes])
    users_arr   = np.array([node_user[n] for n in all_nodes])
    node_colors = [C_FRAUD if labels_arr[i] == 1 else C_NORMAL for i in range(len(all_nodes))]
    node_sizes  = [200 if labels_arr[i] == 1 else 120 for i in range(len(all_nodes))]

    G = nx.Graph()
    G.add_nodes_from(range(len(all_nodes)))
    G.add_edges_from(rur_edges + pacr_edges)

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.set_facecolor("#fafafa")
    fig.patch.set_facecolor("white")

    # R-U-R 엣지 (회색 점선, 얇게)
    nx.draw_networkx_edges(G, pos, edgelist=rur_edges, ax=ax,
                           edge_color=C_RUR, width=1.2, alpha=0.6, style="dashed")
    # PACR 엣지 (주황 실선)
    nx.draw_networkx_edges(G, pos, edgelist=pacr_edges, ax=ax,
                           edge_color=C_PACR, width=2.0, alpha=0.8)
    # 노드
    nx.draw_networkx_nodes(G, pos, ax=ax,
                           node_color=node_colors, node_size=node_sizes,
                           linewidths=0.8, edgecolors="white", alpha=0.95)

    # 유저 레이블 (클러스터 중심 위에)
    for i, u in enumerate(selected_users):
        cx = RADIUS_BIG * np.cos(user_angle[u])
        cy = RADIUS_BIG * np.sin(user_angle[u])
        utype = user_type[u]
        color = C_FRAUD if utype == "fraud" else C_NORMAL
        n_rev = len(user_reviews[u])
        ax.text(cx, cy + RADIUS_SMALL + 0.22,
                f"User {i+1}\n({'Fake' if utype=='fraud' else 'Normal'}, {n_rev} reviews)",
                ha="center", va="bottom", fontsize=8.5,
                color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, alpha=0.85, lw=0.8))

    # 범례
    legend_elements = [
        mpatches.Patch(color=C_FRAUD,  label="Fake Review Node"),
        mpatches.Patch(color=C_NORMAL, label="Normal Review Node"),
        plt.Line2D([0], [0], color=C_RUR,  linewidth=1.5, linestyle="--", label="R-U-R Edge (same user)"),
        plt.Line2D([0], [0], color=C_PACR, linewidth=2.2, linestyle="-",  label="PACR Edge (cross-user)"),
    ]
    ax.legend(handles=legend_elements, loc="lower center",
              fontsize=9.5, framealpha=0.95, edgecolor="#cccccc",
              ncol=2, bbox_to_anchor=(0.5, -0.04))

    fraud_cnt  = int((labels_arr == 1).sum())
    normal_cnt = len(all_nodes) - fraud_cnt
    ax.set_title(
        f"Fraud Ring Subgraph  "
        f"({fraud_cnt} fake + {normal_cnt} normal reviews, "
        f"{len(selected_users)} users)",
        fontsize=12, pad=14
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  ✅ 저장: {out_path}")


# ── Figure 2: t-SNE 노드 임베딩 ──────────────────────────────────
def draw_tsne(model, data, y_all, device, out_path, n_sample=5000):
    print("  임베딩 추출 중...")
    model.eval()
    data_d = data.to(device)
    with torch.no_grad():
        emb = model.embed(data_d.x, data_d.edge_index).cpu().numpy()

    y = y_all.numpy()

    # 층화 샘플링
    rng = np.random.default_rng(SEED)
    fraud_idx  = np.where(y == 1)[0]
    normal_idx = np.where(y == 0)[0]
    n_fraud  = min(len(fraud_idx),  n_sample // 5)   # 비율 유지
    n_normal = min(len(normal_idx), n_sample - n_fraud)
    sel = np.concatenate([
        rng.choice(fraud_idx,  n_fraud,  replace=False),
        rng.choice(normal_idx, n_normal, replace=False),
    ])
    emb_sel = emb[sel]
    y_sel   = y[sel]

    print(f"  t-SNE 실행 중... ({len(sel)}개 노드)")
    tsne = TSNE(n_components=2, perplexity=40, learning_rate="auto",
                init="pca", random_state=SEED, n_jobs=-1)
    emb_2d = tsne.fit_transform(emb_sel)

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.set_facecolor("#f8f9fa")
    fig.patch.set_facecolor("white")

    # 정상 먼저 (배경)
    mask_n = y_sel == 0
    ax.scatter(emb_2d[mask_n, 0], emb_2d[mask_n, 1],
               c=C_NORMAL, s=8, alpha=0.35, linewidths=0, label="Normal Review")
    # 사기 위에 (전경)
    mask_f = y_sel == 1
    ax.scatter(emb_2d[mask_f, 0], emb_2d[mask_f, 1],
               c=C_FRAUD, s=18, alpha=0.65, linewidths=0, label="Fake Review")

    ax.legend(fontsize=11, markerscale=2.5, framealpha=0.9,
              edgecolor="#cccccc", loc="best")
    ax.set_title("t-SNE of GraphSAGE Node Embeddings\n"
                 "(Best Model: h=128, dropout=0.5, lr=0.005, layers=3)",
                 fontsize=12, pad=12)
    ax.set_xlabel("t-SNE Dim 1", fontsize=10)
    ax.set_ylabel("t-SNE Dim 2", fontsize=10)
    ax.tick_params(labelsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  ✅ 저장: {out_path}")


# ── Figure 3: PR curve + ROC curve ───────────────────────────────
def draw_pr_roc(model, data, y_all, device, out_path):
    print("  PR / ROC 곡선 계산 중...")
    model.eval()
    data_d = data.to(device)
    with torch.no_grad():
        probs_all = F.softmax(model(data_d.x, data_d.edge_index), dim=1)[:, 1].cpu().numpy()

    y_np = y_all.numpy()
    tm   = data.test_mask.numpy()
    y_test   = y_np[tm]
    p_test   = probs_all[tm]

    # 비교용: 기존 D0 (R-U-R only, 기본 파라미터)
    d0_pred = np.load(os.path.join(PROJECT_ROOT, "outputs", "predictions", "D0_test_preds.npz"))
    y0, p0  = d0_pred["labels"], d0_pred["probs"]

    # 수치
    pr_auc_best = average_precision_score(y_test, p_test)
    pr_auc_base = average_precision_score(y0, p0)
    roc_best    = roc_auc_score(y_test, p_test)
    roc_base    = roc_auc_score(y0, p0)

    # 곡선
    prec_b, rec_b, _ = precision_recall_curve(y_test, p_test)
    prec_0, rec_0, _ = precision_recall_curve(y0, p0)
    fpr_b, tpr_b, _  = roc_curve(y_test, p_test)
    fpr_0, tpr_0, _  = roc_curve(y0, p0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("white")

    # ── PR curve ──
    ax1.set_facecolor("#f8f9fa")
    ax1.plot(rec_b, prec_b, color="#e74c3c", lw=2,
             label=f"Best (SAGE D6k5 Tuned)  AP={pr_auc_best:.4f}")
    ax1.plot(rec_0, prec_0, color="#7f8c8d", lw=1.5, linestyle="--",
             label=f"Baseline (SAGE D0)       AP={pr_auc_base:.4f}")
    fraud_ratio = y_test.mean()
    ax1.axhline(fraud_ratio, color="#bdc3c7", lw=1, linestyle=":",
                label=f"Random  AP={fraud_ratio:.4f}")
    ax1.set_xlabel("Recall", fontsize=11)
    ax1.set_ylabel("Precision", fontsize=11)
    ax1.set_title("Precision-Recall Curve", fontsize=12, pad=10)
    ax1.legend(fontsize=9, framealpha=0.9, edgecolor="#cccccc")
    ax1.set_xlim([0, 1]); ax1.set_ylim([0, 1.02])
    ax1.tick_params(labelsize=9)

    # ── ROC curve ──
    ax2.set_facecolor("#f8f9fa")
    ax2.plot(fpr_b, tpr_b, color="#e74c3c", lw=2,
             label=f"Best (SAGE D6k5 Tuned)  AUC={roc_best:.4f}")
    ax2.plot(fpr_0, tpr_0, color="#7f8c8d", lw=1.5, linestyle="--",
             label=f"Baseline (SAGE D0)       AUC={roc_base:.4f}")
    ax2.plot([0, 1], [0, 1], color="#bdc3c7", lw=1, linestyle=":",
             label="Random  AUC=0.5000")
    ax2.set_xlabel("False Positive Rate", fontsize=11)
    ax2.set_ylabel("True Positive Rate", fontsize=11)
    ax2.set_title("ROC Curve", fontsize=12, pad=10)
    ax2.legend(fontsize=9, framealpha=0.9, edgecolor="#cccccc")
    ax2.set_xlim([0, 1]); ax2.set_ylim([0, 1.02])
    ax2.tick_params(labelsize=9)

    plt.suptitle("GraphSAGE Best Model — Evaluation Curves\n"
                 "(h=128, dropout=0.5, lr=0.005, layers=3, D6k5 edges)",
                 fontsize=11, y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  ✅ 저장: {out_path}")


# ── 메인 ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("최적 모델 시각화 시작")
    print("GraphSAGE | h=128, d=0.5, lr=0.005, layers=3 | D6k5 엣지")
    print("=" * 60)

    os.makedirs(OUT_FIGS, exist_ok=True)

    # 데이터 로드
    df = load_data(DATA_PATH)
    print(f"\n데이터: {len(df):,}개 | Fraud: {df['label'].sum():,}")
    embeddings = np.load(EMB_PATH).astype(np.float32)

    # Split
    trainval_idx, test_idx = train_test_split(
        df.index.tolist(), test_size=0.2, stratify=df["label"], random_state=SEED
    )
    train_idx, val_idx = train_test_split(
        trainval_idx, test_size=0.2,
        stratify=df.loc[trainval_idx, "label"], random_state=SEED
    )
    train_idx = np.array(train_idx)
    val_idx   = np.array(val_idx)
    test_idx  = np.array(test_idx)

    train_mask = torch.zeros(len(df), dtype=torch.bool)
    val_mask   = torch.zeros(len(df), dtype=torch.bool)
    test_mask  = torch.zeros(len(df), dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx]     = True
    test_mask[test_idx]   = True
    y = torch.tensor(df["label"].values, dtype=torch.long)

    # 피처 생성
    print("\n피처 생성 중...")
    x, df = build_features(df, embeddings, train_idx, val_idx, test_idx)

    # 엣지 생성 (RUR + PACR 분리 보관)
    print("\n엣지 생성 중...")
    edge_rur  = build_rur(df)
    edge_pacr = build_pacr(df)
    edge_index = torch.unique(torch.cat([edge_rur, edge_pacr], dim=1), dim=1)
    print(f"  총 엣지: {edge_index.shape[1]:,}개")

    data = PyGData(x=x, edge_index=edge_index, y=y,
                   train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)
    y_train = df.loc[train_idx, "label"].values
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  디바이스: {device}")

    # 모델 학습 or 로드
    in_ch = x.shape[1]
    model = GraphSAGE(in_ch, BEST_CFG["hidden"], 2,
                      BEST_CFG["n_layers"], BEST_CFG["dropout"]).to(device)

    if os.path.exists(BEST_MODEL_PATH):
        print(f"\n기존 모델 로드: {BEST_MODEL_PATH}")
        state = torch.load(BEST_MODEL_PATH, map_location=device, weights_only=True)
        model.load_state_dict(state)
    else:
        print("\n최적 모델 학습 중 (약 2~3분 소요)...")
        model = train_best_model(data, y_train, device)
    model.eval()

    # ── Figure 1: 서브그래프 ──────────────────────────────────────
    print("\n[Figure 1] 사기 클러스터 서브그래프")
    edge_rur_np  = edge_rur.numpy()
    edge_pacr_np = edge_pacr.numpy()
    draw_fraud_subgraph(
        df, edge_rur_np, edge_pacr_np,
        os.path.join(OUT_FIGS, "viz_01_fraud_subgraph.png")
    )

    # ── Figure 2: t-SNE ──────────────────────────────────────────
    print("\n[Figure 2] t-SNE 노드 임베딩")
    draw_tsne(
        model, data, y, device,
        os.path.join(OUT_FIGS, "viz_02_tsne_embeddings.png")
    )

    # ── Figure 3: PR / ROC ───────────────────────────────────────
    print("\n[Figure 3] PR curve + ROC curve")
    draw_pr_roc(
        model, data, y, device,
        os.path.join(OUT_FIGS, "viz_03_pr_roc_curves.png")
    )

    print("\n" + "=" * 60)
    print("완료! 저장 위치: outputs/figures/")
    print("  viz_01_fraud_subgraph.png")
    print("  viz_02_tsne_embeddings.png")
    print("  viz_03_pr_roc_curves.png")
    print("=" * 60)
