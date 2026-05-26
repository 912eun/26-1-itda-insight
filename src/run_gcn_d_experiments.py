"""
GCN 버전 전체 실험 — D0 ~ D6k5
------------------------------------------
GCN_D0  : GCN | Gemini 3085d | R-U-R only          (Baseline)
GCN_D1  : GCN | Gemini 3085d | R-U-R + TextSim
GCN_D2  : GCN | Gemini 3085d | R-U-R + Burst(7d)
GCN_D3  : GCN | Gemini 3085d | R-U-R + Deviation
GCN_D4  : GCN | Gemini 3085d | 4종 all
GCN_D5  : GCN | Gemini 3085d | R-U-R + Co-reviewer(k≥4)
GCN_D6k5: GCN | Gemini 3085d | R-U-R + ProductAligned-CoReviewer(k≥5)
"""

import os, json, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    average_precision_score, f1_score,
    roc_auc_score, precision_score, recall_score,
    confusion_matrix,
)
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data as PyGData

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "subgraph_coreview.csv")
EMB_PATH  = os.path.join(PROJECT_ROOT, "data", "gemini_emb_coreview.npy")

OUT_METRICS = os.path.join(PROJECT_ROOT, "outputs", "metrics")
OUT_MODELS  = os.path.join(PROJECT_ROOT, "outputs", "models")
OUT_PREDS   = os.path.join(PROJECT_ROOT, "outputs", "predictions")
OUT_FIGS    = os.path.join(PROJECT_ROOT, "outputs", "figures")

TEXTSIM_THRESHOLD  = 0.85
BURST_WINDOW_DAYS  = 7
DEVIATION_QUANTILE = 0.80
COREVIEWER_K_MIN   = 4
EPOCHS = 150
HIDDEN = 64

EXPERIMENTS = [
    {"id": "GCN_D0",   "edges": ["rur"],
     "desc": "GCN | R-U-R only (Baseline)"},
    {"id": "GCN_D1",   "edges": ["rur", "textsim"],
     "desc": "GCN | R-U-R + TextSim(≥0.85)"},
    {"id": "GCN_D2",   "edges": ["rur", "burst"],
     "desc": "GCN | R-U-R + Burst(7d)"},
    {"id": "GCN_D3",   "edges": ["rur", "deviation"],
     "desc": "GCN | R-U-R + Deviation(top20%)"},
    {"id": "GCN_D5",   "edges": ["rur", "coreviewer"],
     "desc": f"GCN | R-U-R + Co-reviewer(k≥{COREVIEWER_K_MIN})"},
    {"id": "GCN_D6k5", "edges": ["rur", "prod_aligned_cr"],
     "desc": "GCN | R-U-R + ProductAligned-CoReviewer(k≥5)"},
]


def load_data(path):
    df = pd.read_csv(path).reset_index(drop=True)
    df["date"]      = pd.to_datetime(df["date"])
    df["label"]     = df["label"].map({-1: 1, 1: 0})
    df["date_only"] = df["date"].dt.date
    return df


def build_features(df, embeddings, train_idx, val_idx, test_idx):
    train_df = df.loc[train_idx]
    X_text = embeddings.copy().astype(np.float32)

    df["review_length"]     = df["text"].fillna("").apply(len)
    df["word_count"]        = df["text"].fillna("").apply(lambda x: len(x.split()))
    df["month"]             = df["date"].dt.month
    df["dow"]               = df["date"].dt.dayofweek
    df["is_extreme_rating"] = df["rating"].isin([1.0, 5.0]).astype(float)
    meta_cols = ["rating", "review_length", "word_count", "month", "dow", "is_extreme_rating"]
    X_meta = df[meta_cols].values.astype(np.float32)

    prod_stats = train_df.groupby("prod_id").agg(
        prod_avg_rating   = ("rating", "mean"),
        prod_unique_users = ("user_id", "nunique"),
        prod_review_count = ("rating", "count"),
    ).reset_index()
    user_stats = train_df.groupby("user_id").agg(
        user_review_count = ("rating", "count"),
    ).reset_index()

    df = df.merge(prod_stats, on="prod_id", how="left") \
           .merge(user_stats, on="user_id",  how="left")

    train_global_avg = train_df["rating"].mean()
    df["prod_avg_rating"]   = df["prod_avg_rating"].fillna(train_global_avg)
    df["prod_unique_users"] = df["prod_unique_users"].fillna(0)
    df["prod_review_count"] = df["prod_review_count"].fillna(0)
    df["user_review_count"] = df["user_review_count"].fillna(1)
    df["rating_deviation"]  = (df["rating"] - df["prod_avg_rating"]).abs()

    train_burst = train_df.groupby(["prod_id", "date_only"]).size().reset_index(name="same_day_prod_count")
    df = df.merge(train_burst, on=["prod_id", "date_only"], how="left")
    df["same_day_prod_count"] = df["same_day_prod_count"].fillna(1)

    train_prod_mean = train_df.groupby("prod_id")["rating"].mean()
    prod_mean       = df["prod_id"].map(train_prod_mean).fillna(train_global_avg)
    rating_dev      = (df["rating"] - prod_mean).abs()

    train_dev_max   = (train_df["rating"] - train_df["prod_id"].map(train_prod_mean).fillna(train_global_avg)).abs().max()
    train_burst_max = df.loc[train_idx, "same_day_prod_count"].max()
    train_user_max  = df.loc[train_idx, "user_review_count"].max()

    df["suspicion_score"] = (
        0.30 * rating_dev / (train_dev_max + 1e-9)
        + 0.25 * df["same_day_prod_count"] / (train_burst_max + 1e-9)
        + 0.20 * df["user_review_count"]   / (train_user_max  + 1e-9)
        + 0.10 * df["is_extreme_rating"]
    )

    agg_cols = ["prod_avg_rating", "prod_unique_users", "prod_review_count",
                "user_review_count", "rating_deviation",
                "same_day_prod_count", "suspicion_score"]
    X_agg = df[agg_cols].values.astype(np.float32)

    X_all  = np.hstack([X_text, X_meta, X_agg])
    scaler = StandardScaler()
    X_all[train_idx] = scaler.fit_transform(X_all[train_idx])
    X_all[val_idx]   = scaler.transform(X_all[val_idx])
    X_all[test_idx]  = scaler.transform(X_all[test_idx])

    print(f"  피처: {X_text.shape[1]}d(Gemini) + {X_meta.shape[1]}d(메타) + {X_agg.shape[1]}d(집계) = {X_all.shape[1]}d")
    return torch.tensor(X_all, dtype=torch.float), df


def _make_edge(src_arr, dst_arr, name):
    connected = len(set(src_arr) | set(dst_arr))
    print(f"  {name}: {len(src_arr):,}개 directed edges | 연결 노드 {connected:,}개")
    return torch.tensor(np.stack([src_arr, dst_arr]), dtype=torch.long)


def build_rur(df):
    sl, dl = [], []
    for _, g in df.groupby("user_id"):
        idx = g.index.values
        if len(idx) < 2:
            continue
        s = np.repeat(idx, len(idx)); d = np.tile(idx, len(idx))
        m = s != d; sl.append(s[m]); dl.append(d[m])
    if not sl:
        return torch.empty((2, 0), dtype=torch.long)
    return _make_edge(np.concatenate(sl), np.concatenate(dl), "R-U-R")


def build_textsim(df, embeddings, threshold=TEXTSIM_THRESHOLD):
    norms    = np.linalg.norm(embeddings, axis=1, keepdims=True)
    emb_norm = embeddings / (norms + 1e-9)
    sl, dl = [], []
    for _, g in df.groupby("prod_id"):
        idx = g.index.values
        if len(idx) < 2:
            continue
        sub  = emb_norm[idx]
        sim  = sub @ sub.T
        np.fill_diagonal(sim, 0)
        pairs = np.argwhere(sim >= threshold)
        if len(pairs) == 0:
            continue
        sl.append(idx[pairs[:, 0]]); dl.append(idx[pairs[:, 1]])
    if not sl:
        return torch.empty((2, 0), dtype=torch.long)
    return _make_edge(np.concatenate(sl), np.concatenate(dl), f"TextSim(≥{threshold})")


def build_burst(df, window_days=BURST_WINDOW_DAYS):
    sl, dl = [], []
    for _, g in df.groupby("prod_id"):
        idx   = g.index.values
        if len(idx) < 2:
            continue
        dates = g["date"].values.astype("datetime64[D]").astype(np.int64)
        diff  = np.abs(dates[:, None] - dates[None, :])
        np.fill_diagonal(diff, window_days + 1)
        pairs = np.argwhere(diff <= window_days)
        if len(pairs) == 0:
            continue
        sl.append(idx[pairs[:, 0]]); dl.append(idx[pairs[:, 1]])
    if not sl:
        return torch.empty((2, 0), dtype=torch.long)
    return _make_edge(np.concatenate(sl), np.concatenate(dl), f"Burst({window_days}d)")


def build_deviation(df, train_idx, quantile=DEVIATION_QUANTILE):
    train_df        = df.loc[train_idx]
    train_prod_mean = train_df.groupby("prod_id")["rating"].mean()
    global_avg      = train_df["rating"].mean()
    prod_mean = df["prod_id"].map(train_prod_mean).fillna(global_avg)
    deviation = (df["rating"] - prod_mean).abs()
    threshold = float(deviation.iloc[list(train_idx)].quantile(quantile))
    high_set  = set(deviation[deviation >= threshold].index)
    sl, dl = [], []
    for _, g in df.groupby("prod_id"):
        idx = np.array([i for i in g.index.values if i in high_set])
        if len(idx) < 2:
            continue
        s = np.repeat(idx, len(idx)); d = np.tile(idx, len(idx))
        m = s != d; sl.append(s[m]); dl.append(d[m])
    if not sl:
        return torch.empty((2, 0), dtype=torch.long)
    return _make_edge(np.concatenate(sl), np.concatenate(dl),
                      f"Deviation(≥{threshold:.2f}, top{int((1-quantile)*100)}%)")


def build_coreviewer(df, k_min=COREVIEWER_K_MIN):
    prod_users   = df.groupby("prod_id")["user_id"].apply(list).to_dict()
    user_reviews = df.groupby("user_id").apply(
        lambda g: g.index.tolist(), include_groups=False
    ).to_dict()
    co_count = {}
    for ulist in prod_users.values():
        ulist = list(set(ulist))
        for i in range(len(ulist)):
            for j in range(i + 1, len(ulist)):
                key = (min(ulist[i], ulist[j]), max(ulist[i], ulist[j]))
                co_count[key] = co_count.get(key, 0) + 1
    valid_pairs = [(u1, u2) for (u1, u2), cnt in co_count.items() if cnt >= k_min]
    sl, dl = [], []
    for u1, u2 in valid_pairs:
        r1 = user_reviews.get(u1, [])
        r2 = user_reviews.get(u2, [])
        if not r1 or not r2:
            continue
        a1 = np.array(r1, dtype=np.int64)
        a2 = np.array(r2, dtype=np.int64)
        sl.append(np.repeat(a1, len(a2))); dl.append(np.tile(a2, len(a1)))
        sl.append(np.repeat(a2, len(a1))); dl.append(np.tile(a1, len(a2)))
    if not sl:
        return torch.empty((2, 0), dtype=torch.long)
    return _make_edge(np.concatenate(sl), np.concatenate(dl), f"Co-reviewer(k≥{k_min})")


def build_product_aligned_coreviewer(df, k_min=5):
    prod_users = df.groupby("prod_id")["user_id"].apply(list).to_dict()
    co_count = {}
    for ulist in prod_users.values():
        ulist = list(set(ulist))
        for i in range(len(ulist)):
            for j in range(i + 1, len(ulist)):
                key = (min(ulist[i], ulist[j]), max(ulist[i], ulist[j]))
                co_count[key] = co_count.get(key, 0) + 1
    valid_pairs = [(u1, u2) for (u1, u2), cnt in co_count.items() if cnt >= k_min]
    user_prod_review = {}
    for idx_r, row in df.iterrows():
        user_prod_review[(row["user_id"], row["prod_id"])] = idx_r
    user_prods = df.groupby("user_id")["prod_id"].apply(set).to_dict()
    sl, dl = [], []
    for u1, u2 in valid_pairs:
        shared = user_prods.get(u1, set()) & user_prods.get(u2, set())
        for p in shared:
            r1 = user_prod_review.get((u1, p))
            r2 = user_prod_review.get((u2, p))
            if r1 is not None and r2 is not None:
                sl.extend([r1, r2]); dl.extend([r2, r1])
    if not sl:
        return torch.empty((2, 0), dtype=torch.long)
    return _make_edge(np.array(sl), np.array(dl), f"ProductAligned-CoReviewer(k≥{k_min})")


# ── GCN 모델 ──────────────────────────────────────────────────
class GCN(nn.Module):
    def __init__(self, in_ch, hidden, out_ch):
        super().__init__()
        self.conv1 = GCNConv(in_ch, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.lin   = nn.Linear(hidden, out_ch)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        return self.lin(x)


def find_opt_threshold(y_true, probs):
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.05, 0.95, 0.01):
        f1 = f1_score(y_true, (probs >= t).astype(int), average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t


def run_experiment(exp_id, exp_desc, data, y_train, device):
    t0    = time.time()
    model = GCN(data.x.shape[1], HIDDEN, 2).to(device)
    data_d = data.to(device)

    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(cw, dtype=torch.float, device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    y_np = data.y.numpy()
    vm   = data.val_mask.numpy()
    tm   = data.test_mask.numpy()

    history = {"epoch": [], "loss": [], "val_prauc": []}
    best    = {"val_prauc": 0.0, "epoch": 0, "state": None}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        out  = model(data_d.x, data_d.edge_index)
        loss = criterion(out[data_d.train_mask], data_d.y[data_d.train_mask])
        loss.backward()
        optimizer.step()

        if epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                logits = model(data_d.x, data_d.edge_index)
                probs  = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
            val_pr = average_precision_score(y_np[vm], probs[vm])

            history["epoch"].append(epoch)
            history["loss"].append(float(loss.item()))
            history["val_prauc"].append(float(val_pr))

            if val_pr > best["val_prauc"]:
                best["val_prauc"] = val_pr
                best["epoch"]     = epoch
                best["state"]     = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 50 == 0:
            print(f"    Epoch {epoch:03d} | loss {loss.item():.4f} | val PR-AUC {history['val_prauc'][-1]:.4f}")

    model.load_state_dict(best["state"])
    model.eval()
    with torch.no_grad():
        probs_all = F.softmax(model(data_d.x, data_d.edge_index), dim=1)[:, 1].cpu().numpy()

    probs_val  = probs_all[vm]
    probs_test = probs_all[tm]
    opt_thresh = find_opt_threshold(y_np[vm], probs_val)
    preds_test = (probs_test >= opt_thresh).astype(int)

    cm = confusion_matrix(y_np[tm], preds_test).tolist()
    metrics = {
        "exp_id":    exp_id,
        "exp_desc":  exp_desc,
        "pr_auc":    round(float(average_precision_score(y_np[tm], probs_test)), 4),
        "roc_auc":   round(float(roc_auc_score(y_np[tm], probs_test)), 4),
        "macro_f1":  round(float(f1_score(y_np[tm], preds_test, average="macro", zero_division=0)), 4),
        "precision": round(float(precision_score(y_np[tm], preds_test, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_np[tm], preds_test, zero_division=0)), 4),
        "opt_threshold": round(float(opt_thresh), 2),
        "best_epoch":    best["epoch"],
        "train_time_sec": round(time.time() - t0, 1),
        "edge_count":    int(data.edge_index.shape[1]),
        "n_nodes":       int(data.x.shape[0]),
        "confusion_matrix": cm,
        "class_weights":    [round(float(w), 4) for w in cw],
    }
    return metrics, best["state"], probs_test, y_np[tm], history


def save_outputs(exp_id, metrics, state_dict, probs_test, y_test, history):
    with open(os.path.join(OUT_METRICS, f"{exp_id}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)

    torch.save(state_dict, os.path.join(OUT_MODELS, f"{exp_id}_best.pt"))

    np.savez(os.path.join(OUT_PREDS, f"{exp_id}_test_preds.npz"),
             probs=probs_test, labels=y_test)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history["epoch"], history["loss"], color="steelblue")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title(f"{exp_id} — Training Loss")

    ax2.plot(history["epoch"], history["val_prauc"], color="darkorange")
    ax2.axhline(metrics["pr_auc"], color="green", linestyle="--", label=f"test {metrics['pr_auc']:.4f}")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("PR-AUC")
    ax2.set_title(f"{exp_id} — Val PR-AUC")
    ax2.legend()

    plt.suptitle(f"{exp_id}: {metrics['exp_desc']}", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIGS, f"training_curves_{exp_id}.png"),
                dpi=100, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    print("=" * 60)
    print("GCN 전체 실험 (GCN_D0 ~ GCN_D6k5)")
    print("=" * 60)

    df = load_data(DATA_PATH)
    print(f"\n데이터: {len(df):,}개 | Fraud {df['label'].sum():,} ({df['label'].mean()*100:.2f}%)")

    embeddings = np.load(EMB_PATH).astype(np.float32)
    assert embeddings.shape[0] == len(df), "임베딩 행 수 불일치"
    print(f"Gemini 임베딩: {embeddings.shape}")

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
    print(f"Split: Train {len(train_idx):,} / Val {len(val_idx):,} / Test {len(test_idx):,}")

    train_mask = torch.zeros(len(df), dtype=torch.bool)
    val_mask   = torch.zeros(len(df), dtype=torch.bool)
    test_mask  = torch.zeros(len(df), dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx]     = True
    test_mask[test_idx]   = True
    y = torch.tensor(df["label"].values, dtype=torch.long)

    print("\n피처 생성 중...")
    x, df = build_features(df, embeddings, train_idx, val_idx, test_idx)

    print("\n엣지 빌더 실행 중...")
    edge_rur           = build_rur(df)
    edge_textsim       = build_textsim(df, embeddings)
    edge_burst         = build_burst(df)
    edge_deviation     = build_deviation(df, train_idx)
    edge_coreviewer    = build_coreviewer(df)
    edge_prod_aligned  = build_product_aligned_coreviewer(df, k_min=5)

    edge_pool = {
        "rur":            edge_rur,
        "textsim":        edge_textsim,
        "burst":          edge_burst,
        "deviation":      edge_deviation,
        "coreviewer":     edge_coreviewer,
        "prod_aligned_cr": edge_prod_aligned,
    }

    y_train = df.loc[train_idx, "label"].values
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n디바이스: {device}")

    all_results = []

    for exp in EXPERIMENTS:
        exp_id   = exp["id"]
        exp_desc = exp["desc"]
        print(f"\n{'─'*50}")
        print(f"[{exp_id}] {exp_desc}")

        valid = [edge_pool[e] for e in exp["edges"] if edge_pool[e].shape[1] > 0]
        if not valid:
            print("  엣지 없음 — 스킵")
            continue
        edge_index = torch.unique(torch.cat(valid, dim=1), dim=1)
        print(f"  총 엣지: {edge_index.shape[1]:,}개")

        data = PyGData(x=x, edge_index=edge_index, y=y,
                       train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)

        metrics, state, probs_test, y_test, history = run_experiment(
            exp_id, exp_desc, data, y_train, device
        )
        save_outputs(exp_id, metrics, state, probs_test, y_test, history)
        all_results.append(metrics)

        cm = metrics["confusion_matrix"]
        print(f"\n  ── {exp_id} 결과 ──")
        print(f"  PR-AUC  : {metrics['pr_auc']:.4f}")
        print(f"  ROC-AUC : {metrics['roc_auc']:.4f}")
        print(f"  Macro F1: {metrics['macro_f1']:.4f}  (threshold={metrics['opt_threshold']})")
        print(f"  Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f}")
        print(f"  Best Epoch: {metrics['best_epoch']} | 학습시간: {metrics['train_time_sec']}s")
        print(f"  Confusion Matrix:")
        print(f"               예측:정상  예측:사기")
        print(f"  실제:정상    {cm[0][0]:6d}    {cm[0][1]:6d}")
        print(f"  실제:사기    {cm[1][0]:6d}    {cm[1][1]:6d}")

    # 최종 비교 요약
    sage_results = [
        ("D0",   0.7976, 0.8625, 0.9212, "SAGE | R-U-R only [기준]"),
        ("D1",   0.7894, 0.8557, 0.9172, "SAGE | R-U-R + TextSim"),
        ("D2",   0.7964, 0.8616, 0.9207, "SAGE | R-U-R + Burst"),
        ("D3",   0.7916, 0.8588, 0.9181, "SAGE | R-U-R + Deviation"),
        ("D4",   0.7882, 0.8531, 0.9152, "SAGE | 4종 all"),
        ("D5",   0.7711, 0.8457, 0.9100, "SAGE | R-U-R + Co-reviewer(k≥4)"),
        ("D6k5", 0.8049, 0.8575, 0.9239, "SAGE | R-U-R + ProductAligned-CR(k≥5)"),
    ]

    print(f"\n{'='*70}")
    print("GraphSAGE vs GCN 전체 비교")
    print(f"{'='*70}")
    print(f"{'ID':<12} {'모델':<6} {'PR-AUC':>8} {'Macro F1':>10} {'ROC-AUC':>9}  설명")
    print("─" * 70)
    for sid, pr, f1, roc, desc in sage_results:
        print(f"{'SAGE_'+sid:<12} {'SAGE':<6} {pr:>8.4f} {f1:>10.4f} {roc:>9.4f}  {desc}")
    print("─" * 70)
    baseline_pr = 0.7976
    for r in all_results:
        diff = r["pr_auc"] - baseline_pr
        sign = "+" if diff >= 0 else ""
        print(f"{r['exp_id']:<12} {'GCN':<6} {r['pr_auc']:>8.4f} {r['macro_f1']:>10.4f} "
              f"{r['roc_auc']:>9.4f}  {r['exp_desc']}  ({sign}{diff:.4f} vs SAGE_D0)")

    with open(os.path.join(OUT_METRICS, "GCN_all_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"experiments": all_results}, f, indent=4, ensure_ascii=False)
    print(f"\n✅ 전체 결과 저장: outputs/metrics/GCN_all_summary.json")
