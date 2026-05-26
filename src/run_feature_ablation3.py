"""
개별 컬럼 leave-one-out ablation
---------------------------------
기준: Gemini + meta + agg (3085d, 최고 성능)
각 컬럼을 하나씩 제거했을 때 PR-AUC 변화 측정

결과: outputs/metrics/feature_ablation3_loo_results.json
"""

import os, json, time, sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, precision_score, recall_score

sys.path.insert(0, os.path.dirname(__file__))
from run_d_experiments import load_data, build_rur, DATA_PATH, EMB_PATH, SEED
from run_feature_ablation2 import build_product_aligned_coreviewer, find_opt_threshold

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "metrics")

HIDDEN   = 128
DROPOUT  = 0.5
LR       = 0.005
N_LAYERS = 3
EPOCHS   = 200

META_COLS = ["rating", "review_length", "word_count", "month", "dow", "is_extreme_rating"]
AGG_COLS  = ["prod_avg_rating", "prod_unique_users", "prod_review_count",
             "user_review_count", "rating_deviation", "same_day_prod_count", "suspicion_score"]
ALL_EXTRA_COLS = META_COLS + AGG_COLS


class GraphSAGE(nn.Module):
    def __init__(self, in_ch, hidden, out_ch, n_layers, dropout):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.convs.append(__import__('torch_geometric.nn', fromlist=['SAGEConv']).SAGEConv(in_ch, hidden))
        for _ in range(n_layers - 2):
            self.convs.append(__import__('torch_geometric.nn', fromlist=['SAGEConv']).SAGEConv(hidden, hidden))
        self.convs.append(__import__('torch_geometric.nn', fromlist=['SAGEConv']).SAGEConv(hidden, hidden))
        self.lin = nn.Linear(hidden, out_ch)

    def forward(self, x, edge_index):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin(x)


def build_all_features(df, embeddings, train_idx, val_idx, test_idx):
    """전체 3085d 피처 빌드 후 DataFrame과 함께 반환"""
    train_df = df.loc[train_idx]

    df["review_length"]     = df["text"].fillna("").apply(len)
    df["word_count"]        = df["text"].fillna("").apply(lambda x: len(x.split()))
    df["month"]             = df["date"].dt.month
    df["dow"]               = df["date"].dt.dayofweek
    df["is_extreme_rating"] = df["rating"].isin([1.0, 5.0]).astype(float)
    df["date_only"]         = df["date"].dt.date

    prod_stats = train_df.groupby("prod_id").agg(
        prod_avg_rating   = ("rating", "mean"),
        prod_unique_users = ("user_id", "nunique"),
        prod_review_count = ("rating", "count"),
    ).reset_index()
    user_stats = train_df.groupby("user_id").agg(
        user_review_count = ("rating", "count"),
    ).reset_index()
    df = df.merge(prod_stats, on="prod_id", how="left") \
           .merge(user_stats, on="user_id", how="left")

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
    return df


def features_to_tensor(df, embeddings, train_idx, val_idx, test_idx, drop_col=None):
    X_text = embeddings.copy().astype(np.float32)
    cols = [c for c in ALL_EXTRA_COLS if c != drop_col]
    extra = df[cols].values.astype(np.float32)
    X_all = np.hstack([X_text, extra])

    scaler = StandardScaler()
    X_all[train_idx] = scaler.fit_transform(X_all[train_idx])
    X_all[val_idx]   = scaler.transform(X_all[val_idx])
    X_all[test_idx]  = scaler.transform(X_all[test_idx])
    return torch.tensor(X_all, dtype=torch.float)


def run_experiment(x, edge_index, y, masks, y_train, device):
    from torch_geometric.data import Data as PyGData
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    train_mask, val_mask, test_mask = masks

    data = PyGData(x=x, edge_index=edge_index, y=y,
                   train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)
    model = GraphSAGE(x.shape[1], HIDDEN, 2, N_LAYERS, DROPOUT).to(device)
    data_d = data.to(device)

    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=5e-4)

    y_np = y.numpy()
    vm   = val_mask.numpy()
    tm   = test_mask.numpy()
    best = {"val_prauc": 0.0, "epoch": 0, "state": None}
    t0   = time.time()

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
                probs = F.softmax(model(data_d.x, data_d.edge_index), dim=1)[:, 1].cpu().numpy()
            val_pr = average_precision_score(y_np[vm], probs[vm])
            if val_pr > best["val_prauc"]:
                best = {"val_prauc": val_pr, "epoch": epoch,
                        "state": {k: v.cpu().clone() for k, v in model.state_dict().items()}}

    model.load_state_dict(best["state"])
    model.eval()
    with torch.no_grad():
        probs_all = F.softmax(model(data_d.x, data_d.edge_index), dim=1)[:, 1].cpu().numpy()

    opt_t = find_opt_threshold(y_np[vm], probs_all[vm])
    preds = (probs_all[tm] >= opt_t).astype(int)

    return {
        "pr_auc":    round(float(average_precision_score(y_np[tm], probs_all[tm])), 4),
        "roc_auc":   round(float(roc_auc_score(y_np[tm], probs_all[tm])), 4),
        "macro_f1":  round(float(f1_score(y_np[tm], preds, average="macro", zero_division=0)), 4),
        "precision": round(float(precision_score(y_np[tm], preds, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_np[tm], preds, zero_division=0)), 4),
        "best_epoch": best["epoch"],
        "train_time": round(time.time() - t0, 1),
        "in_dim":    int(x.shape[1]),
    }


if __name__ == "__main__":
    print("개별 컬럼 Leave-One-Out Ablation 시작")

    df_raw = load_data(DATA_PATH)
    embeddings = np.load(EMB_PATH).astype(np.float32)

    trainval_idx, test_idx = train_test_split(
        df_raw.index.tolist(), test_size=0.2, stratify=df_raw["label"], random_state=SEED
    )
    train_idx, val_idx = train_test_split(
        trainval_idx, test_size=0.2,
        stratify=df_raw.loc[trainval_idx, "label"], random_state=SEED
    )
    train_idx = np.array(train_idx)
    val_idx   = np.array(val_idx)
    test_idx  = np.array(test_idx)

    train_mask = torch.zeros(len(df_raw), dtype=torch.bool)
    val_mask   = torch.zeros(len(df_raw), dtype=torch.bool)
    test_mask  = torch.zeros(len(df_raw), dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx]     = True
    test_mask[test_idx]   = True
    y       = torch.tensor(df_raw["label"].values, dtype=torch.long)
    y_train = df_raw.loc[train_idx, "label"].values

    # 엣지 D6k5 고정
    df_edge = load_data(DATA_PATH)
    from run_d_experiments import build_features as _bf
    _, df_edge = _bf(df_edge, embeddings, train_idx, val_idx, test_idx)
    edge_rur   = build_rur(df_edge)
    edge_pacr  = build_product_aligned_coreviewer(df_edge)
    edge_index = torch.unique(torch.cat([edge_rur, edge_pacr], dim=1), dim=1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 전체 피처 한 번만 빌드
    df_full = build_all_features(load_data(DATA_PATH), embeddings, train_idx, val_idx, test_idx)

    results = []

    # 기준선: 전체 (drop 없음)
    print("[BASELINE] 전체 3085d")
    x_base = features_to_tensor(df_full, embeddings, train_idx, val_idx, test_idx, drop_col=None)
    r = run_experiment(x_base, edge_index, y, (train_mask, val_mask, test_mask), y_train, device)
    r.update({"col": "BASELINE", "group": "-", "drop_col": None})
    results.append(r)
    baseline_pr = r["pr_auc"]
    print(f"  PR-AUC={r['pr_auc']:.4f}")

    # leave-one-out
    for col in ALL_EXTRA_COLS:
        group = "meta" if col in META_COLS else "agg"
        print(f"[LOO] drop {col} ({group})")
        x = features_to_tensor(df_full, embeddings, train_idx, val_idx, test_idx, drop_col=col)
        r = run_experiment(x, edge_index, y, (train_mask, val_mask, test_mask), y_train, device)
        delta = round(r["pr_auc"] - baseline_pr, 4)
        r.update({"col": col, "group": group, "drop_col": col, "delta_pr_auc": delta})
        results.append(r)
        print(f"  PR-AUC={r['pr_auc']:.4f} (delta={delta:+.4f})")

    out_path = os.path.join(OUT_DIR, "feature_ablation3_loo_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n완료: {out_path}")
