"""
파생 컬럼 ablation — meta vs agg 분리 검정
-------------------------------------------
튜닝된 하이퍼파라미터 + D6k5 엣지 고정

A: Gemini 3072d only
B: Gemini + meta 6d
C: Gemini + agg 7d
D: Gemini + meta + agg 13d  (D-0 기준)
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
from torch_geometric.nn import SAGEConv
from torch_geometric.data import Data as PyGData

sys.path.insert(0, os.path.dirname(__file__))
from run_d_experiments import load_data, build_rur, DATA_PATH, EMB_PATH, SEED

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "metrics")

# 튜닝된 최적 하이퍼파라미터
HIDDEN   = 128
DROPOUT  = 0.5
LR       = 0.005
N_LAYERS = 3
EPOCHS   = 200

EXPERIMENTS = [
    {"id": "ABL2_A", "use_meta": False, "use_agg": False, "desc": "Gemini only (3072d)"},
    {"id": "ABL2_B", "use_meta": True,  "use_agg": False, "desc": "Gemini + meta (3078d)"},
    {"id": "ABL2_C", "use_meta": False, "use_agg": True,  "desc": "Gemini + agg (3079d)"},
    {"id": "ABL2_D", "use_meta": True,  "use_agg": True,  "desc": "Gemini + meta + agg (3085d)"},
]


class GraphSAGE(nn.Module):
    def __init__(self, in_ch, hidden, out_ch, n_layers, dropout):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(in_ch, hidden))
        for _ in range(n_layers - 2):
            self.convs.append(SAGEConv(hidden, hidden))
        self.convs.append(SAGEConv(hidden, hidden))
        self.lin = nn.Linear(hidden, out_ch)

    def forward(self, x, edge_index):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin(x)


def build_features_selective(df, embeddings, train_idx, val_idx, test_idx,
                              use_meta=True, use_agg=True):
    train_df = df.loc[train_idx]
    X_text = embeddings.copy().astype(np.float32)
    parts = [X_text]

    if use_meta:
        df["review_length"]     = df["text"].fillna("").apply(len)
        df["word_count"]        = df["text"].fillna("").apply(lambda x: len(x.split()))
        df["month"]             = df["date"].dt.month
        df["dow"]               = df["date"].dt.dayofweek
        df["is_extreme_rating"] = df["rating"].isin([1.0, 5.0]).astype(float)
        meta_cols = ["rating", "review_length", "word_count", "month", "dow", "is_extreme_rating"]
        parts.append(df[meta_cols].values.astype(np.float32))

    if use_agg:
        df["review_length"]     = df["text"].fillna("").apply(len)
        df["word_count"]        = df["text"].fillna("").apply(lambda x: len(x.split()))
        df["month"]             = df["date"].dt.month
        df["dow"]               = df["date"].dt.dayofweek
        df["is_extreme_rating"] = df["rating"].isin([1.0, 5.0]).astype(float)
        df["date_only"] = df["date"].dt.date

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
        agg_cols = ["prod_avg_rating", "prod_unique_users", "prod_review_count",
                    "user_review_count", "rating_deviation",
                    "same_day_prod_count", "suspicion_score"]
        parts.append(df[agg_cols].values.astype(np.float32))

    X_all = np.hstack(parts)
    scaler = StandardScaler()
    X_all[train_idx] = scaler.fit_transform(X_all[train_idx])
    X_all[val_idx]   = scaler.transform(X_all[val_idx])
    X_all[test_idx]  = scaler.transform(X_all[test_idx])

    dim_str = f"{X_text.shape[1]}d(Gemini)"
    if use_meta: dim_str += " + 6d(meta)"
    if use_agg:  dim_str += " + 7d(agg)"
    print(f"  피처: {dim_str} = {X_all.shape[1]}d")
    return torch.tensor(X_all, dtype=torch.float), df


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
    return torch.unique(
        torch.tensor(np.stack([np.array(sl), np.array(dl)]), dtype=torch.long), dim=1
    )


def find_opt_threshold(y_true, probs):
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.05, 0.95, 0.01):
        f1 = f1_score(y_true, (probs >= t).astype(int), average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t


def run_experiment(exp_id, desc, x, edge_index, y, masks, y_train, device):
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

        if epoch % 50 == 0:
            print(f"    Epoch {epoch:03d} | val PR-AUC {best['val_prauc']:.4f}")

    model.load_state_dict(best["state"])
    model.eval()
    with torch.no_grad():
        probs_all = F.softmax(model(data_d.x, data_d.edge_index), dim=1)[:, 1].cpu().numpy()

    opt_t = find_opt_threshold(y_np[vm], probs_all[vm])
    preds = (probs_all[tm] >= opt_t).astype(int)

    return {
        "exp_id":    exp_id,
        "exp_desc":  desc,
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
    print("=" * 60)
    print("파생 컬럼 Ablation (meta vs agg 분리)")
    print(f"모델: h{HIDDEN}, d{DROPOUT}, lr{LR}, l{N_LAYERS}, e{EPOCHS}")
    print("=" * 60)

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
    y = torch.tensor(df_raw["label"].values, dtype=torch.long)
    y_train = df_raw.loc[train_idx, "label"].values

    # 엣지는 D6k5 고정
    df_edge = load_data(DATA_PATH)
    _, df_edge = __import__('run_d_experiments').build_features(
        df_edge, embeddings, train_idx, val_idx, test_idx
    )
    edge_rur  = build_rur(df_edge)
    edge_pacr = build_product_aligned_coreviewer(df_edge)
    edge_index = torch.unique(torch.cat([edge_rur, edge_pacr], dim=1), dim=1)
    print(f"엣지: {edge_index.shape[1]:,}개 (R-U-R + ProductAligned-CR k≥5)\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []

    for exp in EXPERIMENTS:
        print(f"[{exp['id']}] {exp['desc']}")
        df_feat = load_data(DATA_PATH)
        x, _ = build_features_selective(
            df_feat, embeddings, train_idx, val_idx, test_idx,
            use_meta=exp["use_meta"], use_agg=exp["use_agg"]
        )
        r = run_experiment(
            exp["id"], exp["desc"], x, edge_index, y,
            (train_mask, val_mask, test_mask), y_train, device
        )
        results.append(r)
        print(f"  → PR-AUC={r['pr_auc']:.4f} | F1={r['macro_f1']:.4f} | {r['train_time']}s\n")

    print("=" * 60)
    print("결과 비교")
    print("=" * 60)
    print(f"{'설정':<35} {'차원':>6} {'PR-AUC':>8} {'Macro F1':>9}")
    print("─" * 60)
    for r in results:
        print(f"{r['exp_desc']:<35} {r['in_dim']:>6} {r['pr_auc']:>8.4f} {r['macro_f1']:>9.4f}")

    with open(os.path.join(OUT_DIR, "feature_ablation2_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n✅ 저장: outputs/metrics/feature_ablation2_results.json")
