"""
Co-review Biclique 서브그래프 — 영현 실험 D-0 ~ D-5
----------------------------------------------------
D-0: GraphSAGE | Gemini 3085d | R-U-R only          (Baseline)
D-1: GraphSAGE | Gemini 3085d | R-U-R + TextSim
D-2: GraphSAGE | Gemini 3085d | R-U-R + Burst(7d)
D-3: GraphSAGE | Gemini 3085d | R-U-R + Deviation
D-4: GraphSAGE | Gemini 3085d | 4종 all
D-5: GraphSAGE | Gemini 3085d | R-U-R + Co-reviewer(k≥4)

공통 규칙 (team_experiment_guide.md 준수):
  - Train/Val/Test = 64/16/20%, stratified, random_state=42
  - Class weight: sklearn 'balanced'
  - Train 기준 통계 산출 (data leakage 방지)
  - Test 평가 단 1회 (최고 val PR-AUC 모델 기준)
  - Optimal threshold: val set에서 Macro F1 최대화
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
from torch_geometric.nn import SAGEConv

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

TEXTSIM_THRESHOLD     = 0.85
BURST_WINDOW_DAYS     = 7
DEVIATION_QUANTILE    = 0.80
COREVIEWER_K_MIN      = 4
EPOCHS = 150
HIDDEN = 64

EXPERIMENTS = [
    {"id": "D0", "edges": ["rur"],
     "desc": "R-U-R only (Baseline)"},
    {"id": "D1", "edges": ["rur", "textsim"],
     "desc": "R-U-R + TextSim(≥0.85)"},
    {"id": "D2", "edges": ["rur", "burst"],
     "desc": "R-U-R + Burst(7d)"},
    {"id": "D3", "edges": ["rur", "deviation"],
     "desc": "R-U-R + Deviation(top20%)"},
    {"id": "D4", "edges": ["rur", "textsim", "burst", "deviation"],
     "desc": "4종 all"},
    {"id": "D5", "edges": ["rur", "coreviewer"],
     "desc": f"R-U-R + Co-reviewer(k≥{COREVIEWER_K_MIN})"},
]


# ── 데이터 로드 ───────────────────────────────────────────────
def load_data(path):
    df = pd.read_csv(path).reset_index(drop=True)
    df["date"]      = pd.to_datetime(df["date"])
    df["label"]     = df["label"].map({-1: 1, 1: 0})
    df["date_only"] = df["date"].dt.date
    return df


# ── 피처 생성 ─────────────────────────────────────────────────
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


# ── 엣지 빌더 ─────────────────────────────────────────────────
def _make_edge(src_arr, dst_arr, name):
    n = len(src_arr)
    connected = len(set(src_arr) | set(dst_arr))
    print(f"  {name}: {n:,}개 directed edges | 연결 노드 {connected:,}개")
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
        print(f"  TextSim(≥{threshold}): 0개 edges")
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
        print(f"  Burst({window_days}d): 0개 edges")
        return torch.empty((2, 0), dtype=torch.long)
    return _make_edge(np.concatenate(sl), np.concatenate(dl), f"Burst({window_days}d)")


def build_deviation(df, train_idx, quantile=DEVIATION_QUANTILE):
    train_df        = df.loc[train_idx]
    train_prod_mean = train_df.groupby("prod_id")["rating"].mean()
    global_avg      = train_df["rating"].mean()

    prod_mean = df["prod_id"].map(train_prod_mean).fillna(global_avg)
    deviation = (df["rating"] - prod_mean).abs()
    threshold = float(deviation.iloc[list(train_idx)].quantile(quantile))

    high_set = set(deviation[deviation >= threshold].index)
    sl, dl = [], []
    for _, g in df.groupby("prod_id"):
        idx = np.array([i for i in g.index.values if i in high_set])
        if len(idx) < 2:
            continue
        s = np.repeat(idx, len(idx)); d = np.tile(idx, len(idx))
        m = s != d; sl.append(s[m]); dl.append(d[m])
    if not sl:
        print(f"  Deviation(top{int((1-quantile)*100)}%): 0개 edges")
        return torch.empty((2, 0), dtype=torch.long)
    return _make_edge(np.concatenate(sl), np.concatenate(dl),
                      f"Deviation(≥{threshold:.2f}, top{int((1-quantile)*100)}%)")


def build_coreviewer(df, k_min=COREVIEWER_K_MIN):
    """R-C-R: 같은 제품을 k_min개 이상 공동 리뷰한 서로 다른 사용자의 리뷰끼리 연결."""
    prod_users = df.groupby("prod_id")["user_id"].apply(list).to_dict()
    user_reviews = df.groupby("user_id").apply(
        lambda g: g.index.tolist(), include_groups=False
    ).to_dict()

    # 공유 제품 수 카운트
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
        sl.append(np.repeat(a1, len(a2)))
        dl.append(np.tile(a2, len(a1)))
        sl.append(np.repeat(a2, len(a1)))
        dl.append(np.tile(a1, len(a2)))

    if not sl:
        print(f"  Co-reviewer(k≥{k_min}): 0개 edges")
        return torch.empty((2, 0), dtype=torch.long)
    return _make_edge(np.concatenate(sl), np.concatenate(dl),
                      f"Co-reviewer(k≥{k_min})")


def merge_edges(*tensors):
    valid = [e for e in tensors if e.shape[1] > 0]
    if not valid:
        return torch.empty((2, 0), dtype=torch.long)
    cat = torch.cat(valid, dim=1)
    return torch.unique(cat, dim=1)


# ── 모델 ──────────────────────────────────────────────────────
class GraphSAGE(nn.Module):
    def __init__(self, in_ch, hidden, out_ch):
        super().__init__()
        self.conv1 = SAGEConv(in_ch, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.lin   = nn.Linear(hidden, out_ch)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        return self.lin(x)


# ── 학습 ──────────────────────────────────────────────────────
def find_opt_threshold(y_true, probs):
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.05, 0.95, 0.01):
        f1 = f1_score(y_true, (probs >= t).astype(int), average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t


def run_experiment(exp_id, exp_desc, data, y_train, device):
    t0    = time.time()
    model = GraphSAGE(data.x.shape[1], HIDDEN, 2).to(device)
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

    # Test 평가 — 단 1회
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


# ── 저장 ──────────────────────────────────────────────────────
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


# ── 메인 ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Co-review Biclique 실험 (D-0 ~ D-4) 시작")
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
    edge_rur        = build_rur(df)
    edge_textsim    = build_textsim(df, embeddings)
    edge_burst      = build_burst(df)
    edge_deviation  = build_deviation(df, train_idx)
    edge_coreviewer = build_coreviewer(df)

    edge_pool = {
        "rur":        edge_rur,
        "textsim":    edge_textsim,
        "burst":      edge_burst,
        "deviation":  edge_deviation,
        "coreviewer": edge_coreviewer,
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

        edge_index = merge_edges(*[edge_pool[e] for e in exp["edges"]])
        print(f"  총 엣지: {edge_index.shape[1]:,}개")

        data = type("Data", (), {
            "x": x, "edge_index": edge_index, "y": y,
            "train_mask": train_mask,
            "val_mask":   val_mask,
            "test_mask":  test_mask,
        })()

        from torch_geometric.data import Data as PyGData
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

    # 전체 비교 요약
    print(f"\n{'='*60}")
    print("전체 실험 결과 비교 (D-0 ~ D-4)")
    print(f"{'='*60}")
    print(f"{'ID':<4} {'PR-AUC':>8} {'Macro F1':>10} {'ROC-AUC':>9} {'Prec':>7} {'Rec':>7}  Edge구성")
    print("─" * 70)
    for r in all_results:
        print(f"{r['exp_id']:<4} {r['pr_auc']:>8.4f} {r['macro_f1']:>10.4f} "
              f"{r['roc_auc']:>9.4f} {r['precision']:>7.4f} {r['recall']:>7.4f}  {r['exp_desc']}")

    # Split 검증 정보 저장
    split_info = {
        "random_state": SEED,
        "total_nodes": len(df),
        "train_size": len(train_idx),
        "val_size":   len(val_idx),
        "test_size":  len(test_idx),
        "train_ratio": round(len(train_idx) / len(df), 4),
        "val_ratio":   round(len(val_idx)   / len(df), 4),
        "test_ratio":  round(len(test_idx)  / len(df), 4),
        "fraud_ratio_train": round(float(df.loc[train_idx, "label"].mean()), 4),
        "fraud_ratio_val":   round(float(df.loc[val_idx,   "label"].mean()), 4),
        "fraud_ratio_test":  round(float(df.loc[test_idx,  "label"].mean()), 4),
        "stratified": True,
    }
    with open(os.path.join(OUT_METRICS, "split_info.json"), "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=4, ensure_ascii=False)
    print(f"\n  Split 검증 (random_state={SEED}):")
    print(f"  Train {len(train_idx):,} ({split_info['train_ratio']*100:.1f}%) "
          f"fraud={split_info['fraud_ratio_train']*100:.2f}%")
    print(f"  Val   {len(val_idx):,}  ({split_info['val_ratio']*100:.1f}%) "
          f"fraud={split_info['fraud_ratio_val']*100:.2f}%")
    print(f"  Test  {len(test_idx):,}  ({split_info['test_ratio']*100:.1f}%) "
          f"fraud={split_info['fraud_ratio_test']*100:.2f}%")

    with open(os.path.join(OUT_METRICS, "D_all_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"split_info": split_info, "experiments": all_results}, f, indent=4, ensure_ascii=False)
    print(f"\n✅ 전체 결과 저장: outputs/metrics/D_all_summary.json")
    print("✅ split 검증: outputs/metrics/split_info.json")
    print("✅ 모델/예측/학습곡선 저장 완료")
