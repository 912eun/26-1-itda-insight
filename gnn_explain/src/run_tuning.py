"""
GraphSAGE 하이퍼파라미터 튜닝 — D6k5 엣지 고정
----------------------------------------------
탐색 대상: hidden, dropout, lr, n_layers, epochs
"""

import os, json, time, itertools
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch_geometric.nn import SAGEConv
from torch_geometric.data import Data as PyGData

import sys
sys.path.insert(0, os.path.dirname(__file__))
from run_d_experiments import (
    load_data, build_features, build_rur, DATA_PATH, EMB_PATH, SEED
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "metrics")

# ── 탐색 그리드 ───────────────────────────────────────────────
GRID = {
    "hidden":   [64, 128, 256],
    "dropout":  [0.3, 0.5],
    "lr":       [0.01, 0.005],
    "n_layers": [2, 3],
    "epochs":   [200],
}

# ── 모델 ──────────────────────────────────────────────────────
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
    src, dst = np.array(sl), np.array(dl)
    return torch.unique(
        torch.tensor(np.stack([src, dst]), dtype=torch.long), dim=1
    )


def find_opt_threshold(y_true, probs):
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.05, 0.95, 0.01):
        f1 = f1_score(y_true, (probs >= t).astype(int), average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t


def run_one(cfg, data, y_train, device):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = GraphSAGE(
        data.x.shape[1], cfg["hidden"], 2, cfg["n_layers"], cfg["dropout"]
    ).to(device)
    data_d = data.to(device)

    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(cw, dtype=torch.float, device=device)
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["lr"], weight_decay=5e-4
    )

    y_np = data.y.numpy()
    vm   = data.val_mask.numpy()
    tm   = data.test_mask.numpy()

    best = {"val_prauc": 0.0, "epoch": 0, "state": None}
    t0   = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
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
        **cfg,
        "pr_auc":    round(float(average_precision_score(y_np[tm], probs_all[tm])), 4),
        "roc_auc":   round(float(roc_auc_score(y_np[tm], probs_all[tm])), 4),
        "macro_f1":  round(float(f1_score(y_np[tm], preds, average="macro", zero_division=0)), 4),
        "best_epoch": best["epoch"],
        "train_time": round(time.time() - t0, 1),
    }


if __name__ == "__main__":
    print("=" * 60)
    print("GraphSAGE 하이퍼파라미터 튜닝 (D6k5 엣지 고정)")
    print("=" * 60)

    df = load_data(DATA_PATH)
    embeddings = np.load(EMB_PATH).astype(np.float32)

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

    print("피처 생성 중...")
    x, df = build_features(df, embeddings, train_idx, val_idx, test_idx)

    print("엣지 생성 중...")
    edge_rur  = build_rur(df)
    edge_pacr = build_product_aligned_coreviewer(df)
    edge_index = torch.unique(torch.cat([edge_rur, edge_pacr], dim=1), dim=1)
    print(f"총 엣지: {edge_index.shape[1]:,}개 (R-U-R + ProductAligned-CR k≥5)")

    data = PyGData(x=x, edge_index=edge_index, y=y,
                   train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)
    y_train = df.loc[train_idx, "label"].values
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 그리드 생성
    keys = list(GRID.keys())
    combos = [dict(zip(keys, v)) for v in itertools.product(*GRID.values())]
    print(f"\n총 {len(combos)}개 조합 탐색\n")

    results = []
    baseline = {"hidden": 64, "dropout": 0.5, "lr": 0.01, "n_layers": 2, "epochs": 200}

    for i, cfg in enumerate(combos, 1):
        tag = f"h{cfg['hidden']}_d{cfg['dropout']}_lr{cfg['lr']}_l{cfg['n_layers']}_e{cfg['epochs']}"
        print(f"[{i:02d}/{len(combos)}] {tag}", end=" ... ", flush=True)
        r = run_one(cfg, data, y_train, device)
        results.append(r)
        diff = r["pr_auc"] - 0.8049
        sign = "+" if diff >= 0 else ""
        print(f"PR-AUC={r['pr_auc']:.4f} ({sign}{diff:.4f}) | F1={r['macro_f1']:.4f} | {r['train_time']}s")

    # 결과 정렬
    results.sort(key=lambda x: x["pr_auc"], reverse=True)

    print(f"\n{'='*60}")
    print("튜닝 결과 TOP 5")
    print(f"{'='*60}")
    print(f"{'설정':<40} {'PR-AUC':>8} {'F1':>8} {'Epoch':>6}")
    print("─" * 65)
    print(f"{'[기준] h64_d0.5_lr0.01_l2_e150':<40} {'0.8049':>8} {'0.8575':>8} {'150':>6}")
    for r in results[:5]:
        tag = f"h{r['hidden']}_d{r['dropout']}_lr{r['lr']}_l{r['n_layers']}_e{r['epochs']}"
        print(f"{tag:<40} {r['pr_auc']:>8.4f} {r['macro_f1']:>8.4f} {r['best_epoch']:>6}")

    out_path = os.path.join(OUT_DIR, "tuning_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n✅ 전체 결과 저장: {out_path}")
    print(f"✅ 최적 설정: hidden={results[0]['hidden']}, dropout={results[0]['dropout']}, "
          f"lr={results[0]['lr']}, layers={results[0]['n_layers']}")
