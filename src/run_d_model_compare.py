"""
Co-review Biclique model comparison for the final D experiment.

Runs GCN and RGCN on the same split/features used by run_d_experiments.py.
The goal is a compact model check, not a full edge sweep:
  - R-U-R only
  - R-U-R + ProductAligned-CoReviewer(k>=5)
"""

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, RGCNConv

from run_d_experiments import (
    DATA_PATH,
    EMB_PATH,
    HIDDEN,
    OUT_METRICS,
    OUT_MODELS,
    OUT_PREDS,
    PROJECT_ROOT,
    SEED,
    build_features,
    build_rur,
    find_opt_threshold,
    load_data,
    merge_edges,
)


EPOCHS = 150
PRODUCT_ALIGNED_K = 5
MODEL_COMPARE_DIR = os.path.join(PROJECT_ROOT, "outputs", "model_compare")


class GCN(nn.Module):
    def __init__(self, in_ch, hidden, out_ch):
        super().__init__()
        self.conv1 = GCNConv(in_ch, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.lin = nn.Linear(hidden, out_ch)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        return self.lin(x)


class RGCN(nn.Module):
    def __init__(self, in_ch, hidden, out_ch, num_relations):
        super().__init__()
        self.conv1 = RGCNConv(in_ch, hidden, num_relations=num_relations, aggr="mean")
        self.conv2 = RGCNConv(hidden, hidden, num_relations=num_relations, aggr="mean")
        self.lin = nn.Linear(hidden, out_ch)

    def forward(self, x, edge_index, edge_type):
        x = F.relu(self.conv1(x, edge_index, edge_type))
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu(self.conv2(x, edge_index, edge_type))
        return self.lin(x)


def build_product_aligned_coreviewer(df, k_min=PRODUCT_ALIGNED_K):
    """Connect only co-reviewed products for user pairs sharing at least k_min products."""
    user_products = df.groupby("user_id")["prod_id"].apply(lambda s: set(s)).to_dict()
    user_product_reviews = (
        df.groupby(["user_id", "prod_id"])
        .apply(lambda g: g.index.tolist(), include_groups=False)
        .to_dict()
    )
    users = list(user_products)
    co_reviewed = {}

    prod_users = df.groupby("prod_id")["user_id"].apply(lambda s: sorted(set(s))).to_dict()
    for prod_id, prod_users_list in prod_users.items():
        for i, u1 in enumerate(prod_users_list):
            for u2 in prod_users_list[i + 1 :]:
                key = (min(u1, u2), max(u1, u2))
                if key not in co_reviewed:
                    co_reviewed[key] = []
                co_reviewed[key].append(prod_id)

    src, dst = [], []
    valid_pairs = 0
    for (u1, u2), products in co_reviewed.items():
        if len(products) < k_min:
            continue
        valid_pairs += 1
        for prod_id in products:
            r1 = user_product_reviews.get((u1, prod_id), [])
            r2 = user_product_reviews.get((u2, prod_id), [])
            if not r1 or not r2:
                continue
            a1 = np.array(r1, dtype=np.int64)
            a2 = np.array(r2, dtype=np.int64)
            src.append(np.repeat(a1, len(a2)))
            dst.append(np.tile(a2, len(a1)))
            src.append(np.repeat(a2, len(a1)))
            dst.append(np.tile(a1, len(a2)))

    if not src:
        print(f"  ProductAligned-CR(k>={k_min}): 0 edges")
        return torch.empty((2, 0), dtype=torch.long), valid_pairs

    edge = torch.tensor(np.stack([np.concatenate(src), np.concatenate(dst)]), dtype=torch.long)
    edge = torch.unique(edge, dim=1)
    print(
        f"  ProductAligned-CR(k>={k_min}): {edge.shape[1]:,} directed edges | "
        f"user pairs {valid_pairs:,}"
    )
    return edge, valid_pairs


def make_typed_edges(edge_items):
    edge_indexes = []
    edge_types = []
    rel_names = []
    for rel_id, (name, edge_index) in enumerate(edge_items):
        if edge_index.shape[1] == 0:
            continue
        edge_indexes.append(edge_index)
        edge_types.append(torch.full((edge_index.shape[1],), rel_id, dtype=torch.long))
        rel_names.append(name)
    if not edge_indexes:
        return torch.empty((2, 0), dtype=torch.long), torch.empty((0,), dtype=torch.long), rel_names
    return torch.cat(edge_indexes, dim=1), torch.cat(edge_types), rel_names


def run_model_experiment(exp_id, model_name, model, data, y_train, device):
    t0 = time.time()
    data_d = data.to(device)
    model = model.to(device)

    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003 if model_name == "RGCN" else 0.01, weight_decay=5e-4)

    y_np = data.y.cpu().numpy()
    vm = data.val_mask.cpu().numpy()
    tm = data.test_mask.cpu().numpy()
    history = {"epoch": [], "loss": [], "val_prauc": []}
    best = {"val_prauc": 0.0, "epoch": 0, "state": None}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        if model_name == "RGCN":
            out = model(data_d.x, data_d.edge_index, data_d.edge_type)
        else:
            out = model(data_d.x, data_d.edge_index)
        loss = criterion(out[data_d.train_mask], data_d.y[data_d.train_mask])
        loss.backward()
        optimizer.step()

        if epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                if model_name == "RGCN":
                    logits = model(data_d.x, data_d.edge_index, data_d.edge_type)
                else:
                    logits = model(data_d.x, data_d.edge_index)
                probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
            val_pr = average_precision_score(y_np[vm], probs[vm])
            history["epoch"].append(epoch)
            history["loss"].append(float(loss.item()))
            history["val_prauc"].append(float(val_pr))
            if val_pr > best["val_prauc"]:
                best["val_prauc"] = float(val_pr)
                best["epoch"] = epoch
                best["state"] = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 50 == 0:
            print(f"    Epoch {epoch:03d} | loss {loss.item():.4f} | val PR-AUC {history['val_prauc'][-1]:.4f}")

    model.load_state_dict(best["state"])
    model.eval()
    with torch.no_grad():
        if model_name == "RGCN":
            logits = model(data_d.x, data_d.edge_index, data_d.edge_type)
        else:
            logits = model(data_d.x, data_d.edge_index)
        probs_all = F.softmax(logits, dim=1)[:, 1].cpu().numpy()

    probs_val = probs_all[vm]
    probs_test = probs_all[tm]
    opt_thresh = find_opt_threshold(y_np[vm], probs_val)
    preds_test = (probs_test >= opt_thresh).astype(int)

    metrics = {
        "exp_id": exp_id,
        "model": model_name,
        "pr_auc": round(float(average_precision_score(y_np[tm], probs_test)), 4),
        "roc_auc": round(float(roc_auc_score(y_np[tm], probs_test)), 4),
        "macro_f1": round(float(f1_score(y_np[tm], preds_test, average="macro", zero_division=0)), 4),
        "precision": round(float(precision_score(y_np[tm], preds_test, zero_division=0)), 4),
        "recall": round(float(recall_score(y_np[tm], preds_test, zero_division=0)), 4),
        "opt_threshold": round(float(opt_thresh), 2),
        "best_epoch": best["epoch"],
        "train_time_sec": round(time.time() - t0, 1),
        "edge_count": int(data.edge_index.shape[1]),
        "n_nodes": int(data.x.shape[0]),
        "confusion_matrix": confusion_matrix(y_np[tm], preds_test).tolist(),
        "class_weights": [round(float(w), 4) for w in cw],
    }
    return metrics, best["state"], probs_test, y_np[tm], history


def save_compare_outputs(exp_id, metrics, state, probs_test, y_test, history):
    os.makedirs(OUT_METRICS, exist_ok=True)
    os.makedirs(OUT_MODELS, exist_ok=True)
    os.makedirs(OUT_PREDS, exist_ok=True)
    os.makedirs(MODEL_COMPARE_DIR, exist_ok=True)

    with open(os.path.join(OUT_METRICS, f"{exp_id}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)
    torch.save(state, os.path.join(OUT_MODELS, f"{exp_id}_best.pt"))
    np.savez(os.path.join(OUT_PREDS, f"{exp_id}_test_preds.npz"), probs=probs_test, labels=y_test)
    with open(os.path.join(MODEL_COMPARE_DIR, f"{exp_id}_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    df = load_data(DATA_PATH)
    embeddings = np.load(EMB_PATH).astype(np.float32)
    assert embeddings.shape[0] == len(df), "embedding row count mismatch"

    trainval_idx, test_idx = train_test_split(
        df.index.tolist(), test_size=0.2, stratify=df["label"], random_state=SEED
    )
    train_idx, val_idx = train_test_split(
        trainval_idx,
        test_size=0.2,
        stratify=df.loc[trainval_idx, "label"],
        random_state=SEED,
    )
    train_idx = np.array(train_idx)
    val_idx = np.array(val_idx)
    test_idx = np.array(test_idx)

    train_mask = torch.zeros(len(df), dtype=torch.bool)
    val_mask = torch.zeros(len(df), dtype=torch.bool)
    test_mask = torch.zeros(len(df), dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True
    y = torch.tensor(df["label"].values, dtype=torch.long)

    print("Feature build...")
    x, df = build_features(df, embeddings, train_idx, val_idx, test_idx)

    print("Edge build...")
    edge_rur = build_rur(df)
    edge_pacr, pacr_pairs = build_product_aligned_coreviewer(df, PRODUCT_ALIGNED_K)
    edge_final = merge_edges(edge_rur, edge_pacr)
    y_train = df.loc[train_idx, "label"].values
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    experiments = [
        ("D_GCN_RUR", "GCN", Data(x=x, edge_index=edge_rur, y=y, train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)),
        ("D_GCN_PACR_K5", "GCN", Data(x=x, edge_index=edge_final, y=y, train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)),
    ]

    typed_rur, typed_rur_type, _ = make_typed_edges([("rur", edge_rur)])
    typed_final, typed_final_type, rel_names = make_typed_edges([("rur", edge_rur), ("pacr_k5", edge_pacr)])
    experiments.extend(
        [
            (
                "D_RGCN_RUR",
                "RGCN",
                Data(
                    x=x,
                    edge_index=typed_rur,
                    edge_type=typed_rur_type,
                    y=y,
                    train_mask=train_mask,
                    val_mask=val_mask,
                    test_mask=test_mask,
                ),
            ),
            (
                "D_RGCN_PACR_K5",
                "RGCN",
                Data(
                    x=x,
                    edge_index=typed_final,
                    edge_type=typed_final_type,
                    y=y,
                    train_mask=train_mask,
                    val_mask=val_mask,
                    test_mask=test_mask,
                ),
            ),
        ]
    )

    all_metrics = []
    for exp_id, model_name, data in experiments:
        print(f"\n[{exp_id}] {model_name} | edges={data.edge_index.shape[1]:,}")
        if model_name == "GCN":
            model = GCN(x.shape[1], HIDDEN, 2)
        else:
            num_relations = int(data.edge_type.max().item() + 1) if data.edge_type.numel() else 1
            model = RGCN(x.shape[1], HIDDEN, 2, num_relations=num_relations)
        metrics, state, probs_test, y_test, history = run_model_experiment(
            exp_id, model_name, model, data, y_train, device
        )
        metrics["edge_setup"] = "R-U-R only" if "RUR" in exp_id else f"R-U-R + ProductAligned-CR(k>={PRODUCT_ALIGNED_K})"
        if model_name == "RGCN":
            metrics["relations"] = ["rur"] if "RUR" in exp_id else rel_names
        metrics["product_aligned_user_pairs_k5"] = pacr_pairs
        save_compare_outputs(exp_id, metrics, state, probs_test, y_test, history)
        all_metrics.append(metrics)
        print(
            f"  PR-AUC={metrics['pr_auc']:.4f} | Macro F1={metrics['macro_f1']:.4f} | "
            f"ROC-AUC={metrics['roc_auc']:.4f} | threshold={metrics['opt_threshold']}"
        )

    summary_path = os.path.join(OUT_METRICS, "D_model_compare_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=4, ensure_ascii=False)
    print(f"\nSaved: {summary_path}")
