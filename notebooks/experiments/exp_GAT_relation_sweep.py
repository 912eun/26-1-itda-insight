"""Relation composition sweep for GAT homogeneous experiment.

This script keeps the GAT architecture/training protocol close to
exp_GAT_homogeneous.ipynb and changes only the homogeneous edge_index.
"""

import copy
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.optim import Adam
from torch_geometric.nn import GATConv


RANDOM_STATE = 42
OUTPUT_DIR = "outputs"
GRAPH_PATH = os.path.join(OUTPUT_DIR, "graph_data.pt")
EXP_NAME = os.environ.get("GAT_EXP_NAME", "exp_GAT_relation_sweep_v2")
MAX_EPOCHS = int(os.environ.get("GAT_MAX_EPOCHS", "300"))
PATIENCE = int(os.environ.get("GAT_PATIENCE", "30"))
LR = float(os.environ.get("GAT_LR", "0.01"))
WEIGHT_DECAY = float(os.environ.get("GAT_WEIGHT_DECAY", "5e-4"))


def set_seed(seed=RANDOM_STATE):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class GAT(nn.Module):
    def __init__(self, in_channels, hidden_channels=32, out_channels=2, heads=4, dropout=0.3):
        super().__init__()
        self.conv1 = GATConv(
            in_channels,
            hidden_channels,
            heads=heads,
            concat=True,
            dropout=dropout,
            add_self_loops=True,
        )
        self.conv2 = GATConv(
            hidden_channels * heads,
            out_channels,
            heads=1,
            concat=False,
            dropout=dropout,
            add_self_loops=True,
        )
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def class_weight_from_train(data, device):
    y = data.y.detach().cpu().numpy()
    train_idx = data.train_mask.detach().cpu().numpy()
    n_train = int(train_idx.sum())
    n_neg = int((y[train_idx] == 0).sum())
    n_pos = int((y[train_idx] == 1).sum())
    return torch.tensor([n_train / (2 * n_neg), n_train / (2 * n_pos)], dtype=torch.float, device=device)


def build_edge_index(data, rels, dev_keep=None):
    parts = []
    generator = torch.Generator(device="cpu").manual_seed(RANDOM_STATE)
    for rel in rels:
        edge_index = data.edge_index_dict[rel].detach().cpu()
        if rel == "deviation" and dev_keep is not None and dev_keep < 1.0:
            edge_count = edge_index.shape[1]
            keep_count = max(1, int(edge_count * dev_keep))
            idx = torch.randperm(edge_count, generator=generator)[:keep_count]
            edge_index = edge_index[:, idx]
        parts.append(edge_index)
    return torch.cat(parts, dim=1).long()


def train_model(model, data, edge_index, class_weight, epochs=MAX_EPOCHS, patience=PATIENCE, delta=0.001):
    optimizer = Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(weight=class_weight)

    best_valid_prauc = 0.0
    best_state = None
    best_epoch = 0
    patience_counter = 0
    history = []

    t_start = time.time()
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            out_v = model(data.x, edge_index)
            valid_loss = criterion(out_v[data.val_mask], data.y[data.val_mask]).item()
            probs = F.softmax(out_v, dim=1)[:, 1].detach().cpu().numpy()
            y_true = data.y.detach().cpu().numpy()
            vm = data.val_mask.detach().cpu().numpy()
            valid_prauc = average_precision_score(y_true[vm], probs[vm])
            valid_f1 = f1_score(
                y_true[vm],
                (probs[vm] >= 0.5).astype(int),
                average="macro",
                zero_division=0,
            )

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(loss.item()),
                "valid_loss": float(valid_loss),
                "valid_pr_auc": float(valid_prauc),
                "valid_macro_f1_at_05": float(valid_f1),
            }
        )

        if valid_prauc > best_valid_prauc + delta:
            best_valid_prauc = float(valid_prauc)
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    elapsed = time.time() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, best_valid_prauc, best_epoch, elapsed


def evaluate(model, data, edge_index):
    model.eval()
    with torch.no_grad():
        out = model(data.x, edge_index)
        probs = F.softmax(out, dim=1)[:, 1].detach().cpu().numpy()

    y_true = data.y.detach().cpu().numpy()
    vm = data.val_mask.detach().cpu().numpy()
    tm = data.test_mask.detach().cpu().numpy()

    best_thr, best_vf1 = 0.5, 0.0
    for thr in np.arange(0.1, 0.95, 0.05):
        vf1 = f1_score(y_true[vm], (probs[vm] >= thr).astype(int), average="macro", zero_division=0)
        if vf1 > best_vf1:
            best_thr, best_vf1 = float(thr), float(vf1)

    preds = (probs[tm] >= best_thr).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true[tm], probs[tm])),
        "macro_f1": float(f1_score(y_true[tm], preds, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true[tm], preds)),
        "precision": float(precision_score(y_true[tm], preds, zero_division=0)),
        "recall": float(recall_score(y_true[tm], preds, zero_division=0)),
        "f1_fraud": float(f1_score(y_true[tm], preds, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true[tm], probs[tm])),
        "confusion_matrix": confusion_matrix(y_true[tm], preds).tolist(),
        "optimal_threshold": best_thr,
        "valid_macro_f1_at_threshold": best_vf1,
    }


def main():
    set_seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(GRAPH_PATH, weights_only=False).to(device)
    class_weight = class_weight_from_train(data, device)

    variants = [
        {"name": "all", "rels": ["rur", "textsim", "burst", "deviation"], "dev_keep": None},
        {"name": "no_deviation", "rels": ["rur", "textsim", "burst"], "dev_keep": None},
        {"name": "rur_burst", "rels": ["rur", "burst"], "dev_keep": None},
        {"name": "rur_textsim_burst", "rels": ["rur", "textsim", "burst"], "dev_keep": None},
        {"name": "rur_deviation", "rels": ["rur", "deviation"], "dev_keep": None},
        {"name": "all_dev50", "rels": ["rur", "textsim", "burst", "deviation"], "dev_keep": 0.50},
        {"name": "all_dev25", "rels": ["rur", "textsim", "burst", "deviation"], "dev_keep": 0.25},
        {"name": "all_dev10", "rels": ["rur", "textsim", "burst", "deviation"], "dev_keep": 0.10},
    ]

    results = []
    best_state = None
    best_name = None
    best_edge_index = None
    best_metrics = None

    for variant in variants:
        print(f"\n=== {variant['name']} ===")
        edge_index = build_edge_index(data, variant["rels"], variant["dev_keep"]).to(device)
        set_seed(RANDOM_STATE)
        model = GAT(data.x.shape[1]).to(device)
        model, history, best_valid_prauc, best_epoch, elapsed = train_model(
            model, data, edge_index, class_weight
        )
        metrics = evaluate(model, data, edge_index)
        row = {
            "experiment": EXP_NAME,
            "variant": variant["name"],
            "relations": variant["rels"],
            "deviation_keep_ratio": variant["dev_keep"],
            "edge_count": int(edge_index.shape[1]),
            "best_valid_pr_auc": best_valid_prauc,
            "best_epoch": best_epoch,
            "training_time_sec": elapsed,
            "params": count_params(model),
            "metrics": metrics,
            "history": history,
        }
        results.append(row)
        print(
            f"{variant['name']}: PR-AUC={metrics['pr_auc']:.4f}, "
            f"MacroF1={metrics['macro_f1']:.4f}, thr={metrics['optimal_threshold']:.2f}, "
            f"ep={best_epoch}, time={elapsed:.1f}s, edges={edge_index.shape[1]:,}"
        )

        if best_metrics is None or metrics["pr_auc"] > best_metrics["pr_auc"]:
            best_state = copy.deepcopy(model.state_dict())
            best_name = variant["name"]
            best_edge_index = edge_index.detach().cpu()
            best_metrics = metrics

    output = {
        "experiment": EXP_NAME,
        "random_state": RANDOM_STATE,
        "training_config": {
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "input_dropout": False,
            "hidden_dropout": 0.3,
        },
        "base_gat_reference": {
            "pr_auc": 0.2742470288030683,
            "macro_f1": 0.6178457663098675,
            "edge": "4종 all homogeneous",
        },
        "main_graphsage_reference": {
            "pr_auc": 0.3124,
            "macro_f1": 0.6262,
        },
        "best_variant": best_name,
        "best_metrics": best_metrics,
        "results": results,
    }

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "models"), exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, f"{EXP_NAME}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    if best_state is not None:
        torch.save(best_state, os.path.join(OUTPUT_DIR, "models", f"{EXP_NAME}_best.pt"))
        torch.save(best_edge_index, os.path.join(OUTPUT_DIR, "models", f"{EXP_NAME}_best_edge_index.pt"))

    print("\n=== BEST ===")
    print(json.dumps({"variant": best_name, **best_metrics}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
