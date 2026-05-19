"""
TASK: TASK-2
INPUT: data/predictions.pkl, data/subgraph.pkl, 학습된 모델, PyG Data
OUTPUT: data/explainer_results.pkl
EXPLAINER_DEPENDENT: False (본인이 생성하는 파일)
MODIFIABLE: True  ← GNNExplainer 파라미터나 로직 수정 시 이 블록만 변경

실행: python src/b_task2_explainer.py
"""

import json
import os
import pickle
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data as PyGData
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.nn import SAGEConv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_d_experiments import (
    SEED,
    build_features, build_rur, load_data,
)

# ── Colab + Google Drive 경로 설정 ────────────────────────────────
# Drive 구조: MyDrive/gnn_explain/{data/, outputs/models/, outputs/metrics/}
GDRIVE_ROOT = "/content/drive/MyDrive/gnn_explain"
PROJECT_ROOT = GDRIVE_ROOT
DATA_DIR     = f"{GDRIVE_ROOT}/data"
MODEL_PATH   = f"{GDRIVE_ROOT}/outputs/models/BEST_TUNED_best.pt"
OUT_METRICS  = f"{GDRIVE_ROOT}/outputs/metrics"
DATA_PATH    = f"{GDRIVE_ROOT}/data/subgraph_coreview.csv"
EMB_PATH     = f"{GDRIVE_ROOT}/data/gemini_emb_coreview.npy"
# ───────────────────────────────────────────────────────────────────

# ── 수정 가능 파라미터 ──────────────────────────────────────────────
EXPLAINER_EPOCHS = 100   # 수렴 안 되면 300으로 올려볼 것
TOP_K_EXPLAIN = 20       # 설명 추출할 사기 예측 노드 수
TOP_K_EDGES = 10         # 노드당 보존할 기여 엣지 수
FALLBACK_ON_ERROR = True  # True면 실패 시 neighbor-stat fallback 자동 전환
HIDDEN = 128
N_LAYERS = 3
DROPOUT = 0.5
# ───────────────────────────────────────────────────────────────────


# ── 모델 (export_pkl.py 와 동일, state_dict 키 검증 완료) ──────────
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


# ── PACR 엣지 빌더 (run_tuning.py 와 동일, k_min=5) ───────────────
def build_product_aligned_coreviewer(df, k_min=5):
    prod_users = df.groupby("prod_id")["user_id"].apply(list).to_dict()
    co_count = {}
    for ulist in prod_users.values():
        ulist = list(set(ulist))
        for i in range(len(ulist)):
            for j in range(i + 1, len(ulist)):
                key = (min(ulist[i], ulist[j]), max(ulist[i], ulist[j]))
                co_count[key] = co_count.get(key, 0) + 1
    valid_pairs = [
        (u1, u2) for (u1, u2), cnt in co_count.items() if cnt >= k_min
    ]
    user_prod_review = {
        (row["user_id"], row["prod_id"]): idx_r
        for idx_r, row in df.iterrows()
    }
    user_prods = df.groupby("user_id")["prod_id"].apply(set).to_dict()
    sl, dl = [], []
    for u1, u2 in valid_pairs:
        shared = user_prods.get(u1, set()) & user_prods.get(u2, set())
        for p in shared:
            r1 = user_prod_review.get((u1, p))
            r2 = user_prod_review.get((u2, p))
            if r1 is not None and r2 is not None:
                sl.extend([r1, r2])
                dl.extend([r2, r1])
    if not sl:
        return torch.empty((2, 0), dtype=torch.long)
    src, dst = np.array(sl), np.array(dl)
    return torch.unique(
        torch.tensor(np.stack([src, dst]), dtype=torch.long), dim=1
    )


# ── fallback: 이웃 통계 ────────────────────────────────────────────
def _fallback_evidence(rid, prob, predictions, edge_index_np):
    node_idx = int(rid)
    neighbor_indices = edge_index_np[1, edge_index_np[0] == node_idx]
    top_edges = []
    for nbr_idx in neighbor_indices[:10]:
        nbr_rid = str(nbr_idx)
        nbr_pred = predictions.get(nbr_rid, {})
        top_edges.append({
            "source_id": nbr_rid,
            "target_id": rid,
            "importance": float(nbr_pred.get("prob", 0.0)),
            "source_text": nbr_pred.get("text", "")[:80],
            "source_label": nbr_pred.get("true_label", -1),
        })
    return {
        "prob": prob,
        "method": "neighbor_stat_fallback",
        "top_edges": sorted(
            top_edges, key=lambda x: -x["importance"]
        )[:5],
    }


# ── 노드별 체크포인트 저장 (Drive에 직접 저장) ────────────────────
def _save_checkpoint(results, save_path):
    with open(save_path, "wb") as f:
        pickle.dump(results, f)


# ── subgraph.pkl importance 업데이트 ──────────────────────────────
def _update_subgraph_importance(results, subgraph_path):
    try:
        with open(subgraph_path, "rb") as f:
            subgraph = pickle.load(f)
        imp_map = {}
        for res in results.values():
            for e in res.get("top_edges", []):
                key = (e["source_id"], e["target_id"])
                imp_map[key] = max(imp_map.get(key, 0.0), e["importance"])
        for edge in subgraph["edges"]:
            edge["importance"] = imp_map.get(
                (edge["source"], edge["target"]), 0.0
            )
        with open(subgraph_path, "wb") as f:
            pickle.dump(subgraph, f)
        nonzero = sum(1 for e in subgraph["edges"] if e["importance"] > 0)
        print(
            f"[TASK-2] subgraph.pkl importance 업데이트 완료"
            f" (비零 엣지: {nonzero:,}개)"
        )
    except FileNotFoundError:
        print("[TASK-2] ⚠ subgraph.pkl 없음 — importance 업데이트 스킵")


# ── 메인 ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    t_start = time.time()
    os.makedirs(OUT_METRICS, exist_ok=True)
    print("=" * 60)
    print("TASK-2 — GNNExplainer 실행")
    print("=" * 60)

    # 1. 데이터 로드 및 전처리 (export_pkl.py 와 동일)
    print("\n[1] 데이터 로드...")
    df = load_data(DATA_PATH)
    embeddings = np.load(EMB_PATH).astype(np.float32)

    trainval_idx, test_idx = train_test_split(
        df.index.tolist(), test_size=0.2,
        stratify=df["label"], random_state=SEED,
    )
    train_idx, val_idx = train_test_split(
        trainval_idx, test_size=0.2,
        stratify=df.loc[trainval_idx, "label"], random_state=SEED,
    )
    train_idx = np.array(train_idx)
    val_idx = np.array(val_idx)
    test_idx = np.array(test_idx)

    x, df = build_features(df, embeddings, train_idx, val_idx, test_idx)
    print(f"    피처: {x.shape}")

    # 2. 엣지 구성
    print("\n[2] 엣지 생성...")
    edge_rur = build_rur(df)
    edge_pacr = build_product_aligned_coreviewer(df, k_min=5)
    edge_index = torch.unique(
        torch.cat([edge_rur, edge_pacr], dim=1), dim=1
    )
    print(f"    총 엣지: {edge_index.shape[1]:,}개")

    y = torch.tensor(df["label"].values, dtype=torch.long)
    train_mask = torch.zeros(len(df), dtype=torch.bool)
    val_mask = torch.zeros(len(df), dtype=torch.bool)
    test_mask = torch.zeros(len(df), dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    _ = PyGData(
        x=x, edge_index=edge_index, y=y,
        train_mask=train_mask, val_mask=val_mask, test_mask=test_mask,
    )

    # 3. 모델 로드
    print("\n[3] 모델 로드...")
    model = GraphSAGE(x.shape[1], HIDDEN, 2, N_LAYERS, DROPOUT)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    print(f"    GraphSAGE(in={x.shape[1]}, hidden={HIDDEN}, layers={N_LAYERS})")

    # 4. predictions.pkl 로드 — 사기 노드 목록
    print("\n[4] predictions.pkl 로드...")
    with open(os.path.join(DATA_DIR, "predictions.pkl"), "rb") as f:
        predictions = pickle.load(f)

    fraud_total = sum(
        1 for v in predictions.values() if v["pred_label"] == 1
    )
    fraud_nodes = sorted(
        [
            (rid, predictions[rid]["prob"])
            for rid in predictions
            if predictions[rid]["pred_label"] == 1
        ],
        key=lambda x: -x[1],
    )[:TOP_K_EXPLAIN]
    print(
        f"    설명 대상: {len(fraud_nodes)}개"
        f" (전체 사기 예측 {fraud_total:,}개 중 상위)"
    )

    # 5. GNNExplainer 설정
    #    model은 raw 로짓(2-class) → multiclass_classification, return_type="raw"
    #    target=1: 사기 클래스(1)를 설명
    print(
        f"\n[5] GNNExplainer 실행"
        f" (epochs={EXPLAINER_EPOCHS}, top_k={TOP_K_EXPLAIN})..."
    )
    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=EXPLAINER_EPOCHS),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(
            mode="multiclass_classification",
            task_level="node",
            return_type="raw",
        ),
    )

    edge_index_np = edge_index.cpu().numpy()
    ckpt_local = os.path.join(DATA_DIR, "explainer_results.pkl")

    # 체크포인트 이어받기 (Colab 재연결 대비)
    if os.path.exists(ckpt_local):
        with open(ckpt_local, "rb") as f:
            results = pickle.load(f)
        print(f"  ↩ 체크포인트 로드: {len(results)}개 노드 이미 완료")
    else:
        results = {}
    gnn_ok = sum(1 for v in results.values() if v["method"] == "GNNExplainer")
    gnn_fb = sum(1 for v in results.values() if v["method"] == "neighbor_stat_fallback")

    for i, (rid, prob) in enumerate(fraud_nodes, 1):
        if rid in results:
            print(f"  [{i:02d}/{len(fraud_nodes)}] 노드 {rid} — 스킵 (이미 완료)")
            continue
        node_idx = int(rid)
        print(
            f"  [{i:02d}/{len(fraud_nodes)}]"
            f" 노드 {rid} (prob={prob:.4f})",
            end=" ... ", flush=True,
        )
        try:
            explanation = explainer(
                x, edge_index,
                index=node_idx,
            )
            edge_mask = explanation.edge_mask.cpu().numpy()

            top_edges = sorted(
                [
                    (
                        int(edge_index_np[0, e]),
                        int(edge_index_np[1, e]),
                        float(edge_mask[e]),
                    )
                    for e in range(len(edge_mask))
                ],
                key=lambda x: -x[2],
            )[:TOP_K_EDGES]

            results[rid] = {
                "prob": prob,
                "method": "GNNExplainer",
                "top_edges": [
                    {
                        "source_id": str(src),
                        "target_id": str(tgt),
                        "importance": float(imp),
                        "source_text": predictions.get(
                            str(src), {}
                        ).get("text", "")[:80],
                        "source_label": predictions.get(
                            str(src), {}
                        ).get("true_label", -1),
                    }
                    for src, tgt, imp in top_edges
                ],
            }
            gnn_ok += 1
            print(f"OK (top imp={top_edges[0][2]:.4f})", end=" ")

        except Exception as e:
            print(f"FALLBACK ({e})", end=" ")
            if FALLBACK_ON_ERROR:
                results[rid] = _fallback_evidence(
                    rid, prob, predictions, edge_index_np
                )
                gnn_fb += 1
            else:
                results[rid] = {
                    "prob": prob, "method": "failed", "top_edges": [],
                }

        _save_checkpoint(results, ckpt_local)
        print("→ saved")

    # 6. subgraph.pkl importance 업데이트
    print("\n[6] subgraph.pkl importance 업데이트...")
    _update_subgraph_importance(
        results, os.path.join(DATA_DIR, "subgraph.pkl")
    )

    # 7. explainer_results.pkl 최종 저장
    save_path = ckpt_local
    _save_checkpoint(results, save_path)
    print(f"\n[7] 최종 저장: {save_path}")

    # 8. task_log.json 기록
    elapsed = round(time.time() - t_start, 1)
    log_path = os.path.join(PROJECT_ROOT, "outputs", "task_log.json")
    try:
        with open(log_path) as f:
            task_log = json.load(f)
    except FileNotFoundError:
        task_log = {}
    task_log["TASK-2"] = {
        "completed_at": datetime.now().isoformat(),
        "elapsed_sec": elapsed,
        "outputs": [save_path],
        "gnn_ok": gnn_ok,
        "gnn_fallback": gnn_fb,
    }
    with open(log_path, "w") as f:
        json.dump(task_log, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 60}")
    print(f"✅ TASK-2 완료  ({elapsed:.0f}초)")
    print(f"   GNNExplainer 성공: {gnn_ok}건 / fallback: {gnn_fb}건")
    print(f"   결과: {save_path}")
