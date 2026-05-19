"""
export_pkl.py — TASK-1
predictions.pkl / subgraph.pkl / neighbors.pkl 생성

run_tuning.py 와 동일한 전처리·split·엣지 구성을 재현한다.
모델: GraphSAGE (hidden=128, n_layers=3)  ← state_dict 키 검증 완료
엣지: R-U-R + ProductAligned-CR(k≥5)
"""

import os, sys, pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from torch_geometric.nn import SAGEConv

# src/ 폴더를 sys.path에 추가해 run_d_experiments 임포트
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_d_experiments import load_data, build_features, build_rur, DATA_PATH, EMB_PATH, SEED

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MODEL_PATH   = os.path.join(PROJECT_ROOT, "outputs", "models", "BEST_TUNED_best.pt")
OUT_DIR      = os.path.join(PROJECT_ROOT, "data")

# state_dict 키에서 확인된 파라미터
HIDDEN   = 128
N_LAYERS = 3
DROPOUT  = 0.5  # eval 모드에서 비활성 → 임의값


# ── 모델 정의 (run_tuning.py 와 동일, get_embeddings 추가) ─────────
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

    def get_embeddings(self, x, edge_index):
        """마지막 linear 직전 hidden 벡터 (128d) 반환 — dropout 없음"""
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
        return x


# ── ProductAligned-CR 엣지 빌더 (run_tuning.py 와 동일, k_min=5) ──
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
                sl.extend([r1, r2])
                dl.extend([r2, r1])

    if not sl:
        return torch.empty((2, 0), dtype=torch.long)
    src, dst = np.array(sl), np.array(dl)
    return torch.unique(
        torch.tensor(np.stack([src, dst]), dtype=torch.long), dim=1
    )


# ── val 기준 최적 threshold ────────────────────────────────────────
def find_opt_threshold(y_true, probs):
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.05, 0.95, 0.01):
        f1 = f1_score(y_true, (probs >= t).astype(int),
                      average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t


# ── 메인 ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 60)
    print("export_pkl.py — predictions / subgraph / neighbors 생성")
    print("=" * 60)

    # 1. 데이터 로드 (label 변환 포함)
    print("\n[1] 데이터 로드...")
    df = load_data(DATA_PATH)
    embeddings = np.load(EMB_PATH).astype(np.float32)
    print(f"    노드: {len(df):,} | Fraud {df['label'].sum():,} ({df['label'].mean()*100:.2f}%)")
    print(f"    Gemini 임베딩: {embeddings.shape}")
    assert embeddings.shape[0] == len(df), "임베딩 행 수 != CSV 행 수"

    # 2. Split (run_tuning.py 와 완전히 동일)
    print("\n[2] Split...")
    trainval_idx, test_idx = train_test_split(
        df.index.tolist(), test_size=0.2,
        stratify=df["label"], random_state=SEED
    )
    train_idx, val_idx = train_test_split(
        trainval_idx, test_size=0.2,
        stratify=df.loc[trainval_idx, "label"], random_state=SEED
    )
    train_idx = np.array(train_idx)
    val_idx   = np.array(val_idx)
    test_idx  = np.array(test_idx)
    print(f"    Train {len(train_idx):,} / Val {len(val_idx):,} / Test {len(test_idx):,}")

    split_label = {}
    for i in train_idx: split_label[int(i)] = "train"
    for i in val_idx:   split_label[int(i)] = "val"
    for i in test_idx:  split_label[int(i)] = "test"

    # 3. 피처 생성 (build_features는 df를 수정해 컬럼을 추가하고 df를 반환)
    print("\n[3] 피처 생성...")
    x, df = build_features(df, embeddings, train_idx, val_idx, test_idx)
    print(f"    x shape: {x.shape}")

    # 4. 엣지 생성
    print("\n[4] 엣지 생성...")
    edge_rur  = build_rur(df)
    edge_pacr = build_product_aligned_coreviewer(df, k_min=5)
    print(f"    R-U-R : {edge_rur.shape[1]:,}개 directed edges")
    print(f"    PACR  : {edge_pacr.shape[1]:,}개 directed edges")

    # 엣지 타입 집합 (subgraph.pkl 용)
    rur_set  = set(map(tuple, edge_rur.t().tolist()))
    pacr_set = set(map(tuple, edge_pacr.t().tolist()))

    # 모델 추론용 엣지 (중복 제거, run_tuning.py 와 동일)
    if edge_rur.shape[1] > 0 and edge_pacr.shape[1] > 0:
        edge_index = torch.unique(torch.cat([edge_rur, edge_pacr], dim=1), dim=1)
    elif edge_rur.shape[1] > 0:
        edge_index = edge_rur
    else:
        edge_index = edge_pacr
    print(f"    추론용 엣지 (중복 제거): {edge_index.shape[1]:,}개")

    # 5. 모델 로드
    print("\n[5] 모델 로드...")
    in_ch = x.shape[1]
    model = GraphSAGE(in_ch, HIDDEN, 2, N_LAYERS, DROPOUT)
    state = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    print(f"    GraphSAGE: in_ch={in_ch}, hidden={HIDDEN}, n_layers={N_LAYERS}")

    # 6. 추론
    print("\n[6] 추론 중...")
    with torch.no_grad():
        logits      = model(x, edge_index)
        probs       = F.softmax(logits, dim=1)[:, 1].numpy()
        emb_128     = model.get_embeddings(x, edge_index).numpy()
    print(f"    probs: {probs.shape} | emb: {emb_128.shape}")

    # 7. Optimal threshold (val 기준)
    y_np = df["label"].values
    opt_threshold = find_opt_threshold(y_np[val_idx], probs[val_idx])
    print(f"    Optimal threshold (val): {opt_threshold:.2f}")

    # ── predictions.pkl ───────────────────────────────────────────
    print("\n[7] predictions.pkl 생성...")
    predictions = {}
    for i in range(len(df)):
        row = df.iloc[i]
        rid = str(i)
        date_val = row["date"]
        if hasattr(date_val, "date"):
            date_str = str(date_val.date())
        else:
            date_str = str(date_val)[:10]

        predictions[rid] = {
            "prob":          float(probs[i]),
            "pred_label":    int(probs[i] >= opt_threshold),
            "true_label":    int(y_np[i]),
            "embedding":     emb_128[i],          # shape (128,)
            "user_id":       str(row["user_id"]),
            "prod_id":       str(row["prod_id"]),
            "rating":        float(row["rating"]),
            "review_length": int(row["review_length"]),
            "text":          str(row["text"])[:200],
            "date":          date_str,
            "split":         split_label[i],
        }

    pred_path = os.path.join(OUT_DIR, "predictions.pkl")
    with open(pred_path, "wb") as f:
        pickle.dump(predictions, f)
    print(f"    저장: {pred_path}  ({len(predictions):,}개)")

    # ── subgraph.pkl ──────────────────────────────────────────────
    print("\n[8] subgraph.pkl 생성...")
    nodes = [
        {
            "id":            rid,
            "user_id":       p["user_id"],
            "prod_id":       p["prod_id"],
            "true_label":    p["true_label"],
            "pred_prob":     p["prob"],
            "pred_label":    p["pred_label"],
            "rating":        p["rating"],
            "review_length": p["review_length"],
            "text":          p["text"],
            "date":          p["date"],
            "split":         p["split"],
        }
        for rid, p in predictions.items()
    ]

    # 엣지: PACR 우선, 그 다음 RUR (각 (src,tgt) 쌍은 한 번만)
    edges = []
    seen  = set()
    for src, tgt in pacr_set:
        key = (src, tgt)
        if key not in seen:
            seen.add(key)
            edges.append({
                "source":    str(src),
                "target":    str(tgt),
                "edge_type": "PACR",
                "importance": 0.0,
            })
    for src, tgt in rur_set:
        key = (src, tgt)
        if key not in seen:
            seen.add(key)
            edges.append({
                "source":    str(src),
                "target":    str(tgt),
                "edge_type": "RUR",
                "importance": 0.0,
            })

    sg_path = os.path.join(OUT_DIR, "subgraph.pkl")
    with open(sg_path, "wb") as f:
        pickle.dump({"nodes": nodes, "edges": edges}, f)
    rur_cnt  = sum(1 for e in edges if e["edge_type"] == "RUR")
    pacr_cnt = sum(1 for e in edges if e["edge_type"] == "PACR")
    print(f"    저장: {sg_path}")
    print(f"    노드 {len(nodes):,} | 엣지 {len(edges):,} (RUR {rur_cnt:,} / PACR {pacr_cnt:,})")

    # ── neighbors.pkl ─────────────────────────────────────────────
    print("\n[9] neighbors.pkl 생성...")
    neighbors = {str(i): [] for i in range(len(df))}
    for e in edges:
        src, tgt = e["source"], e["target"]
        # subgraph edges에 이미 양방향이 포함돼 있으므로 src→tgt 방향만 추가
        if tgt not in neighbors[src]:
            neighbors[src].append(tgt)

    nbr_path = os.path.join(OUT_DIR, "neighbors.pkl")
    with open(nbr_path, "wb") as f:
        pickle.dump(neighbors, f)
    print(f"    저장: {nbr_path}  ({len(neighbors):,}키)")

    # ── 최종 요약 ─────────────────────────────────────────────────
    fraud_pred = sum(1 for p in predictions.values() if p["pred_label"] == 1)
    print(f"\n{'='*60}")
    print("✅ 완료")
    print(f"  Threshold : {opt_threshold:.2f}")
    print(f"  사기 예측 : {fraud_pred:,}건 ({fraud_pred/len(predictions)*100:.1f}%)")
    print(f"  사기 실제 : {int(y_np.sum()):,}건 ({y_np.mean()*100:.1f}%)")
