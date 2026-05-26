"""
Co-review Biclique 서브그래프 기반 GraphSAGE 학습
---------------------------------------------------
subgraph_coreview.csv → 피처 → RUR 엣지 → GraphSAGE → 평가
모든 집계/정규화는 train split 기준으로만 계산 (leakage 방지)

텍스트 피처 옵션:
  기본값 : TF-IDF → TruncatedSVD 128d
  --gemini-emb : Gemini 임베딩 .npy 파일 사용 (3072d)

사용법:
  python train_coreview.py
  python train_coreview.py --gemini-emb data/gemini_emb_coreview.npy
"""

import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score, f1_score,
    roc_auc_score, precision_score, recall_score,
)
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH    = os.path.join(PROJECT_ROOT, "data", "subgraph_coreview.csv")


# ── 데이터 로드 ───────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path).reset_index(drop=True)
    df["date"]      = pd.to_datetime(df["date"])
    df["label"]     = df["label"].map({-1: 1, 1: 0})   # fraud=1, normal=0
    df["date_only"] = df["date"].dt.date
    return df


# ── 피처 생성 ─────────────────────────────────────────────────
def build_features(df: pd.DataFrame, train_idx, val_idx, test_idx,
                   gemini_emb_path: str = None):
    train_df = df.loc[train_idx]

    # 1. 텍스트 피처: Gemini 임베딩(3072d) 또는 TF-IDF → TruncatedSVD(128d)
    if gemini_emb_path and os.path.exists(gemini_emb_path):
        X_text = np.load(gemini_emb_path)
        if X_text.shape[0] != len(df):
            raise ValueError(
                f"임베딩 행 수({X_text.shape[0]}) ≠ 데이터 행 수({len(df)})"
            )
        print(f"  Gemini 임베딩 로드: {gemini_emb_path} ({X_text.shape[1]}d)")
    else:
        tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2),
                                min_df=2, stop_words="english")
        X_tfidf = tfidf.fit_transform(df["text"].fillna(""))
        svd     = TruncatedSVD(n_components=128, random_state=SEED)
        X_text  = svd.fit_transform(X_tfidf)

    # 2. 기본 메타 피처: 6d
    df["review_length"]     = df["text"].fillna("").apply(len)
    df["word_count"]        = df["text"].fillna("").apply(lambda x: len(x.split()))
    df["month"]             = df["date"].dt.month
    df["dow"]               = df["date"].dt.dayofweek
    df["is_extreme_rating"] = df["rating"].isin([1.0, 5.0]).astype(float)
    meta_cols = ["rating", "review_length", "word_count",
                 "month", "dow", "is_extreme_rating"]
    X_meta = df[meta_cols].values.astype(float)

    # 3. 집계/의심행동 피처: 7d — 모두 train 기준으로만 계산
    prod_stats = train_df.groupby("prod_id").agg(
        prod_avg_rating    = ("rating", "mean"),
        prod_unique_users  = ("user_id", "nunique"),
        prod_review_count  = ("rating", "count"),
    ).reset_index()
    user_stats = train_df.groupby("user_id").agg(
        user_review_count  = ("rating", "count"),
    ).reset_index()

    df = df.merge(prod_stats, on="prod_id", how="left") \
           .merge(user_stats, on="user_id",  how="left")

    train_global_avg = train_df["rating"].mean()
    df["prod_avg_rating"]   = df["prod_avg_rating"].fillna(train_global_avg)
    df["prod_unique_users"] = df["prod_unique_users"].fillna(0)
    df["prod_review_count"] = df["prod_review_count"].fillna(0)
    df["user_review_count"] = df["user_review_count"].fillna(1)
    df["rating_deviation"]  = (df["rating"] - df["prod_avg_rating"]).abs()

    # same_day_prod_count: 같은 식당·같은 날 리뷰 수 (train 기준)
    train_burst = train_df.groupby(["prod_id", "date_only"]).size().reset_index(name="same_day_prod_count")
    df = df.merge(train_burst, on=["prod_id", "date_only"], how="left")
    df["same_day_prod_count"] = df["same_day_prod_count"].fillna(1)

    # suspicion_score — 정규화 기준도 train 통계로만
    train_prod_mean = train_df.groupby("prod_id")["rating"].mean()
    prod_mean = df["prod_id"].map(train_prod_mean).fillna(train_global_avg)

    rating_dev = (df["rating"] - prod_mean).abs()
    train_dev_max   = (train_df["rating"] - train_df["prod_id"].map(train_prod_mean).fillna(train_global_avg)).abs().max()
    train_burst_max = df.loc[train_idx, "same_day_prod_count"].max()
    train_user_max  = df.loc[train_idx, "user_review_count"].max()

    rating_dev_norm = rating_dev / (train_dev_max + 1e-9)
    burst_norm      = df["same_day_prod_count"] / (train_burst_max + 1e-9)
    user_act        = df["user_review_count"] / (train_user_max + 1e-9)
    extreme         = df["is_extreme_rating"]

    df["suspicion_score"] = (
        0.30 * rating_dev_norm
        + 0.25 * burst_norm
        + 0.20 * user_act
        + 0.10 * extreme
    )

    agg_cols = [
        "prod_avg_rating", "prod_unique_users", "prod_review_count",
        "user_review_count", "rating_deviation",
        "same_day_prod_count", "suspicion_score",
    ]
    X_agg = df[agg_cols].values.astype(float)

    # 합치기 + StandardScaler (train fit → 전체 transform)
    X_all = np.hstack([X_text, X_meta, X_agg])
    scaler = StandardScaler()
    X_all[train_idx] = scaler.fit_transform(X_all[train_idx])
    X_all[val_idx]   = scaler.transform(X_all[val_idx])
    X_all[test_idx]  = scaler.transform(X_all[test_idx])

    text_label = f"Gemini {X_text.shape[1]}d" if gemini_emb_path and os.path.exists(gemini_emb_path or "") else f"TF-IDF+SVD {X_text.shape[1]}d"
    print(f"  피처 차원: {text_label} + 메타 {X_meta.shape[1]}d + 집계 {X_agg.shape[1]}d = {X_all.shape[1]}d")
    return torch.tensor(X_all, dtype=torch.float), df


# ── RUR 엣지 생성 ─────────────────────────────────────────────
def build_rur_edges(df: pd.DataFrame):
    src_list, dst_list = [], []
    for _, grp in df.groupby("user_id"):
        idx = grp.index.values
        if len(idx) < 2:
            continue
        src = np.repeat(idx, len(idx))
        dst = np.tile(idx, len(idx))
        mask = src != dst
        src_list.append(src[mask])
        dst_list.append(dst[mask])

    if not src_list:
        return torch.empty((2, 0), dtype=torch.long)

    src_arr = np.concatenate(src_list)
    dst_arr = np.concatenate(dst_list)
    connected    = len(set(src_arr) | set(dst_arr))
    isolated     = len(df) - connected
    print(f"  Directed RUR: {len(src_arr):,} | Connected: {connected:,} | Isolated: {isolated:,} ({isolated/len(df)*100:.1f}%)")
    return torch.tensor(np.stack([src_arr, dst_arr]), dtype=torch.long)


# ── 모델 ──────────────────────────────────────────────────────
class GraphSAGE(nn.Module):
    def __init__(self, in_ch: int, hidden: int, out_ch: int):
        super().__init__()
        self.conv1 = SAGEConv(in_ch, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.lin   = nn.Linear(hidden, out_ch)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        return self.lin(x)


# ── 학습 및 평가 ──────────────────────────────────────────────
def train_and_evaluate(data, epochs: int = 150):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = GraphSAGE(data.x.shape[1], 64, 2).to(device)
    data   = data.to(device)

    n_neg = (data.y[data.train_mask] == 0).sum().item()
    n_pos = (data.y[data.train_mask] == 1).sum().item()
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, n_neg / n_pos], device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    best = {"val_prauc": 0}

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        out  = model(data.x, data.edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                probs = F.softmax(model(data.x, data.edge_index), dim=1)[:, 1].cpu().numpy()
            y_np    = data.y.cpu().numpy()
            vm, tm  = data.val_mask.cpu().numpy(), data.test_mask.cpu().numpy()
            val_pr  = average_precision_score(y_np[vm], probs[vm])

            if val_pr > best["val_prauc"]:
                best["val_prauc"]  = val_pr
                preds = (probs[tm] >= 0.5).astype(int)
                best.update({
                    "prauc":  average_precision_score(y_np[tm], probs[tm]),
                    "rocauc": roc_auc_score(y_np[tm], probs[tm]),
                    "f1":     f1_score(y_np[tm], preds, average="macro", zero_division=0),
                    "prec":   precision_score(y_np[tm], preds, zero_division=0),
                    "rec":    recall_score(y_np[tm], preds, zero_division=0),
                })

            if epoch % 50 == 0:
                print(f"  Epoch {epoch:03d} | loss {loss.item():.4f} | val PR-AUC {val_pr:.4f}")

    return best


# ── 메인 ──────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gemini-emb", default=None,
        help="Gemini 임베딩 .npy 경로 (미지정 시 TF-IDF+SVD 128d 사용)",
    )
    args = parser.parse_args()

    print("🚀 Co-review Biclique 실험 시작")
    if args.gemini_emb:
        print(f"  텍스트 피처: Gemini 임베딩 ({args.gemini_emb})")
    else:
        print("  텍스트 피처: TF-IDF + SVD 128d")

    df = load_data(DATA_PATH)
    print(f"노드: {len(df):,} | Fraud: {df['label'].sum():,} ({df['label'].mean()*100:.2f}%)")

    trainval_idx, test_idx = train_test_split(
        df.index, test_size=0.2, stratify=df["label"], random_state=SEED
    )
    train_idx, val_idx = train_test_split(
        trainval_idx, test_size=0.2,
        stratify=df.loc[trainval_idx, "label"], random_state=SEED
    )
    print(f"Split: Train {len(train_idx):,} / Val {len(val_idx):,} / Test {len(test_idx):,}")

    train_mask = torch.zeros(len(df), dtype=torch.bool)
    val_mask   = torch.zeros(len(df), dtype=torch.bool)
    test_mask  = torch.zeros(len(df), dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx]     = True
    test_mask[test_idx]   = True
    y = torch.tensor(df["label"].values, dtype=torch.long)

    print("\n피처 생성 중...")
    x, df = build_features(df, train_idx, val_idx, test_idx, args.gemini_emb)

    print("\nRUR 엣지 생성 중...")
    edge_index = build_rur_edges(df)

    data = Data(x=x, edge_index=edge_index, y=y,
                train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)

    print("\n학습 시작 (150 epoch)...")
    best = train_and_evaluate(data)

    print("\n── 최종 결과 (Test) ──")
    print(f"  PR-AUC   : {best['prauc']:.4f}")
    print(f"  ROC-AUC  : {best['rocauc']:.4f}")
    print(f"  Macro F1 : {best['f1']:.4f}")
    print(f"  Precision: {best['prec']:.4f}")
    print(f"  Recall   : {best['rec']:.4f}")
