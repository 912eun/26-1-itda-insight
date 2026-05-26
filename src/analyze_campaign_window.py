"""
Campaign window 민감도 분석
  - 7 / 14 / 30 / 60 / 90일 window별로 seed 유저 포착률·사기율·recall 비교
  - 30일 설정의 근거 검증용
"""

import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_PATH     = os.path.join(PROJECT_ROOT, "data", "raw", "yelpzip.csv")

JACCARD_THRESHOLD  = 0.05
MIN_SHARED_USERS   = 3
TOP_N_CLUSTERS     = 30
MIN_PRODS_PER_USER = 2

WINDOWS = [7, 14, 30, 60, 90]


def load_data(path):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df["is_fraud"] = (df["label"] == -1).astype(int)
    return df


def build_product_jaccard(df):
    users = df["user_id"].unique()
    prods = df["prod_id"].unique()
    u_idx = {u: i for i, u in enumerate(users)}
    p_idx = {p: i for i, p in enumerate(prods)}
    idx_p = {i: p for p, i in p_idx.items()}

    rows = df["user_id"].map(u_idx).values
    cols = df["prod_id"].map(p_idx).values
    U = csr_matrix((np.ones(len(df)), (rows, cols)),
                   shape=(len(users), len(prods)))

    PP   = (U.T @ U).toarray().astype(np.float32)
    diag = PP.diagonal()
    denom = diag[:, None] + diag[None, :] - PP
    denom = np.where(denom == 0, 1e-9, denom)
    jaccard = PP / denom
    np.fill_diagonal(jaccard, 0)
    return jaccard, PP, idx_p


def detect_top_clusters(jaccard, PP, idx_p):
    adj = ((jaccard >= JACCARD_THRESHOLD) & (PP >= MIN_SHARED_USERS)).astype(np.int8)
    n_comp, labels = connected_components(csr_matrix(adj), directed=False)

    comp_sizes = pd.Series(labels).value_counts()
    scores = {}
    for comp_id in comp_sizes.index:
        pos = np.where(labels == comp_id)[0]
        if len(pos) < 2:
            continue
        sub = jaccard[np.ix_(pos, pos)]
        np.fill_diagonal(sub, 0)
        mean_jac = sub.sum() / (len(pos) * (len(pos) - 1) + 1e-9)
        scores[comp_id] = mean_jac * np.log1p(len(pos))

    top = sorted(scores, key=scores.get, reverse=True)[:TOP_N_CLUSTERS]
    selected_pos = set()
    for cid in top:
        selected_pos.update(np.where(labels == cid)[0].tolist())
    return {idx_p[i] for i in selected_pos}


def analyze_window(prod_df, window_days):
    total_fraud_in_cluster = prod_df["is_fraud"].sum()

    orchestrated = set()
    for user_id, grp in prod_df.groupby("user_id"):
        if grp["prod_id"].nunique() < MIN_PRODS_PER_USER:
            continue
        date_span = (grp["date"].max() - grp["date"].min()).days
        if date_span <= window_days:
            orchestrated.add(user_id)

    seed_df = prod_df[prod_df["user_id"].isin(orchestrated)]
    n_seed         = len(seed_df)
    n_users        = len(orchestrated)
    fraud_in_seed  = seed_df["is_fraud"].sum()
    precision      = fraud_in_seed / n_seed if n_seed > 0 else 0
    recall         = fraud_in_seed / total_fraud_in_cluster if total_fraud_in_cluster > 0 else 0
    f1             = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "window_days":    window_days,
        "n_users":        n_users,
        "n_seed_reviews": n_seed,
        "fraud_in_seed":  int(fraud_in_seed),
        "precision_%":    round(precision * 100, 2),
        "recall_%":       round(recall * 100, 2),
        "F1":             round(f1, 4),
    }


def main():
    print("데이터 로딩...")
    df = load_data(RAW_PATH)
    print(f"  원본: {len(df):,}개 리뷰 / 사기 {df['is_fraud'].mean()*100:.1f}%")

    print("상품 Jaccard & 클러스터 탐지...")
    jaccard, PP, idx_p = build_product_jaccard(df)
    selected_prod_ids  = detect_top_clusters(jaccard, PP, idx_p)
    prod_df = df[df["prod_id"].isin(selected_prod_ids)].copy()
    print(f"  클러스터 내 리뷰: {len(prod_df):,}개 / 사기 {prod_df['is_fraud'].mean()*100:.1f}%\n")

    rows = []
    for w in WINDOWS:
        r = analyze_window(prod_df, w)
        rows.append(r)

    result = pd.DataFrame(rows)

    print("=" * 70)
    print("Campaign Window 민감도 분석")
    print("=" * 70)
    print(result.to_string(index=False))
    print()

    # 30일 기준으로 정규화해서 상대 비교
    base = result[result["window_days"] == 30].iloc[0]
    print("── 30일 대비 상대 변화 ──")
    for _, row in result.iterrows():
        w = int(row["window_days"])
        delta_prec   = row["precision_%"] - base["precision_%"]
        delta_recall = row["recall_%"]    - base["recall_%"]
        delta_f1     = row["F1"]          - base["F1"]
        marker = " ◀ 현재 설정" if w == 30 else ""
        print(f"  {w:3d}일 | precision {delta_prec:+.2f}%p | recall {delta_recall:+.2f}%p | F1 {delta_f1:+.4f}{marker}")

    print()
    best = result.loc[result["F1"].idxmax()]
    print(f"F1 최고 window: {int(best['window_days'])}일  (F1={best['F1']:.4f}, precision={best['precision_%']}%, recall={best['recall_%']}%)")


if __name__ == "__main__":
    main()
