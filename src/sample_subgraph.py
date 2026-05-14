"""
Co-review Biclique 기반 서브그래프 샘플링
------------------------------------------
label 미사용. 조직적 공동 리뷰어 패턴(bipartite co-review)으로 샘플링.

핵심 아이디어:
  - 사기 리뷰는 같은 유저 그룹이 같은 식당 세트를 집중 공략하는 패턴을 남김
  - 이를 bipartite graph에서 "reviewer set이 겹치는 상품 클러스터"로 포착
  - 클러스터 내 여러 상품에 걸쳐 리뷰한 유저 = 조직적 리뷰어 의심 → seed

Step 1. 유저-상품 sparse matrix → 상품-상품 Jaccard 유사도
Step 2. 유사도 기반 상품 클러스터 탐지 (connected components)
Step 3. 클러스터 의심 점수 계산 → 상위 클러스터 선택
Step 4. 조직적 리뷰어 추출 → seed 리뷰
Step 5. matched normal control 추가
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR     = os.path.join(PROJECT_ROOT, "data")
RAW_PATH     = os.path.join(DATA_DIR, "raw", "yelpzip.csv")

JACCARD_THRESHOLD  = 0.05
MIN_SHARED_USERS   = 3
TOP_N_CLUSTERS     = 30
MIN_PRODS_PER_USER = 2
CAMPAIGN_WINDOW_DAYS = 30  # 이 기간 내에 클러스터 내 여러 상품 리뷰 → 캠페인 의심
NORMAL_RATIO       = 0.1
MAX_NODES          = 50_000


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df["label_orig"] = df["label"]
    df = df.drop(columns=["label"])
    return df


def build_product_jaccard(df: pd.DataFrame):
    users = df["user_id"].unique()
    prods = df["prod_id"].unique()
    u_idx  = {u: i for i, u in enumerate(users)}
    p_idx  = {p: i for i, p in enumerate(prods)}
    idx_p  = {i: p for p, i in p_idx.items()}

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


def detect_clusters(jaccard: np.ndarray, PP: np.ndarray,
                    jaccard_threshold: float, min_shared: int):
    adj = ((jaccard >= jaccard_threshold) & (PP >= min_shared)).astype(np.int8)
    n_comp, labels = connected_components(csr_matrix(adj), directed=False)
    return n_comp, labels


def score_clusters(jaccard: np.ndarray, labels: np.ndarray, top_n: int) -> list:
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
    return sorted(scores, key=scores.get, reverse=True)[:top_n]


def extract_seed_reviews(df: pd.DataFrame, selected_prod_ids: set,
                         min_prods_per_user: int,
                         campaign_window_days: int = 30) -> tuple:
    prod_df = df[df["prod_id"].isin(selected_prod_ids)].copy()

    # 클러스터 내 ≥min_prods 상품을 campaign_window_days 이내에 몰아서 리뷰 = 캠페인 의심
    orchestrated = set()
    for user_id, grp in prod_df.groupby("user_id"):
        if grp["prod_id"].nunique() < min_prods_per_user:
            continue
        date_span = (grp["date"].max() - grp["date"].min()).days
        if date_span <= campaign_window_days:
            orchestrated.add(user_id)

    seed_df = prod_df[prod_df["user_id"].isin(orchestrated)]
    return seed_df, orchestrated, prod_df


def add_normal_control(prod_df: pd.DataFrame, seed_df: pd.DataFrame,
                       orchestrated: set, normal_ratio: float) -> pd.DataFrame:
    pool = prod_df[
        (~prod_df.index.isin(seed_df.index)) &
        (~prod_df["user_id"].isin(orchestrated)) &
        (prod_df["rating"].between(2.0, 4.0))
    ]
    n = min(int(len(seed_df) * normal_ratio), len(pool))
    return pool.sample(n=n, random_state=42)


def build_subgraph(df: pd.DataFrame, max_nodes: int = MAX_NODES) -> pd.DataFrame:
    print("  유저-상품 Jaccard 계산 중...")
    jaccard, PP, idx_p = build_product_jaccard(df)

    print("  상품 클러스터 탐지 중...")
    n_comp, labels = detect_clusters(jaccard, PP, JACCARD_THRESHOLD, MIN_SHARED_USERS)
    print(f"  → {n_comp}개 컴포넌트 발견")

    top_clusters = score_clusters(jaccard, labels, TOP_N_CLUSTERS)
    selected_pos = set()
    for cid in top_clusters:
        selected_pos.update(np.where(labels == cid)[0].tolist())
    selected_prod_ids = {idx_p[i] for i in selected_pos}
    print(f"  → 상위 {TOP_N_CLUSTERS}개 클러스터, {len(selected_prod_ids)}개 상품 선택")

    print("  조직적 리뷰어 추출 중...")
    seed_df, orchestrated, prod_df = extract_seed_reviews(
        df, selected_prod_ids, MIN_PRODS_PER_USER, CAMPAIGN_WINDOW_DAYS
    )
    print(f"  → 조직적 리뷰어 {len(orchestrated):,}명, seed 리뷰 {len(seed_df):,}개")

    print("  normal control 추가 중...")
    normal_df = add_normal_control(prod_df, seed_df, orchestrated, NORMAL_RATIO)
    print(f"  → normal control {len(normal_df):,}개")

    result = pd.concat([seed_df, normal_df]).drop_duplicates()
    result["label"] = result["label_orig"]
    result = result.drop(columns=["label_orig"])

    if len(result) > max_nodes:
        result = result.head(max_nodes)
        print(f"  → MAX_NODES({max_nodes:,}) 초과, 축소")

    return result, selected_prod_ids, orchestrated


def save_results(subgraph_df: pd.DataFrame, selected_prod_ids: set,
                 orchestrated: set) -> None:
    label_mapped = subgraph_df["label"].map({-1: 1, 1: 0})
    fraud_count  = int(label_mapped.sum())
    total        = len(subgraph_df)

    out_csv  = os.path.join(DATA_DIR, "subgraph_coreview.csv")
    out_meta = os.path.join(DATA_DIR, "subgraph_coreview_meta.json")

    subgraph_df.to_csv(out_csv, index=False)

    meta = {
        "strategy": "co_review_biclique",
        "label_used_in_sampling": False,
        "jaccard_threshold": JACCARD_THRESHOLD,
        "min_shared_users": MIN_SHARED_USERS,
        "top_n_clusters": TOP_N_CLUSTERS,
        "min_prods_per_user": MIN_PRODS_PER_USER,
        "selected_prod_ids": [int(p) for p in sorted(selected_prod_ids)],
        "orchestrated_user_count": len(orchestrated),
        "actual_nodes": total,
        "fraud_count": fraud_count,
        "fraud_ratio_pct": round(fraud_count / total * 100, 4),
        "user_count": int(subgraph_df["user_id"].nunique()),
        "prod_count": int(subgraph_df["prod_id"].nunique()),
    }
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4, ensure_ascii=False)

    print(f"\n── 최종 서브그래프 요약 ──")
    print(f"  총 노드:       {total:,}개")
    print(f"  선택 상품:     {subgraph_df['prod_id'].nunique():,}개")
    print(f"  유저 수:       {subgraph_df['user_id'].nunique():,}명")
    print(f"  Fraud 비율:    {fraud_count / total * 100:.2f}%")
    print(f"✅ CSV 저장:    {out_csv}")
    print(f"✅ Meta 저장:   {out_meta}")


if __name__ == "__main__":
    print("🚀 Co-review Biclique 서브그래프 샘플링 시작")
    print(f"   MAX_NODES={MAX_NODES:,} | Jaccard≥{JACCARD_THRESHOLD} | 공유유저≥{MIN_SHARED_USERS}")

    df = load_data(RAW_PATH)
    print(f"원본: {len(df):,}개 리뷰 / {df['user_id'].nunique():,}명 / {df['prod_id'].nunique():,}개 상품\n")

    subgraph_df, selected_prod_ids, orchestrated = build_subgraph(df, MAX_NODES)
    save_results(subgraph_df, selected_prod_ids, orchestrated)
