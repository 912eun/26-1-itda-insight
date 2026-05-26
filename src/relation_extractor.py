"""
Custom Relation Feature Extractor
----------------------------------
각 리뷰(노드)에 대해 세 가지 관계 지표를 추출합니다:
  1. RatingDeviationExtractor  — 평점 편차 (리뷰 평점 vs 상품/유저 평균)
  2. SentimentExtractor        — VADER 감성 점수 + 평점-감성 모순 점수
  3. TextSimilarityExtractor   — 같은 상품 내 리뷰들 간 텍스트 유사도 (임베딩 무관)

사용법:
    pipeline = RelationPipeline([
        RatingDeviationExtractor(),
        SentimentExtractor(),
        TextSimilarityExtractor(embeddings=emb_matrix),  # 어떤 임베딩이든 OK
    ])
    features_df = pipeline.fit_transform(df)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Optional
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

class BaseRelationExtractor(ABC):
    """모든 relation extractor의 공통 인터페이스."""

    @abstractmethod
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        df: subgraph_fraud_density.csv 형식 (user_id, prod_id, rating, text, label 포함)
        반환: 원본 df에 새 피처 컬럼이 추가된 DataFrame (inplace 아님)
        """


# ---------------------------------------------------------------------------
# 1. 평점 편차 (Rating Deviation)
# ---------------------------------------------------------------------------

class RatingDeviationExtractor(BaseRelationExtractor):
    """
    각 리뷰의 평점이 해당 상품/유저 평균에서 얼마나 벗어나는지 측정.
    높은 편차 = 이상 신호일 수 있음.
    """

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        prod_mean = df.groupby("prod_id")["rating"].transform("mean")
        user_mean = df.groupby("user_id")["rating"].transform("mean")

        df["rating_dev_prod"] = (df["rating"] - prod_mean).abs()
        df["rating_dev_user"] = (df["rating"] - user_mean).abs()
        # 두 편차를 합산한 종합 이상 점수
        df["rating_dev_combined"] = df["rating_dev_prod"] + df["rating_dev_user"]

        return df


# ---------------------------------------------------------------------------
# 2. 감성 분석 (Sentiment Analysis)
# ---------------------------------------------------------------------------

class SentimentExtractor(BaseRelationExtractor):
    """
    VADER로 감성 점수를 뽑고, 평점과의 모순 점수(contradiction)도 계산.
    평점 1인데 감성이 긍정이거나, 평점 5인데 감성이 부정이면 사기 신호.
    """

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        except ImportError:
            raise ImportError("pip install vaderSentiment")

        df = df.copy()
        analyzer = SentimentIntensityAnalyzer()

        tqdm.pandas(desc="VADER Sentiment")
        df["sentiment_score"] = (
            df["text"].fillna("").progress_apply(
                lambda x: analyzer.polarity_scores(x)["compound"]
            )
        )

        # 평점 1~5 → -1.0 ~ 1.0 정규화
        df["rating_norm"] = (df["rating"] - 3.0) / 2.0

        # 모순 점수: 두 척도 간 절대 차이 (범위 0 ~ 2)
        df["contradiction_score"] = (df["rating_norm"] - df["sentiment_score"]).abs()

        return df


# ---------------------------------------------------------------------------
# 3. 텍스트 유사도 (Text Similarity)
# ---------------------------------------------------------------------------

class TextSimilarityExtractor(BaseRelationExtractor):
    """
    임베딩(numpy array)을 받아 같은 prod_id 내에서
    각 리뷰가 그 상품 내 다른 리뷰들과 얼마나 유사한지 계산.

    embeddings: shape (N, D) — df와 row 순서가 동일해야 함
    model     : embeddings 대신 embed(texts) -> np.ndarray 를 구현한 객체를 넘겨도 됨
    """

    def __init__(
        self,
        embeddings: Optional[np.ndarray] = None,
        model=None,
    ):
        if embeddings is None and model is None:
            raise ValueError("embeddings 또는 model 중 하나는 반드시 제공해야 합니다.")
        self.embeddings = embeddings
        self.model = model

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        emb = self._get_embeddings(df)
        # L2 정규화
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-9, norms)
        emb_norm = emb / norms

        mean_sim = np.zeros(len(df))
        max_sim = np.zeros(len(df))

        for prod_id, group in tqdm(df.groupby("prod_id"), desc="Text Similarity"):
            idx = group.index.tolist()
            if len(idx) < 2:
                continue
            # 위치 기반 인덱스로 변환
            pos = df.index.get_indexer(idx)
            sub = emb_norm[pos]  # (k, D)
            sim_matrix = sub @ sub.T  # (k, k)
            np.fill_diagonal(sim_matrix, np.nan)
            mean_sim[pos] = np.nanmean(sim_matrix, axis=1)
            max_sim[pos] = np.nanmax(sim_matrix, axis=1)

        df["text_sim_mean"] = mean_sim   # 상품 내 평균 유사도 (높으면 복붙 의심)
        df["text_sim_max"] = max_sim     # 상품 내 최대 유사도

        return df

    def _get_embeddings(self, df: pd.DataFrame) -> np.ndarray:
        if self.embeddings is not None:
            if len(self.embeddings) != len(df):
                raise ValueError(
                    f"embeddings 행 수({len(self.embeddings)})가 df 행 수({len(df)})와 다릅니다."
                )
            return np.array(self.embeddings)

        # model.encode(texts) 인터페이스 (SentenceTransformer 등)
        texts = df["text"].fillna("").tolist()
        return np.array(self.model.encode(texts, show_progress_bar=True))


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class RelationPipeline:
    """
    여러 extractor를 순서대로 적용하는 파이프라인.
    각 extractor가 컬럼을 추가하며 다음 extractor로 전달됩니다.
    """

    def __init__(self, extractors: list[BaseRelationExtractor]):
        self.extractors = extractors

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        for extractor in self.extractors:
            df = extractor.fit_transform(df)
        return df

    @property
    def feature_columns(self) -> list[str]:
        """추출된 피처 컬럼 이름 목록 (학습 시 사용)."""
        return [
            "rating_dev_prod",
            "rating_dev_user",
            "rating_dev_combined",
            "sentiment_score",
            "rating_norm",
            "contradiction_score",
            "text_sim_mean",
            "text_sim_max",
        ]


# ---------------------------------------------------------------------------
# 단독 실행 예시
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os

    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_path = os.path.join(PROJECT_ROOT, "data", "subgraph_fraud_density.csv")
    emb_path = os.path.join(PROJECT_ROOT, "data", "gemini_embeddings.npy")

    df = pd.read_csv(data_path)
    print(f"데이터 로드: {len(df):,}개 리뷰")

    # TextSimilarity는 임베딩이 없으면 skip
    extractors = [RatingDeviationExtractor(), SentimentExtractor()]

    if os.path.exists(emb_path):
        emb = np.load(emb_path)
        if len(emb) == len(df):
            extractors.append(TextSimilarityExtractor(embeddings=emb))
            print(f"임베딩 로드: {emb.shape}")
        else:
            print(f"⚠️ 임베딩 수({len(emb)}) ≠ df 행 수({len(df)}), TextSimilarity 제외")
    else:
        print("⚠️ 임베딩 파일 없음, TextSimilarity 제외")

    pipeline = RelationPipeline(extractors)
    df_out = pipeline.fit_transform(df)

    out_path = os.path.join(PROJECT_ROOT, "data", "relation_features.csv")
    df_out.to_csv(out_path, index=False)
    print(f"\n✅ 저장 완료: {out_path}")
    print(df_out[[c for c in pipeline.feature_columns if c in df_out.columns]].describe())
