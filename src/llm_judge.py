"""
LLM-as-a-Judge
--------------
GNN이 확신하지 못한 '회색 지대' 리뷰를 LLM이 최종 판별.
텍스트 + 평점뿐 아니라 relation_extractor에서 뽑은 지표도 함께 입력받아
더 근거 있는 판단을 내립니다.

지원 모델 백엔드:
  - Gemini  (기본값, google-genai)
  - OpenAI  (openai 패키지 필요)
  - 추가 백엔드: LLMBackend 를 상속해 구현

사용법:
    from llm_judge import LLMJudge, GeminiBackend

    judge = LLMJudge(backend=GeminiBackend(api_key="..."))
    result = judge.judge(
        review_text  = "최고의 식당이에요!",
        rating       = 5,
        relation_metrics = {
            "sentiment_score":    0.85,
            "contradiction_score": 0.10,
            "rating_dev_prod":    2.3,
            "rating_dev_user":    1.8,
            "text_sim_max":       0.97,   # 다른 리뷰와 거의 동일 → 복붙 의심
        }
    )
    # result = {"decision": "Fraud"|"Normal", "confidence": 0~100, "reasoning": "..."}
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# LLM 백엔드 인터페이스
# ---------------------------------------------------------------------------

class LLMBackend(ABC):
    """어떤 LLM이든 이 인터페이스를 구현하면 LLMJudge에 꽂을 수 있음."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """prompt → JSON 문자열 반환."""


class GeminiBackend(LLMBackend):
    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-2.5-flash"):
        try:
            from google import genai
            from google.genai import types as gtypes
        except ImportError:
            raise ImportError("pip install google-genai")

        self._types = gtypes
        self.model = model
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY가 없습니다.")
        self.client = genai.Client(api_key=key)

    def generate(self, prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=self._types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        return response.text


class OpenAIBackend(LLMBackend):
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o-mini"):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("pip install openai")

        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY가 없습니다.")
        self.client = OpenAI(api_key=key)
        self.model = model

    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.1,
        )
        return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Prompt 빌더
# ---------------------------------------------------------------------------

def _build_prompt(
    review_text: str,
    rating: float,
    gnn_prob: float,
    relation_metrics: dict[str, float] = None,
) -> str:
    return f"""당신은 배달/상점 리뷰 어뷰징(Fraud) 판별 AI 판사입니다.
Graph Neural Network(GNN)이 아래 리뷰를 판별하지 못한 '회색 지대(Gray Zone)'로 분류했습니다.
리뷰 텍스트와 평점만을 근거로 최종 판별하세요.

[GNN 정보]
- GNN 사기 확률: {gnn_prob:.1%} (0.4~0.6 사이라 GNN이 확신하지 못함)

[리뷰 정보]
- 평점 (1~5): {rating}
- 리뷰 내용: "{str(review_text)[:800]}"

[판단 기준]
1. 구체적 경험 없이 모호한 칭찬/비난만 나열하는 복붙형 문체
2. 평점과 리뷰 내용이 극단적으로 모순되는 경우
3. 지나치게 홍보성이거나 인위적인 어투
4. 반대로, 실제 경험이 구체적으로 담긴 자연스러운 리뷰는 정상으로 판단

반드시 다음 JSON 형식으로만 응답하세요:
{{
    "decision": "Fraud" 또는 "Normal",
    "confidence": 0에서 100 사이의 확신도,
    "reasoning": "판단 이유 (2문장 이내, 텍스트의 어떤 특징이 결정적이었는지 포함)"
}}\
"""


# ---------------------------------------------------------------------------
# LLM Judge
# ---------------------------------------------------------------------------

@dataclass
class JudgeResult:
    decision: str          # "Fraud" | "Normal"
    confidence: float      # 0 ~ 100
    reasoning: str
    raw: str = field(repr=False, default="")

    @property
    def is_fraud(self) -> bool:
        return self.decision.lower() == "fraud"


class LLMJudge:
    """
    백엔드에 무관한 LLM 판사.
    어떤 LLMBackend 구현체든 꽂을 수 있습니다.
    """

    def __init__(self, backend: Optional[LLMBackend] = None):
        if backend is None:
            backend = GeminiBackend()
        self.backend = backend

    def judge(
        self,
        review_text: str,
        rating: float,
        gnn_prob: float = 0.5,
        relation_metrics: Optional[dict[str, float]] = None,
    ) -> JudgeResult:
        prompt = _build_prompt(review_text, rating, gnn_prob)
        raw = self.backend.generate(prompt)
        return self._parse(raw)

    def judge_batch(
        self,
        df,                           # DataFrame: text, rating, + relation columns
        relation_columns: list[str],  # 지표 컬럼 이름 목록
        text_col: str = "text",
        rating_col: str = "rating",
    ) -> list[JudgeResult]:
        results = []
        for _, row in df.iterrows():
            metrics = {col: float(row[col]) for col in relation_columns if col in row}
            result = self.judge(row[text_col], row[rating_col], metrics)
            results.append(result)
        return results

    def _parse(self, raw: str) -> JudgeResult:
        try:
            # JSON 블록만 추출 (마크다운 코드블록 감싸인 경우 대비)
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            data = json.loads(match.group() if match else raw)
            return JudgeResult(
                decision=data.get("decision", "Unknown"),
                confidence=float(data.get("confidence", 0)),
                reasoning=data.get("reasoning", ""),
                raw=raw,
            )
        except Exception:
            return JudgeResult(
                decision="Unknown",
                confidence=0.0,
                reasoning="파싱 실패",
                raw=raw,
            )


# ---------------------------------------------------------------------------
# 단독 실행 예시
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import pandas as pd
    from relation_extractor import RelationPipeline, RatingDeviationExtractor, SentimentExtractor

    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    raw_path = os.path.join(PROJECT_ROOT, "data", "raw", "yelpzip.csv")

    df = pd.read_csv(raw_path)
    df["label"] = df["label"].map({-1: 1, 1: 0})

    # 관계 지표 추출
    pipeline = RelationPipeline([RatingDeviationExtractor(), SentimentExtractor()])
    df = pipeline.fit_transform(df)

    # GNN이 헷갈려한 회색 지대 시뮬레이션: contradiction 높은 것 위주로 3개
    hard_examples = (
        df.sort_values("contradiction_score", ascending=False)
        .head(50)
        .sample(3, random_state=42)
        .reset_index(drop=True)
    )

    RELATION_COLS = [
        "sentiment_score", "contradiction_score",
        "rating_dev_prod", "rating_dev_user", "rating_dev_combined",
    ]

    judge = LLMJudge()  # 기본값: GeminiBackend

    print("\n--- LLM-as-a-Judge (관계 지표 포함) ---")
    results = judge.judge_batch(hard_examples, RELATION_COLS)

    for i, (result, (_, row)) in enumerate(zip(results, hard_examples.iterrows())):
        print(f"\n[{i+1}번 리뷰] 실제 레이블: {'Fraud' if row['label'] == 1 else 'Normal'}")
        print(f"  평점: {row['rating']} / 감성: {row['sentiment_score']:.2f} / 모순: {row['contradiction_score']:.2f}")
        print(f"  → 판결: {result.decision} (확신도 {result.confidence}%)")
        print(f"  → 이유: {result.reasoning}")
