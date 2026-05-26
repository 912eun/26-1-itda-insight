"""
LLM-as-a-Judge 파이프라인
--------------------------
1. D6k5 GNN 예측에서 gray zone (prob 0.4~0.6) 추출
2. Gemini LLM이 텍스트 + 평점 + GNN 확률값으로 최종 판별
3. GNN 단독 vs GNN+LLM 성능 비교
"""

import os, json, sys
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score, f1_score,
    roc_auc_score, precision_score, recall_score,
    confusion_matrix,
)
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
from llm_judge import LLMJudge, GeminiBackend

SEED = 42
GRAY_LOW  = 0.4
GRAY_HIGH = 0.6
GNN_PRED_PATH = os.path.join(os.path.dirname(__file__), "..", "outputs", "predictions", "D6k5_test_preds.npz")
DATA_PATH     = os.path.join(os.path.dirname(__file__), "..", "data", "subgraph_coreview.csv")
OUT_DIR       = os.path.join(os.path.dirname(__file__), "..", "outputs", "metrics")


def load_test_idx(df):
    trainval_idx, test_idx = train_test_split(
        df.index.tolist(), test_size=0.2, stratify=df["label"], random_state=SEED
    )
    return np.array(test_idx)


def main():
    print("=" * 55)
    print("LLM-as-a-Judge 파이프라인")
    print("=" * 55)

    # ── 데이터 로드 ───────────────────────────────────────
    df_raw = pd.read_csv(DATA_PATH)
    df_raw["date"]  = pd.to_datetime(df_raw["date"])
    df_raw["label"] = df_raw["label"].map({-1: 1, 1: 0})

    test_idx = load_test_idx(df_raw)
    df_test  = df_raw.loc[test_idx].reset_index(drop=True)
    print(f"테스트셋: {len(df_test):,}개 | Fraud {df_test['label'].sum():,}")

    # ── GNN 예측 로드 ─────────────────────────────────────
    pred = np.load(GNN_PRED_PATH)
    gnn_probs  = pred["probs"]
    gnn_labels = pred["labels"]
    assert len(gnn_probs) == len(df_test), "예측 수 불일치"

    df_test["gnn_prob"]  = gnn_probs
    df_test["true_label"] = gnn_labels

    # ── Gray zone 추출 ────────────────────────────────────
    gray_mask = (gnn_probs >= GRAY_LOW) & (gnn_probs <= GRAY_HIGH)
    df_gray   = df_test[gray_mask].copy()
    print(f"\nGray zone ({GRAY_LOW}~{GRAY_HIGH}): {len(df_gray)}개 ({gray_mask.mean()*100:.1f}%)")

    # ── LLM Judge 실행 ────────────────────────────────────
    print(f"\nLLM Judge 실행 중... ({len(df_gray)}개 리뷰)")
    judge = LLMJudge(backend=GeminiBackend(model="gemini-3.1-pro-preview"))

    llm_decisions = []
    llm_confidences = []
    llm_reasonings = []

    for _, row in tqdm(df_gray.iterrows(), total=len(df_gray)):
        result = judge.judge(
            review_text=str(row.get("text", "")),
            rating=float(row["rating"]),
            gnn_prob=float(row["gnn_prob"]),
        )
        llm_decisions.append(1 if result.is_fraud else 0)
        llm_confidences.append(result.confidence)
        llm_reasonings.append(result.reasoning)

    df_gray["llm_pred"]       = llm_decisions
    df_gray["llm_confidence"] = llm_confidences
    df_gray["llm_reasoning"]  = llm_reasonings

    # ── 최종 예측 조합 (GNN + LLM) ───────────────────────
    # gray zone: LLM 판정 사용 / 나머지: GNN threshold 0.74 사용
    GNN_THRESHOLD = 0.74
    gnn_preds = (gnn_probs >= GNN_THRESHOLD).astype(int)

    combined_preds = gnn_preds.copy()
    gray_positions = np.where(gray_mask)[0]
    for i, pos in enumerate(gray_positions):
        combined_preds[pos] = llm_decisions[i]

    y_true = gnn_labels

    def metrics_dict(name, y_true, y_pred, y_prob=None):
        m = {
            "model": name,
            "macro_f1":  round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall":    round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        }
        if y_prob is not None:
            m["pr_auc"]  = round(float(average_precision_score(y_true, y_prob)), 4)
            m["roc_auc"] = round(float(roc_auc_score(y_true, y_prob)), 4)
        return m

    gnn_m  = metrics_dict("GNN (D6k5)", y_true, gnn_preds, gnn_probs)
    comb_m = metrics_dict("GNN + LLM Judge", y_true, combined_preds)

    # ── 결과 출력 ─────────────────────────────────────────
    print("\n" + "=" * 55)
    print("성능 비교")
    print("=" * 55)
    for m in [gnn_m, comb_m]:
        print(f"\n[{m['model']}]")
        if "pr_auc" in m:
            print(f"  PR-AUC  : {m['pr_auc']:.4f}")
            print(f"  ROC-AUC : {m['roc_auc']:.4f}")
        print(f"  Macro F1: {m['macro_f1']:.4f}")
        print(f"  Precision: {m['precision']:.4f} | Recall: {m['recall']:.4f}")
        cm = m["confusion_matrix"]
        print(f"  Confusion Matrix:")
        print(f"               예측:정상  예측:사기")
        print(f"  실제:정상    {cm[0][0]:6d}    {cm[0][1]:6d}")
        print(f"  실제:사기    {cm[1][0]:6d}    {cm[1][1]:6d}")

    # gray zone 내 LLM 정확도
    gray_true = df_gray["true_label"].values
    gray_llm  = np.array(llm_decisions)
    gray_acc  = (gray_true == gray_llm).mean()
    gray_f1   = f1_score(gray_true, gray_llm, average="macro", zero_division=0)
    print(f"\n[Gray zone 내 LLM 단독]")
    print(f"  샘플 수: {len(df_gray)}개")
    print(f"  Accuracy: {gray_acc:.4f} | Macro F1: {gray_f1:.4f}")

    # ── 저장 ─────────────────────────────────────────────
    out = {
        "gnn_only":    gnn_m,
        "gnn_llm":     comb_m,
        "gray_zone": {
            "n_samples":  len(df_gray),
            "accuracy":   round(float(gray_acc), 4),
            "macro_f1":   round(float(gray_f1), 4),
            "threshold":  [GRAY_LOW, GRAY_HIGH],
        },
        "samples": df_gray[["rating","text","true_label","gnn_prob",
                              "llm_pred","llm_confidence","llm_reasoning"]
                           ].to_dict(orient="records"),
    }
    out_path = os.path.join(OUT_DIR, "llm_judge_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n✅ 결과 저장: {out_path}")


if __name__ == "__main__":
    main()
