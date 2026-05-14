"""
Gemini 임베딩 추출기
--------------------
어떤 서브그래프 CSV가 들어와도 동작하도록 설계.

사용법:
  # 기본 (subgraph_coreview.csv)
  python extract_gemini_embeddings.py

  # 다른 서브그래프 지정
  python extract_gemini_embeddings.py --input data/subgraph_ego_hybrid.csv

  # 출력 경로까지 직접 지정
  python extract_gemini_embeddings.py --input data/subgraph_ego_hybrid.csv \
                                      --output data/gemini_emb_ego.npy

출력 파일명 자동 규칙 (--output 미지정 시):
  data/subgraph_xxx.csv  →  data/gemini_emb_xxx.npy
"""

import os
import argparse
import pandas as pd
import numpy as np
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from dotenv import load_dotenv

try:
    from google import genai
except ImportError:
    print("google-genai 패키지가 없습니다. 'pip install google-genai'를 실행해주세요.")
    exit(1)

# ── 설정 ─────────────────────────────────────────────────────
# embed_content는 단건만 지원 → 텍스트 1개씩 병렬 처리
MAX_WORKERS  = 20
SAVE_EVERY   = 100   # 100개 완료마다 저장
RETRY_DELAY  = 5    # 429 발생 시 초기 대기(초), 이후 지수 백오프

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_INPUT = os.path.join(PROJECT_ROOT, "data", "subgraph_coreview.csv")
# ─────────────────────────────────────────────────────────────


def resolve_output_path(input_path: str) -> str:
    """입력 CSV 이름에서 출력 npy 경로를 자동 생성."""
    base = os.path.splitext(os.path.basename(input_path))[0]  # e.g. subgraph_coreview
    # subgraph_xxx → gemini_emb_xxx
    if base.startswith("subgraph_"):
        suffix = base[len("subgraph_"):]
    else:
        suffix = base
    return os.path.join(os.path.dirname(input_path), f"gemini_emb_{suffix}.npy")


def embed_one(client, idx: int, text: str, retry_delay: int):
    """텍스트 1개 임베딩. 실패 시 지수 백오프 재시도."""
    truncated = str(text)[:1500]
    retries = 6
    delay = retry_delay
    while retries > 0:
        try:
            res = client.models.embed_content(
                model="gemini-embedding-2", contents=truncated
            )
            return idx, res.embeddings[0].values
        except Exception as e:
            retries -= 1
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                time.sleep(delay)
                delay = min(delay * 2, 60)
            else:
                if retries == 0:
                    print(f"\n⚠️  idx {idx} 실패: {e}")
                    return idx, None
                time.sleep(2)
    return idx, None


def extract(input_path: str, output_path: str) -> None:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        print("⚠️ GEMINI_API_KEY가 .env에 없습니다.")
        exit(1)

    client = genai.Client(api_key=api_key)

    df    = pd.read_csv(input_path)
    texts = df["text"].fillna("").tolist()
    total = len(texts)
    print(f"대상: {input_path} ({total:,}개)")
    print(f"출력: {output_path}")

    # resume: 기존 파일 있으면 이어서
    if os.path.exists(output_path):
        existing  = np.load(output_path)
        start_idx = len(existing)
        results   = {i: existing[i] for i in range(start_idx)}
        print(f"이어서 시작: {start_idx}개 완료, {total - start_idx}개 남음")
    else:
        start_idx = 0
        results   = {}

    if start_idx >= total:
        print("✅ 이미 모든 임베딩 완료.")
        return

    print(f"🚀 추출 시작 (workers={MAX_WORKERS}, 개별 요청)")

    save_lock        = threading.Lock()
    completed_count  = [0]

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(embed_one, client, i, texts[i], RETRY_DELAY): i
            for i in range(start_idx, total)
        }

        with tqdm(total=total - start_idx, desc="Gemini Embeddings") as pbar:
            for future in as_completed(futures):
                idx, emb = future.result()
                if emb is not None:
                    results[idx] = emb

                completed_count[0] += 1
                pbar.update(1)

                if completed_count[0] % SAVE_EVERY == 0:
                    with save_lock:
                        _save_consecutive(results, output_path, 0, total)

    _save_consecutive(results, output_path, 0, total)
    saved = sum(1 for k in results if k < total)
    print(f"🎉 완료: {saved:,}개 저장 → {output_path}")
    if saved < total:
        print(f"⚠️ {total - saved}개 미완료. 재실행하면 이어서 시작합니다.")


def _save_consecutive(results: dict, path: str, start: int, total: int) -> None:
    """구멍 없이 연속된 앞부분만 저장."""
    end = start
    for k in range(start, total):
        if k in results:
            end = k + 1
        else:
            break
    if end > start:
        np.save(path, np.array([results[k] for k in range(end)]))


# ── CLI ──────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gemini 임베딩 추출")
    parser.add_argument(
        "--input", "-i",
        default=DEFAULT_INPUT,
        help=f"서브그래프 CSV 경로 (기본: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="출력 .npy 경로 (미지정 시 입력 파일명 기반 자동 생성)",
    )
    args = parser.parse_args()

    input_path  = args.input
    output_path = args.output or resolve_output_path(input_path)

    extract(input_path, output_path)
