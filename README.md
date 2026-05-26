# GRAPE: 그래프 신경망 기반 조직적 어뷰징 네트워크 탐지

**Graph-based Review Abusing Pattern Extractor**

[![Python Version](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://abusing-dashboard-oursight.streamlit.app/)
[![Dashboard](https://img.shields.io/badge/Live%20Dashboard-바로%20보기-brightgreen?style=flat)](https://abusing-dashboard-oursight.streamlit.app/)

**Team Oursight** — 안가은 · 김지윤 · 손영현 · 신영은 | INSIGHT 학술제 **🏆 1등**

---

## 개요

YelpZip 데이터셋에서 조직적 사기 리뷰 캠페인 네트워크를 탐지하는 GNN 기반 파이프라인입니다.
사기 리뷰의 본질은 텍스트 품질이 아닌 **관계망의 문제**라는 가설 아래, Co-review Biclique 서브그래프 위에서 GraphSAGE로 조직적 행동 패턴을 직접 탐지합니다.

### 최종 성능 (Test set 기준)

| PR-AUC | Macro F1 | ROC-AUC | Precision | Recall |
|:------:|:--------:|:-------:|:---------:|:------:|
| **0.8539** | **0.8860** | **0.9393** | 0.8281 | 0.7935 |

---

## 핵심 설계

### 1. 서브그래프 샘플링: Co-review Biclique + Campaign Window

전체 608,458건의 리뷰에서 라벨 없이 조직적 패턴만으로 서브그래프를 추출합니다.

1. 전체 유저-상품 이분 그래프에서 상품 간 Jaccard 유사도 계산 (threshold=0.05, min_shared_users=3)
2. Connected Components로 상위 30개 클러스터(421개 상품) 탐지
3. Campaign Window(30일 이내, 2개 이상 상품)로 조직적 리뷰어 추출
4. Hard negative(2~4점 정상 리뷰) 10% 혼합

**최종 서브그래프:** 27,907 노드 / 사기 비율 17.17% / 조직적 리뷰어 10,193명(81.2%)

### 2. 그래프 엣지 설계

| Relation | 정의 | 엣지 수 | FF ratio | Homophily |
|----------|------|:-------:|:--------:|:---------:|
| **R-U-R** (기본, 채택) | 같은 유저의 리뷰끼리 | 50,602 | 17.0% (5.8x) | 98.2% |
| **PACR** (Custom, 채택) | 5개 이상 상품을 함께 리뷰한 서로 다른 유저 | 2,580 | — | — |
| R-T-R | 같은 상품 + 같은 달 | 175,456 | 7.8% | 70.6% |
| R-S-R | 같은 상품 + 같은 별점 | 3,468,690 | 2.9% | 74.6% |

**채택 근거:** R-T-R은 PR-AUC 0.3859로 R-U-R의 절반에 불과, R-S-R은 OOM 발생 및 FF ratio 기준선 미달. TextSim/Burst/Deviation은 과도한 엣지 증가로 오히려 성능 하락.

### 3. 노드 피처 (총 3,085d)

| 그룹 | 차원 | 설명 |
|------|:----:|------|
| Gemini embedding-2 | 3,072d | 리뷰 원문 → dense vector (의미·맥락·감정 반영) |
| 메타 피처 | 6d | rating, review_length, word_count, month, dow, is_extreme_rating |
| 집계 피처 | 7d | prod_avg_rating, prod_unique_users, prod_review_count, user_review_count, rating_deviation, same_day_prod_count, suspicion_score |

집계 피처는 train mask 기준 산출 후 전체 노드에 적용 (data leakage 방지).

### 4. 최종 모델: GraphSAGE

```
hidden=128 · layers=3 · dropout=0.5
lr=0.005 · epochs=200 · D6k5 엣지 (R-U-R + PACR k≥5)
threshold=0.71 (valid Macro F1 최대화)
```

GNNExplainer를 통해 사기 확률 상위 50개 노드의 판정 근거 엣지를 추출하며, R-U-R 엣지가 사기 판정의 핵심 기여 신호로 일관되게 식별됩니다.

---

## 디렉터리 구조

```text
itda/
│
├── data/                          # 원본 및 가공 데이터 (Git 제외)
│
├── outputs/
│   └── metrics/                   # 실험별 지표 JSON (Git 포함)
│
├── notebooks/
│   ├── 00_data_pipeline.ipynb     # 공통 전처리·샘플링·split·인덱싱
│   └── experiments/               # 팀원별 개별 실험 노트북
│
├── src/
│   ├── sample_subgraph.py         # Co-review Biclique + Campaign Window 샘플링
│   ├── extract_gemini_embeddings.py  # Gemini embedding-2 추출
│   ├── train_hybrid.py            # GraphSAGE 학습 메인
│   ├── train_hybrid_rur.py        # R-U-R baseline 학습
│   ├── train_coreview.py          # Co-review 기반 학습
│   ├── evaluate_baselines.py      # PR-AUC, Macro F1 평가
│   ├── run_d_experiments.py       # D-series (엣지 ablation) 실험 runner
│   ├── run_gcn_compare.py         # GCN/RGCN 비교 실험
│   ├── run_tuning.py              # 하이퍼파라미터 탐색
│   ├── visualize_best_model.py    # t-SNE 임베딩 시각화
│   ├── llm_judge.py               # LLM 기반 리뷰 판별 (보조)
│   ├── relation_extractor.py      # Relation 후보 추출
│   ├── compute_ff_ratio.py        # FF ratio / Homophily 계산
│   └── eda_organized_fraud_viz.py # EDA 시각화
│
└── docs/
    ├── 최종 발표/                 # 최종 발표 자료 및 분석 보고서
    ├── implementation_logs/       # 실험 진행 로그 및 PR 기록
    ├── experiments_plan.md        # 실험 계획
    └── guidelines/                # 대회 가이드라인
```

---

## 환경 설정

의존성 관리는 `conda` 환경을 권장합니다 (Python 3.10 추천).

```bash
# 저장소 클론
git clone <repository-url>
cd itda

# 가상환경 생성 및 활성화
conda env create -f environment.yml
conda activate gnn_abuse_env

# 환경 변수 설정 (Gemini API 키 필요)
cp .env.example .env
# .env 파일에 GEMINI_API_KEY 입력
```

---

## 실행 흐름

### Step 1. 공통 데이터 파이프라인

```bash
jupyter notebook notebooks/00_data_pipeline.ipynb
```

- 원본 `yelpzip.csv` 로드 → Label 변환 (−1→1, 1→0) → Co-review Biclique 샘플링 → Stratified Split (64/16/20) → 집계 피처 생성

### Step 2. Gemini 임베딩 추출

```bash
python src/extract_gemini_embeddings.py
```

### Step 3. 모델 학습 (최종 설정)

```bash
python src/train_hybrid.py \
  --hidden 128 --layers 3 --dropout 0.5 \
  --lr 0.005 --epochs 200 --edge_type D6k5
```

### Step 4. 실험 재현 (엣지 ablation)

```bash
python src/run_d_experiments.py   # D-0 ~ D-6k5 전체 실험
python src/run_gcn_compare.py     # GraphSAGE / GCN / RGCN 비교
```

### Step 5. Streamlit 대시보드

**배포된 대시보드 바로 보기:** [abusing-dashboard-oursight.streamlit.app](https://abusing-dashboard-oursight.streamlit.app/)

로컬 실행:
```bash
streamlit run app.py
```

대시보드는 4개 탭으로 구성됩니다:
- **홈**: KPI 현황, 미조치 고위험 리뷰·유저 Top3, 월별 추이, 정상/사기 네트워크 병렬 비교
- **트랙 1 (리뷰 삭제)**: 임계값 슬라이더 · 판정 근거 패널(1-hop 네트워크 · GNNExplainer 기여 엣지 · 확률 게이지 · 원문)
- **트랙 2 (유저 차단)**: 사기 의심 리뷰 2건 이상 유저 목록 · 개별 판정 근거
- **식당별 점검**: 사기 패턴 유형 분류 · co-bursting 시각화

---

## 데이터 다운로드

용량 문제로 원본 데이터는 포함되지 않습니다.

1. YelpZip 데이터셋(`yelpzip.csv`)을 다운로드합니다.
2. `data/` 폴더에 위치시킵니다.
3. `notebooks/00_data_pipeline.ipynb`를 실행하면 이후 파이프라인에 필요한 파일이 자동 생성됩니다.

---

## 주요 실험 결과 요약

| 실험 | Edge 구성 | PR-AUC | Macro F1 |
|------|-----------|:------:|:--------:|
| D-0 Baseline | R-U-R only | 0.7976 | 0.8625 |
| D-6k5 | R-U-R + PACR(k≥5) | 0.8049 | 0.8575 |
| + 하이퍼파라미터 튜닝 | hidden=128, 3-layer, lr=0.005 | 0.8539 | 0.8860 |
| GCN (R-U-R + PACR) | — | 0.8135 | 0.8877 |
| RGCN (R-U-R only) | — | 0.7895 | 0.8496 |

피처 ablation: Gemini(3072d) + meta(6d) + agg(7d) = **3,085d** 조합이 전 설정 중 최고 PR-AUC (0.8539).

---

## 최종 제출물

| 파일 | 설명 |
|------|------|
| `docs/최종 발표/서강대학교_Oursight_발표.pdf` | 최종 발표 슬라이드 |
| `docs/최종 발표/서강대학교_Oursight_분석보고서.pdf` | 분석 보고서 |
| `docs/최종 발표/서강대학교_Oursight_시각화요약보고서.pdf` | GNNExplainer + 대시보드 보고서 |
