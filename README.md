# GRAPE · 조직적 리뷰 조작 탐지

[![Python 3.9 | 3.10 | 3.11](https://img.shields.io/badge/Python-3.9%20%7C%203.10%20%7C%203.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-3C2179?style=flat&logo=pyg&logoColor=white)](https://pyg.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)

Graph-based Review Abusing Pattern Extractor

리뷰의 문장뿐 아니라 누가, 어떤 상품에, 언제 함께 리뷰를 남겼는지를 분석하는 그래프 신경망 프로젝트입니다. 의심 리뷰를 찾는 모델에서 나아가, 연결 관계와 판정 근거를 운영자가 확인할 수 있는 대시보드까지 구성했습니다.

안가은 · 김지윤 · 손영현 · 신영은  

[대시보드](https://abusing-dashboard-oursight.streamlit.app/) · [분석·발표 자료](docs/최종%20발표/) · [실험 기록](docs/implementation_logs/)

## 01. 문제

조작 리뷰는 자연스러운 문장으로 작성될 수 있습니다. 반면 여러 계정이 같은 상품 묶음에 짧은 기간 동안 리뷰를 남기는 행동은 관계망에 흔적을 남깁니다. 이 프로젝트는 개별 문장 분류에 공동 리뷰 관계와 시간 패턴을 결합합니다.

데이터는 YelpZip의 리뷰 608,458건, 사용자 260,239명, 상품 5,044개입니다. 데이터의 라벨은 Yelp 추천 여부에 기반한 대리 지표이며, 실제 부정행위를 확정한 법적·수동 판정과는 다릅니다.

## 02. 탐지 흐름

![GRAPE의 후보 추출·그래프 모델·설명과 검토 흐름](docs/images/grape-architecture.svg)

### 후보 추출과 관계 설계

사용자–상품 이분 그래프에서 공통 리뷰어가 있는 상품군을 찾고, 30일 이내 여러 상품에 리뷰를 남긴 패턴을 모았습니다. 라벨로 캠페인 후보를 고르지 않도록 구성하고, 구분하기 어려운 정상 리뷰도 포함했습니다.

| 관계 | 연결 방식 | 선택 |
|---|---|---|
| R-U-R | 같은 사용자가 작성한 리뷰끼리 연결 | 기본 관계 · 50,602개 엣지 |
| PACR | 5개 이상 상품을 함께 리뷰한 서로 다른 사용자의 리뷰 연결 | 조직적 행동을 보완 · 2,580개 엣지 |
| 상품·시기·별점 관계 | 같은 상품, 같은 달 또는 별점으로 연결 | 성능·메모리 비용을 비교한 뒤 제외 |
| TextSim·Burst·Deviation | 문장 유사도, 집중 작성, 별점 편차 연결 | 엣지가 늘어도 성능이 좋아지지 않아 최종 구성에서 제외 |

### 모델과 설명

![GRAPE의 특징·관계 입력, GraphSAGE 계층과 설명 모듈](docs/images/grape-model.svg)

리뷰별 입력은 텍스트 임베딩 3,072차원, 메타 정보 6차원, 집계 정보 7차원입니다. 집계 통계는 학습 집합을 기준으로 계산하고, 사용자·상품 ID 자체를 암기하는 입력은 제외했습니다.

최종 모델은 3층 GraphSAGE, 은닉 차원 128, dropout 0.5입니다. 학습률 0.005로 200 epoch 학습하며, 분류 임계값 0.71은 검증 집합의 Macro F1을 기준으로 선택했습니다.

GNNExplainer는 의심 확률 상위 50개 리뷰의 기여 엣지를 추출합니다. 대시보드는 이를 원문·주변 네트워크와 함께 보여주어 검토를 돕습니다. 모델의 출력은 자동 삭제·차단의 확정 판정이 아닙니다.

## 03. 실험 결과

![관계 추가와 하이퍼파라미터 조정에 따른 PR-AUC 비교](docs/images/grape-results.svg)

*동일 프로젝트 내 실험 비교입니다. 마지막 단계는 관계 구성뿐 아니라 하이퍼파라미터도 조정했으므로, 향상분 전체를 PACR의 효과로 해석하지 않습니다.*

| 시험 집합 지표 | 결과 |
|---|---:|
| PR-AUC | 0.8539 |
| Macro F1 | 0.8860 |
| ROC-AUC | 0.9393 |
| Precision / Recall | 0.8281 / 0.7935 |

시험 집합 5,582건의 판정 분포는 다음과 같습니다.

| 실제 라벨 \ 예측 | 정상 | 의심 |
|---|---:|---:|
| 정상 | 4,465 | 158 |
| 의심 | 198 | 761 |

핵심은 관계를 많이 추가하는 것보다 행동 가설에 맞는 연결을 선택하는 것이었습니다. 단순 텍스트 유사도나 밀집 연결은 오히려 잡음을 늘렸습니다.

## 04. 운영 화면과 한계

대시보드는 전체 현황, 리뷰 검토, 사용자 검토, 식당별 점검으로 구성됩니다. 의심 확률과 함께 기여 관계·원문·집중 작성 시점을 확인할 수 있습니다.

- 현재 결과는 Yelp 음식점 리뷰의 표본 그래프에 대한 실험입니다. 다른 플랫폼이나 처음 보는 사용자에 대한 일반화는 별도 검증이 필요합니다.
- 설명은 상위 후보를 대상으로 미리 계산합니다. 모든 리뷰의 실시간 설명 서비스를 구현한 범위는 아닙니다.
- 추천 여부를 대리 라벨로 사용하므로, 운영 조치에는 사람의 확인이 필요합니다.

## 05. 실행

```bash
git clone --branch main https://github.com/912eun/26-1-itda-insight.git
cd 26-1-itda-insight
conda env create -f environment.yml
conda activate gnn_abuse_env
jupyter notebook notebooks/00_data_pipeline.ipynb
```

원본 데이터와 임베딩 등 대용량 산출물은 별도로 준비해야 합니다. 공통 노트북에서 데이터 경로와 전처리 결과를 확인한 뒤, 임베딩 추출과 관계 비교 실험을 실행합니다.

```bash
# Gemini 인증 정보를 로컬 환경에 설정한 뒤 실행
python src/extract_gemini_embeddings.py

# data/subgraph_coreview.csv, data/gemini_emb_coreview.npy 필요
python src/run_d_experiments.py
python src/run_tuning.py
```

실험별 입력·출력은 [실험 계획](docs/experiments_plan.md)과 [설명·시각화 작업 흐름](gnn_explain/track_B_workflow_v2.md)을 따릅니다. 대시보드는 [배포 페이지](https://abusing-dashboard-oursight.streamlit.app/)에서 확인할 수 있습니다.

## 06. 코드와 자료

| 경로 | 내용 |
|---|---|
| `notebooks/00_data_pipeline.ipynb` | 공통 전처리·표본 추출·분할 |
| `src/sample_subgraph.py` | 공동 리뷰 패턴 추출 |
| `src/extract_gemini_embeddings.py` | 리뷰 임베딩 생성 |
| `src/run_d_experiments.py`, `src/run_tuning.py` | 관계 비교·모델 조정 |
| `notebooks/experiments/` | GAT·RGCN·GraphSAGE 및 특징 비교 |
| `gnn_explain/` | 추론 결과·설명 엣지·네트워크·운영 검토 자료 생성 |
| `docs/` | 설계, 실험 기록, 최종 발표·분석 자료 |
