# 🕵️ YelpZip GNN: 조직적 어뷰징 리뷰 탐지 프로젝트

[![Python Version](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)

**YelpZip GNN 프로젝트는 리뷰 단위 그래프에서 조직적 어뷰징을 탐지하기 위해, 대회 가이드라인에 맞춘 서브그래프 샘플링, Label 변환, Relation 설계, GNN 학습, 설명가능한 시각화를 하나의 파이프라인으로 묶은 종합 연구 레포지토리입니다.**

---

## 🎯 핵심 과제 및 제약 사항

이 프로젝트는 대회 가이드라인을 엄격히 준수하여 설계되었습니다.

- **노드 (Node):** 리뷰 단위로 고정
- **엣지 (Edge):** 기본 Relation 1개 이상 + **Custom Relation 1개 이상** 반드시 포함
- **파이프라인 순서:** 밀도 중심의 **샘플링을 진행한 후 분할(Split)** 수행
- **Label 변환:** 사기(Fake) = `1`, 정상(Real) = `0`
- **평가 지표:** `PR-AUC`, `Macro F1`
- **최종 산출물:** 분석 보고서, 학습 코드, 시각화 대시보드(Streamlit), 발표 자료

---

## 📂 디렉터리 구조 (Directory Structure)

본 프로젝트는 재현성과 팀 협업(Git 충돌 방지)을 최우선으로 설계되었습니다.

```text
26-1-itda-insight/
│
├── data/                        # 원본 및 가공 데이터 (Git 제외: 용량 제한)
│                                # ※ README 아래의 데이터 다운로드 방법 참고
├── outputs/                     # 모델 가중치, 지표, 시각화 그림 (Git 제외)
│
├── notebooks/
│   ├── 00_data_pipeline.ipynb   # 공통 파이프라인 (전처리/샘플링/split/인덱싱)
│   │
│   └── experiments/             # 팀원별 개별 실험용 노트북 (충돌 방지)
│       
├── src/                         # 공통 파이썬 모듈 (노트북에서 import하여 사용)
│   ├── graph_builder.py         # edge 생성 함수들
│   ├── models.py                # GCN, GraphSAGE, GAT 클래스 정의
│   ├── train.py                 # 학습 루프 로직
│   └── evaluate.py              # PR-AUC, Macro F1 계산 함수
│
└── docs/                        # 프로젝트 관련 문서 모음
    ├── workflow.md              # 노트북(ipynb) 셀 → 파이썬 모듈(.py) 변환 가이드
    ├── module_plan.md           # 코드 모듈화 설계도 및 매핑 규칙
    ├── implementation_logs/     # 진행 상황 및 PR 로그 기록
    └── guidelines/              # 원본 대회 가이드라인 및 참고 문서
```

---

## 💾 데이터 다운로드 및 준비

본 레포지토리는 용량 문제로 원본 데이터를 포함하고 있지 않습니다. 아래 방법에 따라 데이터를 준비해 주세요.

1. 대회 또는 Kaggle에서 제공하는 `yelpzip.csv` 원본 파일을 다운로드합니다.
2. 프로젝트 루트의 `data/` 폴더 안에 다운로드한 파일을 위치시킵니다.
3. `notebooks/00_data_pipeline.ipynb`를 실행하면 자동으로 `data/` 폴더 내에 전처리 및 분할된 데이터가 생성됩니다.

---

## 🛠 환경 설정 및 설치 (Installation)

의존성 패키지와 파이썬 버전 관리를 위해 `conda` 환경 사용을 권장합니다. 
지원되는 파이썬 버전은 **3.9 ~ 3.11** (추천: 3.10) 입니다.

1. **저장소 클론**
   ```bash
   git clone <repository-url>
   cd itda
   ```

2. **Conda 가상환경 생성 및 활성화**
   ```bash
   conda env create -f environment.yml
   conda activate gnn_abuse_env
   ```

3. **환경 변수 설정**
   `.env.example` 파일을 복사하여 `.env`를 생성하고 필요한 키를 입력합니다.
   ```bash
   cp .env.example .env
   ```

---

## 🚀 파이프라인 실행 흐름 (Workflow)

본 프로젝트는 예선 통과를 위한 **빠른 실험(Agile) 워크플로우**를 따릅니다.
노트북에서 코드를 `.py`로 이관하는 상세 과정은 [`docs/workflow.md`](docs/workflow.md)를 참고하세요.

### Stage 1: 공통 데이터 파이프라인 구축 (`notebooks/00_data_pipeline.ipynb`)
- 원본 데이터 로드, 결측치 처리, Label 변환
- 밀도 중심 서브그래프 샘플링 및 Train/Test 분할
- 파이프라인 실행 완료 시 `data/` 폴더에 최종 산출물 고정 (이후 변경 금지)

### Stage 2: 개별 모델링 실험 (`notebooks/experiments/`)
- 팀원별로 할당된 각자의 노트북 안에서 자유롭게 실험 진행
- `src/graph_builder.py`에 공통 엣지 생성 로직을 추가하며 실험
- GCN, GraphSAGE, GAT 등 다양한 구조와 파라미터 튜닝 시도

### Stage 3: 코드 모듈화 및 본선 준비 (`src/` 이관)
- 실험을 통해 검증된 최고 성능의 로직들을 `src/` 폴더 안의 파이썬 파일들(`models.py`, `train.py`, `evaluate.py` 등)로 정리
- `docs/module_plan.md`의 설계도에 맞춰 코드를 옮기고 재사용성 확보

---

## 📝 진행 상황 및 이슈 트래킹

프로젝트 전반의 초기 세팅 및 데이터 탐색 기록은 `docs/implementation_logs/PR_01_initial_setup_and_eda.md`에서 확인하실 수 있습니다.
