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

본 프로젝트는 재현성과 기능별 모듈화를 최우선으로 설계되었습니다. 상세한 폴더 관리 방법은 [`docs/directory_guide.md`](docs/directory_guide.md)를 참고하세요.

```text
repo-root/
├── app/               # 본선용 대시보드 (Streamlit)
├── configs/           # 데이터, 모델, 학습 파라미터(YAML)
├── data/              # 데이터셋 및 전처리/매핑 결과 (Git 제외)
├── docs/              # 산출물, 기획 문서, 회의록 및 가이드라인
├── models/            # 학습된 모델 체크포인트 (Git 제외)
├── outputs/           # 시각화 이미지, 테이블, 결과 리포트
├── scripts/           # 실행 스크립트 (전처리, 학습, 평가)
├── src/gnn_abuse/     # 파이프라인 핵심 모듈 (데이터, 엣지, 모델 로직) [안에 있는 게 똑같은데 뭐가 다르냐? src에는 진짜 최소 기능 코드만 넣음, 밖의 폴더(script, model)에서는 src 안의 코드를 불러와서 쓴다]
└── test/              # Data Leakage 방지 및 무결성 테스트 코드
```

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

프로젝트는 크게 4개의 스테이지로 진행됩니다.

### Stage 1: 데이터 준비 (`scripts/run_preprocess.py`)
- 원본 YelpZip 데이터 로드 및 Label 변환
- 서브그래프 샘플링 및 Train/Valid/Test 분할
- 노드 Feature 생성 및 인덱싱

### Stage 2: Relation 설계 (`scripts/run_relation_build.py`)
- 기본 Relation 구축 (R-U-R, R-T-R, R-S-R)
- **Custom Relation** 생성 (텍스트 유사도, User Burst, 평점 편차 등)
- 엣지 통계(Homophily 등) 점검 및 최종 확정

### Stage 3: 모델링 및 평가 (`scripts/run_train.py` & `run_eval.py`)
- PyTorch Geometric 기반의 GNN 모델(GCN, GAT, GraphSAGE) 학습
- Validation Set을 이용한 하이퍼파라미터 튜닝
- Test Set으로 최종 1회 평가 (PR-AUC, Macro F1)

### Stage 4: 해석 및 시각화 (`app/`)
- 발견된 의심 네트워크 시각화
- 근거 텍스트 및 특징 정보 표시
- Streamlit 기반의 인터랙티브 대시보드 구동

---

## 📝 진행 상황 및 이슈 트래킹

팀 내 회의록, Custom Relation 설계 아이디어 및 구체적인 To-Do 리스트는 `docs/progress_and_todo.md`에서 지속적으로 업데이트 및 관리합니다.
