# YelpZip GNN 프로젝트 진행 상황 및 To-Do

이 문서는 현재까지의 프로젝트 진행 상황을 요약하고, 앞으로 진행해야 할 주요 과제들을 정리한 문서입니다.

## 1. 현재까지의 진행 사항 (Progress)

### 1.1 레포지토리 구조 및 환경 설정
* `guideline.md`를 바탕으로 대회 규정을 만족하는 구조적이고 모듈화된 디렉터리 구성 완료 (`data`, `src`, `models`, `docs`, `scripts`, `test`, `app` 등).
* `.gitignore` 설정을 통해 원본/가공 데이터, 모델 체크포인트, `.env` 파일 등 불필요하거나 민감한 파일이 Git에 업로드되지 않도록 제한.
* `environment.yml` 파일을 작성하여 팀원 간 파이썬 버전(`Python 3.10`)을 통일하고, GNN 분석에 필요한 주요 라이브러리(`PyTorch`, `PyTorch Geometric`, `NetworkX`)와 현재까지 `work.ipynb`에서 사용한 데이터 분석 라이브러리(`pandas`, `numpy`, `matplotlib`, `scikit-learn` 등)를 명시함.

### 1.2 데이터 탐색(EDA) 및 전처리 (`work.ipynb`)
* **원본 데이터 로드 및 확인:** YelpZip 데이터(약 60만 개의 리뷰)를 성공적으로 로드하여 결측치 및 중복 여부 점검 완료.
* **Label 변환:** 대회 규정에 따라 사기 리뷰(-1)를 1로, 정상 리뷰(1)를 0으로 변환 완료 (비율: 정상 86.78%, 사기 13.22%).
* **기본 시각화 및 분포 확인:** 전체 label 분포 및 정상/사기 리뷰 간의 rating 분포 차이를 시각화하여 저장 완료.

---

## 2. 향후 진행해야 할 사항 (To-Do List)

### 2.1 Custom Relation 기획 및 확정 (현재 논의 중)
* **Status:** 팀원 간 아이디어 회의 진행 중.
* **To-Do:** 단순한 R-U-R, R-T-R, R-S-R 외에, 어뷰징 네트워크의 특징을 잘 잡아낼 수 있는 독창적인 **Custom Relation** 1개 이상을 결정해야 함.
* **후보군:**
  * **텍스트 유사도 (Text Similarity):** 리뷰 내용 간 코사인 유사도를 기반으로 한 연결.
  * **사용자 패턴 (User Burst):** 짧은 시간 내에 다수의 리뷰를 작성하는 이상 행동 연결.
  * **평점 편차 (Rating Deviation):** 평균 평점과 크게 벗어난 리뷰어 간의 관계 형성.
* **Action:** 통계적 유의성(homophily 점검 등)을 확인하여 가장 적합한 Custom Relation을 확정할 것.

### 2.2 서브그래프 샘플링 및 데이터 분할
* 대회 규정에 맞추어 **무작위 샘플링이 아닌 밀도 중심의 서브그래프 샘플링** 진행.
* 데이터 누수(Data Leakage)를 방지하기 위해 반드시 **샘플링 이후에 Train / Valid / Test 셋으로 분할** 수행.
* 모델링에 사용할 최종 매핑 파일(Mapping ID) 및 인덱싱 결과 저장.

### 2.3 Feature 생성 및 기본 Relation 구현
* 노드(리뷰)에 들어갈 Feature 생성 (텍스트 임베딩, 시간 파생변수, 메타데이터 등).
* 기본 Relation (R-U-R 등) 엣지 파이프라인 구축 및 통계치 검증 (`src/gnn_abuse/relations/` 구현).

### 2.4 GNN 모델 설계 및 실험
* `PyTorch Geometric` 기반의 모델 뼈대 구축 (GCN, GAT, GraphSAGE).
* Multi-relation 입력을 처리할 수 있는 구조(Heterogeneous Graph) 적용.
* 모델 검증 메트릭 도입: **PR-AUC, Macro F1**.
* 최적의 임계값(Threshold)을 찾기 위한 실험 코드 작성 (`src/gnn_abuse/evaluation/`).

### 2.5 대시보드 및 결과 시각화 준비
* 예선 제출용 코드 정리 및 문서화 (`docs/report_draft/`).
* 본선을 대비하여 Streamlit(`app/`)을 활용해 어뷰징 네트워크를 탐색하고 결과를 해석할 수 있는 대시보드 초안 작성.
