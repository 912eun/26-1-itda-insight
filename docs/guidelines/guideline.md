# Antigravity Gemini용 레포 구조 설계 문서

## 1. 문서 목적

이 문서는 새로 만들 GNN 프로젝트 레포의 디렉터리 구조와 작업 분리를 정의하기 위한 참조 문서다. 목표는 다음 세 가지다.

1. 대회 가이드라인을 구조적으로 만족하는 코드베이스를 만든다.
2. 현재까지 진행한 데이터 샘플링, 전처리, relation 설계, 모델링 실험을 체계적으로 분리한다.
3. Antigravity의 Gemini 모델이 레포를 자동 생성하거나 재구성할 때 일관된 기준으로 파일을 배치할 수 있게 한다.

---

## 2. 프로젝트 한 줄 정의

**YelpZip 리뷰 그래프에서 조직적 어뷰징 네트워크를 탐지하는 GNN 프로젝트**

핵심 제약은 다음과 같다.

* 노드는 **리뷰 단위로 고정**한다.
* 엣지는 **기본 Relation 1개 + Custom Relation 1개 이상**을 포함해야 한다.
* 먼저 **샘플링 후 분할**해야 한다.
* 원본 label은 **사기 = 1,*정상 = 0**으로 변환해야 한다.
* 평가 지표는 **PR-AUC**와 **Macro F1**이다.
* 최종 제출물에는 **예선 보고서, 코드, 본선 시각화/대시보드, 최종 코드**가 포함되어야 한다.

---

## 3. 레포 설계 원칙

### 3.1 기능별 분리

코드는 아래 축으로 분리한다.

* **data/**: 원본 및 가공 데이터, split 결과, 인덱싱 결과
* **src/**: 재사용 가능한 파이프라인 코드
* **models/**: GNN 모델 정의 및 학습 체크포인트
* **scripts/**: 실행용 스크립트와 실험 런처
* **docs/**: 가이드라인 정리, 실험 기록, 보고서 초안, 설계 메모
* **app/**: 대시보드 또는 시각화 UI
* **test/**: 데이터 검증, relation 검증, 모델 sanity check

### 3.2 재현성 우선

* 모든 split과 샘플링은 `random_state`를 고정한다.
* 데이터 전처리, relation 생성, 학습, 평가를 각각 독립 실행 가능하게 만든다.
* 중간 산출물은 파일로 저장한다.
* 최종 보고서에 실험 조건과 분할 기준을 그대로 옮길 수 있어야 한다.

### 3.3 해석 가능성 우선

이 프로젝트는 단순 성능 경쟁보다 **왜 이 edge를 썼는가**가 중요하다.
따라서 relation 생성 로직, 통계 검증 결과, 그래프 특성 요약을 별도 문서화한다.

---

## 4. 추천 레포 구조

```text
repo-root/
├── README.md
├── pyproject.toml
├── poetry.lock
├── .gitignore
├── .env.example
├── configs/
│   ├── data.yaml
│   ├── model.yaml
│   ├── train.yaml
│   └── paths.yaml
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   ├── splits/
│   └── mappings/
├── docs/
│   ├── guidelines/
│   ├── experiment_notes/
│   ├── relation_design/
│   ├── feature_validation/
│   └── report_draft/
├── src/
│   └── gnn_abuse/
│       ├── __init__.py
│       ├── data/
│       │   ├── load_raw.py
│       │   ├── preprocess.py
│       │   ├── sample_subgraph.py
│       │   ├── split_data.py
│       │   └── index_nodes.py
│       ├── features/
│       │   ├── text_features.py
│       │   ├── temporal_features.py
│       │   └── validation.py
│       ├── relations/
│       │   ├── base_relations.py
│       │   ├── custom_relations.py
│       │   ├── graph_builder.py
│       │   └── relation_stats.py
│       ├── models/
│       │   ├── gcn.py
│       │   ├── gat.py
│       │   ├── graphsage.py
│       │   └── trainers.py
│       ├── evaluation/
│       │   ├── metrics.py
│       │   └── thresholding.py
│       ├── visualization/
│       │   ├── graph_viz.py
│       │   └── dashboard_assets.py
│       └── utils/
│           ├── io.py
│           ├── seed.py
│           └── logging.py
├── scripts/
│   ├── run_preprocess.py
│   ├── run_relation_build.py
│   ├── run_train.py
│   ├── run_eval.py
│   └── run_dashboard.py
├── app/
│   ├── streamlit_app.py
│   ├── pages/
│   └── assets/
├── models/
│   ├── checkpoints/
│   └── exported/
├── test/
│   ├── test_data_validation.py
│   ├── test_relation_rules.py
│   └── test_train_sanity.py
└── outputs/
    ├── figures/
    ├── tables/
    └── reports/
```

---

## 5. 각 폴더의 역할

### `data/`

원본 데이터와 중간 산출물을 모두 둔다.

* `raw/`: Kaggle 원본 또는 최초 수집본
* `interim/`: 샘플링 전후 중간 파일
* `processed/`: label 변환, feature 추가 후 정제본
* `splits/`: train/valid/test mask, split csv
* `mappings/`: `user_id`, `prod_id`, `review_id` 정수 인덱스 매핑

### `docs/`

대회용 문서와 설계 메모를 분리한다.

* `guidelines/`: 대회 규정 요약
* `experiment_notes/`: 시도한 모델/특징/엣지 조합 기록
* `relation_design/`: 기본 relation, custom relation, 선택 근거
* `feature_validation/`: 통계 검증 결과
* `report_draft/`: 보고서 초안과 최종본

### `src/gnn_abuse/data/`

데이터 파이프라인.

* 원본 로딩
* label 변환
* 서브그래프 샘플링
* train/valid/test 분할
* 노드 인덱싱

### `src/gnn_abuse/features/`

노드 feature 생성과 검증.

* 텍스트 임베딩
* 시간 파생변수
* rating 기반 feature
* 유의미하지 않은 feature 제거 기록

### `src/gnn_abuse/relations/`

이 프로젝트의 핵심.

* 기본 relation 구현
* custom relation 구현
* edge statistics
* homophily 점검
* edge 수 점검

### `src/gnn_abuse/models/`

GNN 모델 정의와 학습 루프.

* GCN, GAT, GraphSAGE
* multi-relation 입력 대응
* ablation 대비용 공통 trainer

### `src/gnn_abuse/evaluation/`

* PR-AUC
* Macro F1
* threshold sweep
* validation/test 분리 평가

### `app/`

본선용 시각화와 대시보드.

* 리뷰 네트워크 탐색
* 의심 리뷰 근거 확인
* 노드별 텍스트/메타데이터 표시
* edge relation별 설명

### `test/`

핵심 규정 위반을 막기 위한 자동검증.

* label 변환이 올바른가
* 샘플링 후 분할이 먼저 수행되었는가
* relation 생성이 규정에 맞는가
* test leakage가 없는가

---

## 6. 대회 진행 흐름을 레포 구조에 매핑

### Stage 1: 데이터 준비

* 원본 로드
* label 변환
* 샘플링
* split
* 인덱싱
* feature 생성

### Stage 2: relation 설계

* 기본 relation 1개 선택
* custom relation 후보 생성
* edge 수 / homophily / label purity 비교
* 최종 relation 확정

### Stage 3: 모델링

* GCN / GAT / GraphSAGE 비교
* validation으로 하이퍼파라미터 튜닝
* test set은 최종 1회 평가

### Stage 4: 해석 및 시각화

* 의심 네트워크 시각화
* 근거 텍스트 표시
* 대시보드/발표 자료 작성

---

## 7. 현재 진행 상황을 반영한 설계 메모

현재까지 정리된 방향은 다음과 같다.

* 원본 YelpZip은 약 60만 개 리뷰이며, label은 사기 -1 / 정상 1이므로 대회 규정에 맞춰 사기 1 / 정상 0으로 바꿔야 한다.
* 샘플링은 랜덤 추출이 아니라 밀도 중심의 서브그래프 샘플링이어야 한다.
* 분할은 샘플링 이후에 수행해야 한다.
* 기본 relation 후보는 R-U-R, R-T-R, R-S-R이며, 최소 1개를 반드시 포함해야 한다.
* custom relation은 텍스트 유사도, user burst, 평균 평점 편차 같은 축으로 확장하는 것이 적절하다.
* 예선 제출물에는 분석 보고서와 코드가 필요하고, 본선에서는 대시보드와 발표 자료가 필요하다.

---

## 8. Antigravity Gemini에게 줄 실제 생성 지시문

아래 지시를 기준으로 레포를 생성하거나 리팩터링한다.

**지시문:**

1. 위 디렉터리 구조를 기준으로 파일을 생성한다.
2. 데이터 처리, relation 생성, 모델 학습, 평가, 시각화가 서로 느슨하게 결합되도록 만든다.
3. 샘플링 → 전처리 → 분할 → 인덱싱 → relation 생성 → 학습 → 평가 순서를 코드와 파일명으로 드러낸다.
4. `docs/`에 대회 규정 요약, relation 설계 근거, feature 검증 결과를 저장한다.
5. `test/`에 규정 위반을 잡는 검증 코드를 넣는다.
6. `app/`에는 본선용 대시보드 진입점을 둔다.
7. `README.md`에는 프로젝트 목적, 구조, 실행 순서, 산출물을 적는다.
8. 모든 핵심 실험 파라미터는 `configs/`로 빼서 재현 가능하게 만든다.

---

## 9. README에 들어갈 요약 문장

**YelpZip GNN 프로젝트는 리뷰 단위 그래프에서 조직적 어뷰징을 탐지하기 위해, 대회 가이드라인에 맞춘 서브그래프 샘플링, label 변환, relation 설계, GNN 학습, 설명가능한 시각화를 하나의 파이프라인으로 묶은 레포다.**

---

## 10. 우선순위

1. `data/`와 `src/gnn_abuse/data/`부터 만든다.
2. relation 설계와 검증 코드를 먼저 안정화한다.
3. 모델은 단순한 기준선부터 넣는다.
4. 마지막에 대시보드와 발표용 시각화를 붙인다.

---

## 11. 권장 파일명 규칙

* 데이터 산출물: `subgraph_clean.csv`, `subgraph_split.csv`, `subgraph_indexed.csv`
* 매핑 파일: `id_mappings.pkl`
* 마스크 파일: `masks.npz`
* relation 통계: `relation_stats.json`
* 검증 리포트: `feature_validation_report.md`
* 모델 체크포인트: `best_model.pt`
* 최종 보고서: `final_report.pdf`

---

## 12. 최종 목표

이 레포는 단순한 코드 저장소가 아니라, **대회 규정, 데이터 처리, 그래프 설계, 모델링, 시각화, 보고서 작성이 서로 연결된 실행 가능한 연구 레포**여야 한다.
