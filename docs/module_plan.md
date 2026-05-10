# 🏗️ 모듈 설계도 (Module Plan)

이 문서는 예선이 끝난 후, Jupyter Notebook에서 검증된 코드(셀)들을 `src/` 폴더 안의 어떤 파이썬 파일(`.py`)로 옮겨담을지 미리 약속해 둔 설계도입니다.

코드를 이관할 때는 반드시 아래의 매핑(Mapping) 규칙을 따라주세요.

---

## 1. 전처리 및 엣지 생성 ➡️ `src/graph_builder.py`

**[대상 노트북 셀]**
* `notebooks/00_data_pipeline.ipynb`에 있는 코드
* `pd.read_csv()`로 데이터를 불러오는 로직
* Label을 변환하고 결측치를 처리하는 로직
* Subgraph 샘플링 및 Train/Test 인덱스(Split) 생성 로직
* R-U-R, 텍스트 유사도 등 기본/Custom 엣지(Edge)를 만들어내는 함수

**[변환 목표]**
- `load_and_clean_data(filepath)`
- `build_edges(df)`
- `split_graph_data(nodes, edges)` 등

---

## 2. GNN 모델 구조 ➡️ `src/models.py`

**[대상 노트북 셀]**
* `notebooks/experiments/` 안에 있는 각 팀원들의 모델 클래스 선언부
* `torch.nn.Module`을 상속받아 `__init__`과 `forward`를 정의한 클래스 (GCN, GraphSAGE, GAT 등)

**[변환 목표]**
- `class GCNAbuseDetector(nn.Module): ...`
- `class SAGEAbuseDetector(nn.Module): ...`

---

## 3. 학습 루프 (Training Loop) ➡️ `src/train.py`

**[대상 노트북 셀]**
* `for epoch in range(num_epochs):` 로 시작하는 학습 루프 셀
* Optimizer(`Adam`) 선언 및 Loss(`BCEWithLogitsLoss`) 계산 로직
* 모델 가중치(Checkpoint)를 `outputs/` 폴더에 `.pt` 파일로 저장하는 로직

**[변환 목표]**
- `def train_model(model, data, optimizer, criterion, epochs=100): ...`

---

## 4. 모델 평가 및 성능 측정 ➡️ `src/evaluate.py`

**[대상 노트북 셀]**
* 학습이 끝난 모델을 `eval()` 모드로 바꾸고 Test 데이터에 대한 예측 확률을 뽑는 셀
* `scikit-learn`을 이용해 **PR-AUC**와 **Macro F1** 점수를 계산하는 로직
* 최적의 Threshold를 찾는 로직

**[변환 목표]**
- `def calculate_metrics(y_true, y_pred_prob): ...`
- `def evaluate_model(model, test_data): ...`
