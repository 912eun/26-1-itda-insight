# 🔄 Workflow: Jupyter Notebook ➡️ Python (.py) 변환 가이드

예선 단계에서는 빠른 실험을 위해 주피터 노트북(`notebooks/`)을 주로 사용하지만, 본선용 제출 및 안정적인 재현을 위해서는 최종적으로 노트북의 코드를 `.py` 파일(`src/`)로 옮기는 **모듈화 과정**이 필수적입니다.

이 문서는 노트북 셀을 파이썬 모듈로 안전하게 이관(Refactoring)하는 절차를 안내합니다.

---

## 1. 변환 시기
* **예선 진행 중:** 무조건 `notebooks/` 안에서 실험! 파이썬 모듈화에 시간을 뺏기지 마세요.
* **예선 통과 후 (본선 준비):** 성능이 가장 잘 나온 베스트 모델과 전처리 로직이 확정되었을 때 변환을 시작합니다.

## 2. 변환 원칙 (3-Steps)

### Step 1: 노트북 코드 정리 (Cleanup)
- 중간에 출력을 확인하기 위해 임시로 찍어본 `print()`, `df.head()` 등의 셀은 과감히 지웁니다.
- 하드코딩된 경로(예: `df = pd.read_csv('/Users/sye/...')`)를 상대 경로(`../data/...`)로 수정합니다.

### Step 2: 함수/클래스로 묶기 (Wrapping)
- 절차지향적으로 나열된 코드를 논리적인 단위의 함수(`def`)나 클래스(`class`)로 감쌉니다.
- **나쁜 예:**
  ```python
  # 셀에 그냥 작성된 코드
  df['text_len'] = df['text'].apply(len)
  edges = build_rur_edges(df)
  ```
- **좋은 예:**
  ```python
  def create_features(df: pd.DataFrame) -> pd.DataFrame:
      df['text_len'] = df['text'].apply(len)
      return df
  ```

### Step 3: `src/` 폴더로 이동 (Migration)
- 함수화된 코드를 복사하여 `docs/module_plan.md`에 정의된 설계도에 따라 `src/` 내부의 알맞은 파일(예: `graph_builder.py`, `models.py`)에 붙여넣습니다.
- 노트북의 상단에 있던 `import pandas as pd`, `import torch` 등의 패키지 임포트 구문도 `.py` 파일의 최상단에 빼먹지 않고 적어줍니다.

---

## 3. 변환 확인 (Sanity Check)
모듈화가 끝났다면, 파이썬 터미널에서 스크립트를 실행했을 때 노트북에서 실행했던 것과 **정확히 동일한 결과(동일한 PR-AUC 점수 등)**가 나오는지 확인해야 합니다.
이 과정에서 에러가 없다면, 성공적으로 워크플로우가 이관된 것입니다!
