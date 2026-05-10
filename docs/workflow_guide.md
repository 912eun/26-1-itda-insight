# 팀 워크플로우 가이드: Jupyter에서 Python 스크립트로

본 프로젝트는 효율적인 실험과 안정적인 모델 학습을 위해 **Jupyter Notebook과 Python 스크립트(`.py`)를 혼합한 하이브리드 워크플로우**를 권장합니다.

이 문서는 팀원들이 코드를 작성하고 레포지토리에 반영하는 표준 절차를 안내합니다.

---

## 🚀 3단계 핵심 워크플로우

### Step 1: 아이디어 스케치 및 탐색 (Jupyter Notebook)
새로운 피처(Feature)를 만들거나, Custom Relation 아이디어를 테스트할 때는 즉각적인 피드백과 시각화가 가능한 주피터 노트북을 활용합니다.

- **위치:** `work.ipynb` 또는 개인별 테스트용 노트북 생성 (단, 테스트용 노트북은 가급적 `.gitignore`에 추가하거나 커밋하지 않는 것을 권장)
- **작업 내용:**
  1. 데이터를 메모리에 로드하고 분포를 시각화합니다.
  2. 생각한 로직(예: 텍스트 코사인 유사도 계산)을 셀 단위로 작성해 봅니다.
  3. 로직이 정상적으로 동작하고 의미 있는 결과가 나오는지 검증합니다.

### Step 2: 코드 모듈화 및 이사 (Python `.py` 변환)
노트북에서 검증된 로직은 일회성 코드로 남겨두지 않고, 재사용 가능한 **함수(Function)**나 **클래스(Class)** 형태로 다듬어 `src/` 폴더로 옮깁니다.

- **위치:** `src/gnn_abuse/` 하위의 적절한 폴더
- **작업 예시:**
  - 노트북에서 작성한 텍스트 유사도 계산 코드를 `def calculate_text_similarity(df): ...` 형태로 감쌉니다.
  - 이 함수를 `src/gnn_abuse/relations/custom_relations.py` 파일 안에 복사해 넣습니다.
- **체크리스트:**
  - 하드코딩된 변수(경로, 특정 숫자 등)가 없는지 확인합니다.
  - 누구나 호출해서 쓸 수 있도록 `return` 값이 명확한지 확인합니다.

### Step 3: 스크립트를 통한 전체 파이프라인 자동화 실행
부품(`src/`)이 완성되었다면, 이제 전체 과정을 연결하는 스크립트(`scripts/`)에서 해당 함수를 불러와 터미널에서 한 번에 실행시킵니다.

- **위치:** `scripts/` 하위 파일들
- **작업 예시:**
  `scripts/run_relation_build.py` 파일 내에서 방금 만든 함수를 불러옵니다.
  ```python
  # 모듈 불러오기
  from src.gnn_abuse.relations.custom_relations import calculate_text_similarity

  if __name__ == "__main__":
      # 데이터 로드
      df = load_data()
      
      # Step 2에서 만든 함수 실행
      similarity_edges = calculate_text_similarity(df)
      
      # 결과 저장
      save_edges(similarity_edges)
  ```
- **실행:**
  터미널(CLI)에서 아래 명령어로 스크립트를 구동합니다.
  ```bash
  python scripts/run_relation_build.py
  ```

---

## 📌 요약 및 주의사항

* **Jupyter Notebook은 '스케치북'입니다.** 코드를 짜고 부수는 것은 자유롭지만, 최종 산출물을 노트북 통째로 남겨두지 마세요.
* **`src/`는 '레고 블록 창고'입니다.** 언제든 가져다 쓸 수 있도록 함수 단위로 예쁘게 포장해서 넣어주세요.
* **`scripts/`는 '조립 설명서'입니다.** 터미널 명령어 한 줄로 전처리부터 학습까지 자동으로 돌아가게 만드는 것이 최종 목표입니다.
