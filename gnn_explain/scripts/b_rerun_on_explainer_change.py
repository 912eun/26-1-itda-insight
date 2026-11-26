"""
사용법: python scripts/b_rerun_on_explainer_change.py
GNNExplainer 결과가 바뀌었을 때 EXPLAINER_DEPENDENT 태스크를 순서대로 재실행.
"""

import subprocess, sys

EXPLAINER_DEPENDENT_TASKS = [
    "src/b_task3_cytoscape_builder.py",   # importance → elements
    "src/b_task4d_viz_edge_contrib.py",   # importance → bar chart
    "src/b_task5_campaign_clusters.py",   # importance → 클러스터 위험도
    "src/b_task8_action_queue.py",        # 클러스터 위험도 → 큐 순서
]

def rerun_all():
    print("=" * 60)
    print("EXPLAINER 변경 감지 — 의존 태스크 재실행 시작")
    print("=" * 60)
    for script in EXPLAINER_DEPENDENT_TASKS:
        print(f"\n▶ {script}")
        result = subprocess.run(
            [sys.executable, script],
            capture_output=True, text=True
        )
        print(result.stdout)
        if result.returncode != 0:
            print(f"⚠ 오류:\n{result.stderr}")
            break
    print("\n✅ 재실행 완료")

if __name__ == "__main__":
    rerun_all()
