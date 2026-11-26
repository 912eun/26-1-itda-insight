import os
import pandas as pd
import numpy as np

print("🚀 각 Relation 별 FF, NN, FN 엣지 비율(Homophily) 분석 시작...")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'subgraph_fraud_density.csv')

df = pd.read_csv(DATA_PATH)
df['date'] = pd.to_datetime(df['date'])
df['month'] = df['date'].dt.to_period('M').astype(str)

labels = df['label'].values

def analyze_edges(relation_name, group_cols):
    edges_src = []
    edges_dst = []
    
    for _, group in df.groupby(group_cols):
        indices = group.index.values
        n = len(indices)
        if n > 1:
            src = np.repeat(indices, n)
            dst = np.tile(indices, n)
            mask = src != dst
            edges_src.append(src[mask])
            edges_dst.append(dst[mask])
            
    if edges_src:
        src = np.concatenate(edges_src)
        dst = np.concatenate(edges_dst)
    else:
        src = np.array([])
        dst = np.array([])

    if len(src) == 0:
        print(f"\n[{relation_name}] 엣지 없음")
        return

    # Undirected 처리 (위에서 양방향 모두 생성되므로 전체를 대상으로 하되, 중복 카운트 방지를 위해 방향 무관하게 볼 수도 있지만
    # 비율을 볼 것이므로 그냥 전체 directed 엣지에 대해 계산해도 됨)
    src_labels = labels[src]
    dst_labels = labels[dst]
    
    # 1: Fraud, 0: Normal
    ff_mask = (src_labels == 1) & (dst_labels == 1)
    nn_mask = (src_labels == 0) & (dst_labels == 0)
    fn_mask = (src_labels != dst_labels)  # F-N 또는 N-F
    
    ff_edges = ff_mask.sum()
    nn_edges = nn_mask.sum()
    fn_edges = fn_mask.sum()
    total_edges = len(src)
    
    print(f"\n==========================================")
    print(f"📊 {relation_name} Relation Edge Analysis")
    print(f"  - 총 엣지 수 (Directed): {total_edges:,}")
    print(f"  - Fraud-Fraud (F-F) 엣지 : {ff_edges:,} ({ff_edges/total_edges*100:.2f}%)")
    print(f"  - Normal-Normal (N-N) 엣지: {nn_edges:,} ({nn_edges/total_edges*100:.2f}%)")
    print(f"  - Fraud-Normal (F-N) 엣지: {fn_edges:,} ({fn_edges/total_edges*100:.2f}%)")
    
    # Fraud 노드 관점에서의 Homophily (F-F / (F-F + F-N))
    ff_connected_total = ff_edges + fn_edges
    if ff_connected_total > 0:
        ff_homophily = ff_edges / ff_connected_total * 100
        print(f"  🔥 Fraud Node Homophily (F-F / Total F-edges): {ff_homophily:.2f}%")
    
    # Normal 노드 관점에서의 Homophily
    nn_connected_total = nn_edges + fn_edges
    if nn_connected_total > 0:
        nn_homophily = nn_edges / nn_connected_total * 100
        print(f"  🟢 Normal Node Homophily (N-N / Total N-edges): {nn_homophily:.2f}%")

analyze_edges('RUR', ['user_id'])
analyze_edges('RTR (Same Month)', ['prod_id', 'month'])
analyze_edges('RSR (Same Star)', ['prod_id', 'rating'])

print("\n==========================================")
print("✅ 분석 완료!")
