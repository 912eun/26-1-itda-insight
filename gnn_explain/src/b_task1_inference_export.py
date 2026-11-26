"""
TASK: TASK-1
INPUT: 학습된 모델 체크포인트, 서브그래프 PyG Data 객체, 리뷰 DataFrame
OUTPUT: data/predictions.pkl, data/subgraph.pkl, data/neighbors.pkl
EXPLAINER_DEPENDENT: False
"""

import torch, pickle, numpy as np, pandas as pd
from pathlib import Path

Path("data").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)

def export_predictions(model, data, df_sub, threshold=0.71, save_dir="data/"):
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        probs = torch.softmax(out, dim=1)[:, 1]
        embeddings = model.get_embeddings(data.x, data.edge_index)

    probs_np  = probs.cpu().numpy()
    embs_np   = embeddings.cpu().numpy()
    id_list   = df_sub["review_id"].tolist()

    # predictions.pkl
    predictions = {
        row["review_id"]: {
            "prob":          float(probs_np[i]),
            "pred_label":    int(probs_np[i] >= threshold),
            "true_label":    int(row["label"]),
            "embedding":     embs_np[i],
            "user_id":       row["user_id"],
            "prod_id":       row["prod_id"],
            "rating":        float(row["rating"]),
            "review_length": int(row["review_length"]),
            "text":          str(row["text"])[:200],
            "date":          str(row["date"]),
        }
        for i, row in df_sub.reset_index(drop=True).iterrows()
    }
    with open(save_dir + "predictions.pkl", "wb") as f:
        pickle.dump(predictions, f)

    # subgraph.pkl
    edge_index  = data.edge_index.cpu().numpy()
    edge_types  = data.edge_type.cpu().numpy() if hasattr(data, "edge_type") else None
    nodes = [{"id": rid, **predictions[rid]} for rid in id_list]
    edges = [
        {
            "source":    id_list[edge_index[0, j]],
            "target":    id_list[edge_index[1, j]],
            "edge_type": "PACR" if (edge_types is not None and edge_types[j] == 1) else "RUR",
            "importance": 0.0,
        }
        for j in range(edge_index.shape[1])
    ]
    with open(save_dir + "subgraph.pkl", "wb") as f:
        pickle.dump({"nodes": nodes, "edges": edges}, f)

    # neighbors.pkl
    neighbors = {rid: [] for rid in id_list}
    for j in range(edge_index.shape[1]):
        src = id_list[edge_index[0, j]]
        tgt = id_list[edge_index[1, j]]
        if tgt not in neighbors[src]:
            neighbors[src].append(tgt)
    with open(save_dir + "neighbors.pkl", "wb") as f:
        pickle.dump(neighbors, f)

    print(f"[TASK-1] 완료: {len(nodes)}개 노드, {len(edges)}개 엣지")
    return predictions, nodes, edges


if __name__ == "__main__":
    # 실제 실행 시 모델·데이터 로드 코드로 교체
    print("[TASK-1] 모델과 데이터를 직접 로드 후 export_predictions() 호출")
