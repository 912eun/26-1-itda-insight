import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, f1_score
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv

print("🚀 RUR, RTR, RSR 기본 모델 평가 스크립트 시작...")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'subgraph_fraud_density.csv')

df = pd.read_csv(DATA_PATH)
df['date'] = pd.to_datetime(df['date'])
df['month'] = df['date'].dt.to_period('M').astype(str)

print(f"✅ 데이터 로드 완료: {len(df):,} 개 리뷰")

# 1. Train/Val/Test Split (64% / 16% / 20%)
trainval_idx, test_idx = train_test_split(
    df.index, test_size=0.2, stratify=df['label'], random_state=42
)
train_idx, valid_idx = train_test_split(
    trainval_idx, test_size=0.2, stratify=df.loc[trainval_idx, 'label'], random_state=42
)

train_mask = torch.zeros(len(df), dtype=torch.bool)
val_mask = torch.zeros(len(df), dtype=torch.bool)
test_mask = torch.zeros(len(df), dtype=torch.bool)
train_mask[train_idx] = True
val_mask[valid_idx] = True
test_mask[test_idx] = True

y = torch.tensor(df['label'].values, dtype=torch.long)

print(f"🔹 분할 완료: Train {train_mask.sum()}, Val {val_mask.sum()}, Test {test_mask.sum()}")

# 2. Node Features (TF-IDF)
print("🔹 TF-IDF 노드 피처 생성 중...")
tfidf = TfidfVectorizer(max_features=128, stop_words='english')
X = tfidf.fit_transform(df['text'].fillna(''))
x = torch.tensor(X.toarray(), dtype=torch.float)

# 3. Edge Index 생성 (RUR, RTR, RSR)
def build_edges(group_cols):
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
        return torch.tensor([src, dst], dtype=torch.long)
    else:
        return torch.empty((2, 0), dtype=torch.long)

print("🔹 RUR (Review-User-Review) 엣지 생성 중...")
edge_index_rur = build_edges(['user_id'])
print(f"  RUR 엣지 수: {edge_index_rur.shape[1]:,}")

print("🔹 RTR (Review-Time-Review) 엣지 생성 중 (같은 달)...")
edge_index_rtr = build_edges(['prod_id', 'month'])
print(f"  RTR 엣지 수: {edge_index_rtr.shape[1]:,}")

print("🔹 RSR (Review-Star-Review) 엣지 생성 중 (같은 별점)...")
edge_index_rsr = build_edges(['prod_id', 'rating'])
print(f"  RSR 엣지 수: {edge_index_rsr.shape[1]:,}")

# 4. 모델 정의 (GraphSAGE 기본형)
class GraphSAGE(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)
        self.dropout = 0.3

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x

# 5. 훈련 및 평가 루프
def train_and_evaluate(relation_name, edge_index):
    print(f"\n==========================================")
    print(f"🚀 모델 평가: GraphSAGE on {relation_name} Relation")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = GraphSAGE(x.shape[1], 64, 2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    
    data = Data(x=x.to(device), edge_index=edge_index.to(device), y=y.to(device),
                train_mask=train_mask.to(device), val_mask=val_mask.to(device), test_mask=test_mask.to(device))
    
    # Class weight 계산
    num_neg = (data.y[data.train_mask] == 0).sum().item()
    num_pos = (data.y[data.train_mask] == 1).sum().item()
    weight = torch.tensor([1.0, num_neg/num_pos], device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    
    best_val_prauc = 0
    best_test_prauc = 0
    best_test_f1 = 0
    
    for epoch in range(1, 151):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        
        # Validation & Test 평가
        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                out_eval = model(data.x, data.edge_index)
                probs = F.softmax(out_eval, dim=1)[:, 1].cpu().numpy()
                
                y_val = data.y[data.val_mask].cpu().numpy()
                p_val = probs[data.val_mask.cpu().numpy()]
                val_prauc = average_precision_score(y_val, p_val)
                
                if val_prauc > best_val_prauc:
                    best_val_prauc = val_prauc
                    
                    y_test = data.y[data.test_mask].cpu().numpy()
                    p_test = probs[data.test_mask.cpu().numpy()]
                    best_test_prauc = average_precision_score(y_test, p_test)
                    
                    # Threshold 최적화 로직 없이 기본 0.5로 F1 측정
                    preds = (p_test >= 0.5).astype(int)
                    best_test_f1 = f1_score(y_test, preds, average='macro', zero_division=0)
                    
    print(f"✅ {relation_name} 최종 Test PR-AUC: {best_test_prauc:.4f} | Macro F1: {best_test_f1:.4f}")
    return best_test_prauc, best_test_f1

results = {}
results['RUR'] = train_and_evaluate('RUR', edge_index_rur)
results['RTR'] = train_and_evaluate('RTR', edge_index_rtr)
results['RSR'] = train_and_evaluate('RSR', edge_index_rsr)

print(f"\n==========================================")
print("🏆 실험 결과 요약 🏆")
best_rel = max(results, key=lambda k: results[k][0])
for rel, (prauc, f1) in results.items():
    print(f"- {rel:3s} | PR-AUC: {prauc:.4f} | Macro F1: {f1:.4f} {'(🌟 BEST)' if rel == best_rel else ''}")
print(f"==========================================")
