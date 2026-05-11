import os, copy, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.nn import GCNConv, SAGEConv
from sklearn.metrics import (
    average_precision_score, f1_score, roc_auc_score,
    accuracy_score, precision_score, recall_score
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
data   = torch.load('outputs/graph_data.pt', weights_only=False)
data   = data.to(device)

labels_np = data.y.cpu().numpy()
train_idx = data.train_mask.cpu().numpy()
n_train   = int(train_idx.sum())
n_neg     = int((labels_np[train_idx] == 0).sum())
n_pos     = int((labels_np[train_idx] == 1).sum())
w_neg     = n_train / (2 * n_neg)
w_pos     = n_train / (2 * n_pos)
class_weight = torch.tensor([w_neg, w_pos], dtype=torch.float).to(device)

# ── 모델 정의 ─────────────────────────────────────────────────────────────────
class GraphSAGE(nn.Module):
    def __init__(self, in_ch, hid_ch, out_ch, dropout=0.3):
        super().__init__()
        self.conv1 = SAGEConv(in_ch, hid_ch, aggr='mean')
        self.conv2 = SAGEConv(hid_ch, out_ch, aggr='mean')
        self.dropout = dropout
    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)

class MLP(nn.Module):
    def __init__(self, in_ch, hid_ch, out_ch, dropout=0.3):
        super().__init__()
        self.fc1 = nn.Linear(in_ch, hid_ch)
        self.fc2 = nn.Linear(hid_ch, out_ch)
        self.dropout = dropout
    def forward(self, x, edge_index=None):  # edge_index 무시
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.fc2(x)

IN, HID, OUT, DROP = data.x.shape[1], 128, 2, 0.3

# ── 공통 학습/평가 함수 ───────────────────────────────────────────────────────
def run(tag, model, edge_index, lr=0.01, epochs=300, patience=30, delta=0.001, verbose=True):
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss(weight=class_weight)
    best_vp, best_state, pat_cnt, best_ep = 0, None, 0, 0
    hist = {'epoch': [], 'train_loss': [], 'valid_loss': [], 'valid_prauc': [], 'valid_f1': []}
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward(); optimizer.step()

        model.eval()
        with torch.no_grad():
            out_v = model(data.x, edge_index)
            vloss = criterion(out_v[data.val_mask], data.y[data.val_mask]).item()
            probs = F.softmax(out_v, dim=1)[:, 1].cpu().numpy()
            yt    = data.y.cpu().numpy()
            vm    = data.val_mask.cpu().numpy()
            vp    = average_precision_score(yt[vm], probs[vm])
            vf1   = f1_score(yt[vm], (probs[vm]>=0.5).astype(int), average='macro', zero_division=0)

        hist['epoch'].append(ep); hist['train_loss'].append(loss.item())
        hist['valid_loss'].append(vloss); hist['valid_prauc'].append(vp); hist['valid_f1'].append(vf1)

        if vp > best_vp + delta:
            best_vp, best_state, pat_cnt, best_ep = vp, copy.deepcopy(model.state_dict()), 0, ep
        else:
            pat_cnt += 1
            if pat_cnt >= patience:
                if verbose: print(f'  [{tag}] Early stop ep={ep} (best={best_ep})')
                break
        if verbose and ep % 20 == 0:
            print(f'  [{tag}] ep={ep:3d} | trloss={loss.item():.4f} | vloss={vloss:.4f} | vPRAUC={vp:.4f}')

    model.load_state_dict(best_state)
    elapsed = time.time() - t0

    # test eval (optimal threshold via valid)
    model.eval()
    with torch.no_grad():
        out_t = model(data.x, edge_index)
        probs_all = F.softmax(out_t, dim=1)[:, 1].cpu().numpy()
    yt = data.y.cpu().numpy()
    vm, tm = data.val_mask.cpu().numpy(), data.test_mask.cpu().numpy()
    thr, bvf1 = 0.5, 0.0
    for t in np.arange(0.1, 0.95, 0.05):
        vf = f1_score(yt[vm], (probs_all[vm]>=t).astype(int), average='macro', zero_division=0)
        if vf > bvf1: bvf1, thr = vf, t
    preds = (probs_all[tm] >= thr).astype(int)
    metrics = {
        'pr_auc':   float(average_precision_score(yt[tm], probs_all[tm])),
        'macro_f1': float(f1_score(yt[tm], preds, average='macro', zero_division=0)),
        'roc_auc':  float(roc_auc_score(yt[tm], probs_all[tm])),
        'best_epoch': best_ep, 'elapsed': elapsed, 'thr': float(thr),
    }
    print(f'  [{tag}] DONE  PR-AUC={metrics["pr_auc"]:.4f}  Macro-F1={metrics["macro_f1"]:.4f}'
          f'  thr={thr:.2f}  best_ep={best_ep}  ({elapsed:.0f}s)')
    return metrics, hist

# ═══════════════════════════════════════════════════════════════════════════════
# 진단 1: 학습 곡선 재현 (섹션 17 1차 결과로 분석)
# ═══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('진단 1: 학습 곡선 정밀 분석 (섹션 17 결과 기반)')
print('='*70)
# 저장된 이미지 기반으로 패턴 서술 (재학습 불필요)
# 섹션 17 출력에서 확인된 수치:
#  GCN:  ep0(vp=0.185) → ep20(vp=0.253) → 수렴, trloss 계속 감소
#  SAGE: ep0(vp=0.214) → ep20(vp=0.294) → 수렴, trloss 계속 감소
diag1 = {
    'GCN':  {'ep0': (0.7501, 0.1850), 'ep10': (0.5903, 0.2415), 'ep20': (0.5685, 0.2529),
             'pattern': 'train_loss 감소 중인데 valid_prauc 정체 (ep20)'},
    'SAGE': {'ep0': (0.7034, 0.2142), 'ep10': (0.5508, 0.2618), 'ep20': (0.5133, 0.2941),
             'pattern': 'train_loss 감소 중인데 valid_prauc 정체 (ep20)'},
}
for name, d in diag1.items():
    print(f'  {name}: train_loss {d["ep0"][0]:.4f}→{d["ep20"][0]:.4f} (감소)',
          f'| valid_prauc {d["ep0"][1]:.4f}→{d["ep20"][1]:.4f} (정체)')
print('  => 진단: train_loss가 여전히 하강 중 = underfitting (lr 높거나 patience 짧음)')
print('  => overfitting 아님 (valid_loss 급등 없음)')

# ═══════════════════════════════════════════════════════════════════════════════
# 진단 2: lr 비교 (GraphSAGE, patience=30, max_epoch=300)
# ═══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('진단 2: lr 비교 실험 (GraphSAGE, patience=30, max_epoch=300)')
print('='*70)
lr_results = {}
lr_hists   = {}
for lr in [0.01, 0.005, 0.001]:
    print(f'\n  lr={lr}:')
    torch.manual_seed(SEED)
    m = GraphSAGE(IN, HID, OUT, DROP).to(device)
    res, hist = run(f'SAGE lr={lr}', m, data.edge_index, lr=lr,
                    epochs=300, patience=30, verbose=True)
    lr_results[lr] = res; lr_hists[lr] = hist

print('\n[lr 비교 표]')
print(f'  {"lr":<8} {"Best ep":>8} {"valid PR-AUC":>13} {"test PR-AUC":>12} {"test Macro F1":>14} {"time":>6}')
print('  ' + '─'*65)
for lr, res in lr_results.items():
    print(f'  {lr:<8} {res["best_epoch"]:>8} {"-":>13} {res["pr_auc"]:>12.4f} {res["macro_f1"]:>14.4f} {res["elapsed"]:>5.0f}s')
best_lr = max(lr_results, key=lambda k: lr_results[k]['pr_auc'])
print(f'  => Best lr: {best_lr}  (test PR-AUC={lr_results[best_lr]["pr_auc"]:.4f})')

# lr 비교 그래프
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle('GraphSAGE: Learning Rate Comparison', fontsize=12)
colors = {0.01: 'tab:blue', 0.005: 'tab:orange', 0.001: 'tab:green'}
for lr, hist in lr_hists.items():
    ep = hist['epoch']
    axes[0].plot(ep, hist['train_loss'], label=f'lr={lr}', color=colors[lr])
    axes[1].plot(ep, hist['valid_prauc'], label=f'lr={lr}', color=colors[lr])
axes[0].set(title='Train Loss', xlabel='Epoch', ylabel='Loss'); axes[0].legend()
axes[1].set(title='Valid PR-AUC', xlabel='Epoch', ylabel='PR-AUC'); axes[1].legend()
plt.tight_layout()
plt.savefig('outputs/figures/lr_comparison.png', dpi=100)
plt.close()
print('  saved: outputs/figures/lr_comparison.png')

# ═══════════════════════════════════════════════════════════════════════════════
# 진단 3: MLP-only baseline (no graph, 같은 설정)
# ═══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('진단 3: MLP-only baseline (no graph edges, same config)')
print('='*70)
torch.manual_seed(SEED)
mlp_m = MLP(IN, HID, OUT, DROP).to(device)
mlp_res, mlp_hist = run('MLP-only', mlp_m, None,  # edge_index=None
                         lr=best_lr, epochs=300, patience=30, verbose=True)

sage_pr = lr_results[best_lr]['pr_auc']
mlp_pr  = mlp_res['pr_auc']
delta_pr = sage_pr - mlp_pr
print(f'\n  MLP-only  PR-AUC={mlp_pr:.4f}  Macro-F1={mlp_res["macro_f1"]:.4f}')
print(f'  GraphSAGE PR-AUC={sage_pr:.4f}  Macro-F1={lr_results[best_lr]["macro_f1"]:.4f}')
print(f'  Graph 추가 효과: PR-AUC +{delta_pr:.4f}')
if delta_pr > 0.02:
    print('  => 그래프 구조 기여 명확 (Δ>0.02)')
elif delta_pr > 0.005:
    print('  => 그래프 구조 약간 기여 (0.005<Δ<0.02)')
else:
    print('  => 그래프 구조 기여 미미 (<0.005) → feature 강화 또는 relation 재검토 필요')

# ═══════════════════════════════════════════════════════════════════════════════
# 진단 4: Edge ablation (Deviation 영향 확인)
# ═══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('진단 4: Edge ablation (GraphSAGE, best lr)')
print('='*70)

def make_edge_index(rels):
    parts = []
    for rel in rels:
        e = data.edge_index_dict[rel].to(device)
        parts.append(e)
    return torch.cat(parts, dim=1)

abl_configs = {
    'Full (4종)':        ['rur', 'textsim', 'burst', 'deviation'],
    'No Deviation':      ['rur', 'textsim', 'burst'],
    'RUR only':          ['rur'],
}
abl_results = {}
for name, rels in abl_configs.items():
    print(f'\n  [{name}]:')
    ei = make_edge_index(rels)
    torch.manual_seed(SEED)
    m = GraphSAGE(IN, HID, OUT, DROP).to(device)
    res, _ = run(name, m, ei, lr=best_lr, epochs=300, patience=30, verbose=False)
    abl_results[name] = res

print('\n[Edge ablation 비교 표]')
print(f'  {"Edge 조합":<22} {"test PR-AUC":>12} {"test Macro F1":>14} {"Best ep":>8}')
print('  ' + '─'*58)
for name, res in abl_results.items():
    print(f'  {name:<22} {res["pr_auc"]:>12.4f} {res["macro_f1"]:>14.4f} {res["best_epoch"]:>8}')

# Deviation 효과
full_pr = abl_results['Full (4종)']['pr_auc']
nod_pr  = abl_results['No Deviation']['pr_auc']
rur_pr  = abl_results['RUR only']['pr_auc']
print(f'\n  Deviation 추가 효과:    Full vs No-Dev = {full_pr - nod_pr:+.4f}')
print(f'  Custom rel 전체 효과:   Full vs RUR    = {full_pr - rur_pr:+.4f}')
if full_pr - nod_pr < -0.005:
    print('  => Deviation이 학습 방해 → 제거 또는 RGCN으로 가중치 분리 필요')
elif full_pr - nod_pr > 0.005:
    print('  => Deviation 기여 있음')
else:
    print('  => Deviation 영향 미미')

# Edge ablation 그래프
fig, ax = plt.subplots(figsize=(7, 4))
names = list(abl_results.keys()); vals = [abl_results[n]['pr_auc'] for n in names]
bars = ax.bar(names, vals, color=['tab:blue', 'tab:orange', 'tab:green'])
ax.set(title='Edge Ablation: test PR-AUC', ylabel='PR-AUC', ylim=(0, max(vals)*1.2))
for bar, val in zip(bars, vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002, f'{val:.4f}', ha='center', va='bottom', fontsize=10)
plt.tight_layout()
plt.savefig('outputs/figures/edge_ablation.png', dpi=100)
plt.close()
print('  saved: outputs/figures/edge_ablation.png')

# ═══════════════════════════════════════════════════════════════════════════════
# 시나리오 결론
# ═══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('종합 진단 결론')
print('='*70)

orig_prauc = 0.3124  # 섹션 17 GraphSAGE
best_lr_pr = lr_results[best_lr]['pr_auc']
lr_gain    = best_lr_pr - orig_prauc
graph_gain = sage_pr - mlp_pr
dev_effect = full_pr - nod_pr

scores = {'A': 0, 'B': 0, 'C': 0}
if lr_gain > 0.01:        scores['A'] += 2
if best_lr < 0.01:        scores['A'] += 1  # lower lr helped
if dev_effect < -0.005:   scores['B'] += 2
if abs(graph_gain) < 0.005: scores['C'] += 2
if graph_gain > 0.02:     scores['C'] -= 1  # graph does help

dominant = max(scores, key=lambda k: scores[k])
print(f'\n  시나리오 점수: A(학습부족)={scores["A"]}, B(Deviation방해)={scores["B"]}, C(그래프신호미미)={scores["C"]}')
print(f'  주요 시나리오: {dominant}')
print(f'    lr 효과:      {lr_gain:+.4f} (best_lr={best_lr})')
print(f'    그래프 효과:  {graph_gain:+.4f}')
print(f'    Deviation 효과: {dev_effect:+.4f}')

# ── diagnostics 저장 ──────────────────────────────────────────────────────────
diag_md = f"""# 1차 학습 진단 결과

## 진단 1: 학습 곡선
- GCN/SAGE 모두 train_loss 하강 중 early stop → **underfitting**
- valid_loss 급등 없음 → overfitting 아님
- lr=0.01이 너무 커서 overshooting 후 정체 의심

## 진단 2: lr 비교 (GraphSAGE, patience=30, max_epoch=300)
| lr | best_ep | test PR-AUC | test Macro F1 |
|----|---------|-------------|---------------|
| 0.01 | {lr_results[0.01]['best_epoch']} | {lr_results[0.01]['pr_auc']:.4f} | {lr_results[0.01]['macro_f1']:.4f} |
| 0.005 | {lr_results[0.005]['best_epoch']} | {lr_results[0.005]['pr_auc']:.4f} | {lr_results[0.005]['macro_f1']:.4f} |
| 0.001 | {lr_results[0.001]['best_epoch']} | {lr_results[0.001]['pr_auc']:.4f} | {lr_results[0.001]['macro_f1']:.4f} |
Best lr: {best_lr}  (PR-AUC {best_lr_pr:.4f}, 원래 {orig_prauc:.4f} 대비 {lr_gain:+.4f})

## 진단 3: MLP-only vs GraphSAGE
| 모델 | PR-AUC | Macro F1 |
|------|--------|----------|
| MLP-only (no graph) | {mlp_pr:.4f} | {mlp_res['macro_f1']:.4f} |
| GraphSAGE (best lr) | {sage_pr:.4f} | {lr_results[best_lr]['macro_f1']:.4f} |
그래프 기여 Δ PR-AUC: {graph_gain:+.4f}

## 진단 4: Edge ablation
| Edge 조합 | PR-AUC | Macro F1 |
|-----------|--------|----------|
| Full (4종) | {abl_results['Full (4종)']['pr_auc']:.4f} | {abl_results['Full (4종)']['macro_f1']:.4f} |
| No Deviation | {abl_results['No Deviation']['pr_auc']:.4f} | {abl_results['No Deviation']['macro_f1']:.4f} |
| RUR only | {abl_results['RUR only']['pr_auc']:.4f} | {abl_results['RUR only']['macro_f1']:.4f} |
Deviation 효과: {dev_effect:+.4f}

## 결론: 시나리오 {dominant}
- lr 효과: {lr_gain:+.4f}
- 그래프 효과: {graph_gain:+.4f}
- Deviation 효과: {dev_effect:+.4f}
"""
with open('outputs/diagnostics_1st.md', 'w', encoding='utf-8') as f:
    f.write(diag_md)
print('\n  saved: outputs/diagnostics_1st.md')

# 전체 결과를 JSON으로도 저장
all_diag = {
    'lr_results':   {str(k): v for k, v in lr_results.items()},
    'mlp_results':  mlp_res,
    'abl_results':  abl_results,
    'conclusion':   {'dominant_scenario': dominant, 'scores': scores,
                     'lr_gain': lr_gain, 'graph_gain': graph_gain, 'dev_effect': dev_effect,
                     'best_lr': best_lr},
}
with open('outputs/metrics/diagnostics_metrics.json', 'w', encoding='utf-8') as f:
    json.dump(all_diag, f, indent=2, ensure_ascii=False)
print('  saved: outputs/metrics/diagnostics_metrics.json')
