import json, numpy as np, warnings; warnings.filterwarnings('ignore')
import torch, torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
torch.manual_seed(0); torch.set_num_threads(2)
d = json.load(open('draws.json')); rounds = sorted(int(k) for k in d)
X = np.zeros((len(rounds), 45), dtype=np.float32)
for i, r in enumerate(rounds): X[i, np.array(d[str(r)]) - 1] = 1
N, W, L = len(X), 10, 20
F = np.array([X[s - W:s].ravel() for s in range(W, N)]); Y = X[W:N]; f = X[N - W:N].ravel()[None]
P = []
P.append(OneVsRestClassifier(LogisticRegression(C=0.1, max_iter=300)).fit(F, Y).predict_proba(f)[0])
P.append(XGBClassifier(n_estimators=60, max_depth=3, subsample=0.8, tree_method='hist', n_jobs=2, verbosity=0).fit(F, Y).predict_proba(f)[0])
P.append(OneVsRestClassifier(LGBMClassifier(n_estimators=60, num_leaves=8, subsample=0.8, subsample_freq=1, verbose=-1, n_jobs=2)).fit(F, Y).predict_proba(f)[0])
class Net(nn.Module):
    def __init__(s): super().__init__(); s.r = nn.LSTM(45, 64, batch_first=True); s.o = nn.Linear(64, 45)
    def forward(s, x): h, _ = s.r(x); return s.o(h[:, -1])
xs = torch.tensor(np.stack([X[t - L:t] for t in range(L, N)])); ys = torch.tensor(X[L:N])
net = Net(); opt = torch.optim.Adam(net.parameters(), 3e-3, weight_decay=1e-4)
for ep in range(25):
    pm = torch.randperm(len(xs))
    for b in range(0, len(xs), 64):
        j = pm[b:b+64]; opt.zero_grad(); nn.BCEWithLogitsLoss()(net(xs[j]), ys[j]).backward(); opt.step()
with torch.no_grad(): P.append(torch.sigmoid(net(torch.tensor(X[N - L:N][None]))).numpy()[0])
p = np.mean(P, 0); p = p / p.sum()
rng = np.random.default_rng(1256); sets = set()
while len(sets) < 30: sets.add(tuple(sorted(int(n) + 1 for n in rng.choice(45, 6, replace=False, p=p))))
top = np.argsort(-p)[:10] + 1
print('확률 상위 10:', ' '.join(map(str, top)), '| 최고/최저 확률 %.3f%% / %.3f%%' % (p.max() * 100, p.min() * 100))
for i, s in enumerate(sorted(sets), 1): print(f'{i:2d}. ' + ' '.join(f'{n:2d}' for n in s))
json.dump({'rows': [{'set': i, 'numbers': ' · '.join(map(str, s)), 'target_round': rounds[-1] + 1} for i, s in enumerate(sorted(sets), 1)]}, open('dash/pick30.json', 'w'), ensure_ascii=False)
