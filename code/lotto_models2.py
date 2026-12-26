# 로또 6/45: 16가지 방법 백테스트 + 학습 조건 실험(행 제거, 열 제거, 이상치 제거) + 전체 학습 후 다음 회차 번호
import json, os, math, numpy as np, warnings
warnings.filterwarnings('ignore')
import torch, torch.nn as nn
from sklearn.cluster import KMeans, HDBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, IsolationForest
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

torch.set_num_threads(4); torch.manual_seed(0)
SRC = open(os.path.abspath(__file__), encoding='utf-8').read()
OUT = 'dash'
d = json.load(open('draws.json')); rounds = sorted(int(k) for k in d)
X = np.zeros((len(rounds), 45), dtype=np.float32)
for i, r in enumerate(rounds): X[i, np.array(d[str(r)]) - 1] = 1
N = len(X)
rng = np.random.default_rng(7)

def save(name, rows):
    meta = [{'label': 'lotto_models2.py', 'value': SRC, 'type': 'code', 'lang': 'python'}, {'label': 'Input', 'value': f'draws.csv (1~{N}회)'}]
    json.dump({'rows': rows, 'meta': meta}, open(f'{OUT}/{name}.json', 'w'), ensure_ascii=False)

def top6(score): return np.argsort(-(np.asarray(score) + rng.random(45) * 1e-6))[:6]

# ── 신경망 모델 ──
class SeqNet(nn.Module):
    def __init__(self, kind, L):
        super().__init__(); self.kind = kind
        if kind == 'lstm':
            self.rnn = nn.LSTM(45, 64, batch_first=True)
        else:
            self.inp = nn.Linear(45, 32); self.pos = nn.Parameter(torch.zeros(1, L, 32))
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(32, 4, 64, dropout=0.1, batch_first=True), 2)
        self.out = nn.Linear(64 if kind == 'lstm' else 32, 45)
    def forward(self, x):
        if self.kind == 'lstm': h, _ = self.rnn(x); return self.out(h[:, -1])
        h = self.enc(self.inp(x) + self.pos[:, :x.shape[1]]); return self.out(h[:, -1])

def fit_seq(kind, M, idx, L, epochs=25):
    # idx: 학습에 쓸 목표 회차 번호들 (각각 앞의 L회가 입력)
    idx = [t for t in idx if t >= L]
    xs = torch.tensor(np.stack([M[t - L:t] for t in idx])); ys = torch.tensor(M[idx])
    net = SeqNet(kind, L); opt = torch.optim.Adam(net.parameters(), 3e-3, weight_decay=1e-4); lossf = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        perm = torch.randperm(len(xs))
        for b in range(0, len(xs), 64):
            j = perm[b:b + 64]; opt.zero_grad(); lossf(net(xs[j]), ys[j]).backward(); opt.step()
    net.eval(); return net

def seq_pick(net, M, t, L):
    with torch.no_grad(): return top6(torch.sigmoid(net(torch.tensor(M[t - L:t][None]))).numpy()[0])

class VAE(nn.Module):
    def __init__(self):
        super().__init__(); self.e = nn.Sequential(nn.Linear(45, 32), nn.ReLU()); self.mu = nn.Linear(32, 4); self.lv = nn.Linear(32, 4)
        self.dec = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 45))
    def forward(self, x):
        h = self.e(x); mu, lv = self.mu(h), self.lv(h); z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        return self.dec(z), mu, lv

def fit_vae(M, epochs=40):
    net = VAE(); opt = torch.optim.Adam(net.parameters(), 3e-3); x = torch.tensor(M)
    for ep in range(epochs):
        perm = torch.randperm(len(x))
        for b in range(0, len(x), 64):
            j = perm[b:b + 64]; opt.zero_grad(); rec, mu, lv = net(x[j])
            loss = nn.functional.binary_cross_entropy_with_logits(rec, x[j], reduction='sum') - 0.5 * torch.sum(1 + lv - mu ** 2 - lv.exp())
            (loss / len(j)).backward(); opt.step()
    net.eval(); return net

def vae_pick(net, M, t):
    # 최근 10회의 잠재 평균을 디코딩해서 확률 상위 6개
    with torch.no_grad():
        mu = net.mu(net.e(torch.tensor(M[t - 10:t]))).mean(0, keepdim=True)
        return top6(torch.sigmoid(net.dec(mu)).numpy()[0])

def cl_pick(labels, cur, centers):
    nxt = [labels[i + 1] for i in range(len(labels) - 1) if labels[i] == cur]
    pc = np.bincount(nxt, minlength=len(centers)).argmax() if nxt else cur
    return top6(centers[pc])

def lag(M, t, W): return M[t - W:t].ravel()

def ci(h):
    h = np.array(h); m = h.mean(); se = h.std(ddof=1) / math.sqrt(len(h))
    return float(m), float(m - 1.96 * se), float(m + 1.96 * se), float((h >= 3).mean() * 100), len(h)

FAMILY = {'무작위': '기준', '많이 나온 번호': '빈도 규칙', '적게 나온 번호': '빈도 규칙', '최근 50회 많이 나온 번호': '빈도 규칙',
          'k-평균 군집': '비지도학습', '가우시안 혼합': '비지도학습', 'HDBSCAN 군집': '비지도학습', 'VAE(변분 오토인코더)': '비지도학습',
          '로지스틱 회귀': '지도학습', '신경망(MLP)': '지도학습', '랜덤 포레스트': 'Tree 계열', '엑스트라 트리': 'Tree 계열', 'XGBoost': 'Tree 계열', 'LightGBM': 'Tree 계열', 'LSTM': '딥러닝 시계열', '트랜스포머': '딥러닝 시계열'}

def fit_trees(F, Y):
    et = ExtraTreesClassifier(150, min_samples_leaf=5, random_state=0, n_jobs=-1).fit(F, Y)
    xg = XGBClassifier(n_estimators=60, max_depth=3, learning_rate=0.1, subsample=0.8, tree_method='hist', n_jobs=4, verbosity=0).fit(F, Y)
    lg = OneVsRestClassifier(LGBMClassifier(n_estimators=60, num_leaves=8, learning_rate=0.1, subsample=0.8, subsample_freq=1, verbose=-1, n_jobs=4)).fit(F, Y)
    return et, xg, lg

def tree_picks(et, xg, lg, f):
    return {'엑스트라 트리': top6([pp[0, 1] if pp.shape[1] > 1 else 0 for pp in et.predict_proba(f)]),
            'XGBoost': top6(xg.predict_proba(f)[0]), 'LightGBM': top6(lg.predict_proba(f)[0])}

# ── 1. 16가지 방법, 601회부터 백테스트 (25회마다 다시 학습) ──
START, EVERY, W, L = 600, 25, 10, 20
hits = {k: [] for k in FAMILY}
fit_at = None
for t in range(START, N - 1):
    hist = X[:t + 1]; nxt = X[t + 1]
    if fit_at is None or t - fit_at >= EVERY:
        fit_at = t
        km = KMeans(8, n_init=3, random_state=0).fit(hist)
        gm = GaussianMixture(8, covariance_type='diag', random_state=0).fit(hist)
        hd = HDBSCAN(min_cluster_size=10).fit(hist)
        hl = hd.labels_; hk = sorted(set(hl) - {-1})
        hcent = np.array([hist[hl == k].mean(0) for k in hk]) if hk else None
        vae = fit_vae(hist)
        F = np.array([lag(X, s, W) for s in range(W, t + 1)]); Y = X[W:t + 1]
        lr = OneVsRestClassifier(LogisticRegression(C=0.1, max_iter=300)).fit(F, Y)
        mlp = MLPClassifier((64,), max_iter=300, random_state=0).fit(F, Y)
        rf = RandomForestClassifier(150, min_samples_leaf=5, random_state=0, n_jobs=-1).fit(F, Y)
        et, xg, lg = fit_trees(F, Y)
        lstm = fit_seq('lstm', X, list(range(L, t + 1)), L)
        trf = fit_seq('trf', X, list(range(L, t + 1)), L)
    kl = km.predict(hist); gl = gm.predict(hist)
    if hcent is not None and hl[-1] != -1 and t == fit_at:
        hd_pick = cl_pick(np.where(hl == -1, 0, np.searchsorted(hk, hl)), int(np.searchsorted(hk, hl[-1])), hcent)
    elif t == fit_at:
        hd_pick = top6(hist.sum(0))
    f = lag(X, t + 1, W)[None, :]
    picks = {
        '무작위': rng.choice(45, 6, replace=False), '많이 나온 번호': top6(hist.sum(0)), '적게 나온 번호': top6(-hist.sum(0)),
        '최근 50회 많이 나온 번호': top6(hist[-50:].sum(0)),
        'k-평균 군집': cl_pick(kl, kl[-1], km.cluster_centers_), '가우시안 혼합': cl_pick(gl, gl[-1], gm.means_),
        'HDBSCAN 군집': hd_pick, 'VAE(변분 오토인코더)': vae_pick(vae, X, t + 1),
        '로지스틱 회귀': top6(lr.predict_proba(f)[0]), '신경망(MLP)': top6(mlp.predict_proba(f)[0]),
        '랜덤 포레스트': top6([pp[0, 1] if pp.shape[1] > 1 else 0 for pp in rf.predict_proba(f)]),
        'LSTM': seq_pick(lstm, X, t + 1, L), '트랜스포머': seq_pick(trf, X, t + 1, L),
    }
    picks.update(tree_picks(et, xg, lg, f))
    for k, v in picks.items(): hits[k].append(int(nxt[v].sum()))
    if t % 50 == 0: print("backtest", t, flush=True)
rows = []
for k, h in hits.items():
    m, lo, hi, h3, n = ci(h)
    rows.append({'model': k, 'family': FAMILY[k], 'avg_hits': round(m, 3), 'ci_lo': round(lo, 3), 'ci_hi': round(hi, 3), 'n': n, 'hit3_pct': round(h3, 2), 'theory': 0.8})
save('models', rows)
print('models done', json.dumps([(r['model'], r['avg_hits']) for r in rows], ensure_ascii=False))

# ── 2. 학습 조건 실험: 같은 시험 회차(601~), 50회마다 다시 학습 ──
iso_scores = -IsolationForest(n_estimators=300, random_state=0).fit(X).score_samples(X)
CONDS = ['모든 회차', '행 제거: 최근 300회만', '열 제거: 직전 1회만', '이상치 제거: 튀는 5% 뺌']
ABL = ['로지스틱 회귀', '신경망(MLP)', 'XGBoost', 'LSTM', '트랜스포머', '많이 나온 번호']
ah = {(c, m): [] for c in CONDS for m in ABL}
EV2 = 50
for c in CONDS:
    fit_at = None
    for t in range(START, N - 1):
        if fit_at is None or t - fit_at >= EV2:
            fit_at = t
            Wc = 1 if c.startswith('열') else W; Lc = 3 if c.startswith('열') else L
            tgt = list(range(max(Wc, Lc), t + 1))
            if c.startswith('행'): tgt = [s for s in tgt if s > t - 300]
            if c.startswith('이상치'):
                cut = np.quantile(iso_scores[:t + 1], 0.95)  # 그때까지의 회차 안에서만 기준을 정함
                tgt = [s for s in tgt if iso_scores[s] < cut]
            F = np.array([lag(X, s, Wc) for s in tgt]); Y = X[tgt]
            lr = OneVsRestClassifier(LogisticRegression(C=0.1, max_iter=300)).fit(F, Y)
            mlp = MLPClassifier((64,), max_iter=300, random_state=0).fit(F, Y)
            xg = XGBClassifier(n_estimators=60, max_depth=3, learning_rate=0.1, subsample=0.8, tree_method='hist', n_jobs=4, verbosity=0).fit(F, Y)
            lstm = fit_seq('lstm', X, tgt, Lc); trf = fit_seq('trf', X, tgt, Lc)
            freq = X[tgt].sum(0)
        f = lag(X, t + 1, Wc)[None, :]
        pk = {'로지스틱 회귀': top6(lr.predict_proba(f)[0]), '신경망(MLP)': top6(mlp.predict_proba(f)[0]), 'XGBoost': top6(xg.predict_proba(f)[0]),
              'LSTM': seq_pick(lstm, X, t + 1, Lc), '트랜스포머': seq_pick(trf, X, t + 1, Lc), '많이 나온 번호': top6(freq)}
        for m, v in pk.items(): ah[(c, m)].append(int(X[t + 1][v].sum()))
    print('cond done', c)
rows = []
for (c, m), h in ah.items():
    a, lo, hi, h3, n = ci(h)
    rows.append({'key': f'{c}|{m}', 'condition': c, 'model': m, 'avg_hits': round(a, 3), 'ci_lo': round(lo, 3), 'ci_hi': round(hi, 3), 'n': n})
save('ablation', rows)

# ── 3. 1~마지막 회 전체로 학습한 모델이 다음 회차에 고르는 번호 (참고용) ──
T = N
F = np.array([lag(X, s, W) for s in range(W, T)]); Y = X[W:T]
lr = OneVsRestClassifier(LogisticRegression(C=0.1, max_iter=300)).fit(F, Y)
mlp = MLPClassifier((64,), max_iter=300, random_state=0).fit(F, Y)
rf = RandomForestClassifier(150, min_samples_leaf=5, random_state=0, n_jobs=-1).fit(F, Y)
et, xg, lg = fit_trees(F, Y)
lstm = fit_seq('lstm', X, list(range(L, T)), L); trf = fit_seq('trf', X, list(range(L, T)), L); vae = fit_vae(X)
f = X[T - W:T].ravel()[None, :]
nxt = {'LSTM': seq_pick(lstm, X, T, L), '트랜스포머': seq_pick(trf, X, T, L), 'VAE(변분 오토인코더)': vae_pick(vae, X, T),
       '로지스틱 회귀': top6(lr.predict_proba(f)[0]), '신경망(MLP)': top6(mlp.predict_proba(f)[0]),
       '랜덤 포레스트': top6([pp[0, 1] if pp.shape[1] > 1 else 0 for pp in rf.predict_proba(f)]),
       **tree_picks(et, xg, lg, f), '많이 나온 번호': top6(X.sum(0)), '무작위': rng.choice(45, 6, replace=False)}
save('nextpick', [{'model': k, 'numbers': ' · '.join(str(n + 1) for n in sorted(v)), 'target_round': rounds[-1] + 1} for k, v in nxt.items()])
print('all done')
