# 로또 6/45 1~1255회: 분포 확인, 차원 축소(PCA, t-SNE, UMAP), 9가지 예측 방법 백테스트
import json, os, sys, math, numpy as np, warnings
warnings.filterwarnings('ignore')
from math import comb
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, IsolationForest
import umap

SRC = open(os.path.abspath(__file__), encoding='utf-8').read()
OUT = 'dash'
d = json.load(open('draws.json')); rounds = sorted(int(k) for k in d)
X = np.zeros((len(rounds), 45))
for i, r in enumerate(rounds): X[i, np.array(d[str(r)]) - 1] = 1
N = len(X)
rng = np.random.default_rng(7)
Xr = np.zeros_like(X)
for i in range(N): Xr[i, rng.choice(45, 6, replace=False)] = 1
C45 = comb(45, 6)

def save(name, rows):
    meta = [{'label': 'lotto_dash.py', 'value': SRC, 'type': 'code', 'lang': 'python'},
            {'label': 'Input', 'value': f'draws.csv (1~{N}회)'}]
    json.dump({'rows': rows, 'meta': meta}, open(f'{OUT}/{name}.json', 'w'), ensure_ascii=False)

# 원본 회차 CSV
with open(f'{OUT}/draws.csv', 'w') as f:
    f.write('round,n1,n2,n3,n4,n5,n6\n')
    for r in rounds: f.write(','.join(map(str, [r] + d[str(r)])) + '\n')

# 1. 번호별 빈도
cnt = X.sum(0)
save('freq', [{'number': i + 1, 'count': int(cnt[i]), 'expected': round(N * 6 / 45, 2)} for i in range(45)])

# 2. 홀짝 (홀수 23개, 짝수 22개)
odd = X[:, 0::2].sum(1)
save('oddeven', [{'odd': k, 'label': f'홀{k}:짝{6-k}', 'actual_pct': round(float((odd == k).mean() * 100), 2),
                  'theory_pct': round(comb(23, k) * comb(22, 6 - k) / C45 * 100, 2)} for k in range(7)])

# 3. 합계 분포: 이론값은 6개 조합 전체를 동적 계획법으로 센 것
dp = np.zeros((7, 280), dtype=object); dp[0][0] = 1
for n in range(1, 46):
    for k in range(6, 0, -1):
        for s in range(279, n - 1, -1): dp[k][s] += dp[k - 1][s - n]
sums = np.array([sum(d[str(r)]) for r in rounds])
rows = []
for b in range(20, 260, 20):
    th = sum(dp[6][s] for s in range(b, b + 20)) / C45
    rows.append({'bin': f'{b}~{b+19}', 'start': b, 'actual_pct': round(float(((sums >= b) & (sums < b + 20)).mean() * 100), 2), 'theory_pct': round(float(th) * 100, 2)})
save('sums', rows)

# 4. 연속 번호가 한 쌍 이상 있는 회차
has = np.array([any(b - a == 1 for a, b in zip(d[str(r)], d[str(r)][1:])) for r in rounds])
save('consec', [{'label': '연속 번호 있음', 'actual_pct': round(float(has.mean() * 100), 2), 'theory_pct': round((1 - comb(40, 6) / C45) * 100, 2)},
                {'label': '연속 번호 없음', 'actual_pct': round(float((~has).mean() * 100), 2), 'theory_pct': round(comb(40, 6) / C45 * 100, 2)}])

# 5. 등수별 확률 (보너스 1개 별도 추첨)
p = [(1, '6개 일치', 1 / C45), (2, '5개 + 보너스', 6 / C45), (3, '5개 일치', 6 * 38 / C45),
     (4, '4개 일치', comb(6, 4) * comb(39, 2) / C45), (5, '3개 일치', comb(6, 3) * comb(39, 3) / C45)]
save('prizes', [{'rank': f'{r}등', 'condition': c, 'one_in': round(1 / q), 'pct': q * 100} for r, c, q in p])

# 6. PCA 설명력
pr = PCA().fit(X).explained_variance_ratio_; pz = PCA().fit(Xr).explained_variance_ratio_
save('pca', [{'component': i + 1, 'real_pct': round(float(pr[i]) * 100, 3), 'random_pct': round(float(pz[i]) * 100, 3), 'flat_pct': round(100 / 44, 3)} for i in range(10)])

# 7. 2차원 지도: PCA, t-SNE, UMAP
rows = []
for kind, M in (('실제', X), ('무작위', Xr)):
    for meth, e in (('PCA', PCA(2).fit_transform(M)),
                    ('t-SNE', TSNE(2, perplexity=30, metric='jaccard', init='random', random_state=0).fit_transform(M.astype(bool))),
                    ('UMAP', umap.UMAP(n_neighbors=15, min_dist=0.1, metric='jaccard', random_state=0).fit_transform(M.astype(bool)))):
        e = (e - e.mean(0)) / e.std(0)
        rows += [{'method': meth, 'kind': kind, 'round': rounds[i], 'x': round(float(e[i, 0]), 3), 'y': round(float(e[i, 1]), 3)} for i in range(N)]
save('embed', rows)

# 8. 튀는 회차 (Isolation Forest): 실제와 무작위의 점수 분포 비교
iso = IsolationForest(n_estimators=300, random_state=0).fit(X); sc = -iso.score_samples(X)
iso2 = IsolationForest(n_estimators=300, random_state=0).fit(Xr); sc2 = -iso2.score_samples(Xr)
top = np.argsort(-sc)[:8]
save('anomaly', [{'round': rounds[i], 'numbers': ' · '.join(map(str, d[str(rounds[i])])), 'score': round(float(sc[i]), 4),
                  'pct_rank': round(float((sc2 < sc[i]).mean() * 100), 1)} for i in top])

# 9. 백테스트: 601회부터 매 회차, 그 전까지만 보고 6개를 골라 다음 회차와 비교
START, EVERY, W = 600, 25, 10
def lagged(M, t):  # t 이전 W회를 펼친 특징 → t회
    return M[t - W:t].ravel()
models = {}
def top6(score): return np.argsort(-score)[:6]
hits = {k: [] for k in ['무작위', '많이 나온 번호', '적게 나온 번호', '최근 50회 많이 나온 번호', 'k-평균 군집', '가우시안 혼합', '로지스틱 회귀', '신경망(MLP)', '랜덤 포레스트']}
fit_at = None
for t in range(START, N - 1):
    hist = X[:t + 1]; nxt = X[t + 1]
    if fit_at is None or t - fit_at >= EVERY:
        fit_at = t
        km = KMeans(8, n_init=3, random_state=0).fit(hist)
        gm = GaussianMixture(8, covariance_type='diag', random_state=0).fit(hist)
        F = np.array([lagged(X, s) for s in range(W, t + 1)]); Y = X[W:t + 1]
        lr = OneVsRestClassifier(LogisticRegression(C=0.1, max_iter=300)).fit(F, Y)
        mlp = MLPClassifier((64,), max_iter=300, random_state=0).fit(F, Y)
        rf = RandomForestClassifier(150, min_samples_leaf=5, random_state=0, n_jobs=-1).fit(F, Y)
    def cl_pick(model, labels, cur, centers):
        nxtl = [labels[i + 1] for i in range(len(labels) - 1) if labels[i] == cur]
        pc = np.bincount(nxtl, minlength=8).argmax() if nxtl else cur
        return top6(centers[pc])
    kl = km.predict(hist); gl = gm.predict(hist)
    picks = {
        '무작위': rng.choice(45, 6, replace=False),
        '많이 나온 번호': top6(hist.sum(0) + rng.random(45) * 1e-3),
        '적게 나온 번호': top6(-hist.sum(0) + rng.random(45) * 1e-3),
        '최근 50회 많이 나온 번호': top6(hist[-50:].sum(0) + rng.random(45) * 1e-3),
        'k-평균 군집': cl_pick(km, kl, kl[-1], km.cluster_centers_),
        '가우시안 혼합': cl_pick(gm, gl, gl[-1], gm.means_),
    }
    f = lagged(X, t + 1)[None, :]
    picks['로지스틱 회귀'] = top6(lr.predict_proba(f)[0])
    picks['신경망(MLP)'] = top6(mlp.predict_proba(f)[0])
    picks['랜덤 포레스트'] = top6(np.array([pp[0, 1] if pp.shape[1] > 1 else 0 for pp in rf.predict_proba(f)]))
    for k, v in picks.items(): hits[k].append(int(nxt[v].sum()))
family = {'무작위': '기준', '많이 나온 번호': '빈도 규칙', '적게 나온 번호': '빈도 규칙', '최근 50회 많이 나온 번호': '빈도 규칙',
          'k-평균 군집': '비지도학습', '가우시안 혼합': '비지도학습', '로지스틱 회귀': '지도학습', '신경망(MLP)': '지도학습', '랜덤 포레스트': '지도학습'}
rows = []
for k, h in hits.items():
    h = np.array(h); m = h.mean(); se = h.std(ddof=1) / math.sqrt(len(h))
    rows.append({'model': k, 'family': family[k], 'avg_hits': round(float(m), 3), 'ci_lo': round(float(m - 1.96 * se), 3), 'ci_hi': round(float(m + 1.96 * se), 3),
                 'n': int(len(h)), 'hit3_pct': round(float((h >= 3).mean() * 100), 2), 'theory': 0.8})
save('models', rows)
print(json.dumps(rows, ensure_ascii=False, indent=0))
