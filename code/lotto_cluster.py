# 로또 회차 군집화: 실루엣(실제 vs 무작위), k-평균·HDBSCAN 군집, 군집별 특징
import json, os, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.cluster import KMeans, HDBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
import umap
SRC = open(os.path.abspath(__file__), encoding='utf-8').read()
d = json.load(open('draws.json')); rounds = sorted(int(k) for k in d)
X = np.zeros((len(rounds), 45))
for i, r in enumerate(rounds): X[i, np.array(d[str(r)]) - 1] = 1
N = len(X); rng = np.random.default_rng(7)
Xr = np.zeros_like(X)
for i in range(N): Xr[i, rng.choice(45, 6, replace=False)] = 1
def save(name, rows):
    json.dump({'rows': rows, 'meta': [{'label': 'lotto_cluster.py', 'value': SRC, 'type': 'code', 'lang': 'python'}, {'label': 'Input', 'value': f'draws.csv (1~{N}회)'}]}, open(f'dash/{name}.json', 'w'), ensure_ascii=False)
# 1. k별 실루엣: 실제 vs 무작위 (무작위는 5번 반복 평균)
rows = []
for k in range(2, 11):
    s_real = silhouette_score(X, KMeans(k, n_init=5, random_state=0).fit_predict(X), metric='jaccard')
    s_ag = silhouette_score(X, AgglomerativeClustering(k, metric='jaccard', linkage='average').fit_predict(X.astype(bool)), metric='jaccard')
    sr = []
    for s in range(5):
        R = np.zeros_like(X); g = np.random.default_rng(100 + s)
        for i in range(N): R[i, g.choice(45, 6, replace=False)] = 1
        sr.append(silhouette_score(R, KMeans(k, n_init=5, random_state=0).fit_predict(R), metric='jaccard'))
    gm = GaussianMixture(k, covariance_type='diag', random_state=0).fit(X); gr = GaussianMixture(k, covariance_type='diag', random_state=0).fit(Xr)
    rows.append({'k': k, 'kmeans_real': round(float(s_real), 4), 'kmeans_random': round(float(np.mean(sr)), 4), 'agglo_real': round(float(s_ag), 4),
                 'gmm_bic_real': round(float(gm.bic(X))), 'gmm_bic_random': round(float(gr.bic(Xr)))})
    print(rows[-1], flush=True)
save('clustersil', rows)
# 2. 군집 라벨: k-평균(k=5, 원래 45칸) / HDBSCAN(UMAP 10차원 위에서)
K = 5
km = KMeans(K, n_init=10, random_state=0).fit(X); kl = km.labels_
Z = umap.UMAP(n_components=10, n_neighbors=15, min_dist=0.0, metric='jaccard', random_state=0).fit_transform(X.astype(bool))
hl = HDBSCAN(min_cluster_size=15).fit_predict(Z)
Zr = umap.UMAP(n_components=10, n_neighbors=15, min_dist=0.0, metric='jaccard', random_state=0).fit_transform(Xr.astype(bool))
hlr = HDBSCAN(min_cluster_size=15).fit_predict(Zr)
save('clusterlab', [{'round': rounds[i], 'kmeans': int(kl[i]) + 1, 'hdbscan': int(hl[i]) + 1 if hl[i] >= 0 else 0} for i in range(N)])
# 3. 군집별 특징 (k-평균)
rows = []
for c in range(K):
    m = kl == c; sub = X[m]; fr = sub.mean(0)
    top = np.argsort(-fr)[:6] + 1
    sums = np.array([sum(d[str(rounds[i])]) for i in np.where(m)[0]])
    rows.append({'cluster': f'군집 {c+1}', 'size': int(m.sum()), 'top_numbers': ' · '.join(map(str, sorted(top))),
                 'top_share_pct': round(float(np.sort(fr)[-6:].mean() * 100), 1), 'avg_sum': round(float(sums.mean()), 1),
                 'low_share_pct': round(float(sub[:, :23].sum(1).mean() / 6 * 100), 1)})
save('clusterprof', rows)
hn = int((hl >= 0).max() and len(set(hl) - {-1})); hnr = len(set(hlr) - {-1})
save('hdbsum', [{'kind': '실제', 'clusters': len(set(hl) - {-1}), 'noise_pct': round(float((hl < 0).mean() * 100), 1)},
                {'kind': '무작위', 'clusters': hnr, 'noise_pct': round(float((hlr < 0).mean() * 100), 1)}])
print(rows); print(json.load(open('dash/hdbsum.json'))['rows'])
