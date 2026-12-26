import json, numpy as np
from scipy.stats import chisquare, chi2_contingency
d = json.load(open('draws.json')); rounds = sorted(int(k) for k in d)
X = np.zeros((len(rounds), 45))
for i, r in enumerate(rounds): X[i, np.array(d[str(r)]) - 1] = 1
N = len(X); rng = np.random.default_rng(0)
def eras(M, size):
    out = []
    for s in range(0, len(M) - size + 1, size):
        c = M[s:s+size].sum(0); out.append((s, chisquare(c).pvalue, c))
    return out
def homog(M, size):
    tab = np.array([M[s:s+size].sum(0) for s in range(0, len(M) - size + 1, size)])
    return chi2_contingency(tab)[1]
def rand_M():
    R = np.zeros_like(X)
    for i in range(N): R[i, rng.choice(45, 6, replace=False)] = 1
    return R
ROWS=[]
for size in (50, 100, 250):
    E = eras(X, size); ps = np.array([p for _, p, _ in E])
    sims = [sum(p < 0.05 for _, p, _ in eras(R, size)) for R in [rand_M() for _ in range(200)]]
    print(f'\n[{size}회씩 {len(E)}구간] p<0.05 구간 {int((ps<0.05).sum())}개 (무작위면 평균 {np.mean(sims):.1f}개, 95% 범위 ~{np.percentile(sims,95):.0f}개) | 구간 간 차이 검정 p={homog(X,size):.3f}')
    ROWS.append({'window': f'{size}회씩', 'segments': len(E), 'sig_segments': int((ps<0.05).sum()), 'random_avg': round(float(np.mean(sims)),2), 'homog_p': round(float(homog(X,size)),3)})
    for s, p, c in E:
        if p < 0.05:
            hot = np.argsort(-c)[:3] + 1
            print(f'  {rounds[s]}~{rounds[s+size-1]}회 p={p:.3f}  많이 나온 번호 {list(hot)}')
# 편향 구간이 다음 구간에도 이어지나: 앞 100회 상위 6개 → 다음 100회 맞힌 개수
hits = []
for s in range(100, N - 100, 100):
    top = np.argsort(-X[s-100:s].sum(0))[:6]
    hits.append(X[s:s+100][:, top].sum(1).mean())
print(f'\n앞 100회 최다 6개를 다음 100회에 썼을 때 평균 {np.mean(hits):.3f}개 (무작위 0.8)')

import os
SRC=open(os.path.abspath(__file__),encoding='utf-8').read()
json.dump({'rows':ROWS,'meta':[{'label':'lotto_era.py','value':SRC,'type':'code','lang':'python'}]},open('dash/era.json','w'),ensure_ascii=False)
